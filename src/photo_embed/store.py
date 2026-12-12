"""SQLite storage: library roots, images, embeddings, OCR, annotations, jobs.

The database is the single source of truth for the index and all metadata;
photo folders are only ever read. Paths are stored relative to a library
root (NFC-normalised), so a root can move (/Volumes/shared -> /nas/shared)
without re-indexing. Hand-made annotations are keyed by the photo's content
hash (see hashing.py), so they follow the photo across moves and duplicates.

One Store (one connection) per thread. The embedding matrix cache is shared
between threads and invalidated through a generation counter stored in the
database, so it also notices changes made by other processes.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import timing
from .library import nfc, resolve_path

SCHEMA_VERSION = 11
PURGE_DAYS = 30  # removed roots keep their index data this long (restorable)

def new_person_uid() -> str:
    return f"p-{uuid.uuid4()}"


SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);

CREATE TABLE IF NOT EXISTS roots (
    id              INTEGER PRIMARY KEY,
    name            TEXT NOT NULL UNIQUE,
    path            TEXT NOT NULL,
    kind            TEXT NOT NULL DEFAULT 'archive',   -- archive (read-only) | inbox (writable, later)
    status          TEXT NOT NULL DEFAULT 'unknown',   -- online | offline | unknown
    status_detail   TEXT,
    last_scan_at    REAL,
    last_scan_files INTEGER,
    added_at        REAL NOT NULL,
    paused          INTEGER NOT NULL DEFAULT 0,        -- 1: not scanned or indexed (photos stay searchable)
    skip_dirs       TEXT,                              -- newline-separated folder names / relative paths to skip
    removed_at      REAL,                              -- soft-removed: hidden, purged after PURGE_DAYS
    backup          INTEGER NOT NULL DEFAULT 0         -- 1: copies of photos kept elsewhere; shown only if not elsewhere
);

CREATE TABLE IF NOT EXISTS images (
    id            INTEGER PRIMARY KEY,
    root_id       INTEGER NOT NULL REFERENCES roots(id) ON DELETE CASCADE,
    rel_path      TEXT NOT NULL,          -- NFC, relative to the root
    size          INTEGER NOT NULL,
    mtime         REAL NOT NULL,
    content_hash  TEXT,                   -- hashing.image_data_hash, NULL until computed
    width         INTEGER,
    height        INTEGER,
    taken_at      TEXT,                   -- local capture time "YYYY-MM-DD[ HH:MM:SS]"
    date_source   TEXT,                   -- exif | filename
    lat           REAL,                   -- GPS position (WGS84) and altitude (m)
    lon           REAL,
    alt           REAL,
    camera        TEXT,                   -- "Canon EOS R5"
    lens          TEXT,
    focal_mm      REAL,
    fnumber       REAL,
    exposure_s    REAL,
    iso           INTEGER,
    file_caption  TEXT,                   -- a caption stored in the file by a photo program (read only)
    meta_version  INTEGER,                -- images.META_VERSION that filled the columns above (NULL: not yet)
    place         TEXT,                   -- "Hanko, Uusimaa, Finland" (from lat/lon, offline)
    place_names   TEXT,                   -- searchable place names in several languages
    place_version INTEGER,
    thumb         TEXT,                   -- relative to the data dir
    indexed_at    REAL NOT NULL,
    missing_since REAL,                   -- set when a scan of an online root no longer finds it
    UNIQUE (root_id, rel_path)
);
CREATE INDEX IF NOT EXISTS images_content_hash ON images(content_hash);

CREATE TABLE IF NOT EXISTS embeddings (
    image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    model    TEXT NOT NULL,
    dim      INTEGER NOT NULL,
    vec      BLOB NOT NULL,
    PRIMARY KEY (image_id, model)
);

CREATE TABLE IF NOT EXISTS ocr (
    image_id INTEGER PRIMARY KEY REFERENCES images(id) ON DELETE CASCADE,
    engine   TEXT NOT NULL,
    lines    TEXT NOT NULL,               -- JSON [[text, confidence, [x, y, w, h]], ...]
    norm     TEXT NOT NULL                -- ocr.normalize()d tokens
);

-- Searchable text per image: OCR text, hand-made notes (tags, caption), folder names.
CREATE VIRTUAL TABLE IF NOT EXISTS text_fts USING fts5(image_id UNINDEXED, ocr, notes, path, place);
CREATE VIRTUAL TABLE IF NOT EXISTS text_vocab USING fts5vocab(text_fts, row);  -- every word in it (read-only view)

-- Hand-made annotations, keyed by content hash.
CREATE TABLE IF NOT EXISTS tags (
    id           TEXT PRIMARY KEY,        -- UUID
    content_hash TEXT NOT NULL,
    kind         TEXT NOT NULL DEFAULT 'keyword',   -- keyword | person | sail | ...
    value        TEXT NOT NULL,
    region       TEXT,                    -- JSON [x, y, w, h], 0..1 on the EXIF-rotated image
    origin       TEXT NOT NULL DEFAULT 'local',     -- local | cloud
    author       TEXT,
    status       TEXT NOT NULL DEFAULT 'active',    -- active | pending | hidden
    created_at   REAL NOT NULL,
    updated_at   REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS tags_content_hash ON tags(content_hash);

-- Faces found in photos (optional, see faces.py). Keyed by content hash, like tags.
CREATE TABLE IF NOT EXISTS faces (
    id           INTEGER PRIMARY KEY,
    content_hash TEXT NOT NULL,
    model        TEXT NOT NULL,
    x REAL NOT NULL, y REAL NOT NULL, w REAL NOT NULL, h REAL NOT NULL,  -- 0..1 on the EXIF-rotated image
    score        REAL NOT NULL,           -- detection confidence
    embedding    BLOB NOT NULL,           -- float32, L2-normalised
    created_at   REAL NOT NULL,
    status       TEXT,                    -- NULL: not reviewed | named | stranger | notface
    person_id    INTEGER,                 -- set when status = 'named'
    named_at     REAL
);
CREATE INDEX IF NOT EXISTS faces_hash ON faces(content_hash);
CREATE INDEX IF NOT EXISTS faces_person ON faces(person_id);
CREATE TABLE IF NOT EXISTS people (
    id         INTEGER PRIMARY KEY,
    name       TEXT NOT NULL UNIQUE COLLATE NOCASE,
    created_at REAL NOT NULL,
    note       TEXT,                    -- the owner's note ("Venla's sailing buddy"): shown, not searched
    uid        TEXT                     -- permanent id ("p-<uuid>"): kept through renames, shared with others
);
CREATE TABLE IF NOT EXISTS share_sources (    -- family members whose shared faces were imported (sharing.py)
    id          INTEGER PRIMARY KEY,
    annotator   TEXT NOT NULL UNIQUE,         -- their installation's permanent id
    name        TEXT NOT NULL,                -- what they call themselves
    exported_at TEXT,
    imported_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS shared_people (    -- the people in a source's latest bundle
    source_id INTEGER NOT NULL REFERENCES share_sources(id) ON DELETE CASCADE,
    uid       TEXT NOT NULL,                  -- their permanent id
    label     TEXT NOT NULL,                  -- the name they use
    status    TEXT NOT NULL,                  -- linked | new (made here by the import) | pending (the name is
                                              -- someone else's here: same or different person, to decide)
    PRIMARY KEY (source_id, uid)
);
CREATE TABLE IF NOT EXISTS shared_faces (     -- what those people look like: only for suggesting names
    id        INTEGER PRIMARY KEY,
    source_id INTEGER NOT NULL REFERENCES share_sources(id) ON DELETE CASCADE,
    uid       TEXT NOT NULL,                  -- whose face (permanent id; used once it is known here)
    year      INTEGER,
    embedding BLOB NOT NULL                   -- float32, L2-normalised
);
CREATE INDEX IF NOT EXISTS shared_faces_source ON shared_faces(source_id);
CREATE TABLE IF NOT EXISTS shared_decisions (  -- "this face is / is not them" from a source, on a photo here
    id           INTEGER PRIMARY KEY,
    source_id    INTEGER NOT NULL REFERENCES share_sources(id) ON DELETE CASCADE,
    content_hash TEXT NOT NULL,               -- the photo here it was matched to
    matched      TEXT NOT NULL,               -- exact (the same file content) | similar (a copy: time + look)
    x REAL NOT NULL, y REAL NOT NULL, w REAL NOT NULL, h REAL NOT NULL,   -- the face box, 0..1
    kind         TEXT NOT NULL,               -- named | not
    uid          TEXT NOT NULL,               -- whom (permanent id)
    at           TEXT
);
CREATE INDEX IF NOT EXISTS shared_decisions_source ON shared_decisions(source_id);
CREATE TABLE IF NOT EXISTS shared_applied (   -- faces named here from a trusted source (`unshare` undoes them)
    face_id   INTEGER PRIMARY KEY,
    source_id INTEGER NOT NULL REFERENCES share_sources(id) ON DELETE CASCADE,
    person_id INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS images_taken_at ON images(taken_at);
CREATE TABLE IF NOT EXISTS person_aliases (  -- permanent ids of people merged into another one
    uid       TEXT PRIMARY KEY,
    person_id INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS person_groups (  -- the owner's groups of people ("purjehdus", "family")
    person_id INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
    name      TEXT NOT NULL COLLATE NOCASE,
    PRIMARY KEY (person_id, name)
);
CREATE TABLE IF NOT EXISTS face_quality (   -- how good the face picture is (facequality.py)
    face_id  INTEGER PRIMARY KEY,
    found    INTEGER,                     -- the face points were found on it; NULL: no picture
    roll     REAL, yaw REAL,              -- tilt in degrees; turn: nose off the eye middle, in eye distances
    bright   REAL, contrast REAL, sharp REAL,
    kps      BLOB                         -- float32 5×2: eyes, nose, mouth corners, 0..1 on the face picture
);
CREATE TABLE IF NOT EXISTS face_rejects (   -- "this face is not that person" (kept for suggestions)
    face_id   INTEGER NOT NULL,
    person_id INTEGER NOT NULL,
    PRIMARY KEY (face_id, person_id)
);
CREATE TABLE IF NOT EXISTS face_scans (     -- photos already looked at (also those without faces)
    content_hash TEXT NOT NULL,
    model        TEXT NOT NULL,
    faces        INTEGER NOT NULL,
    scanned_at   REAL NOT NULL,
    PRIMARY KEY (content_hash, model)
);

CREATE TABLE IF NOT EXISTS captions (
    content_hash TEXT PRIMARY KEY,
    text         TEXT NOT NULL,
    origin       TEXT NOT NULL DEFAULT 'local',
    author       TEXT,
    updated_at   REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS comments (
    id           TEXT PRIMARY KEY,
    content_hash TEXT NOT NULL,
    text         TEXT NOT NULL,
    origin       TEXT NOT NULL DEFAULT 'local',
    author       TEXT,
    status       TEXT NOT NULL DEFAULT 'active',
    created_at   REAL NOT NULL,
    updated_at   REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS comments_content_hash ON comments(content_hash);

CREATE TABLE IF NOT EXISTS event_edits (   -- the user's changes to the automatic events (events.py)
    kind         TEXT NOT NULL,   -- split | join (before this photo) | event | trip (title/hidden of the one with it)
    content_hash TEXT NOT NULL,
    title        TEXT,
    hidden       INTEGER NOT NULL DEFAULT 0,
    updated_at   REAL NOT NULL,
    PRIMARY KEY (kind, content_hash)
);

CREATE TABLE IF NOT EXISTS jobs (
    id         INTEGER PRIMARY KEY,
    root_id    INTEGER NOT NULL REFERENCES roots(id) ON DELETE CASCADE,
    rel_path   TEXT NOT NULL,
    kind       TEXT NOT NULL DEFAULT 'index',
    status     TEXT NOT NULL DEFAULT 'pending',   -- pending | running | failed
    attempts   INTEGER NOT NULL DEFAULT 0,
    error      TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    UNIQUE (root_id, rel_path, kind)
);
"""

MAX_JOB_ATTEMPTS = 3


class NeedsMigration(Exception):
    pass


@dataclass
class Root:
    id: int
    name: str
    path: str
    kind: str
    status: str
    status_detail: str | None
    last_scan_at: float | None
    last_scan_files: int | None
    paused: bool = False
    skip_dirs: str | None = None
    removed_at: float | None = None
    backup: bool = False

    @property
    def skip_list(self) -> list[str]:
        return [x.strip().strip("/") for x in (self.skip_dirs or "").splitlines() if x.strip().strip("/")]

    @property
    def active(self) -> bool:
        """Scanned and indexed (not paused, not removed)."""
        return not self.paused and self.removed_at is None


@dataclass
class FileState:
    id: int
    size: int
    mtime: float
    content_hash: str | None
    missing_since: float | None
    has_embedding: bool
    has_ocr: bool


@dataclass
class ImageState:
    id: int
    content_hash: str | None
    thumb: str | None
    width: int | None
    size: int


@dataclass
class Job:
    id: int
    root_id: int
    rel_path: str
    attempts: int


@dataclass
class Hit:
    image_id: int
    path: str
    thumb: str | None
    taken_at: str | None
    score: float
    text: str | None = None  # matched OCR/notes text, if any
    km: float | None = None  # distance from the place searched for ("near Inkoo"), if it has GPS
    located: str | None = None  # for a place search: "gps" | "guessed" (from a photo taken close in time) | "unknown"
    why: list = field(default_factory=list)  # hints of what matched: {"kind", "text", "match": [...]}


GUESS_WINDOW_H = 3  # a photo without GPS is placed where the nearest photo with GPS within this many hours was
_GUESSES: dict[str, tuple] = {}  # db path -> (generation, guesses)
SOFT_EXTRA = 2   # a number in a query also matches one up to this many digits longer ("30587" ~ "030587")
_NUMBERS: dict[str, tuple] = {}  # db path -> (text version, numbers in the text)

META_COLS = ("lat", "lon", "alt", "camera", "lens", "focal_mm", "fnumber", "exposure_s", "iso", "file_caption")
_LIVE = "root_id IN (SELECT id FROM roots WHERE removed_at IS NULL)"
_ROOT_COLS = ("id, name, path, kind, status, status_detail, last_scan_at, last_scan_files, "
              "paused, skip_dirs, removed_at, backup")

# Shared across Store instances/threads: (db_path, model) -> (generation, matrix, meta, taken_at array,
# copy aliases, {(image id, content hash): matrix row})
_MATRIX_CACHE: dict[tuple[str, str], tuple[int, np.ndarray, list[tuple], np.ndarray, dict[int, int], dict]] = {}


def shown_copies(rows: list, hash_col: int, id_col: int = 0) -> tuple[list, dict[int, int]]:
    """One row per picture: of identical copies (same content hash) the first row is kept, so order
    the rows by preference (copies in backup folders last, then the oldest). Returns the kept rows
    and {left-out image id: kept image id}."""
    kept, aliases, first = [], {}, {}
    for r in rows:
        h = r[hash_col]
        if h is None:
            kept.append(r)
        elif h in first:
            aliases[r[id_col]] = first[h]
        else:
            first[h] = r[id_col]
            kept.append(r)
    return kept, aliases
_MATRIX_LOCK = threading.Lock()


def _is_v1(conn: sqlite3.Connection) -> bool:
    cols = [r[1] for r in conn.execute("PRAGMA table_info(images)")]
    return "path" in cols and "root_id" not in cols


def _connect(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, timeout=30)
    conn.execute("PRAGMA busy_timeout=30000")
    # WAL is kept in the file once set. Setting it doesn't wait for a busy database (SQLite answers
    # "locked" at once): a new index opened by two threads at the same time (the page asking for the
    # status while the background thread starts) would fail, so it is tried again.
    for attempt in range(300):
        try:
            if conn.execute("PRAGMA journal_mode").fetchone()[0].lower() != "wal":
                conn.execute("PRAGMA journal_mode=WAL")
            break
        except sqlite3.OperationalError as e:
            if "locked" not in str(e) or attempt == 299:
                raise
            time.sleep(0.1)
    return conn


class Store:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.data_dir = self.db_path.parent
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.conn = _connect(self.db_path)
        if _is_v1(self.conn):
            self.conn.close()
            raise NeedsMigration(
                f"{self.db_path} uses the old (v1) schema with absolute paths. Run "
                "`photo-embed migrate --map OLD_FOLDER=NEW_FOLDER ...` once to convert it.")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.executescript(SCHEMA)
        self.conn.execute("INSERT OR IGNORE INTO meta VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))
        self.conn.execute("INSERT OR IGNORE INTO meta VALUES ('generation', '0')")
        self.conn.commit()
        self._dirty = False  # embeddings/visibility changed -> bump generation on commit
        self._upgrade()
        self._ensure_ids()

    def _upgrade(self) -> None:
        version = int(self.conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()[0])
        if version >= SCHEMA_VERSION:
            return
        if version < 3:
            # v3: date_source + dates from file names; folder names in the text index
            from .dates import date_from_path

            cols = [r[1] for r in self.conn.execute("PRAGMA table_info(images)")]
            if "date_source" not in cols:
                self.conn.execute("ALTER TABLE images ADD COLUMN date_source TEXT")
            self.conn.execute("UPDATE images SET date_source = 'exif' WHERE taken_at IS NOT NULL AND date_source IS NULL")
            for image_id, rel in self.conn.execute(
                    "SELECT id, rel_path FROM images WHERE taken_at IS NULL").fetchall():
                d = date_from_path(rel)
                if d:
                    self.conn.execute("UPDATE images SET taken_at = ?, date_source = 'filename' WHERE id = ?",
                                      (d, image_id))
            # (the text index gains its folder column in the v5 step below, which rebuilds it)
        if version < 4:
            # v4: pausing, skipped folders and soft removal of roots
            cols = [r[1] for r in self.conn.execute("PRAGMA table_info(roots)")]
            for col, decl in (("paused", "INTEGER NOT NULL DEFAULT 0"), ("skip_dirs", "TEXT"),
                              ("removed_at", "REAL")):
                if col not in cols:
                    self.conn.execute(f"ALTER TABLE roots ADD COLUMN {col} {decl}")
        if version < 6:
            # v6: naming faces (columns added to the face table of step 1)
            cols = [r[1] for r in self.conn.execute("PRAGMA table_info(faces)")]
            for col, typ in (("status", "TEXT"), ("person_id", "INTEGER"), ("named_at", "REAL")):
                if col not in cols:
                    self.conn.execute(f"ALTER TABLE faces ADD COLUMN {col} {typ}")
        if version < 7:
            # v7: a note per person (person groups are a new table)
            if "note" not in [r[1] for r in self.conn.execute("PRAGMA table_info(people)")]:
                self.conn.execute("ALTER TABLE people ADD COLUMN note TEXT")
        if version < 8:
            # v8: backup roots (their copies give way to the same photo elsewhere)
            if "backup" not in [r[1] for r in self.conn.execute("PRAGMA table_info(roots)")]:
                self.conn.execute("ALTER TABLE roots ADD COLUMN backup INTEGER NOT NULL DEFAULT 0")
        if version < 5:
            # v5: GPS, camera and exposure metadata, place names (searchable)
            cols = [r[1] for r in self.conn.execute("PRAGMA table_info(images)")]
            for col, decl in (("lat", "REAL"), ("lon", "REAL"), ("alt", "REAL"), ("camera", "TEXT"),
                              ("lens", "TEXT"), ("focal_mm", "REAL"), ("fnumber", "REAL"),
                              ("exposure_s", "REAL"), ("iso", "INTEGER"), ("meta_version", "INTEGER"),
                              ("place", "TEXT"), ("place_names", "TEXT"), ("place_version", "INTEGER")):
                if col not in cols:
                    self.conn.execute(f"ALTER TABLE images ADD COLUMN {col} {decl}")
            self.conn.execute("DROP TABLE IF EXISTS text_fts")
            self.conn.execute(
                "CREATE VIRTUAL TABLE text_fts USING fts5(image_id UNINDEXED, ocr, notes, path, place)")
            self.rebuild_text()
        if version < 9:
            # v9: captions stored in the files (read with the other metadata: META_VERSION 2)
            if "file_caption" not in [r[1] for r in self.conn.execute("PRAGMA table_info(images)")]:
                self.conn.execute("ALTER TABLE images ADD COLUMN file_caption TEXT")
        if version < 10:
            # v10: captions read better (UTF-8 read as Latin-1 repaired, editor notes left out):
            # the photos with one are read again
            self.conn.execute("UPDATE images SET meta_version = NULL WHERE file_caption IS NOT NULL")
        if version < 11:
            # v11: permanent person ids (filled in by _ensure_ids below)
            if "uid" not in [r[1] for r in self.conn.execute("PRAGMA table_info(people)")]:
                self.conn.execute("ALTER TABLE people ADD COLUMN uid TEXT")
        self.conn.execute("UPDATE meta SET value = ? WHERE key = 'schema_version'", (str(SCHEMA_VERSION),))
        self._dirty = True
        self.commit()

    def _ensure_ids(self) -> None:
        """Every person has a permanent id, and this installation an annotator id (for sharing)."""
        self.conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS people_uid ON people(uid)")
        missing = [pid for (pid,) in self.conn.execute("SELECT id FROM people WHERE uid IS NULL")]
        self.conn.executemany("UPDATE people SET uid = ? WHERE id = ?", [(new_person_uid(), pid) for pid in missing])
        self.conn.execute("INSERT OR IGNORE INTO meta VALUES ('annotator_id', ?)", (f"a-{uuid.uuid4()}",))
        self.conn.commit()

    def annotator_id(self) -> str:
        """This installation's permanent id, recorded with what is shared from it."""
        return self.conn.execute("SELECT value FROM meta WHERE key = 'annotator_id'").fetchone()[0]

    def close(self) -> None:
        self.conn.close()

    def commit(self) -> None:
        if self._dirty:
            self.conn.execute("UPDATE meta SET value = CAST(value AS INTEGER) + 1 WHERE key = 'generation'")
            self._dirty = False
        self.conn.commit()

    def generation(self) -> int:
        return int(self.conn.execute("SELECT value FROM meta WHERE key = 'generation'").fetchone()[0])

    # ---- roots ------------------------------------------------------------

    def roots(self, include_removed: bool = False) -> list[Root]:
        where = "" if include_removed else "WHERE removed_at IS NULL"
        return [Root(*r) for r in self.conn.execute(f"SELECT {_ROOT_COLS} FROM roots {where} "
                                     "ORDER BY removed_at IS NOT NULL, name COLLATE NOCASE")]

    def root(self, key: str | int) -> Root | None:
        """A root by id or name, including removed ones."""
        col = "id" if isinstance(key, int) else "name"
        row = self.conn.execute(f"SELECT {_ROOT_COLS} FROM roots WHERE {col} = ?", (key,)).fetchone()
        return Root(*row) if row else None

    def add_root(self, name: str, path: str, kind: str = "archive", skip_dirs: str | None = None) -> Root:
        try:
            self.conn.execute("INSERT INTO roots (name, path, kind, added_at, skip_dirs) VALUES (?, ?, ?, ?, ?)",
                              (name, path, kind, time.time(), skip_dirs or None))
        except sqlite3.IntegrityError:
            raise ValueError(f"the name “{name}” is already used") from None
        self.commit()
        return self.root(name)

    def update_root(self, root_id: int, *, name: str | None = None, path: str | None = None,
                    paused: bool | None = None, skip_dirs: str | None = None, backup: bool | None = None) -> Root:
        """Rename, re-point (files keep their index data), pause/resume, change skipped folders, or mark
        as a backup."""
        sets, args = [], []
        if name is not None:
            sets.append("name = ?"); args.append(name)
        if path is not None:
            sets.append("path = ?, status = 'unknown'"); args.append(path)
            self._dirty = True
        if paused is not None:
            sets.append("paused = ?"); args.append(int(paused))
        if skip_dirs is not None:
            sets.append("skip_dirs = ?"); args.append(skip_dirs.strip() or None)
        if backup is not None:
            sets.append("backup = ?"); args.append(int(backup))
            self._dirty = True  # which copy of a photo is shown
        if sets:
            try:
                self.conn.execute(f"UPDATE roots SET {', '.join(sets)} WHERE id = ?", (*args, root_id))
            except sqlite3.IntegrityError:
                raise ValueError(f"the name “{name}” is already used") from None
            if paused:
                self.conn.execute("UPDATE jobs SET status = 'pending' WHERE root_id = ? AND status = 'running'",
                                  (root_id,))
            self.commit()
        return self.root(root_id)

    def soft_remove_root(self, root_id: int) -> int:
        """Hide a root and its photos; the index data is kept for PURGE_DAYS so it can be restored."""
        self.conn.execute("UPDATE roots SET removed_at = ? WHERE id = ? AND removed_at IS NULL",
                          (time.time(), root_id))
        self.conn.execute("DELETE FROM jobs WHERE root_id = ?", (root_id,))
        self._dirty = True
        self.commit()
        return self.conn.execute("SELECT COUNT(*) FROM images WHERE root_id = ?", (root_id,)).fetchone()[0]

    def restore_root(self, root_id: int) -> None:
        self.conn.execute("UPDATE roots SET removed_at = NULL, status = 'unknown' WHERE id = ?", (root_id,))
        self._dirty = True
        self.commit()

    def purge_removed_roots(self, older_than: float = PURGE_DAYS * 86400) -> list[str]:
        """Permanently delete index data of roots removed at least `older_than` seconds ago."""
        cutoff = time.time() - older_than
        names = [r[0] for r in self.conn.execute(
            "SELECT name FROM roots WHERE removed_at IS NOT NULL AND removed_at <= ?", (cutoff,))]
        for name in names:
            self.remove_root(name)
        return names

    def root_counts(self) -> dict[int, dict]:
        """Per root: photos (visible), missing, queued and failed jobs."""
        out: dict[int, dict] = {}
        for rid, photos, missing in self.conn.execute(
                """SELECT root_id, SUM(missing_since IS NULL), SUM(missing_since IS NOT NULL)
                   FROM images GROUP BY root_id"""):
            out.setdefault(rid, {}).update(photos=photos, missing=missing)
        for rid, status, n in self.conn.execute("SELECT root_id, status, COUNT(*) FROM jobs GROUP BY 1, 2"):
            key = "failed" if status == "failed" else "queued"
            d = out.setdefault(rid, {})
            d[key] = d.get(key, 0) + n
        for rid, n in self.conn.execute(  # photos that are also in another folder of the library
                """SELECT i.root_id, COUNT(*) FROM images i
                   WHERE i.missing_since IS NULL AND i.content_hash IS NOT NULL AND EXISTS (
                       SELECT 1 FROM images o JOIN roots r ON r.id = o.root_id
                       WHERE o.content_hash = i.content_hash AND o.root_id <> i.root_id
                         AND o.missing_since IS NULL AND r.removed_at IS NULL)
                   GROUP BY i.root_id"""):
            out.setdefault(rid, {})["elsewhere"] = n
        return out

    def move_root(self, name: str, new_path: str) -> None:
        self.update_root(self.root(name).id, path=new_path)

    def remove_root(self, name: str) -> int:
        """Delete a root and its index data now (thumbnails no longer used by others too)."""
        root = self.root(name)
        if root is None:
            return 0
        ids = [r[0] for r in self.conn.execute("SELECT id FROM images WHERE root_id = ?", (root.id,))]
        thumbs = {r[0] for r in self.conn.execute(
            "SELECT thumb FROM images WHERE root_id = ? AND thumb IS NOT NULL", (root.id,))}
        self.conn.executemany("DELETE FROM text_fts WHERE image_id = ?", [(i,) for i in ids])
        self.conn.execute("DELETE FROM roots WHERE id = ?", (root.id,))
        still_used = {r[0] for r in self.conn.execute("SELECT DISTINCT thumb FROM images WHERE thumb IS NOT NULL")}
        thumb_dir = (self.data_dir / "thumbs").resolve()
        for t in thumbs - still_used:
            p = (self.data_dir / t).resolve()
            if thumb_dir in p.parents:  # only ever delete our own thumbnails
                p.unlink(missing_ok=True)
        self._dirty = True
        self.commit()
        return len(ids)

    def set_root_status(self, root_id: int, status: str, detail: str | None = None,
                        files: int | None = None) -> None:
        if files is None:
            self.conn.execute("UPDATE roots SET status = ?, status_detail = ? WHERE id = ?",
                              (status, detail, root_id))
        else:
            self.conn.execute(
                """UPDATE roots SET status = ?, status_detail = ?, last_scan_at = ?, last_scan_files = ?
                   WHERE id = ?""", (status, detail, time.time(), files, root_id))

    def root_for_path(self, path: str) -> tuple[Root, str] | None:
        """The root containing an absolute path, and the NFC path relative to it."""
        path = os.path.abspath(os.path.expanduser(path))
        best = None
        for root in self.roots():
            prefix = root.path.rstrip("/") + "/"
            if path.startswith(prefix) and (best is None or len(root.path) > len(best.path)):
                best = root
        if best is None:
            return None
        return best, nfc(path[len(best.path.rstrip("/")) + 1:])

    # ---- scanning ---------------------------------------------------------

    def root_files(self, root_id: int, model: str, ocr_engine: str | None) -> dict[str, FileState]:
        rows = self.conn.execute(
            """SELECT i.rel_path, i.id, i.size, i.mtime, i.content_hash, i.missing_since,
                      EXISTS(SELECT 1 FROM embeddings e WHERE e.image_id = i.id AND e.model = ?),
                      EXISTS(SELECT 1 FROM ocr o WHERE o.image_id = i.id AND o.engine = ?)
               FROM images i WHERE i.root_id = ?""",
            (model, ocr_engine or "", root_id))
        return {r[0]: FileState(r[1], r[2], r[3], r[4], r[5], bool(r[6]), bool(r[7])) for r in rows}

    def set_missing(self, image_ids: list[int]) -> None:
        if image_ids:
            now = time.time()
            self.conn.executemany("UPDATE images SET missing_since = ? WHERE id = ?",
                                  [(now, i) for i in image_ids])
            self._dirty = True

    def clear_missing(self, image_ids: list[int]) -> None:
        if image_ids:
            self.conn.executemany("UPDATE images SET missing_since = NULL WHERE id = ?",
                                  [(i,) for i in image_ids])
            self._dirty = True

    def missing_images(self, root_id: int | None = None, older_than: float = 0) -> list[tuple[int, str, str]]:
        """(image_id, root name, rel_path) of images missing for at least `older_than` seconds."""
        cutoff = time.time() - older_than
        sql = """SELECT i.id, r.name, i.rel_path FROM images i JOIN roots r ON r.id = i.root_id
                 WHERE i.missing_since IS NOT NULL AND i.missing_since <= ? AND r.status = 'online'
                   AND r.removed_at IS NULL"""
        args: list = [cutoff]
        if root_id is not None:
            sql += " AND r.id = ?"
            args.append(root_id)
        return self.conn.execute(sql, args).fetchall()

    def delete_images(self, image_ids: list[int]) -> None:
        thumb_dir = (self.data_dir / "thumbs").resolve()
        for image_id in image_ids:
            row = self.conn.execute("SELECT thumb FROM images WHERE id = ?", (image_id,)).fetchone()
            self.conn.execute("DELETE FROM text_fts WHERE image_id = ?", (image_id,))
            self.conn.execute("DELETE FROM images WHERE id = ?", (image_id,))
            if row and row[0]:
                in_use = self.conn.execute("SELECT 1 FROM images WHERE thumb = ?", (row[0],)).fetchone()
                p = (self.data_dir / row[0]).resolve()
                if not in_use and thumb_dir in p.parents:
                    p.unlink(missing_ok=True)
        self._dirty = True

    # ---- jobs -------------------------------------------------------------

    def enqueue(self, root_id: int, rel_paths: list[str], kind: str = "index") -> int:
        """Queue work for files; returns how many jobs were added (or failed ones re-armed)."""
        now = time.time()
        before = self.conn.total_changes
        self.conn.executemany(
            """INSERT INTO jobs (root_id, rel_path, kind, created_at, updated_at) VALUES (?, ?, ?, ?, ?)
               ON CONFLICT(root_id, rel_path, kind) DO NOTHING""",
            [(root_id, p, kind, now, now) for p in rel_paths])
        return self.conn.total_changes - before

    def claim_jobs(self, limit: int) -> list[Job]:
        rows = self.conn.execute(
            """SELECT j.id, j.root_id, j.rel_path, j.attempts FROM jobs j JOIN roots r ON r.id = j.root_id
               WHERE j.status = 'pending' AND r.status = 'online' AND r.paused = 0 AND r.removed_at IS NULL
               ORDER BY j.id LIMIT ?""",
            (limit,)).fetchall()
        self.conn.executemany("UPDATE jobs SET status = 'running', updated_at = ? WHERE id = ?",
                              [(time.time(), r[0]) for r in rows])
        self.conn.commit()
        return [Job(*r) for r in rows]

    def finish_job(self, job_id: int) -> None:
        self.conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))

    def fail_job(self, job_id: int, error: str) -> None:
        self.conn.execute(
            """UPDATE jobs SET attempts = attempts + 1, error = ?, updated_at = ?,
                 status = CASE WHEN attempts + 1 >= ? THEN 'failed' ELSE 'pending' END
               WHERE id = ?""", (error[:500], time.time(), MAX_JOB_ATTEMPTS, job_id))

    def requeue_running(self) -> None:
        """After a crash/restart, jobs left 'running' go back to the queue."""
        self.conn.execute("UPDATE jobs SET status = 'pending' WHERE status = 'running'")
        self.conn.commit()

    def retry_failed(self) -> int:
        n = self.conn.execute("UPDATE jobs SET status = 'pending', attempts = 0 WHERE status = 'failed'").rowcount
        self.conn.commit()
        return n

    def job_counts(self) -> dict[str, int]:
        return dict(self.conn.execute("SELECT status, COUNT(*) FROM jobs GROUP BY status").fetchall())

    def failed_jobs(self, limit: int = 10) -> list[tuple[str, str, str]]:
        return self.conn.execute(
            """SELECT r.name, j.rel_path, j.error FROM jobs j JOIN roots r ON r.id = j.root_id
               WHERE j.status = 'failed' ORDER BY j.updated_at DESC LIMIT ?""", (limit,)).fetchall()

    # ---- images, embeddings, OCR -----------------------------------------

    def image_state(self, root_id: int, rel_path: str) -> ImageState | None:
        row = self.conn.execute(
            "SELECT id, content_hash, thumb, width, size FROM images WHERE root_id = ? AND rel_path = ?",
            (root_id, rel_path)).fetchone()
        return ImageState(*row) if row else None

    def upsert_image(self, *, root_id: int, rel_path: str, size: int, mtime: float, content_hash: str,
                     width: int | None = None, height: int | None = None, taken_at: str | None = None,
                     date_source: str | None = None, thumb: str | None = None, meta: dict | None = None) -> int:
        """Insert/update an image. `meta` (images.read_meta) replaces the camera/GPS columns; without it
        they are kept but marked stale, so the metadata pass re-reads them from the file."""
        from .images import META_VERSION

        m = meta or {}
        meta_vals = [m.get(k) for k in META_COLS] + [META_VERSION if meta is not None else None]
        prev = self.image_state(root_id, rel_path)
        prev_caption = self.conn.execute("SELECT file_caption FROM images WHERE id = ?",
                                         (prev.id,)).fetchone()[0] if prev else None
        if prev and prev.content_hash and prev.content_hash != content_hash:
            # The file's image content changed: derived data is stale.
            self.conn.execute("DELETE FROM embeddings WHERE image_id = ?", (prev.id,))
            self.conn.execute("DELETE FROM ocr WHERE image_id = ?", (prev.id,))
            self._dirty = True
        (image_id,) = self.conn.execute(
            """INSERT INTO images (root_id, rel_path, size, mtime, content_hash, width, height,
                                   taken_at, date_source, thumb, indexed_at,
                                   lat, lon, alt, camera, lens, focal_mm, fnumber, exposure_s, iso, file_caption,
                                   meta_version)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(root_id, rel_path) DO UPDATE SET
                 size = excluded.size, mtime = excluded.mtime, content_hash = excluded.content_hash,
                 width = COALESCE(excluded.width, width), height = COALESCE(excluded.height, height),
                 taken_at = COALESCE(excluded.taken_at, taken_at),
                 date_source = COALESCE(excluded.date_source, date_source),
                 thumb = COALESCE(excluded.thumb, thumb),
                 indexed_at = excluded.indexed_at, missing_since = NULL,
                 lat = IIF(excluded.meta_version IS NULL, lat, excluded.lat),
                 lon = IIF(excluded.meta_version IS NULL, lon, excluded.lon),
                 alt = IIF(excluded.meta_version IS NULL, alt, excluded.alt),
                 camera = IIF(excluded.meta_version IS NULL, camera, excluded.camera),
                 lens = IIF(excluded.meta_version IS NULL, lens, excluded.lens),
                 focal_mm = IIF(excluded.meta_version IS NULL, focal_mm, excluded.focal_mm),
                 fnumber = IIF(excluded.meta_version IS NULL, fnumber, excluded.fnumber),
                 exposure_s = IIF(excluded.meta_version IS NULL, exposure_s, excluded.exposure_s),
                 iso = IIF(excluded.meta_version IS NULL, iso, excluded.iso),
                 file_caption = IIF(excluded.meta_version IS NULL, file_caption, excluded.file_caption),
                 meta_version = excluded.meta_version,
                 place_version = IIF(excluded.meta_version IS NULL OR excluded.lat IS NOT lat
                                     OR excluded.lon IS NOT lon, NULL, place_version)
               RETURNING id""",
            (root_id, rel_path, size, mtime, content_hash, width, height, taken_at, date_source, thumb,
             time.time(), *meta_vals),
        ).fetchone()
        if prev is None or prev.content_hash != content_hash:
            self.refresh_text(image_id)  # annotations of this content now apply here
        elif meta is not None and prev_caption != m.get("file_caption"):
            self.refresh_text_for_hash(content_hash)
        return image_id

    def has_embedding(self, image_id: int, model: str) -> bool:
        return self.conn.execute("SELECT 1 FROM embeddings WHERE image_id = ? AND model = ?",
                                 (image_id, model)).fetchone() is not None

    def has_ocr(self, image_id: int, engine: str) -> bool:
        return self.conn.execute("SELECT 1 FROM ocr WHERE image_id = ? AND engine = ?",
                                 (image_id, engine)).fetchone() is not None

    def embedding_for_hash(self, content_hash: str, model: str) -> np.ndarray | None:
        """An existing embedding of identical image content (duplicates are embedded once)."""
        row = self.conn.execute(
            """SELECT e.vec FROM images i JOIN embeddings e ON e.image_id = i.id
               WHERE i.content_hash = ? AND e.model = ? LIMIT 1""", (content_hash, model)).fetchone()
        return np.frombuffer(row[0], dtype=np.float32) if row else None

    def ocr_for_hash(self, content_hash: str, engine: str) -> list | None:
        row = self.conn.execute(
            """SELECT o.lines FROM images i JOIN ocr o ON o.image_id = i.id
               WHERE i.content_hash = ? AND o.engine = ? LIMIT 1""", (content_hash, engine)).fetchone()
        return json.loads(row[0]) if row else None

    def thumb_for_hash(self, content_hash: str) -> str | None:
        row = self.conn.execute(
            "SELECT thumb FROM images WHERE content_hash = ? AND thumb IS NOT NULL LIMIT 1",
            (content_hash,)).fetchone()
        return row[0] if row and (self.data_dir / row[0]).exists() else None

    def put_embedding(self, image_id: int, model: str, vec: np.ndarray) -> None:
        vec = np.ascontiguousarray(vec, dtype=np.float32)
        self.conn.execute("INSERT OR REPLACE INTO embeddings (image_id, model, dim, vec) VALUES (?, ?, ?, ?)",
                          (image_id, model, vec.shape[0], vec.tobytes()))
        self._dirty = True

    def put_ocr(self, image_id: int, engine: str, lines: list, norm: str) -> None:
        self.conn.execute("INSERT OR REPLACE INTO ocr (image_id, engine, lines, norm) VALUES (?, ?, ?, ?)",
                          (image_id, engine, json.dumps(lines, ensure_ascii=False), norm))
        self.refresh_text(image_id)

    def image_id_for_path(self, path: str) -> int | None:
        found = self.root_for_path(path)
        if not found:
            return None
        root, rel = found
        row = self.conn.execute("SELECT id FROM images WHERE root_id = ? AND rel_path = ?",
                                (root.id, rel)).fetchone()
        return row[0] if row else None

    def embedding_for_image(self, image_id: int, model: str) -> np.ndarray | None:
        row = self.conn.execute("SELECT vec FROM embeddings WHERE image_id = ? AND model = ?",
                                (image_id, model)).fetchone()
        return np.frombuffer(row[0], dtype=np.float32) if row else None

    def ocr_lines(self, image_id: int) -> tuple[str, list] | None:
        row = self.conn.execute("SELECT engine, lines FROM ocr WHERE image_id = ?", (image_id,)).fetchone()
        return (row[0], json.loads(row[1])) if row else None

    # ---- searchable text -------------------------------------------------

    def _notes_for_hash(self, content_hash: str | None) -> str:
        if not content_hash:
            return ""
        from .ocr import normalize

        parts = [v for (v,) in self.conn.execute(
            "SELECT value FROM tags WHERE content_hash = ? AND status = 'active'", (content_hash,))]
        cap = self.conn.execute("SELECT text FROM captions WHERE content_hash = ?", (content_hash,)).fetchone()
        if cap:
            parts.append(cap[0])
        parts += [c for (c,) in self.conn.execute(   # captions in the files (copies may differ)
            "SELECT DISTINCT file_caption FROM images WHERE content_hash = ? AND file_caption IS NOT NULL",
            (content_hash,))]
        return " ".join(normalize(p) for p in parts).strip()

    def refresh_text(self, image_id: int) -> None:
        from .ocr import normalize

        row = self.conn.execute(
            """SELECT i.content_hash, o.norm, i.rel_path, i.place_names FROM images i
               LEFT JOIN ocr o ON o.image_id = i.id WHERE i.id = ?""", (image_id,)).fetchone()
        self.conn.execute("DELETE FROM text_fts WHERE image_id = ?", (image_id,))
        if not row:
            return
        ocr_text, notes = row[1] or "", self._notes_for_hash(row[0])
        folders = normalize(os.path.dirname(row[2]))  # folder names only, not file names
        place = normalize(row[3] or "")
        if ocr_text or notes or folders or place:
            self.conn.execute("INSERT INTO text_fts (image_id, ocr, notes, path, place) VALUES (?, ?, ?, ?, ?)",
                              (image_id, ocr_text, notes, folders, place))

    def rebuild_text(self) -> None:
        for (image_id,) in self.conn.execute("SELECT id FROM images").fetchall():
            self.refresh_text(image_id)

    def refresh_text_for_hash(self, content_hash: str) -> None:
        for (image_id,) in self.conn.execute("SELECT id FROM images WHERE content_hash = ?",
                                             (content_hash,)).fetchall():
            self.refresh_text(image_id)

    @staticmethod
    def _fts_terms(tokens: list[str], op: str) -> str:
        return f" {op} ".join('"' + t.replace('"', '""') + '"' for t in tokens)

    def number_variants(self, token: str) -> list[str]:
        """Longer numbers in the text that contain this one: "30587" -> 030587, "2716" -> 27161 (OCR reads
        extra digits: the other side of a sail, a neighbouring boat). At most SOFT_EXTRA more digits
        (one for a 3-digit number); none for shorter numbers or words."""
        if len(token) < 3 or not token.isdigit():
            return []
        extra = SOFT_EXTRA if len(token) >= 4 else 1
        return [t for t in self._terms()[0] if token in t and 0 < len(t) - len(token) <= extra]

    def mirror_variants(self, token: str) -> list[str]:
        """6-letter words that are this 3-letter country code with its mirror image in front, as OCR reads
        an optimist sail seen through: "FIN" -> MITFIN, VIRFIN (from "NIF"). The mirrored letters are
        misread, except the middle one, which must match (this keeps out DELFIN, VUODEN...)."""
        if len(token) != 3 or not token.isalpha():
            return []
        return [t for t in self._terms()[1] if t.endswith(token) and t[1] == token[1]]

    def text_variants(self, token: str) -> list[str]:
        """Other forms a code may have in OCR'd text (number_variants; mirror_variants when the library
        setting for sailing photos is on)."""
        return self.number_variants(token) or (self.mirror_variants(token) if self.sail_codes_enabled() else [])

    def sail_codes_enabled(self) -> bool:
        """Library setting: sailing photos (country codes read through the sail, see mirror_variants)."""
        row = self.conn.execute("SELECT value FROM meta WHERE key = 'sail_codes'").fetchone()
        return bool(row and row[0] == "on")

    def set_sail_codes(self, on: bool) -> None:
        self.conn.execute("INSERT OR REPLACE INTO meta VALUES ('sail_codes', ?)", ("on" if on else "off",))
        self.commit()

    def update_check_enabled(self) -> bool:
        """Setting: ask GitHub about once a day whether a newer release is out (on unless turned off)."""
        row = self.conn.execute("SELECT value FROM meta WHERE key = 'update_check'").fetchone()
        return not (row and row[0] == "off")

    def set_update_check(self, on: bool) -> None:
        self.conn.execute("INSERT OR REPLACE INTO meta VALUES ('update_check', ?)", ("on" if on else "off",))
        self.commit()

    def _terms(self) -> tuple[list[str], list[str]]:
        """(every number, every 6-letter word) in the searchable text, cached until the text changes."""
        key = (str(self.db_path), self.text_version())
        cached = _NUMBERS.get(key[0])
        if cached and cached[0] == key[1]:
            return cached[1]
        numbers, sixes = [], []
        for (t,) in self.conn.execute("SELECT term FROM text_vocab"):
            if t.isdigit():
                numbers.append(t)
            elif len(t) == 6 and t.isalpha():
                sixes.append(t.upper())
        _NUMBERS[key[0]] = (key[1], (numbers, sixes))
        return numbers, sixes

    def text_matches(self, tokens: list[str], soft: bool = True) -> dict[int, tuple[str, str, str]]:
        """image_id -> (ocr, notes, folders) for images whose searchable text
        (OCR, tags/caption or folder names) contains ALL tokens; with `soft`, a number may also be
        part of a slightly longer one (number_variants)."""
        if not tokens:
            return {}
        groups = []
        for t in tokens:
            options = [t] + (self.text_variants(t) if soft else [])
            groups.append("(" + self._fts_terms(options, "OR") + ")")
        rows = self.conn.execute(
            """SELECT f.image_id, f.ocr, f.notes, f.path FROM text_fts f JOIN images i ON i.id = f.image_id
               JOIN roots r ON r.id = i.root_id
               WHERE text_fts MATCH ? AND i.missing_since IS NULL AND r.removed_at IS NULL""",
            (" AND ".join(groups),)).fetchall()
        return {int(i): (o or "", n or "", p or "") for i, o, n, p in rows}

    def word_matches(self, words: list[str]) -> dict[int, tuple[str, str]]:
        """image_id -> (notes, folders + place names) for images whose tags/caption, folder names or
        place names contain ANY word. (OCR text is excluded here: it is too noisy to match ordinary words.)"""
        return {i: (n, f"{p} {pl}") for i, (n, p, pl) in self.name_matches(words).items()}

    def name_matches(self, words: list[str]) -> dict[int, tuple[str, str, str]]:
        """As word_matches, with folder and place names apart: image_id -> (notes, folders, places)."""
        if not words:
            return {}
        query = "{notes path place} : (" + self._fts_terms(words, "OR") + ")"
        rows = self.conn.execute(
            """SELECT f.image_id, f.notes, f.path, f.place FROM text_fts f
               JOIN images i ON i.id = f.image_id
               JOIN roots r ON r.id = i.root_id
               WHERE text_fts MATCH ? AND i.missing_since IS NULL AND r.removed_at IS NULL""", (query,)).fetchall()
        return {int(i): (n or "", p or "", pl or "") for i, n, p, pl in rows}

    def name_vocabulary(self) -> set[str]:
        """Every word in folder, place and tag names (normalised; letters only)."""
        words: set[str] = set()
        for col in ("path", "notes", "place"):
            for (value,) in self.conn.execute(f"SELECT DISTINCT {col} FROM text_fts"):
                words.update(t for t in (value or "").split() if t.isalpha())
        return words

    # ---- faces (optional; see faces.py) ----------------------------------------

    def faces_enabled(self) -> bool:
        row = self.conn.execute("SELECT value FROM meta WHERE key = 'faces'").fetchone()
        return bool(row and row[0] == "on")

    def set_faces_enabled(self, on: bool) -> None:
        self.conn.execute("INSERT OR REPLACE INTO meta VALUES ('faces', ?)", ("on" if on else "off",))
        self.commit()

    def images_needing_faces(self, limit: int, model: str) -> list[tuple[str, str]]:
        """(content hash, absolute path): one file per photo not yet scanned for faces (online folders)."""
        rows = self.conn.execute(
            """SELECT i.content_hash, r.path, i.rel_path FROM images i JOIN roots r ON r.id = i.root_id
               WHERE i.content_hash IS NOT NULL AND i.missing_since IS NULL
                 AND r.status = 'online' AND r.paused = 0 AND r.removed_at IS NULL
                 AND NOT EXISTS (SELECT 1 FROM face_scans s WHERE s.content_hash = i.content_hash AND s.model = ?)
               GROUP BY i.content_hash ORDER BY min(i.id) LIMIT ?""", (model, limit)).fetchall()
        return [(h, resolve_path(root, rel)) for h, root, rel in rows]

    def put_faces(self, content_hash: str, model: str, found: list[tuple[tuple, float, np.ndarray]]) -> list[int]:
        """Store the faces found in a photo (box 0..1, score, embedding); returns their ids."""
        now = time.time()
        self.conn.execute("DELETE FROM faces WHERE content_hash = ? AND model = ?", (content_hash, model))
        ids = [self.conn.execute(
            """INSERT INTO faces (content_hash, model, x, y, w, h, score, embedding, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (content_hash, model, *[float(v) for v in box], float(score),
             np.asarray(emb, dtype=np.float32).tobytes(), now)).lastrowid for box, score, emb in found]
        self.conn.execute("INSERT OR REPLACE INTO face_scans VALUES (?, ?, ?, ?)",
                          (content_hash, model, len(found), now))
        return ids

    def face_stats(self, model: str) -> dict:
        q = lambda sql, *a: self.conn.execute(sql, a).fetchone()[0]  # noqa: E731
        return dict(
            faces=q("SELECT COUNT(*) FROM faces WHERE model = ?", model),
            scanned=q("SELECT COUNT(*) FROM face_scans WHERE model = ?", model),
            with_faces=q("SELECT COUNT(*) FROM face_scans WHERE model = ? AND faces > 0", model),
            pending=q(f"""SELECT COUNT(DISTINCT i.content_hash) FROM images i JOIN roots r ON r.id = i.root_id
                          WHERE i.content_hash IS NOT NULL AND i.missing_since IS NULL AND r.removed_at IS NULL
                            AND NOT EXISTS (SELECT 1 FROM face_scans s WHERE s.content_hash = i.content_hash
                                            AND s.model = ?)""", model))

    def orphan_face_ids(self) -> list[int]:
        """Faces of photos no longer in the library (removed folders, pruned files)."""
        return [r[0] for r in self.conn.execute(
            "SELECT id FROM faces WHERE content_hash NOT IN (SELECT content_hash FROM images "
            "WHERE content_hash IS NOT NULL)")]

    def faces_needing_quality(self, limit: int) -> list[int]:
        """Faces (not "not a face") whose picture isn't measured yet, newest first."""
        return [r[0] for r in self.conn.execute(
            """SELECT f.id FROM faces f LEFT JOIN face_quality q ON q.face_id = f.id
               WHERE q.face_id IS NULL AND coalesce(f.status, '') != 'notface' ORDER BY f.id DESC LIMIT ?""",
            (limit,))]

    def put_face_quality(self, rows: list[tuple[int, dict | None]]) -> None:
        """(face id, facequality.measure() or None when there's no picture)."""
        self.conn.executemany(
            "INSERT OR REPLACE INTO face_quality VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [(int(fid), None, None, None, None, None, None, None) if q is None else
             (int(fid), int(q["found"]), q["roll"], q["yaw"], q["bright"], q["contrast"], q["sharp"],
              None if q["kps"] is None else np.asarray(q["kps"], dtype=np.float32).tobytes())
             for fid, q in rows])

    def face_quality(self, ids) -> dict[int, dict]:
        """face id -> measures (as facequality.measure(), with `pitch` from the points), for those measured."""
        from . import facequality

        ids = [int(i) for i in ids]
        out: dict[int, dict] = {}
        for k in range(0, len(ids), 900):
            chunk = ids[k:k + 900]
            for fid, found, roll, yaw, bright, contrast, sharp, kps in self.conn.execute(
                    f"""SELECT face_id, found, roll, yaw, bright, contrast, sharp, kps FROM face_quality
                        WHERE face_id IN ({",".join("?" * len(chunk))}) AND found IS NOT NULL""", chunk):
                out[fid] = dict(found=bool(found), roll=roll, yaw=yaw, bright=bright, contrast=contrast, sharp=sharp,
                                pitch=facequality.pitch(np.frombuffer(kps, dtype=np.float32)) if kps else None)
        return out

    def delete_faces(self, ids: list[int] | None = None) -> list[int]:
        """Delete these faces (None: all face data, scans included); returns the ids deleted."""
        if ids is None:
            ids = [r[0] for r in self.conn.execute("SELECT id FROM faces")]
            self.conn.execute("DELETE FROM faces")
            self.conn.execute("DELETE FROM face_scans")
            self.conn.execute("DELETE FROM face_rejects")
            self.conn.execute("DELETE FROM face_quality")
            self.conn.execute("DELETE FROM person_aliases")
            self.conn.execute("DELETE FROM share_sources")   # and their people and faces
            self.conn.execute("DELETE FROM people")
        else:
            self.conn.executemany("DELETE FROM faces WHERE id = ?", [(i,) for i in ids])
            self.conn.execute("DELETE FROM face_rejects WHERE face_id NOT IN (SELECT id FROM faces)")
            self.conn.execute("DELETE FROM face_quality WHERE face_id NOT IN (SELECT id FROM faces)")
            self.conn.execute("DELETE FROM face_scans WHERE content_hash NOT IN (SELECT content_hash FROM images "
                              "WHERE content_hash IS NOT NULL)")
        self.commit()
        return ids

    # ---- people (naming faces; see people.py) ----------------------------------------

    def face_vectors(self, where: str = "status IS NULL", args=()) -> tuple[np.ndarray, np.ndarray]:
        """(face ids, embeddings as an n × d matrix) of the faces matching `where`."""
        rows = self.conn.execute(f"SELECT id, embedding FROM faces WHERE {where} ORDER BY id", args).fetchall()
        if not rows:
            return np.zeros(0, dtype=np.int64), np.zeros((0, 512), dtype=np.float32)
        return (np.array([r[0] for r in rows], dtype=np.int64),
                np.stack([np.frombuffer(r[1], dtype=np.float32) for r in rows]))

    def face_embeddings(self, ids) -> np.ndarray:
        """Embeddings of these faces, in this order (missing faces left out)."""
        ids = [int(i) for i in ids]
        found: dict[int, bytes] = {}
        for k in range(0, len(ids), 900):
            chunk = ids[k:k + 900]
            found.update(self.conn.execute(
                f"SELECT id, embedding FROM faces WHERE id IN ({','.join('?' * len(chunk))})", chunk))
        vecs = [np.frombuffer(found[i], dtype=np.float32) for i in ids if i in found]
        return np.stack(vecs) if vecs else np.zeros((0, 512), dtype=np.float32)

    def face_px(self, ids) -> dict[int, int]:
        """Face size in pixels, on the photo as read for detection (long side ≤ 1600)."""
        out = {}
        ids = [int(i) for i in ids]
        for k in range(0, len(ids), 900):
            chunk = ids[k:k + 900]
            for fid, area, iw, ih in self.conn.execute(
                    f"""SELECT f.id, f.w * f.h,
                               (SELECT max(width) FROM images i WHERE i.content_hash = f.content_hash),
                               (SELECT max(height) FROM images i WHERE i.content_hash = f.content_hash)
                        FROM faces f WHERE f.id IN ({",".join("?" * len(chunk))})""", chunk):
                if iw and ih:
                    out[fid] = round(float(np.sqrt(area * iw * ih)) * min(1.0, 1600 / max(iw, ih)))
        return out

    def face_info(self, ids) -> dict[int, dict]:
        """Per face: a photo showing it (live, preferring online folders), its date, box and size in pixels."""
        out = {}
        ids = [int(i) for i in ids]
        for k in range(0, len(ids), 500):
            chunk = ids[k:k + 500]
            for fid, x, y, w, h, status, pid, image_id, taken, iw, ih in self.conn.execute(
                    f"""SELECT f.id, f.x, f.y, f.w, f.h, f.status, f.person_id,
                               (SELECT i.id FROM images i JOIN roots r ON r.id = i.root_id
                                 WHERE i.content_hash = f.content_hash AND i.missing_since IS NULL
                                   AND r.removed_at IS NULL ORDER BY r.status = 'online' DESC, i.id LIMIT 1) AS iid,
                               (SELECT i.taken_at FROM images i WHERE i.content_hash = f.content_hash
                                 AND i.taken_at IS NOT NULL LIMIT 1),
                               (SELECT i.width FROM images i WHERE i.content_hash = f.content_hash LIMIT 1),
                               (SELECT i.height FROM images i WHERE i.content_hash = f.content_hash LIMIT 1)
                        FROM faces f WHERE f.id IN ({",".join("?" * len(chunk))})""", chunk):
                px = None
                if iw and ih:  # face size on the photo as read for detection (long side ≤ 1600)
                    scale = min(1.0, 1600 / max(iw, ih))
                    px = round(float(np.sqrt(w * h * iw * ih)) * scale)
                out[fid] = dict(id=fid, box=[x, y, w, h], status=status, person_id=pid, image_id=image_id,
                                taken=taken, px=px)
        return out

    def people(self) -> list[dict]:
        rows = self.conn.execute(
            """SELECT p.id, p.name, COUNT(f.id), MIN(f.taken), MAX(f.taken),
                      (SELECT f2.id FROM faces f2 WHERE f2.person_id = p.id ORDER BY f2.score * f2.w DESC LIMIT 1)
               FROM people p LEFT JOIN (
                   SELECT f.id, f.person_id,
                          (SELECT i.taken_at FROM images i WHERE i.content_hash = f.content_hash
                            AND i.taken_at IS NOT NULL LIMIT 1) AS taken
                   FROM faces f WHERE f.status = 'named') f ON f.person_id = p.id
               GROUP BY p.id ORDER BY COUNT(f.id) DESC, p.name""").fetchall()
        notes = dict(self.conn.execute("SELECT id, note FROM people WHERE note IS NOT NULL"))
        uids = dict(self.conn.execute("SELECT id, uid FROM people"))
        groups = self._groups_by_person()
        return [dict(id=i, name=n, faces=c, first=a, last=b, cover=cv, note=notes.get(i), groups=groups.get(i, []),
                     uid=uids.get(i)) for i, n, c, a, b, cv in rows]

    def person(self, person_id: int) -> dict | None:
        row = self.conn.execute("SELECT id, name, note, uid FROM people WHERE id = ?", (person_id,)).fetchone()
        if not row:
            return None
        return dict(id=row[0], name=row[1], note=row[2], groups=self._groups_by_person(person_id).get(person_id, []),
                    uid=row[3])

    def uid_owners(self) -> dict[str, int]:
        """Every permanent id known here (own and merged ones) -> person id."""
        out = dict(self.conn.execute("SELECT uid, person_id FROM person_aliases"))
        out.update(self.conn.execute("SELECT uid, id FROM people WHERE uid IS NOT NULL"))
        return out

    def shared_face_vectors(self) -> tuple[np.ndarray, np.ndarray]:
        """(person ids, embeddings) of the imported faces of people known here (see sharing.py)."""
        owners = self.uid_owners()
        rows = [(owners[u], e) for u, e in self.conn.execute("SELECT uid, embedding FROM shared_faces ORDER BY id")
                if u in owners]
        if not rows:
            return np.zeros(0, dtype=np.int64), np.zeros((0, 512), dtype=np.float32)
        return (np.array([r[0] for r in rows], dtype=np.int64),
                np.stack([np.frombuffer(r[1], dtype=np.float32) for r in rows]))

    def person_by_uid(self, uid: str) -> int | None:
        """The person with this permanent id, also one merged into someone else (then that someone)."""
        row = self.conn.execute("SELECT id FROM people WHERE uid = ?", (uid,)).fetchone() or \
            self.conn.execute("SELECT person_id FROM person_aliases WHERE uid = ?", (uid,)).fetchone()
        return row[0] if row else None

    def add_person_alias(self, uid: str, person_id: int) -> bool:
        """Remember another permanent id for this person (theirs elsewhere); False if it's already known."""
        if self.person_by_uid(uid) is not None:
            return False
        self.conn.execute("INSERT INTO person_aliases VALUES (?, ?)", (uid, person_id))
        return True

    def _groups_by_person(self, person_id: int | None = None) -> dict[int, list[str]]:
        out: dict[int, list[str]] = {}
        sql = "SELECT person_id, name FROM person_groups" + (" WHERE person_id = ?" if person_id is not None else "")
        for pid, g in self.conn.execute(sql + " ORDER BY name COLLATE NOCASE",
                                        () if person_id is None else (person_id,)):
            out.setdefault(pid, []).append(g)
        return out

    def group_members(self) -> dict[str, list[int]]:
        """Group name -> its people (person ids)."""
        out: dict[str, list[int]] = {}
        for g, pid in self.conn.execute("SELECT name, person_id FROM person_groups ORDER BY name COLLATE NOCASE, person_id"):
            key = next((k for k in out if k.lower() == g.lower()), g)
            out.setdefault(key, []).append(pid)
        return out

    def person_groups(self) -> list[tuple[str, int]]:
        """Every group with its number of people, biggest first."""
        return self.conn.execute(
            """SELECT name, COUNT(*) FROM person_groups GROUP BY name COLLATE NOCASE
               ORDER BY COUNT(*) DESC, name COLLATE NOCASE""").fetchall()

    def update_person(self, person_id: int, *, note: str | None = None, groups: list[str] | None = None) -> None:
        """Set the note ("" clears it) and/or the groups (a group typed in another case joins the existing one)."""
        if note is not None:
            self.conn.execute("UPDATE people SET note = ? WHERE id = ?", (" ".join(note.split()) or None, person_id))
        if groups is not None:
            known = {g.lower(): g for g, _ in self.person_groups()}
            clean: dict[str, str] = {}
            for g in groups:
                g = " ".join(str(g).split()).strip(",")
                if g and g.lower() not in clean:
                    clean[g.lower()] = known.get(g.lower(), g)
            self.conn.execute("DELETE FROM person_groups WHERE person_id = ?", (person_id,))
            self.conn.executemany("INSERT INTO person_groups VALUES (?, ?)", [(person_id, g) for g in clean.values()])
            self._bump_faces()   # groups are used in searches and facets

    def name_splits(self) -> list[dict]:
        """Proposals for names with a note in brackets, "Eino K. (purjehdus)" -> name "Eino K." and group
        "purjehdus". A note several people share is a group (a near miss of one, a typo of it), the rest
        are notes; `conflict` when the short name is taken by someone else."""
        rows = []
        for pid, name in self.conn.execute("SELECT id, name FROM people ORDER BY name COLLATE NOCASE"):
            m = re.match(r"^(.*?)\s*\(([^()]*)\)\s*$", name)
            if m and m.group(1).strip() and m.group(2).strip():
                rows.append((pid, name, m.group(1).strip(), " ".join(m.group(2).split())))
        counts: dict[str, int] = {}
        for *_, label in rows:
            counts[label.lower()] = counts.get(label.lower(), 0) + 1
        shared = {k for k, n in counts.items() if n >= 2}
        taken = {n.lower(): pid for pid, n in self.conn.execute("SELECT id, name FROM people")}
        out = []
        for pid, name, base, label in rows:
            key = label.lower()
            if key not in shared and len(key) >= 5:
                near = [g for g in shared if _edits(key, g) <= 2]
                if len(near) == 1:
                    key = near[0]
                    label = next(lb for *_, lb in rows if lb.lower() == key)
            other = taken.get(base.lower())
            out.append(dict(id=pid, name=name, new_name=base, kind="group" if key in shared else "note", value=label,
                            conflict=other is not None and other != pid))
        return out

    def split_names(self, items: list[dict]) -> int:
        """Apply name splits: [{id, name, note?, group?}]; the note is added to an existing one."""
        todo = []
        for it in items:   # check everything first: all or nothing
            pid, name = int(it["id"]), " ".join(str(it["name"]).split())
            if not name or self.person(pid) is None:
                continue
            other = self.conn.execute("SELECT id FROM people WHERE name = ? AND id != ?", (name, pid)).fetchone()
            if other or sum(" ".join(str(x["name"]).split()).lower() == name.lower() for x in items) > 1:
                raise ValueError(f"“{name}” is already someone else’s name")
            todo.append((pid, name, it))
        for pid, name, it in todo:
            self.conn.execute("UPDATE people SET name = ? WHERE id = ?", (name, pid))
            p = self.person(pid)
            if it.get("note"):
                note = it["note"] if not p["note"] else f"{p['note']}; {it['note']}"
                self.conn.execute("UPDATE people SET note = ? WHERE id = ?", (note, pid))
            if it.get("group"):
                self.update_person(pid, groups=p["groups"] + [it["group"]])
        self._bump_faces()
        return len(todo)

    def person_id(self, name: str, create: bool = True, uid: str | None = None) -> int | None:
        """The person with this name; made if missing (`create`), with permanent id `uid` if it is given
        and not yet known here, else a new one."""
        name = " ".join(name.split())
        if not name or name.startswith("~"):
            raise ValueError("a name is needed")
        row = self.conn.execute("SELECT id FROM people WHERE name = ?", (name,)).fetchone()
        if row:
            return row[0]
        if not create:
            return None
        if not uid or self.person_by_uid(uid) is not None:
            uid = new_person_uid()
        return self.conn.execute("INSERT INTO people (name, created_at, uid) VALUES (?, ?, ?)",
                                 (name, time.time(), uid)).lastrowid

    def person_face_ids(self, person_id: int) -> list[int]:
        """The person's faces, newest photo first."""
        return [r[0] for r in self.conn.execute(
            """SELECT f.id FROM faces f WHERE f.person_id = ? AND f.status = 'named'
               ORDER BY (SELECT max(i.taken_at) FROM images i WHERE i.content_hash = f.content_hash) DESC, f.id DESC""",
            (person_id,))]

    def label_faces(self, ids, status: str | None, person_id: int | None = None) -> int:
        """Name faces (status 'named' + person), mark them stranger/notface, or clear them (None).
        A face taken away from a person is remembered as "not this person"."""
        if status not in (None, "named", "stranger", "notface") or (status == "named") != (person_id is not None):
            raise ValueError("bad face label")
        now = time.time()
        n = 0
        for fid in ids:
            old = self.conn.execute("SELECT person_id FROM faces WHERE id = ?", (int(fid),)).fetchone()
            if old is None:
                continue
            if old[0] is not None and old[0] != person_id:
                self.conn.execute("INSERT OR IGNORE INTO face_rejects VALUES (?, ?)", (int(fid), old[0]))
            if person_id is not None:
                self.conn.execute("DELETE FROM face_rejects WHERE face_id = ? AND person_id = ?", (int(fid), person_id))
            self.conn.execute("UPDATE faces SET status = ?, person_id = ?, named_at = ? WHERE id = ?",
                              (status, person_id, now if status else None, int(fid)))
            n += 1
        self._bump_faces()
        return n

    def reject_faces(self, ids, person_id: int) -> None:
        """These (unnamed) faces are not this person: not suggested as them again."""
        self.conn.executemany("INSERT OR IGNORE INTO face_rejects VALUES (?, ?)", [(int(f), person_id) for f in ids])
        self._bump_faces()

    def faces_in_image(self, image_id: int) -> list[int]:
        """Face ids in a photo, left to right."""
        return [r[0] for r in self.conn.execute(
            """SELECT f.id FROM faces f JOIN images i ON i.content_hash = f.content_hash
               WHERE i.id = ? ORDER BY f.x""", (image_id,))]

    def rename_person(self, person_id: int, name: str) -> int:
        """Rename; to the name of another person: merge into them. Returns the person id that remains."""
        name = " ".join(name.split())
        if not name or name.startswith("~"):
            raise ValueError("a name is needed")
        other = self.conn.execute("SELECT id FROM people WHERE name = ? AND id != ?", (name, person_id)).fetchone()
        if other:
            # the merged person's permanent ids stay valid: they now mean the one that remains
            self.conn.execute("UPDATE person_aliases SET person_id = ? WHERE person_id = ?", (other[0], person_id))
            self.conn.execute("INSERT OR IGNORE INTO person_aliases SELECT uid, ? FROM people WHERE id = ? AND uid IS NOT NULL",
                              (other[0], person_id))
            self.conn.execute("UPDATE faces SET person_id = ? WHERE person_id = ?", (other[0], person_id))
            self.conn.execute("UPDATE OR IGNORE face_rejects SET person_id = ? WHERE person_id = ?",
                              (other[0], person_id))
            self.conn.execute("DELETE FROM face_rejects WHERE person_id = ?", (person_id,))
            self.conn.execute("INSERT OR IGNORE INTO person_groups SELECT ?, name FROM person_groups WHERE person_id = ?",
                              (other[0], person_id))
            self.conn.execute("""UPDATE people SET note = coalesce(note, (SELECT note FROM people WHERE id = ?))
                                 WHERE id = ?""", (person_id, other[0]))
            self.conn.execute("DELETE FROM person_groups WHERE person_id = ?", (person_id,))
            self.conn.execute("DELETE FROM people WHERE id = ?", (person_id,))
            self._bump_faces()
            return other[0]
        self.conn.execute("UPDATE people SET name = ? WHERE id = ?", (name, person_id))
        self._bump_faces()
        return person_id

    def delete_person(self, person_id: int) -> None:
        """Forget a person: their faces become unnamed again."""
        self.conn.execute("UPDATE faces SET status = NULL, person_id = NULL, named_at = NULL WHERE person_id = ?",
                          (person_id,))
        self.conn.execute("DELETE FROM face_rejects WHERE person_id = ?", (person_id,))
        self.conn.execute("DELETE FROM person_groups WHERE person_id = ?", (person_id,))
        self.conn.execute("DELETE FROM people WHERE id = ?", (person_id,))
        self._bump_faces()

    def person_names(self) -> list[tuple[int, str]]:
        return self.conn.execute("SELECT id, name FROM people ORDER BY id").fetchall()

    def images_with_people(self, groups: list[list[int]], match: str = "all",
                           extra: dict[int, set[str]] | None = None) -> list[int]:
        """Photos (image ids) showing someone of every group (match "all") or of some group ("any"),
        as named by the user; `extra`: more photos (content hashes) per person, e.g. "probably them"."""
        found: set[str] | None = None
        for g in groups:
            ids = [int(p) for p in g]
            hashes = {r[0] for r in self.conn.execute(
                f"""SELECT DISTINCT content_hash FROM faces
                    WHERE status = 'named' AND person_id IN ({",".join("?" * len(ids))})""", ids)} if ids else set()
            for p in ids:
                hashes |= (extra or {}).get(p, set())
            found = hashes if found is None else (found & hashes if match == "all" else found | hashes)
        if not found:
            return []
        hashes = sorted(found)
        out = []
        for k in range(0, len(hashes), 500):
            chunk = hashes[k:k + 500]
            out += [r[0] for r in self.conn.execute(
                f"SELECT id FROM images WHERE content_hash IN ({','.join('?' * len(chunk))})", chunk)]
        return out

    def content_hashes(self, image_ids) -> dict[int, str]:
        ids = [int(i) for i in image_ids]
        out = {}
        for k in range(0, len(ids), 500):
            chunk = ids[k:k + 500]
            out.update(self.conn.execute(
                f"SELECT id, content_hash FROM images WHERE content_hash IS NOT NULL AND id IN ({','.join('?' * len(chunk))})",
                chunk).fetchall())
        return out

    def people_in_images(self, image_ids) -> dict[int, list[tuple[int, str]]]:
        """image id -> [(person id, name)] named in it, left to right."""
        out: dict[int, list[tuple[int, str]]] = {}
        ids = [int(i) for i in image_ids]
        for k in range(0, len(ids), 500):
            chunk = ids[k:k + 500]
            for iid, pid, name in self.conn.execute(
                    f"""SELECT i.id, p.id, p.name FROM images i JOIN faces f ON f.content_hash = i.content_hash
                        JOIN people p ON p.id = f.person_id
                        WHERE f.status = 'named' AND i.id IN ({",".join("?" * len(chunk))})
                        ORDER BY i.id, f.x""", chunk):
                if (pid, name) not in out.setdefault(iid, []):
                    out[iid].append((pid, name))
        return out

    def face_counts(self) -> dict:
        rows = dict(self.conn.execute("SELECT coalesce(status, 'unnamed'), COUNT(*) FROM faces GROUP BY 1").fetchall())
        return dict(unnamed=rows.get("unnamed", 0), named=rows.get("named", 0),
                    stranger=rows.get("stranger", 0), notface=rows.get("notface", 0))

    def faces_version(self) -> str:
        """Changes when faces are found or named (caches of groups compare it)."""
        row = self.conn.execute("SELECT value FROM meta WHERE key = 'faces_version'").fetchone()
        top = self.conn.execute("SELECT max(id) FROM faces").fetchone()[0]
        return f"{top}:{row[0] if row else 0}"

    def _bump_faces(self) -> None:
        self.conn.execute("INSERT INTO meta VALUES ('faces_version', '1') ON CONFLICT(key) "
                          "DO UPDATE SET value = CAST(value AS INTEGER) + 1")

    def match_texts(self, ids) -> dict[int, tuple[str, str, str, str, str]]:
        """image_id -> (ocr, notes, folders, place names, place label) for these images (search hints)."""
        ids = [int(i) for i in ids]
        out: dict[int, tuple[str, str, str, str, str]] = {}
        for k in range(0, len(ids), 500):
            chunk = ids[k:k + 500]
            rows = self.conn.execute(
                f"""SELECT f.image_id, f.ocr, f.notes, f.path, f.place, i.place FROM text_fts f
                    JOIN images i ON i.id = f.image_id WHERE f.image_id IN ({",".join("?" * len(chunk))})""",
                chunk).fetchall()
            out.update({int(r[0]): tuple(x or "" for x in r[1:]) for r in rows})
        return out

    def coordinates(self, ids) -> tuple[np.ndarray, np.ndarray]:
        """(lat, lon) arrays for these image ids; NaN where a photo has no GPS position."""
        pos = {i: (a, b) for i, a, b in self.conn.execute(
            "SELECT id, lat, lon FROM images WHERE lat IS NOT NULL AND lon IS NOT NULL")}
        lat = np.array([pos.get(int(i), (np.nan, np.nan))[0] for i in ids], dtype=np.float64)
        lon = np.array([pos.get(int(i), (np.nan, np.nan))[1] for i in ids], dtype=np.float64)
        return lat, lon

    def guessed_positions(self) -> dict[int, tuple[float, float, int]]:
        """image id -> (lat, lon, minutes apart) for photos without GPS but with a camera clock time:
        where the nearest photo with GPS was taken, if it is within GUESS_WINDOW_H hours; failing that,
        for a photo on a trip (events.py), where the trip's nearest photo with GPS was taken: a trip is
        days away from home with nothing at home in between, so its photos are from its places, even
        those of a camera whose clock is hours off.

        Only camera times (EXIF): a date from a file name (WhatsApp images) can be the day an image
        arrived from anyone, anywhere; tested on this library, those guesses were mostly wrong,
        while clock-time guesses were right within 20 km 99% of the time.
        """
        key = str(self.db_path.resolve())
        gen = self.generation()
        hit = _GUESSES.get(key)
        if hit and hit[0] == gen:
            return hit[1]
        rows = self.conn.execute(
            """SELECT taken_at, lat, lon FROM images WHERE lat IS NOT NULL AND lon IS NOT NULL
               AND taken_at IS NOT NULL AND missing_since IS NULL ORDER BY taken_at""").fetchall()
        out: dict[int, tuple[float, float, int]] = {}
        if rows:
            t = np.array([r[0][:19].replace(" ", "T") for r in rows], dtype="datetime64[s]").astype(np.int64)
            todo = self.conn.execute(
                """SELECT id, taken_at FROM images WHERE lat IS NULL AND date_source = 'exif'
                   AND taken_at IS NOT NULL AND length(taken_at) >= 16""").fetchall()
            if todo:
                q = np.array([r[1][:19].replace(" ", "T") for r in todo], dtype="datetime64[s]").astype(np.int64)
                right = np.clip(np.searchsorted(t, q), 0, len(t) - 1)
                left = np.clip(right - 1, 0, len(t) - 1)
                best = np.where(np.abs(t[left] - q) <= np.abs(t[right] - q), left, right)
                gap = np.abs(t[best] - q)
                for (iid, _), j, g in zip(todo, best, gap):
                    if g <= GUESS_WINDOW_H * 3600:
                        out[iid] = (rows[j][1], rows[j][2], int(g // 60))
            self._trip_guesses(out)
        _GUESSES[key] = (gen, out)
        return out

    def _trip_guesses(self, out: dict) -> None:
        from . import events

        for trip in events.compute(self).trips:
            ids = [i for e in trip.events for i in e.image_ids]
            rows = []
            for k in range(0, len(ids), 900):
                chunk = ids[k:k + 900]
                rows += self.conn.execute(
                    f"SELECT id, taken_at, lat, lon FROM images WHERE id IN ({','.join('?' * len(chunk))})",
                    chunk).fetchall()
            t = {r[0]: np.datetime64(r[1][:19].replace(" ", "T"), "s").astype(np.int64) for r in rows}
            known = [r for r in rows if r[2] is not None and r[3] is not None]
            if not known:
                continue
            kt = np.array([t[r[0]] for r in known])
            for iid, _, lat, _ in rows:
                if lat is None and iid not in out:
                    j = int(np.argmin(np.abs(kt - t[iid])))
                    out[iid] = (known[j][2], known[j][3], int(abs(kt[j] - t[iid]) // 60))

    # ---- events (events.py) ---------------------------------------------------

    def event_edits(self) -> list[tuple[str, str, str | None, int, float]]:
        """(kind, content hash, title, hidden, updated at)."""
        return self.conn.execute("SELECT kind, content_hash, title, hidden, updated_at FROM event_edits").fetchall()

    def _bump_events(self) -> None:
        self.conn.execute("INSERT INTO meta VALUES ('events_version', '1') ON CONFLICT(key) "
                          "DO UPDATE SET value = CAST(value AS INTEGER) + 1")

    def set_event_break(self, content_hash: str, kind: str | None) -> None:
        """An event starts at this photo ("split"), or continues across it ("join"); None: automatic."""
        if kind not in (None, "split", "join"):
            raise ValueError(kind)
        self.conn.execute("DELETE FROM event_edits WHERE content_hash = ? AND kind IN ('split', 'join')",
                          (content_hash,))
        if kind:
            self.conn.execute("INSERT INTO event_edits (kind, content_hash, updated_at) VALUES (?, ?, ?)",
                              (kind, content_hash, time.time()))
        self._bump_events()
        self.conn.commit()

    def set_event_name(self, kind: str, hashes: list[str], title: str | None, hidden: bool) -> None:
        """Name / hide the event or trip made of these photos (kept on its first photo; older edits on
        its other photos are dropped so they can't come back after a split)."""
        if kind not in ("event", "trip") or not hashes:
            raise ValueError(kind)
        for k in range(0, len(hashes), 500):
            chunk = hashes[k:k + 500]
            self.conn.execute(f"DELETE FROM event_edits WHERE kind = ? AND content_hash IN ({','.join('?' * len(chunk))})",
                              (kind, *chunk))
        if title or hidden:
            self.conn.execute("INSERT INTO event_edits VALUES (?, ?, ?, ?, ?)",
                              (kind, hashes[0], title or None, int(bool(hidden)), time.time()))
        self._bump_events()
        self.conn.commit()

    def text_version(self) -> tuple:
        """Changes whenever the searchable text changes (for caches)."""
        return tuple(self.conn.execute("SELECT count(*), max(rowid) FROM text_fts").fetchone())

    # ---- annotations -----------------------------------------------------

    def tags_for(self, content_hash: str) -> list[dict]:
        rows = self.conn.execute(
            """SELECT id, kind, value, region, origin, author, status, created_at FROM tags
               WHERE content_hash = ? ORDER BY created_at""", (content_hash,)).fetchall()
        return [dict(id=r[0], kind=r[1], value=r[2], region=json.loads(r[3]) if r[3] else None,
                     origin=r[4], author=r[5], status=r[6], created_at=r[7]) for r in rows]

    def add_tag(self, content_hash: str, value: str, kind: str = "keyword", region: list | None = None,
                origin: str = "local", author: str | None = None, status: str = "active") -> dict:
        value = value.strip()
        if not value:
            raise ValueError("empty tag")
        if region is not None:
            if len(region) != 4 or not all(0.0 <= float(v) <= 1.0 for v in region):
                raise ValueError("region must be [x, y, w, h] in 0..1")
            region = [float(v) for v in region]
        now = time.time()
        tag_id = str(uuid.uuid4())
        self.conn.execute(
            """INSERT INTO tags (id, content_hash, kind, value, region, origin, author, status,
                                 created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (tag_id, content_hash, kind, value, json.dumps(region) if region else None, origin, author,
             status, now, now))
        self.refresh_text_for_hash(content_hash)
        return dict(id=tag_id, kind=kind, value=value, region=region, origin=origin, author=author,
                    status=status, created_at=now)

    def delete_tag(self, tag_id: str) -> bool:
        row = self.conn.execute("SELECT content_hash FROM tags WHERE id = ?", (tag_id,)).fetchone()
        if not row:
            return False
        self.conn.execute("DELETE FROM tags WHERE id = ?", (tag_id,))
        self.refresh_text_for_hash(row[0])
        return True

    def caption_for(self, content_hash: str) -> str | None:
        row = self.conn.execute("SELECT text FROM captions WHERE content_hash = ?", (content_hash,)).fetchone()
        return row[0] if row else None

    def set_caption(self, content_hash: str, text: str, author: str | None = None) -> None:
        text = text.strip()
        if text:
            self.conn.execute(
                """INSERT INTO captions (content_hash, text, author, updated_at) VALUES (?, ?, ?, ?)
                   ON CONFLICT(content_hash) DO UPDATE SET text = excluded.text,
                     author = excluded.author, updated_at = excluded.updated_at""",
                (content_hash, text, author, time.time()))
        else:
            self.conn.execute("DELETE FROM captions WHERE content_hash = ?", (content_hash,))
        self.refresh_text_for_hash(content_hash)

    # ---- search ------------------------------------------------------------

    def visible(self, model: str) -> tuple[np.ndarray, list[tuple], np.ndarray]:
        """(embedding matrix, meta rows, capture-date strings) of every visible photo with `model`:
        one row per picture, identical copies elsewhere left out (see `shown_copies`)."""
        return self._visible(model)[:3]

    def copy_aliases(self, model: str) -> dict[int, int]:
        """Image id of a left-out identical copy -> the image id shown for it in `visible`."""
        return self._visible(model)[3]

    def _visible(self, model: str) -> tuple[np.ndarray, list[tuple], np.ndarray, dict[int, int]]:
        gen = self.generation()
        key = (str(self.db_path.resolve()), model)
        with _MATRIX_LOCK:
            cached = _MATRIX_CACHE.get(key)
            if cached and cached[0] == gen:
                return cached[1:5]
        with timing.span("photos"):
            return self._build_visible(model, gen, key, cached)

    def _build_visible(self, model: str, gen, key, cached) -> tuple:
        rows = self.conn.execute(
            """SELECT i.id, r.path, i.rel_path, i.thumb, i.taken_at, i.content_hash
               FROM images i JOIN roots r ON r.id = i.root_id JOIN embeddings e ON e.image_id = i.id
               WHERE e.model = ? AND i.missing_since IS NULL AND r.removed_at IS NULL
               ORDER BY r.backup, i.id""",
            (model,)).fetchall()
        rows, aliases = shown_copies(rows, hash_col=5)
        rows.sort(key=lambda r: r[0])
        # vectors: those of the last build again (while indexing the index changes all the time, but
        # little); only new or changed pictures are read
        before: dict[tuple[int, str], int] = cached[5] if cached else {}
        prev = cached[1] if cached else None
        missing = [r[0] for r in rows if (r[0], r[5]) not in before]
        fresh: dict[int, bytes] = {}
        for k in range(0, len(missing), 900):
            chunk = missing[k:k + 900]
            fresh.update(self.conn.execute(
                f"SELECT image_id, vec FROM embeddings WHERE model = ? AND image_id IN ({','.join('?' * len(chunk))})",
                (model, *chunk)))
        if rows:
            dim = prev.shape[1] if prev is not None and prev.size else len(next(iter(fresh.values()))) // 4
            mat = np.empty((len(rows), dim), dtype=np.float32)
            for j, r in enumerate(rows):
                i = before.get((r[0], r[5]))
                mat[j] = prev[i] if i is not None else np.frombuffer(fresh[r[0]], dtype=np.float32)
        else:
            mat = np.zeros((0, 0), dtype=np.float32)
        data = str(self.data_dir)
        meta = [(r[0], os.path.join(r[1], r[2]), os.path.join(data, r[3]) if r[3] else None, r[4])
                for r in rows]
        taken = np.array([r[4] or "" for r in rows], dtype="U19")
        where = {(r[0], r[5]): j for j, r in enumerate(rows)}
        with _MATRIX_LOCK:
            _MATRIX_CACHE[key] = (gen, mat, meta, taken, aliases, where)
        return mat, meta, taken, aliases

    def copies(self, image_id: int) -> list[dict]:
        """The other files with the same picture (identical image data) in the library: the ones in
        backup folders after the others, files missing from disk last (`missing`: since when)."""
        return [dict(id=r[0], root=r[1], rel_path=r[2], path=os.path.join(r[3], r[2]), backup=bool(r[4]),
                     missing=r[5])
                for r in self.conn.execute(
                    """SELECT o.id, r.name, o.rel_path, r.path, r.backup, o.missing_since FROM images i
                       JOIN images o ON o.content_hash = i.content_hash AND o.id <> i.id
                       JOIN roots r ON r.id = o.root_id
                       WHERE i.id = ? AND r.removed_at IS NULL
                       ORDER BY o.missing_since IS NOT NULL, r.backup, r.name COLLATE NOCASE, o.rel_path""",
                    (image_id,))]

    def scores(self, query_vec: np.ndarray, model: str) -> tuple[list[tuple], np.ndarray]:
        """(meta rows, cosine scores) for every visible image embedded with `model`.

        Brute force: vectors are L2-normalised, so a dot product is the cosine
        similarity; ~100k x 1152 floats is ~0.5 GB and takes milliseconds.
        """
        mat, meta, _ = self.visible(model)
        if not meta:
            return [], np.zeros(0, dtype=np.float32)
        return meta, mat @ query_vec.astype(np.float32)

    def search(self, query_vec: np.ndarray, model: str, k: int,
               exclude_id: int | None = None) -> list[Hit]:
        meta, scores = self.scores(query_vec, model)
        exclude_id = self.copy_aliases(model).get(exclude_id, exclude_id)  # a copy: the photo shown for it
        hits: list[Hit] = []
        for idx in np.argsort(-scores):
            if meta[idx][0] == exclude_id:
                continue
            hits.append(Hit(*meta[idx], score=float(scores[idx])))
            if len(hits) >= k:
                break
        return hits

    # ---- details & stats ----------------------------------------------------

    def photo(self, image_id: int) -> dict | None:
        row = self.conn.execute(
            """SELECT i.id, r.name, r.path, r.status, i.rel_path, i.size, i.mtime, i.content_hash,
                      i.width, i.height, i.taken_at, i.thumb, i.missing_since, i.date_source,
                      i.lat, i.lon, i.alt, i.camera, i.lens, i.focal_mm, i.fnumber, i.exposure_s, i.iso,
                      i.file_caption, i.place
               FROM images i JOIN roots r ON r.id = i.root_id WHERE i.id = ?""", (image_id,)).fetchone()
        if not row:
            return None
        (iid, root_name, root_path, root_status, rel, size, mtime, chash,
         width, height, taken_at, thumb, missing, date_source, *exif, place) = row
        ocr = self.ocr_lines(iid)
        return dict(
            id=iid, root=root_name, root_path=root_path, root_status=root_status, rel_path=rel,
            path=os.path.join(root_path, rel), folder=os.path.dirname(rel), name=os.path.basename(rel),
            size=size, mtime=mtime, content_hash=chash, width=width, height=height, taken_at=taken_at,
            date_source=date_source, place=place, **dict(zip(META_COLS, exif)),
            thumb=str(self.data_dir / thumb) if thumb else None, missing_since=missing,
            ocr_engine=ocr[0] if ocr else None, ocr_lines=ocr[1] if ocr else [],
            tags=self.tags_for(chash) if chash else [], caption=self.caption_for(chash) if chash else None,
            people=[dict(id=p, name=n) for p, n in self.people_in_images([iid]).get(iid, [])],
        )

    def original_path(self, image_id: int) -> str | None:
        """Path to open the original (handles NFC/NFD differences), or None if unknown."""
        row = self.conn.execute(
            "SELECT r.path, i.rel_path FROM images i JOIN roots r ON r.id = i.root_id WHERE i.id = ?",
            (image_id,)).fetchone()
        return resolve_path(row[0], row[1]) if row else None

    # ---- camera metadata & places ---------------------------------------------------

    def images_needing_meta(self, limit: int, version: int) -> list[tuple[int, str]]:
        """(image_id, absolute path) of indexed photos whose camera/GPS metadata hasn't been read yet."""
        rows = self.conn.execute(
            """SELECT i.id, r.path, i.rel_path FROM images i JOIN roots r ON r.id = i.root_id
               WHERE (i.meta_version IS NULL OR i.meta_version < ?) AND i.content_hash IS NOT NULL
                 AND i.missing_since IS NULL AND r.status = 'online' AND r.paused = 0 AND r.removed_at IS NULL
               ORDER BY i.id LIMIT ?""", (version, limit)).fetchall()
        from .library import resolve_path

        return [(i, resolve_path(root, rel)) for i, root, rel in rows]

    def put_meta(self, image_id: int, meta: dict | None, version: int) -> None:
        """Store metadata read from the file (None: unreadable; marked done so it isn't retried forever)."""
        m = meta or {}
        old = self.conn.execute("SELECT lat, lon, file_caption, content_hash FROM images WHERE id = ?",
                                (image_id,)).fetchone()
        moved = old is None or (old[0], old[1]) != (m.get("lat"), m.get("lon"))
        self.conn.execute(
            f"""UPDATE images SET {", ".join(f"{c} = ?" for c in META_COLS)}, meta_version = ?
                {", place_version = NULL" if moved else ""} WHERE id = ?""",
            (*[m.get(c) for c in META_COLS], version, image_id))
        if old is not None and old[2] != m.get("file_caption") and old[3]:
            self.refresh_text_for_hash(old[3])   # searchable

    def images_needing_place(self, limit: int, version: int) -> list[tuple[int, float, float]]:
        return self.conn.execute(
            """SELECT id, lat, lon FROM images
               WHERE (place_version IS NULL OR place_version < ?) AND lat IS NOT NULL AND lon IS NOT NULL
               ORDER BY id LIMIT ?""", (version, limit)).fetchall()

    def put_place(self, image_id: int, place: str | None, names: str | None, version: int) -> None:
        self.conn.execute("UPDATE images SET place = ?, place_names = ?, place_version = ? WHERE id = ?",
                          (place, names, version, image_id))
        self.refresh_text(image_id)

    def positions_to_share(self) -> bool:
        """Is there a copy without a GPS position whose picture has one in another copy?"""
        return self.conn.execute(
            """SELECT 1 FROM images i WHERE i.lat IS NULL AND i.content_hash IS NOT NULL AND EXISTS
               (SELECT 1 FROM images o WHERE o.content_hash = i.content_hash
                                              AND o.lat IS NOT NULL AND o.lon IS NOT NULL) LIMIT 1"""
        ).fetchone() is not None

    def share_positions(self) -> int:
        """Copies of a picture without a GPS position take it (and its place) from a copy that has one.

        Copies are the same picture by their image data; their metadata can differ, as when a program
        added the position to one copy only. Without this, the copy shown (and its event, trip and place
        searches) could lack a position another copy has. Reading a copy's metadata again clears its
        borrowed position, and the next pass gives it back. Returns how many copies got a position."""
        rows = self.conn.execute(
            """SELECT i.id, o.lat, o.lon, o.alt, o.place, o.place_names, o.place_version
               FROM images i
               JOIN (SELECT content_hash, min(id) AS id FROM images
                     WHERE lat IS NOT NULL AND lon IS NOT NULL GROUP BY content_hash) s
                 ON s.content_hash = i.content_hash
               JOIN images o ON o.id = s.id
               WHERE i.lat IS NULL AND i.content_hash IS NOT NULL""").fetchall()
        for iid, lat, lon, alt, place, names, version in rows:
            self.conn.execute("""UPDATE images SET lat = ?, lon = ?, alt = ?, place = ?, place_names = ?,
                                 place_version = ? WHERE id = ?""", (lat, lon, alt, place, names, version, iid))
            self.refresh_text(iid)   # place names are searchable
        if rows:
            self._dirty = True
        return len(rows)

    def clear_places(self) -> None:
        """Photos that lost their GPS position (metadata edited) lose their place too."""
        ids = [r[0] for r in self.conn.execute("SELECT id FROM images WHERE lat IS NULL AND place IS NOT NULL")]
        for image_id in ids:
            self.put_place(image_id, None, None, 0)

    def camera_ids(self, term: str) -> tuple[set[int], list[str]]:
        """Images whose camera (or lens) name matches `term`, and the matching camera names.

        The term must match from the start of a word, ignoring case, spaces and dashes:
        "z8" -> "Nikon Z 8", "r5" -> "Canon EOS R5", "eos r5" too, but "one" is not "Canon EOS".
        """
        compact = re.sub(r"[\s\-_]+", "", term.lower())
        if not compact:
            return set(), []

        def matches(name: str) -> bool:
            words = [w for w in re.split(r"[\s\-_]+", name.lower()) if w]
            return any("".join(words[i:]).startswith(compact) for i in range(len(words)))

        names = [r[0] for r in self.conn.execute(
            "SELECT DISTINCT camera FROM images WHERE camera IS NOT NULL UNION "
            "SELECT DISTINCT lens FROM images WHERE lens IS NOT NULL")]
        hit = [n for n in names if matches(n)]
        if not hit:
            return set(), []
        marks = ",".join("?" * len(hit))
        rows = self.conn.execute(
            f"SELECT id, camera FROM images WHERE camera IN ({marks}) OR lens IN ({marks})", (*hit, *hit)).fetchall()
        return {r[0] for r in rows}, sorted({r[1] for r in rows if r[1]})

    def cameras(self) -> list[tuple[str, int]]:
        return self.conn.execute(
            f"""SELECT camera, COUNT(*) FROM images WHERE camera IS NOT NULL AND missing_since IS NULL AND {_LIVE}
                GROUP BY camera ORDER BY 2 DESC""").fetchall()

    def stats(self) -> dict:
        from .images import META_VERSION

        q = lambda sql: self.conn.execute(sql).fetchall()  # noqa: E731
        return {
            "images": q(f"SELECT COUNT(*) FROM images WHERE missing_since IS NULL AND {_LIVE}")[0][0],
            # one per picture: identical copies (same content) once; not yet hashed ones each
            "pictures": q(f"SELECT COUNT(DISTINCT content_hash) + COUNT(*) - COUNT(content_hash) FROM images "
                          f"WHERE missing_since IS NULL AND {_LIVE}")[0][0],
            "missing": q(f"SELECT COUNT(*) FROM images WHERE missing_since IS NOT NULL AND {_LIVE}")[0][0],
            "undated": q(f"SELECT COUNT(*) FROM images WHERE taken_at IS NULL AND missing_since IS NULL "
                         f"AND {_LIVE}")[0][0],
            "with_gps": q(f"SELECT COUNT(*) FROM images WHERE lat IS NOT NULL AND missing_since IS NULL "
                          f"AND {_LIVE}")[0][0],
            "meta_pending": q(f"SELECT COUNT(*) FROM images WHERE (meta_version IS NULL OR meta_version < {META_VERSION}) "
                              f"AND missing_since IS NULL "
                              f"AND content_hash IS NOT NULL AND {_LIVE}")[0][0],
            "hashed": q("SELECT COUNT(*) FROM images WHERE content_hash IS NOT NULL")[0][0],
            "unique_content": q("SELECT COUNT(DISTINCT content_hash) FROM images")[0][0],
            "embeddings_by_model": dict(q("SELECT model, COUNT(*) FROM embeddings GROUP BY model")),
            "ocr": q("SELECT COUNT(*) FROM ocr")[0][0],
            "ocr_with_text": q("SELECT COUNT(*) FROM ocr WHERE norm != ''")[0][0],
            "tags": q("SELECT COUNT(*) FROM tags")[0][0],
            "captions": q("SELECT COUNT(*) FROM captions")[0][0],
            "jobs": self.job_counts(),
        }


# ---- migration from schema v1 (absolute paths) -----------------------------

def _statements(script: str) -> list[str]:
    """Split an SQL script into complete statements (safe with ';' in comments)."""
    out, buf = [], ""
    for line in script.splitlines(keepends=True):
        buf += line
        if sqlite3.complete_statement(buf):
            out.append(buf.strip())
            buf = ""
    return out


def migrate_v1(db_path: Path, mappings: list[tuple[str, str, str]]) -> dict:
    """Convert a v1 database in place; a full backup is written first.

    `mappings` are (old_folder, new_folder, root_name). Images under old_folder
    become images of root `root_name` located at new_folder, keeping their ids,
    so embeddings and OCR carry over unchanged. Images under no mapping are dropped.
    Content hashes are filled in by the next scan/index run (reads each file once).
    """
    db_path = Path(db_path)
    data_dir = db_path.parent.resolve()
    conn = _connect(db_path)
    if not _is_v1(conn):
        conn.close()
        raise ValueError("database is not in the v1 format; nothing to migrate")
    backup_path = db_path.with_name(db_path.name + ".v1-backup")
    dst = sqlite3.connect(backup_path)
    conn.backup(dst)
    dst.close()

    conn.isolation_level = None  # manage the transaction explicitly
    conn.execute("PRAGMA foreign_keys=OFF")
    conn.execute("PRAGMA legacy_alter_table=ON")  # keep FKs in embeddings/ocr pointing at "images"
    rows = conn.execute(
        "SELECT id, path, size, mtime, width, height, taken_at, thumb, indexed_at FROM images").fetchall()
    ordered = sorted(mappings, key=lambda m: len(m[0]), reverse=True)
    report: dict = {"backup": str(backup_path), "roots": {name: 0 for _, _, name in mappings}, "dropped": 0}
    try:
        conn.execute("BEGIN")
        conn.execute("ALTER TABLE images RENAME TO images_v1")
        conn.execute("DROP TABLE IF EXISTS ocr_fts")
        conn.execute("DROP TABLE IF EXISTS failures")
        for stmt in _statements(SCHEMA):
            conn.execute(stmt)
        root_ids = {}
        for old, new, name in mappings:
            root_ids[old] = conn.execute("INSERT INTO roots (name, path, added_at) VALUES (?, ?, ?) RETURNING id",
                                         (name, new, time.time())).fetchone()[0]
        keep = []
        for (iid, path, size, mtime, width, height, taken_at, thumb, indexed_at) in rows:
            match = next((m for m in ordered if path.startswith(m[0].rstrip("/") + "/")), None)
            if match is None:
                report["dropped"] += 1
                continue
            old, _, name = match
            rel = nfc(path[len(old.rstrip("/")) + 1:])
            if thumb and Path(thumb).is_absolute():
                try:
                    thumb = str(Path(thumb).resolve().relative_to(data_dir))
                except ValueError:
                    thumb = None
            keep.append((iid, root_ids[old], rel, size, mtime, width, height, taken_at, thumb, indexed_at))
            report["roots"][name] += 1
        conn.executemany(
            """INSERT INTO images (id, root_id, rel_path, size, mtime, width, height, taken_at, thumb, indexed_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""", keep)
        conn.execute("DROP TABLE images_v1")
        conn.execute("DELETE FROM embeddings WHERE image_id NOT IN (SELECT id FROM images)")
        conn.execute("DELETE FROM ocr WHERE image_id NOT IN (SELECT id FROM images)")
        # Text index and file-name dates are filled by the v2 -> v3 upgrade on next open.
        conn.execute("INSERT OR REPLACE INTO meta VALUES ('schema_version', '2')")
        conn.execute("INSERT OR REPLACE INTO meta VALUES ('generation', '1')")
        problems = conn.execute("PRAGMA foreign_key_check").fetchall()
        if problems:
            raise RuntimeError(f"foreign key check failed after migration: {problems[:5]}")
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()
    return report


def _edits(a: str, b: str) -> int:
    """Levenshtein distance (short strings)."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]
