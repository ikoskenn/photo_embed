"""Bring face names from another index (an older install, a checkout's ./data) into this one.

Faces belong to a picture (its content hash), so a photo matches whatever its folder or file name.
In a picture both have looked at, each labelled face goes to the face at the same spot (the same
detector finds the same boxes). A picture this index has not looked at yet takes the other index's
faces as they are, if they come from the same detector. Labels made here are never overwritten,
so it can be run again (after adding folders, say).
"""
from __future__ import annotations

import shutil
import sqlite3
import time
from pathlib import Path

MIN_OVERLAP = 0.5   # intersection over union of the two boxes


def _open_read_only(path: Path) -> sqlite3.Connection:
    if not path.exists():
        raise FileNotFoundError(path)
    conn = sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True)
    try:
        conn.execute("SELECT 1 FROM faces LIMIT 1")
    except sqlite3.OperationalError as e:
        conn.close()
        if "no such table" in str(e):
            raise ValueError(f"{path} has no face data") from e
        # read-only without its -shm file (another user's, or a copy): safe when nothing writes to it
        conn = sqlite3.connect(f"file:{path.resolve()}?mode=ro&immutable=1", uri=True)
        conn.execute("SELECT 1 FROM faces LIMIT 1")
    return conn


def _columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}


def overlap(a, b) -> float:
    """Intersection over union of two (x, y, w, h) boxes."""
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def import_faces(store, source: Path, dry_run: bool = False) -> dict:
    """Copy people (names, notes, groups) and face labels from the index at `source`.
    Returns counts; with dry_run nothing is changed."""
    from .faces import crop_path

    source = Path(source)
    src = _open_read_only(source)
    try:
        stats, copied = _import(store, src, dry_run)
    finally:
        src.close()
    if not dry_run:   # the face pictures of copied faces, from the other index's folder (made when found)
        for theirs, ours in copied:
            a, b = crop_path(source.parent, theirs), crop_path(store.data_dir, ours)
            if a.exists():
                b.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(a, b)
    return stats


def _import(store, src: sqlite3.Connection, dry_run: bool) -> tuple[dict, list[tuple[int, int]]]:
    dst = store.conn
    stats = dict(people_new=0, people_known=0, notes=0, groups=0, labelled=0, already=0,
                 copied_faces=0, copied_pictures=0, not_here=0, no_match=0, other_model=0, rejects=0)
    labelled_cols = _columns(src, "faces")
    if "status" not in labelled_cols:
        return stats, []   # an index from before faces could be named
    has_note = "note" in _columns(src, "people")
    has_uid = "uid" in _columns(src, "people")
    has_groups = bool(src.execute("SELECT 1 FROM sqlite_master WHERE name = 'person_groups'").fetchone())
    has_rejects = bool(src.execute("SELECT 1 FROM sqlite_master WHERE name = 'face_rejects'").fetchone())
    has_named_at = "named_at" in labelled_cols

    here = {h for (h,) in dst.execute("SELECT DISTINCT content_hash FROM images WHERE missing_since IS NULL")}
    scanned_here = {(h, m) for h, m in dst.execute("SELECT content_hash, model FROM face_scans")}
    models_here = {m for (m,) in dst.execute("SELECT DISTINCT model FROM face_scans")}

    copied: list[tuple[int, int]] = []
    if dst.in_transaction:
        dst.commit()
    dst.execute("BEGIN IMMEDIATE")   # one change, or none
    try:
        # people: by permanent id, else by name (as typed there); a person new here keeps their permanent
        # id, one known here under another id gets theirs as a second one; a note only where this index
        # has none; groups added
        people: dict[int, int] = {}   # their id -> our id
        for pid, name, note, uid in src.execute(
                f"SELECT id, name, {'note' if has_note else 'NULL'}, {'uid' if has_uid else 'NULL'} FROM people"):
            ours = (store.person_by_uid(uid) if uid else None) or store.person_id(name, create=False)
            if ours is None:
                ours = store.person_id(name, uid=uid)
                stats["people_new"] += 1
            else:
                stats["people_known"] += 1
                if uid:
                    store.add_person_alias(uid, ours)
            people[pid] = ours
            if note and dst.execute("SELECT note IS NULL FROM people WHERE id = ?", (ours,)).fetchone()[0]:
                dst.execute("UPDATE people SET note = ? WHERE id = ?", (note, ours))
                stats["notes"] += 1
            if has_groups:
                for (g,) in src.execute("SELECT name FROM person_groups WHERE person_id = ?", (pid,)):
                    if dst.execute("INSERT OR IGNORE INTO person_groups VALUES (?, ?)", (ours, g)).rowcount:
                        stats["groups"] += 1

        # faces, a picture at a time
        face_map: dict[int, int] = {}   # their face id -> ours (labelled or copied)
        pictures = [h for (h,) in src.execute(
            "SELECT DISTINCT content_hash FROM faces WHERE status IS NOT NULL OR id IN (SELECT face_id FROM face_rejects)"
            if has_rejects else "SELECT DISTINCT content_hash FROM faces WHERE status IS NOT NULL")]
        cols = "id, model, x, y, w, h, score, embedding, created_at, status, person_id, " + \
               ("named_at" if has_named_at else "NULL")
        now = time.time()
        for h in pictures:
            theirs = src.execute(f"SELECT {cols} FROM faces WHERE content_hash = ?", (h,)).fetchall()
            labelled = [f for f in theirs if f[9] is not None]
            if h not in here:
                stats["not_here"] += len(labelled)
                continue
            for model in {f[1] for f in theirs}:
                faces = [f for f in theirs if f[1] == model]
                n_labelled = sum(f[9] is not None for f in faces)
                if (h, model) not in scanned_here:
                    if models_here and model not in models_here:
                        stats["other_model"] += n_labelled
                        continue
                    # not looked at here yet: take their faces (all of them, so it isn't scanned again)
                    for f in faces:
                        status, person = f[9], people.get(f[10])
                        if status == "named" and person is None:
                            status = None
                        face_map[f[0]] = dst.execute(
                            """INSERT INTO faces (content_hash, model, x, y, w, h, score, embedding, created_at,
                                                  status, person_id, named_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                            (h, model, *f[2:9], status, person if status == "named" else None,
                             (f[11] or now) if status else None)).lastrowid
                        copied.append((f[0], face_map[f[0]]))
                        stats["labelled"] += status is not None
                    scan = src.execute("SELECT faces, scanned_at FROM face_scans WHERE content_hash = ? AND model = ?",
                                       (h, model)).fetchone()
                    dst.execute("INSERT OR REPLACE INTO face_scans VALUES (?, ?, ?, ?)",
                                (h, model, scan[0] if scan else len(faces), scan[1] if scan else now))
                    stats["copied_faces"] += len(faces)
                    stats["copied_pictures"] += 1
                    continue
                ours = dst.execute("SELECT id, x, y, w, h, status FROM faces WHERE content_hash = ? AND model = ?",
                                   (h, model)).fetchall()
                taken: set[int] = set()
                # the best-overlapping pairs first
                pairs = sorted(((overlap(f[2:6], o[1:5]), f, o) for f in faces for o in ours),
                               key=lambda p: -p[0])
                matched: set[int] = set()
                for ov, f, o in pairs:
                    if ov < MIN_OVERLAP or f[0] in matched or o[0] in taken:
                        continue
                    matched.add(f[0])
                    taken.add(o[0])
                    face_map[f[0]] = o[0]
                    if f[9] is None:
                        continue
                    if o[5] is not None:
                        stats["already"] += 1   # named (or marked) here: kept
                        continue
                    person = people.get(f[10])
                    if f[9] == "named" and person is None:
                        continue
                    dst.execute("UPDATE faces SET status = ?, person_id = ?, named_at = ? WHERE id = ?",
                                (f[9], person if f[9] == "named" else None, f[11] or now, o[0]))
                    stats["labelled"] += 1
                stats["no_match"] += sum(1 for f in faces if f[9] is not None and f[0] not in matched)

        # "not this person", for the faces that came over
        if has_rejects:
            for fid, pid in src.execute("SELECT face_id, person_id FROM face_rejects"):
                if fid in face_map and pid in people:
                    if dst.execute("INSERT OR IGNORE INTO face_rejects VALUES (?, ?)",
                                   (face_map[fid], people[pid])).rowcount:
                        stats["rejects"] += 1
        store._bump_faces()
        if dry_run:
            dst.rollback()
        else:
            dst.commit()
    except BaseException:
        dst.rollback()
        raise
    return stats, copied


def describe(stats: dict, dry_run: bool = False) -> str:
    s = stats
    lines = [("Would import" if dry_run else "Imported") +
             f": {s['labelled']} face labels, {s['people_new']} new people"
             + (f" ({s['people_known']} already here)" if s["people_known"] else "")
             + f", {s['notes']} notes, {s['groups']} group memberships"
             + (f", {s['rejects']} 'not this person' marks" if s["rejects"] else "")]
    if s["copied_pictures"]:
        lines.append(f"  {s['copied_pictures']} photos not yet looked at here took their {s['copied_faces']} faces "
                     "from there")
    if s["already"]:
        lines.append(f"  {s['already']} faces already labelled here: kept as they are")
    if s["not_here"]:
        lines.append(f"  {s['not_here']} labels are for photos not in this library (run again after adding them)")
    if s["no_match"]:
        lines.append(f"  {s['no_match']} labels found no face at the same spot here")
    if s["other_model"]:
        lines.append(f"  {s['other_model']} labels are from another face model: left out")
    return "\n".join(lines)
