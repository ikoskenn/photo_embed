"""Sharing what people look like with family members (docs/sharing-format.md, step 2).

`export_looks` writes a bundle with the named faces of the people chosen: their face
vectors and the year of each photo, nothing else (no photos, file hashes, times, places or
face pictures). `import_bundle` reads one made elsewhere. Imported faces are kept apart
from this library's own, by source, and are only used for suggesting names: a face here
that looks like Venla's shared faces is offered as "Venla?" to confirm. A newer bundle
from the same person replaces their earlier one, and `forget_source` takes it all away.

With `photos`, a bundle also carries decisions about photos ("this face is Venla", "...is not
Venla") with the photo's keys: its content hash, and for copies made smaller or re-compressed
by a messaging app the capture time, camera, aspect ratio and a perceptual hash (dHash of the
thumbnail). The importer finds the same photo (`match_photo`) and the same face on it (box
overlap): a family member's name becomes a suggestion there, their "not" keeps a name from
being suggested, and with `trust` their names are given to faces not named here.

Bundles travel encrypted (age format, https://age-encryption.org: a passphrase, scrypt):
`export_looks` makes up a passphrase to tell the recipient another way, and the result can
also be opened with the standard `age` tool.

People are matched by their permanent id (people.uid). One not known here is added (no
faces of their own yet), unless the name is already someone else's here: then it waits
until the user says whether they are the same person (`same`) or not (`separate`).
"""
from __future__ import annotations

import getpass
import io
import json
import secrets
import time
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

FORMAT = "photo-embed-share/1"
SUFFIX = ".pe-share.zip"
MAX_FILE = 512 * 1024 * 1024   # uncompressed size of any part of a bundle: refuse anything bigger
MIN_FACE_PX = 40               # smaller faces (background people) give unreliable vectors: not exported
AGE_MAGIC = b"age-encryption.org/v1\n"
PASS_ALPHABET = "23456789ABCDEFGHJKMNPQRSTUVWXYZ"   # no 0/O, 1/I/L: easy to read out
PASS_GROUPS = 4                                   # 4 groups of 4: about 79 bits
MATCH_BITS = 4        # dHash bits a copy may differ by (re-compressed copies of the user's photos: at most 4)
MATCH_ASPECT = 0.01   # aspect ratio difference allowed (copies: at most 0.5 %)
MATCH_SECONDS = 2     # capture time difference allowed when both have a full time
MIN_OVERLAP = 0.5     # a shared face box and a face found here: intersection over union


class NeedsPassphrase(ValueError):
    """The bundle is encrypted and no passphrase was given."""


def new_passphrase() -> str:
    return "-".join("".join(secrets.choice(PASS_ALPHABET) for _ in range(4)) for _ in range(PASS_GROUPS))


def is_encrypted(path: Path) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(len(AGE_MAGIC)) == AGE_MAGIC
    except OSError:
        return False


def _decrypt(data: bytes, passphrase: str) -> bytes:
    """Decrypt; a made-up passphrase may be typed in lower case, with spaces or without dashes."""
    from pyrage import DecryptError, passphrase as age

    tries = [passphrase]
    plain = "".join(c for c in passphrase.upper() if c.isalnum())
    if len(plain) == 4 * PASS_GROUPS and all(c in PASS_ALPHABET for c in plain):
        tries.append("-".join(plain[i:i + 4] for i in range(0, len(plain), 4)))
    for p in dict.fromkeys(tries):
        try:
            return age.decrypt(data, p)
        except DecryptError:
            pass
    raise ValueError("wrong passphrase")


def _iso(ts: float | None) -> str:
    return datetime.fromtimestamp(ts or time.time(), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def share_name(store, name: str | None = None) -> str:
    """The name this installation's exports are signed with: given (and remembered), or the last one,
    or the login name."""
    if name and name.strip():
        name = " ".join(name.split())
        store.conn.execute("INSERT OR REPLACE INTO meta VALUES ('share_name', ?)", (name,))
        store.conn.commit()
        return name
    row = store.conn.execute("SELECT value FROM meta WHERE key = 'share_name'").fetchone()
    return row[0] if row else getpass.getuser()


def dhash(img) -> str:
    """64-bit difference hash of an upright image: grayscale, 9×8 (box filter), a bit for each pixel
    brighter than the one to its right, row by row; 16 hex digits."""
    from PIL import Image

    px = img.convert("L").resize((9, 8), Image.Resampling.BOX).tobytes()
    bits = 0
    for r in range(8):
        for c in range(8):
            bits = bits << 1 | (px[r * 9 + c] > px[r * 9 + c + 1])
    return f"{bits:016x}"


def _thumb_look(store, thumb: str | None) -> tuple[str, float] | None:
    """(dHash, aspect ratio) of a photo, from its thumbnail (upright, as indexed)."""
    from PIL import Image

    if not thumb:
        return None
    try:
        with Image.open(store.data_dir / thumb) as im:
            return dhash(im), round(im.width / im.height, 3)
    except OSError:
        return None


def photo_keys(store, content_hash: str) -> dict:
    """What identifies a photo elsewhere: the content hash, and for copies the time, camera, aspect, dHash."""
    row = store.conn.execute(
        """SELECT taken_at, camera, thumb FROM images WHERE content_hash = ?
           ORDER BY missing_since IS NOT NULL, thumb IS NULL LIMIT 1""", (content_hash,)).fetchone()
    keys = dict(hash=content_hash)
    if row:
        taken, camera, thumb = row
        if taken:
            keys["taken"] = taken.replace(" ", "T")
        if camera:
            keys["camera"] = camera
        look = _thumb_look(store, thumb)
        if look:
            keys["dhash"], keys["aspect"] = look
    return keys


def export_looks(store, path: Path, names: list[str], from_name: str | None = None,
                 passphrase: str | None = None, photos: bool = False) -> dict:
    """Write what these people look like to a bundle at `path`, encrypted with `passphrase` unless it
    is None; with `photos` also the decisions about their faces on photos (named / not them), with the
    photos' keys. Returns the sender's name, the face counts per person and the photos described."""
    from .faces import MODEL

    people = []
    for name in names:
        pid = store.person_id(name, create=False)
        if pid is None:
            raise ValueError(f"nobody is called “{name}” here")
        if pid not in [p[0] for p in people]:
            people.append((pid, store.person(pid)))
    me, sender = store.annotator_id(), share_name(store, from_name)
    person_lines, face_lines, vectors, counts = [], [], [], {}
    keys: dict[str, dict] = {}

    def where(h, box):
        if h not in keys:
            keys[h] = photo_keys(store, h)
        return dict(photo=keys[h], box=[round(v, 4) for v in box])

    for pid, person in people:
        rows = store.conn.execute(
            """SELECT f.id, f.embedding, f.named_at,
                      (SELECT min(substr(i.taken_at, 1, 4)) FROM images i WHERE i.content_hash = f.content_hash),
                      f.content_hash, f.x, f.y, f.w, f.h
               FROM faces f WHERE f.person_id = ? AND f.status = 'named' AND f.model = ? ORDER BY f.id""",
            (pid, MODEL)).fetchall()
        px = store.face_px([r[0] for r in rows])
        rows = [r for r in rows if px.get(r[0], MIN_FACE_PX) >= MIN_FACE_PX]   # (size unknown: kept)
        person_lines.append(dict(type="person", person=person["uid"], label=person["name"], by=me, at=_iso(None)))
        for fid, blob, named_at, year, h, *box in rows:
            face_lines.append(dict(type="face", face=f"f-{fid}", vector=len(vectors),
                                   year=int(year) if year else None, by=me, at=_iso(named_at),
                                   **(where(h, box) if photos else {})))
            face_lines.append(dict(type="named", face=f"f-{fid}", person=person["uid"], by=me, at=_iso(named_at)))
            vectors.append(np.frombuffer(blob, dtype=np.float32))
        counts[person["name"]] = len(rows)
        if photos:   # faces said not to be them
            for fid, h, *box in store.conn.execute(
                    """SELECT f.id, f.content_hash, f.x, f.y, f.w, f.h FROM face_rejects r JOIN faces f ON f.id = r.face_id
                       WHERE r.person_id = ? AND f.model = ? ORDER BY f.id""", (pid, MODEL)):
                face_lines.append(dict(type="face", face=f"f-{fid}", by=me, at=_iso(None), **where(h, box)))
                face_lines.append(dict(type="not", face=f"f-{fid}", person=person["uid"], by=me, at=_iso(None)))
    manifest = dict(format=FORMAT, created_at=_iso(None), created_by=me, annotators={me: sender},
                    face_model=f"insightface/{MODEL}", parts=["looks", "decisions"] if photos else ["looks"],
                    people=[p["uid"] for _, p in people])
    buf = io.BytesIO()
    np.save(buf, np.stack(vectors).astype(np.float16) if vectors else np.zeros((0, 512), np.float16),
            allow_pickle=False)
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
        z.writestr("people.jsonl", "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in person_lines))
        z.writestr("faces.jsonl", "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in face_lines))
        z.writestr("vectors.npy", buf.getvalue())
    out = data.getvalue()
    if passphrase is not None:
        from pyrage import passphrase as age
        out = age.encrypt(out, passphrase)
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(out)
    tmp.replace(path)
    return dict(sender=sender, people=counts, photos=len(keys))


# ---- reading ----------------------------------------------------------------------------

class Bundle:
    """A bundle's contents, checked: who made it, the people (uid -> label), and the faces of each."""

    def __init__(self, path: Path, passphrase: str | None = None):
        from .faces import MODEL

        try:
            data = Path(path).read_bytes()
        except OSError as e:
            raise ValueError(str(e)) from e
        if data.startswith(AGE_MAGIC):
            if not passphrase:
                raise NeedsPassphrase("it is encrypted: the passphrase is needed")
            data = _decrypt(data, passphrase)
        try:
            z = zipfile.ZipFile(io.BytesIO(data))
        except zipfile.BadZipFile as e:
            raise ValueError(f"not a shared-faces bundle ({e})") from e
        with z:
            for info in z.infolist():
                if info.file_size > MAX_FILE:
                    raise ValueError(f"{info.filename} is too big")
            names = set(z.namelist())
            for need in ("manifest.json", "people.jsonl", "faces.jsonl", "vectors.npy"):
                if need not in names:
                    raise ValueError(f"not a shared-faces bundle (no {need})")
            m = json.loads(z.read("manifest.json"))
            if not str(m.get("format", "")).startswith("photo-embed-share/"):
                raise ValueError("not a shared-faces bundle")
            if m["format"] != FORMAT:
                raise ValueError(f"made by a newer photo-embed ({m['format']}): update this one first")
            if m.get("face_model") != f"insightface/{MODEL}":
                raise ValueError(f"made with another face model ({m.get('face_model')}): its faces can't be used here")
            self.annotator = str(m["created_by"])
            self.sender = str((m.get("annotators") or {}).get(self.annotator) or "someone")
            self.created_at = m.get("created_at")
            people = [json.loads(line) for line in z.read("people.jsonl").decode().splitlines() if line.strip()]
            faces = [json.loads(line) for line in z.read("faces.jsonl").decode().splitlines() if line.strip()]
            vectors = np.load(io.BytesIO(z.read("vectors.npy")), allow_pickle=False)
        if vectors.ndim != 2 or (len(vectors) and vectors.shape[1] != 512) or not np.isfinite(vectors).all():
            raise ValueError("its face vectors are damaged")
        vectors = vectors.astype(np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        self.vectors = vectors / np.where(norms > 0, norms, 1)

        # records only add up: the newest one about a thing wins; unknown types are for newer versions
        self.labels: dict[str, str] = {}
        withdrawn: set[str] = set()
        for r in sorted(people, key=lambda r: str(r.get("at", ""))):
            if r.get("type") == "person" and r.get("person") and r.get("label"):
                self.labels[str(r["person"])] = " ".join(str(r["label"]).split())
                withdrawn.discard(str(r["person"]))
            elif r.get("type") == "withdrawn" and r.get("person"):
                withdrawn.add(str(r["person"]))
        self.withdrawn = withdrawn
        rows: dict[str, tuple[int, int | None]] = {}
        spots: dict[str, tuple[dict, list[float]]] = {}       # face -> (photo keys, box)
        decided: dict[str, tuple[str, str | None]] = {}   # face -> (time, person or None)
        nots: list[tuple[str, str, str]] = []             # (face, person, time)
        for r in faces:
            kind, face = r.get("type"), str(r.get("face", ""))
            if kind == "face":
                if isinstance(r.get("vector"), int) and 0 <= r["vector"] < len(self.vectors):
                    rows[face] = (r["vector"], r.get("year") if isinstance(r.get("year"), int) else None)
                box = r.get("box")
                if isinstance(r.get("photo"), dict) and isinstance(box, list) and len(box) == 4 \
                        and all(isinstance(v, (int, float)) and 0 <= v <= 1 for v in box):
                    spots[face] = (r["photo"], [float(v) for v in box])
            elif kind in ("named", "stranger", "not_a_face"):
                at = str(r.get("at", ""))
                if face not in decided or at >= decided[face][0]:
                    decided[face] = (at, str(r["person"]) if kind == "named" and r.get("person") else None)
            elif kind == "not" and r.get("person"):
                nots.append((face, str(r["person"]), str(r.get("at", ""))))
        known = lambda uid: uid in self.labels and uid not in withdrawn   # noqa: E731
        self.faces: dict[str, list[tuple[int, int | None]]] = {}   # uid -> [(vector row, year)]
        self.decisions: list[dict] = []                            # about photos: kind, uid, photo, box, at
        for face, (at, uid) in decided.items():
            if uid and known(uid):
                if face in rows:
                    self.faces.setdefault(uid, []).append(rows[face])
                if face in spots:
                    self.decisions.append(dict(kind="named", uid=uid, photo=spots[face][0], box=spots[face][1], at=at))
        for face, uid, at in nots:
            if known(uid) and face in spots and decided.get(face, ("", None))[1] != uid:
                self.decisions.append(dict(kind="not", uid=uid, photo=spots[face][0], box=spots[face][1], at=at))


def import_bundle(store, path: Path, same=(), separate=(), dry_run: bool = False,
                  passphrase: str | None = None, trust: bool = False) -> dict:
    """Bring in a bundle. `same` / `separate`: names (as in the bundle) whose holder here, with another
    id, is the same person / a different one. `trust`: the sender's names on photos are given to the
    faces here that have no name (instead of being suggested). Returns what was done, for `describe`."""
    b = Bundle(Path(path), passphrase)
    if b.annotator == store.annotator_id():
        raise ValueError("that is this library's own export")
    same = {" ".join(n.split()).lower() for n in same}
    separate = {" ".join(n.split()).lower() for n in separate}
    stats = dict(sender=b.sender, created_at=b.created_at, linked=[], new=[], pending=[], faces=0,
                 replaced=False, withdrawn=0, unknown=[n for n in same | separate
                                                        if n not in {x.lower() for x in b.labels.values()}],
                 decisions=len(b.decisions), photos=0, exact=0, similar=0, not_here=0, named=0, trusted=trust)
    conn = store.conn
    if conn.in_transaction:
        conn.commit()
    conn.execute("BEGIN IMMEDIATE")   # one change, or none
    try:
        row = conn.execute("SELECT id FROM share_sources WHERE annotator = ?", (b.annotator,)).fetchone()
        if row:
            stats["replaced"] = True
            previous = {u: s for u, s in conn.execute(
                "SELECT uid, status FROM shared_people WHERE source_id = ?", (row[0],))}
            conn.execute("DELETE FROM shared_faces WHERE source_id = ?", (row[0],))
            conn.execute("DELETE FROM shared_people WHERE source_id = ?", (row[0],))
            conn.execute("DELETE FROM shared_decisions WHERE source_id = ?", (row[0],))
            conn.execute("UPDATE share_sources SET name = ?, exported_at = ?, imported_at = ? WHERE id = ?",
                         (b.sender, b.created_at, time.time(), row[0]))
            source = row[0]
        else:
            previous = {}
            source = conn.execute("INSERT INTO share_sources (annotator, name, exported_at, imported_at) "
                                  "VALUES (?, ?, ?, ?)", (b.annotator, b.sender, b.created_at, time.time())).lastrowid
        for uid in b.withdrawn:   # taken out by the sender: so is what they brought here
            _unapply(store, source, store.person_by_uid(uid))
            stats["withdrawn"] += _drop_person(store, source, uid, previous.get(uid))
        for uid, label in sorted(b.labels.items(), key=lambda x: x[1].lower()):
            if uid in b.withdrawn:
                continue
            here = store.person_by_uid(uid)
            if here is not None:
                status = "new" if previous.get(uid) == "new" else "linked"
                stats["linked"].append(store.person(here)["name"])
            else:
                holder = store.person_id(label, create=False)
                if holder is None:
                    store.person_id(label, uid=uid)
                    status = "new"
                    stats["new"].append(label)
                elif label.lower() in same:
                    store.add_person_alias(uid, holder)
                    status = "linked"
                    stats["linked"].append(store.person(holder)["name"])
                elif label.lower() in separate:
                    name = _free_name(store, f"{label} ({b.sender})")
                    store.person_id(name, uid=uid)
                    status = "new"
                    stats["new"].append(name)
                else:
                    status = "pending"
                    stats["pending"].append(label)
            conn.execute("INSERT INTO shared_people VALUES (?, ?, ?, ?)", (source, uid, label, status))
            faces = b.faces.get(uid, [])
            conn.executemany("INSERT INTO shared_faces (source_id, uid, year, embedding) VALUES (?, ?, ?, ?)",
                             [(source, uid, year, b.vectors[i].tobytes()) for i, year in faces])
            stats["faces"] += len(faces)
        _import_decisions(store, source, b.decisions, stats)
        if trust:
            stats["named"] = _apply(store, source)
        store._bump_faces()
    except BaseException:
        conn.rollback()
        raise
    if dry_run:
        conn.rollback()
    else:
        conn.commit()
    return stats


def _import_decisions(store, source: int, decisions: list[dict], stats: dict) -> None:
    """Find each decision's photo here and keep it (faces on it are matched when suggesting)."""
    found: dict[str, tuple[str, str] | None] = {}
    looks: dict[str, tuple[str, float] | None] = {}
    rows = []
    for d in decisions:
        key = json.dumps(d["photo"], sort_keys=True)
        if key not in found:
            found[key] = match_photos(store, d["photo"], looks)
            if found[key]:
                stats[found[key][0][1]] += 1
            else:
                stats["not_here"] += 1
        for hit in found[key]:
            rows.append((source, *hit, *d["box"], d["kind"], d["uid"], d["at"]))
    stats["photos"] = len(found)
    store.conn.executemany(
        "INSERT INTO shared_decisions (source_id, content_hash, matched, x, y, w, h, kind, uid, at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)


def match_photo(store, photo: dict, looks: dict | None = None) -> tuple[str, str] | None:
    """The best of match_photos, or None."""
    found = match_photos(store, photo, looks)
    return found[0] if found else None


def match_photos(store, photo: dict, looks: dict | None = None) -> list[tuple[str, str]]:
    """The photo(s) here that `photo` (keys from photo_keys elsewhere) shows: [(content hash, "exact")]
    for the same file content; else copies (made smaller, re-compressed): taken at the same time (±2 s;
    the same day if either has only a date), the same shape, a dHash at most MATCH_BITS off. Of those,
    the ones taken closest in time (a copy keeps the time, a burst shot doesn't), most alike first:
    several when a library holds versions of one photo (an edited one, a backup's). [] if not here.
    `looks` caches dHashes between calls."""
    looks = {} if looks is None else looks
    h = photo.get("hash")
    if h and store.conn.execute("SELECT 1 FROM images WHERE content_hash = ? AND missing_since IS NULL",
                                (h,)).fetchone():
        return [(h, "exact")]
    taken, theirs, aspect = str(photo.get("taken") or ""), photo.get("dhash"), photo.get("aspect")
    if len(taken) < 10 or not isinstance(theirs, str) or not isinstance(aspect, (int, float)) or aspect <= 0:
        return []
    try:
        theirs_bits = int(theirs, 16)
        day = datetime.fromisoformat(taken[:10]).strftime("%Y-%m-%d")
    except ValueError:
        return []
    if len(taken) >= 19:
        try:
            t = datetime.fromisoformat(taken[:19].replace("T", " "))
        except ValueError:
            return []
        lo, hi = ((t + timedelta(seconds=d)).strftime("%Y-%m-%d %H:%M:%S") for d in (-MATCH_SECONDS, MATCH_SECONDS))
        cands = store.conn.execute(
            """SELECT DISTINCT content_hash, thumb, taken_at FROM images WHERE missing_since IS NULL
               AND thumb IS NOT NULL AND (taken_at BETWEEN ? AND ? OR taken_at = ?)""", (lo, hi, day)).fetchall()
    else:
        t = None
        cands = store.conn.execute(
            """SELECT DISTINCT content_hash, thumb, taken_at FROM images WHERE missing_since IS NULL
               AND thumb IS NOT NULL AND taken_at >= ? AND taken_at < ?""", (day, day + "~")).fetchall()
    alike = []
    for ch, thumb, when in cands:
        if ch not in looks:
            looks[ch] = _thumb_look(store, thumb)
        look = looks[ch]
        if look is None or abs(look[1] / aspect - 1) > MATCH_ASPECT:
            continue
        bits = bin(int(look[0], 16) ^ theirs_bits).count("1")
        if bits > MATCH_BITS:
            continue
        off = abs((datetime.fromisoformat(when[:19]) - t).total_seconds()) if t and len(when) >= 19 else 0
        alike.append((off, bits, ch))
    if not alike:
        return []
    closest = min(off for off, _, _ in alike)
    return [(ch, "similar") for off, _, ch in sorted(alike) if off == closest]


def decided_faces(store, source: int | None = None) -> tuple[dict[int, tuple[int, int]], dict[int, set[int]]]:
    """What family members decided about faces here (all sources, or one): ({face id: (person id,
    source)} for faces not named or marked here that they named, {face id: people they said it isn't}).
    A decision goes to the face here whose box overlaps its box most (at least MIN_OVERLAP)."""
    from .face_import import overlap

    owners = store.uid_owners()
    rows = store.conn.execute(
        "SELECT content_hash, x, y, w, h, kind, uid, source_id FROM shared_decisions"
        + (" WHERE source_id = ?" if source is not None else "") + " ORDER BY id",
        (source,) if source is not None else ()).fetchall()
    by_photo: dict[str, list] = {}
    for r in rows:
        if r[6] in owners:
            by_photo.setdefault(r[0], []).append(r)
    named: dict[int, tuple[int, int]] = {}
    nots: dict[int, set[int]] = {}
    hashes = list(by_photo)
    for k in range(0, len(hashes), 500):
        part = hashes[k:k + 500]
        here: dict[str, list] = {}
        for fid, h, *box, status in store.conn.execute(
                f"SELECT id, content_hash, x, y, w, h, status FROM faces WHERE content_hash IN ({','.join('?' * len(part))})",
                part):
            here.setdefault(h, []).append((fid, box, status))
        for h in part:
            for _, *box, kind, uid, src in by_photo[h]:
                best = max(((overlap(box, fb), fid, st) for fid, fb, st in here.get(h, [])), default=None)
                if not best or best[0] < MIN_OVERLAP:
                    continue
                _, fid, status = best
                if kind == "not":
                    nots.setdefault(fid, set()).add(owners[uid])
                elif status is None:
                    named[fid] = (owners[uid], src)
    return named, nots


def _apply(store, source: int) -> int:
    """Give the source's names to faces here with no name (and no "not them" here)."""
    named, _ = decided_faces(store, source)
    own_nots = {(f, p) for f, p in store.conn.execute("SELECT face_id, person_id FROM face_rejects")}
    n = 0
    for fid, (pid, _) in named.items():
        if (fid, pid) in own_nots:
            continue
        store.conn.execute("UPDATE faces SET status = 'named', person_id = ?, named_at = ? WHERE id = ?",
                           (pid, time.time(), fid))
        store.conn.execute("INSERT OR REPLACE INTO shared_applied VALUES (?, ?, ?)", (fid, source, pid))
        n += 1
    return n


def _unapply(store, source: int, person_id: int | None = None) -> None:
    """Take back the names a trusted source gave (those still as it left them)."""
    rows = store.conn.execute(
        "SELECT face_id, person_id FROM shared_applied WHERE source_id = ?"
        + (" AND person_id = ?" if person_id is not None else ""),
        (source, person_id) if person_id is not None else (source,)).fetchall()
    for fid, pid in rows:
        store.conn.execute("""UPDATE faces SET status = NULL, person_id = NULL, named_at = NULL
                              WHERE id = ? AND status = 'named' AND person_id = ?""", (fid, pid))
        store.conn.execute("DELETE FROM shared_applied WHERE face_id = ?", (fid,))


def _free_name(store, name: str) -> str:
    k, out = 2, name
    while store.person_id(out, create=False) is not None:
        out, k = f"{name} {k}", k + 1
    return out


def _drop_person(store, source: int, uid: str, status: str | None) -> int:
    """Undo what a source's person brought here: a second id given to someone here, or a person the
    import made (only while they have no faces named here). 1 if something was removed."""
    conn = store.conn
    others = conn.execute("SELECT 1 FROM shared_people WHERE uid = ? AND source_id != ?", (uid, source)).fetchone()
    if others:
        return 0
    if conn.execute("DELETE FROM person_aliases WHERE uid = ?", (uid,)).rowcount:
        return 1
    if status == "new":
        pid = conn.execute("SELECT id FROM people WHERE uid = ?", (uid,)).fetchone()
        if pid and not conn.execute("SELECT 1 FROM faces WHERE person_id = ? AND status = 'named'", pid).fetchone():
            store.delete_person(pid[0])
            return 1
    return 0


def sources(store) -> list[dict]:
    """The family members whose faces were imported, with their people."""
    out = []
    for sid, annotator, name, exported, imported in store.conn.execute(
            "SELECT id, annotator, name, exported_at, imported_at FROM share_sources ORDER BY name COLLATE NOCASE"):
        people = []
        for uid, label, status in store.conn.execute(
                "SELECT uid, label, status FROM shared_people WHERE source_id = ? ORDER BY label COLLATE NOCASE", (sid,)):
            n = store.conn.execute("SELECT count(*) FROM shared_faces WHERE source_id = ? AND uid = ?",
                                   (sid, uid)).fetchone()[0]
            pid = store.person_by_uid(uid)
            people.append(dict(uid=uid, label=label, status=status, faces=n,
                               here=store.person(pid)["name"] if pid is not None else None))
        decisions = store.conn.execute("SELECT count(*), count(DISTINCT content_hash) FROM shared_decisions "
                                       "WHERE source_id = ?", (sid,)).fetchone()
        applied = store.conn.execute("SELECT count(*) FROM shared_applied WHERE source_id = ?", (sid,)).fetchone()[0]
        out.append(dict(id=sid, annotator=annotator, name=name, exported_at=exported, imported_at=imported,
                        people=people, decisions=decisions[0], photos=decisions[1], applied=applied))
    return out


def forget_source(store, which: str) -> str:
    """Take away everything imported from this family member (their name, or the start of their id)."""
    found = [s for s in sources(store) if s["name"].lower() == which.strip().lower()
             or s["annotator"].startswith(which.strip())]
    if not found:
        raise ValueError(f"nothing was imported from “{which}”")
    if len(found) > 1:
        raise ValueError(f"more than one source is called “{which}”: give the start of its id "
                         f"({', '.join(s['annotator'][:10] for s in found)})")
    src = found[0]
    _unapply(store, src["id"])
    removed = 0
    for p in src["people"]:
        removed += _drop_person(store, src["id"], p["uid"], p["status"])
    store.conn.execute("DELETE FROM share_sources WHERE id = ?", (src["id"],))
    store._bump_faces()
    store.conn.commit()
    return src["name"]


def origins(store) -> tuple[dict[int, str], dict[int, str]]:
    """Where suggestions come from, to show it: ({share source id: their name}, {person id: "Anna, Bert"}
    for people known here mostly from what others shared: fewer than MIN_OWN_FOR_SEARCH faces named here)."""
    from .people import MIN_OWN_FOR_SEARCH

    names = dict(store.conn.execute("SELECT id, name FROM share_sources"))
    if not names:
        return {}, {}
    owners = store.uid_owners()
    own = dict(store.conn.execute("SELECT person_id, count(*) FROM faces WHERE status = 'named' GROUP BY person_id"))
    by_person: dict[int, set[str]] = {}
    for uid, src in store.conn.execute("SELECT DISTINCT uid, source_id FROM shared_faces"):
        pid = owners.get(uid)
        if pid is not None and own.get(pid, 0) < MIN_OWN_FOR_SEARCH:
            by_person.setdefault(pid, set()).add(names[src])
    return names, {pid: ", ".join(sorted(v)) for pid, v in by_person.items()}


def origin(probable, names: dict[int, str], people: dict[int, str], face_id: int, person_id: int) -> str | None:
    """Who a suggestion of `person_id` for this face comes from, if from a family member."""
    src = probable.decided.get(face_id) if probable is not None else None
    if src is not None and src in names:
        return names[src]
    return people.get(person_id)


def describe_import(stats: dict, dry_run: bool) -> str:
    would = "would be " if dry_run else ""
    lines = [f"From {stats['sender']} ({(stats['created_at'] or '')[:10]})"
             + (", replacing what came from them before" if stats["replaced"] else "") + ":"]
    if stats["linked"]:
        lines.append(f"  known here: {', '.join(stats['linked'])}")
    if stats["new"]:
        lines.append(f"  {would}added (no faces named here yet): {', '.join(stats['new'])}")
    lines.append(f"  {stats['faces']} faces {would}used for suggesting names")
    if stats["decisions"]:
        lines.append(f"  {stats['decisions']} decisions about faces on {stats['photos']} photos: "
                     f"{stats['exact'] + stats['similar']} of the photos are here ({stats['exact']} the same file, "
                     f"{stats['similar']} copies), {stats['not_here']} not")
        if stats["trusted"]:
            lines.append(f"  {stats['named']} faces here {would}named as they named them (--trust; "
                         "`faces unshare` takes them back)")
        else:
            lines.append("  their names on those photos are suggested here; --trust would name the faces directly")
    if stats["withdrawn"]:
        lines.append(f"  {stats['withdrawn']} people {would}taken away (withdrawn by the sender)")
    if stats["pending"]:
        lines.append("  waiting for you: these names are someone else's here. Same person or not? Import again with")
        for n in stats["pending"]:
            lines.append(f"    --same \"{n}\"   or   --separate \"{n}\"")
    if stats["unknown"]:
        lines.append(f"  (not in this bundle: {', '.join(stats['unknown'])})")
    if not dry_run:
        lines.append("Suggestions (People page) now include faces like theirs.")
    return "\n".join(lines)
