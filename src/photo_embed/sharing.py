"""Sharing what people look like with family members (docs/sharing-format.md, step 2).

`export_looks` writes a bundle with the named faces of the people chosen: their face
vectors and the year of each photo, nothing else (no photos, file hashes, times, places or
face pictures). `import_bundle` reads one made elsewhere. Imported faces are kept apart
from this library's own, by source, and are only used for suggesting names: a face here
that looks like Venla's shared faces is offered as "Venla?" to confirm. A newer bundle
from the same person replaces their earlier one, and `forget_source` takes it all away.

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
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

FORMAT = "photo-embed-share/1"
SUFFIX = ".pe-share.zip"
MAX_FILE = 512 * 1024 * 1024   # uncompressed size of any part of a bundle: refuse anything bigger
MIN_FACE_PX = 40               # smaller faces (background people) give unreliable vectors: not exported
AGE_MAGIC = b"age-encryption.org/v1\n"
PASS_ALPHABET = "23456789ABCDEFGHJKMNPQRSTUVWXYZ"   # no 0/O, 1/I/L: easy to read out
PASS_GROUPS = 4                                   # 4 groups of 4: about 79 bits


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


def export_looks(store, path: Path, names: list[str], from_name: str | None = None,
                 passphrase: str | None = None) -> dict:
    """Write what these people look like to a bundle at `path`, encrypted with `passphrase` unless it
    is None. Returns the sender's name and the face counts per person."""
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
    for pid, person in people:
        rows = store.conn.execute(
            """SELECT f.id, f.embedding, f.named_at,
                      (SELECT min(substr(i.taken_at, 1, 4)) FROM images i WHERE i.content_hash = f.content_hash)
               FROM faces f WHERE f.person_id = ? AND f.status = 'named' AND f.model = ? ORDER BY f.id""",
            (pid, MODEL)).fetchall()
        px = store.face_px([r[0] for r in rows])
        rows = [r for r in rows if px.get(r[0], MIN_FACE_PX) >= MIN_FACE_PX]   # (size unknown: kept)
        person_lines.append(dict(type="person", person=person["uid"], label=person["name"], by=me, at=_iso(None)))
        for fid, blob, named_at, year in rows:
            face_lines.append(dict(type="face", face=f"f-{fid}", vector=len(vectors),
                                   year=int(year) if year else None, by=me, at=_iso(named_at)))
            face_lines.append(dict(type="named", face=f"f-{fid}", person=person["uid"], by=me, at=_iso(named_at)))
            vectors.append(np.frombuffer(blob, dtype=np.float32))
        counts[person["name"]] = len(rows)
    manifest = dict(format=FORMAT, created_at=_iso(None), created_by=me, annotators={me: sender},
                    face_model=f"insightface/{MODEL}", parts=["looks"], people=[p["uid"] for _, p in people])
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
    return dict(sender=sender, people=counts)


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
        decided: dict[str, tuple[str, str | None]] = {}   # face -> (time, person or None)
        for r in faces:
            kind, face = r.get("type"), str(r.get("face", ""))
            if kind == "face" and isinstance(r.get("vector"), int) and 0 <= r["vector"] < len(self.vectors):
                rows[face] = (r["vector"], r.get("year") if isinstance(r.get("year"), int) else None)
            elif kind in ("named", "stranger", "not_a_face"):
                at = str(r.get("at", ""))
                if face not in decided or at >= decided[face][0]:
                    decided[face] = (at, str(r["person"]) if kind == "named" and r.get("person") else None)
        self.faces: dict[str, list[tuple[int, int | None]]] = {}   # uid -> [(vector row, year)]
        for face, (_, uid) in decided.items():
            if uid and face in rows and uid in self.labels and uid not in withdrawn:
                self.faces.setdefault(uid, []).append(rows[face])


def import_bundle(store, path: Path, same=(), separate=(), dry_run: bool = False,
                  passphrase: str | None = None) -> dict:
    """Bring in a bundle. `same` / `separate`: names (as in the bundle) whose holder here, with another
    id, is the same person / a different one. Returns what was done, for `describe`."""
    b = Bundle(Path(path), passphrase)
    if b.annotator == store.annotator_id():
        raise ValueError("that is this library's own export")
    same = {" ".join(n.split()).lower() for n in same}
    separate = {" ".join(n.split()).lower() for n in separate}
    stats = dict(sender=b.sender, created_at=b.created_at, linked=[], new=[], pending=[], faces=0,
                 replaced=False, withdrawn=0, unknown=[n for n in same | separate
                                                        if n not in {x.lower() for x in b.labels.values()}])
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
            conn.execute("UPDATE share_sources SET name = ?, exported_at = ?, imported_at = ? WHERE id = ?",
                         (b.sender, b.created_at, time.time(), row[0]))
            source = row[0]
        else:
            previous = {}
            source = conn.execute("INSERT INTO share_sources (annotator, name, exported_at, imported_at) "
                                  "VALUES (?, ?, ?, ?)", (b.annotator, b.sender, b.created_at, time.time())).lastrowid
        for uid in b.withdrawn:   # taken out by the sender: so is what they brought here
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
        store._bump_faces()
    except BaseException:
        conn.rollback()
        raise
    if dry_run:
        conn.rollback()
    else:
        conn.commit()
    return stats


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
        out.append(dict(id=sid, annotator=annotator, name=name, exported_at=exported, imported_at=imported,
                        people=people))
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
    removed = 0
    for p in src["people"]:
        removed += _drop_person(store, src["id"], p["uid"], p["status"])
    store.conn.execute("DELETE FROM share_sources WHERE id = ?", (src["id"],))
    store._bump_faces()
    store.conn.commit()
    return src["name"]


def describe_import(stats: dict, dry_run: bool) -> str:
    would = "would be " if dry_run else ""
    lines = [f"From {stats['sender']} ({(stats['created_at'] or '')[:10]})"
             + (", replacing what came from them before" if stats["replaced"] else "") + ":"]
    if stats["linked"]:
        lines.append(f"  known here: {', '.join(stats['linked'])}")
    if stats["new"]:
        lines.append(f"  {would}added (no faces named here yet): {', '.join(stats['new'])}")
    lines.append(f"  {stats['faces']} faces {would}used for suggesting names")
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
