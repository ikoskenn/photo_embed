"""Finding faces: the background pass, storage by content hash, forgetting (with a fake model)."""
import numpy as np
from PIL import Image

from photo_embed import faces
from photo_embed.store import Store


class FakeModel:
    """One face in the top-left corner of every photo; counts calls."""

    def __init__(self):
        self.calls = 0

    def find(self, rgb):
        self.calls += 1
        emb = np.zeros(512, dtype=np.float32)
        emb[self.calls % 512] = 1
        return [((0.1, 0.1, 0.3, 0.4), 0.9, emb)]


def library(tmp_path, n=3, copies=1):
    photos = tmp_path / "photos"
    photos.mkdir()
    store = Store(tmp_path / "data" / "index.sqlite")
    root = store.add_root("photos", str(photos))
    store.set_root_status(root.id, "online")
    for i in range(n):
        for c in range(copies):  # copies: same content in another file
            Image.new("RGB", (200, 150), (i * 40, 80, 120)).save(photos / f"p{i}_{c}.jpg")
            img = store.upsert_image(root_id=root.id, rel_path=f"p{i}_{c}.jpg", size=1, mtime=0,
                                     content_hash=f"h{i}")
            store.put_embedding(img, "m", np.eye(4, dtype=np.float32)[0])
    store.commit()
    return store


def test_scan_once_per_photo(tmp_path):
    store = library(tmp_path, n=3, copies=2)
    model = FakeModel()
    assert faces.scan_faces(store, tmp_path / "data", model) == 3 and model.calls == 3   # copies scanned once
    st = store.face_stats(faces.MODEL)
    assert (st["faces"], st["scanned"], st["with_faces"], st["pending"]) == (3, 3, 3, 0)
    assert faces.scan_faces(store, tmp_path / "data", model) == 0                        # nothing new
    face_id = store.conn.execute("SELECT id FROM faces LIMIT 1").fetchone()[0]
    assert faces.crop_path(tmp_path / "data", face_id).exists()
    emb = np.frombuffer(store.conn.execute("SELECT embedding FROM faces WHERE id = ?", (face_id,)).fetchone()[0],
                        dtype=np.float32)
    assert emb.shape == (512,) and abs(np.linalg.norm(emb) - 1) < 1e-6


def test_unreadable_photo_is_not_retried(tmp_path):
    store = library(tmp_path, n=1)
    (tmp_path / "photos" / "p0_0.jpg").write_bytes(b"not a jpeg")
    assert faces.scan_faces(store, tmp_path / "data", FakeModel()) == 1
    assert store.face_stats(faces.MODEL)["faces"] == 0 and store.face_stats(faces.MODEL)["pending"] == 0


def test_enable_orphans_and_forget(tmp_path):
    store = library(tmp_path, n=2)
    assert not store.faces_enabled()
    store.set_faces_enabled(True)
    assert store.faces_enabled()
    faces.scan_faces(store, tmp_path / "data", FakeModel())
    store.conn.execute("DELETE FROM images WHERE content_hash = 'h0'")   # the photo left the library
    orphans = store.orphan_face_ids()
    assert len(orphans) == 1
    faces.delete_crops(tmp_path / "data", store.delete_faces(orphans))
    assert store.face_stats(faces.MODEL)["faces"] == 1
    ids = store.delete_faces()                                           # forget everything
    faces.delete_crops(tmp_path / "data", ids)
    assert store.face_stats(faces.MODEL)["faces"] == 0 and not any((tmp_path / "data" / "faces").rglob("*.jpg"))


# ---- people: grouping and naming ---------------------------------------------------------

def person_vec(k, noise=0.0, seed=0):
    """Faces of 'person k': near the k-th axis."""
    rng = np.random.default_rng(seed)
    v = np.zeros(512, dtype=np.float32)
    v[k] = 1
    v += rng.normal(0, noise, 512).astype(np.float32)
    return v / np.linalg.norm(v)


def library_with_faces(tmp_path, people=((0, 4), (1, 3), (2, 1))):
    """Photos with one face each: `n` faces of each person `k`."""
    store = library(tmp_path, n=sum(n for _, n in people))
    h = 0
    for k, n in people:
        for j in range(n):
            store.put_faces(f"h{h}", faces.MODEL, [((0.1, 0.1, 0.5, 0.5), 0.9, person_vec(k, 0.02, seed=h))])
            h += 1
    store.commit()
    return store


def test_grouping():
    from photo_embed.people import group

    emb = np.stack([person_vec(0, .02, 1), person_vec(1, .02, 2), person_vec(0, .02, 3), person_vec(0, .02, 4),
                    person_vec(2, .02, 5)])
    groups = group(emb)
    assert sorted(groups[0].tolist()) == [0, 2, 3] and len(groups) == 3          # biggest first, others alone


def test_without():
    from photo_embed.people import without

    groups = [np.array([1, 2, 3]), np.array([4, 5]), np.array([6])]
    left, n = without(groups, {1: None, 2: None, 6: None})
    assert [g.tolist() for g in left] == [[4, 5], [3]] and n == 3              # biggest first again, empty gone
    assert without([], [1]) == ([], 0)
    assert [g.tolist() for g in without(groups, [])[0]] == [[1, 2, 3], [4, 5], [6]]


def test_naming_flow(tmp_path):
    from photo_embed.people import Groups, Suggester

    store = library_with_faces(tmp_path)
    groups, small = Groups().get(store, min_px=0)
    assert [len(g) for g in groups] == [4, 3, 1] and small == 0
    first = groups[0].tolist()
    anna = store.person_id("Anna")
    store.label_faces(first[:3], "named", anna)                                 # one deselected
    store.commit()
    g = Groups()
    left, _ = g.get(store, min_px=0)
    assert [len(x) for x in left] == [3, 1, 1]
    g.split_off([first[3]])                                                     # the deselected one leaves
    assert [len(x) for x in g.get(store, min_px=0)[0]][-1] == 1
    sugg = Suggester.load(store)
    hit = sugg.best(store.face_embeddings([first[3]]), face_ids=[first[3]])
    assert hit and hit[0] == anna                                               # it looks like Anna
    assert sugg.best(store.face_embeddings(groups[1][:1])) is None              # someone else: no name
    # taken away from Anna: remembered, so Anna isn't suggested for it again
    store.label_faces([first[0]], None)
    assert Suggester.load(store).best(store.face_embeddings([first[0]]), face_ids=[first[0]]) is None
    assert store.person_id("anna", create=False) == anna                        # names ignore case
    assert store.people()[0]["faces"] == 2 and store.face_counts()["named"] == 2


def test_rename_merge_and_forget(tmp_path):
    store = library_with_faces(tmp_path)
    ids = store.face_vectors()[0].tolist()
    a, b = store.person_id("Anna"), store.person_id("Anna K")
    store.label_faces(ids[:2], "named", a)
    store.label_faces(ids[2:3], "named", b)
    store.label_faces(ids[7:8], "stranger")
    assert store.rename_person(b, "Anna") == a                                  # merge
    assert [p["name"] for p in store.people()] == ["Anna"] and store.people()[0]["faces"] == 3
    assert store.rename_person(a, "Anna Virtanen") == a
    store.delete_person(a)
    assert store.face_counts() == dict(unnamed=7, named=0, stranger=1, notface=0)
    try:
        store.person_id("~stranger")
        raise AssertionError("names starting with ~ are reserved")
    except ValueError:
        pass


def test_notes_groups_and_name_splits(tmp_path):
    store = Store(tmp_path / "index.sqlite")
    pid = {n: store.person_id(n) for n in ("Eino K. (purjehdus)", "Aada L. (purjehdus)", "Heli H. (purjehuds)",
                                           "Oskar (futis)", "Helmi (futis)", "Mikko (Venlan kaveri)",
                                           "Helmi P.", "Helmi P. (koulu)", "Venla")}
    splits = {x["name"]: x for x in store.name_splits()}
    assert "Venla" not in splits and "Helmi P." not in splits
    assert splits["Eino K. (purjehdus)"] | {} == dict(id=pid["Eino K. (purjehdus)"], name="Eino K. (purjehdus)",
                                                    new_name="Eino K.", kind="group", value="purjehdus", conflict=False)
    assert splits["Heli H. (purjehuds)"]["value"] == "purjehdus"        # a typo of a shared label: that group
    assert splits["Oskar (futis)"]["kind"] == "group"
    assert splits["Mikko (Venlan kaveri)"]["kind"] == "note" and splits["Mikko (Venlan kaveri)"]["value"] == "Venlan kaveri"
    assert splits["Helmi P. (koulu)"]["conflict"] is True               # "Helmi P." is someone else

    store.update_person(pid["Mikko (Venlan kaveri)"], note="from the yard")
    try:   # all or nothing
        store.split_names([dict(id=pid["Eino K. (purjehdus)"], name="Eino K.", group="purjehdus"),
                           dict(id=pid["Helmi P. (koulu)"], name="Helmi P.", note="koulu")])
        raise AssertionError("a taken name must be refused")
    except ValueError:
        pass
    assert store.person(pid["Eino K. (purjehdus)"])["name"] == "Eino K. (purjehdus)"
    items = [dict(id=x["id"], name=x["new_name"], **{x["kind"]: x["value"]}) for x in splits.values() if not x["conflict"]]
    assert store.split_names(items) == 6
    heli = store.person(pid["Heli H. (purjehuds)"])
    assert heli.pop("uid").startswith("p-")
    assert heli == dict(id=pid["Heli H. (purjehuds)"], name="Heli H.", note=None,
                         groups=["purjehdus"])
    assert store.person(pid["Mikko (Venlan kaveri)"])["note"] == "from the yard; Venlan kaveri"   # added to the old note
    assert store.person_groups() == [("purjehdus", 3), ("futis", 2)]
    assert [x["name"] for x in store.name_splits()] == ["Helmi P. (koulu)"]

    store.update_person(pid["Venla"], groups=["Purjehdus", "family", "family ", ""], note="  ")
    assert store.person(pid["Venla"])["groups"] == ["family", "purjehdus"]    # joins the existing group's spelling
    assert store.person(pid["Venla"])["note"] is None
    assert store.rename_person(pid["Eino K. (purjehdus)"], "Venla") == pid["Venla"]   # merge keeps groups
    store.delete_person(pid["Venla"])
    assert store.person_groups() == [("futis", 2), ("purjehdus", 2)]


def test_providers():
    """CoreML only on a Mac, and only the back ends this ONNX Runtime has; the processor always."""
    cpu, coreml, cuda = "CPUExecutionProvider", "CoreMLExecutionProvider", "CUDAExecutionProvider"
    assert faces.providers("darwin", [coreml, "AzureExecutionProvider", cpu]) == [coreml, cpu]
    assert faces.providers("win32", [coreml, cpu]) == [cpu]
    assert faces.providers("win32", [cuda, cpu]) == [cuda, cpu]
    assert faces.providers("linux", [cpu]) == [cpu]


def test_scan_leaves_the_database_writable_while_detecting(tmp_path):
    """Detection takes seconds on a processor: meanwhile naming faces (another connection) must be
    able to write at once, so nothing found earlier is left uncommitted."""
    import sqlite3

    store = library(tmp_path, n=3)
    db = tmp_path / "data" / "index.sqlite"
    writes = []

    class Probe(FakeModel):
        def find(self, rgb):
            other = sqlite3.connect(db, timeout=0)   # no waiting: fails if the scan holds the lock
            other.execute("INSERT INTO meta VALUES ('probe', '1') ON CONFLICT(key) DO UPDATE SET value = value + 1")
            other.commit()
            other.close()
            writes.append(1)
            return super().find(rgb)

    assert faces.scan_faces(store, tmp_path / "data", Probe()) == 3 and len(writes) == 3


def test_probable_matches_same_as_brute_force(tmp_path):
    """The fast way (top-3 mean only where the single closest face reaches the threshold) gives what
    scoring every person for every face gives, "not them" answers included."""
    from photo_embed.people import Suggester, compute_probable

    rng = np.random.default_rng(1)
    store = library(tmp_path, n=120)
    centers = [person_vec(k) for k in range(5)]
    for h in range(120):
        v = centers[h % 5] + rng.normal(0, 0.045, 512).astype(np.float32)   # similarities around the limits
        store.put_faces(f"h{h}", faces.MODEL, [((0.1, 0.1, 0.5, 0.5), 0.9, v / np.linalg.norm(v))])
    store.commit()
    ids = store.face_vectors()[0].tolist()
    for k in range(4):                                             # person 4 stays unnamed
        pid = store.person_id(f"P{k}")
        store.label_faces([i for n, i in enumerate(ids[:60]) if n % 5 == k][: 1 + 3 * k], "named", pid)
    store.commit()
    unnamed = store.face_vectors("status IS NULL")[0].tolist()
    store.reject_faces(unnamed[:4], store.person_id("P1", create=False))
    store.commit()

    sugg = Suggester.load(store)
    uid, uemb = store.face_vectors("status IS NULL")
    for thr in (0.3, 0.45, 0.5):
        want = {}
        for fid, v in zip(uid.tolist(), uemb):
            sims = sugg.emb @ v
            best = None
            for pid in sugg.people:
                if int(pid) in sugg.rejects.get(fid, set()):
                    continue
                s = float(np.sort(sims[sugg.person_ids == pid])[-3:].mean())
                if best is None or s > best[1]:
                    best = (int(pid), s)
            if best and best[1] >= thr:
                want[fid] = (best[0], round(best[1], 3))
        got = {f: (p, s) for f, (p, s, _) in compute_probable(store, threshold=thr).by_face.items()}
        assert got.keys() == want.keys() and len(got) > 5
        assert all(got[f][0] == want[f][0] and abs(got[f][1] - want[f][1]) < 1e-3 for f in got)


def test_permanent_person_ids(tmp_path):
    store = library_with_faces(tmp_path)
    ids = store.face_vectors()[0].tolist()
    a, b, c = store.person_id("Anna"), store.person_id("Anna K"), store.person_id("Bert")
    uid_a, uid_b, uid_c = (store.person(p)["uid"] for p in (a, b, c))
    assert uid_a.startswith("p-") and len({uid_a, uid_b, uid_c}) == 3
    assert {p["uid"] for p in store.people()} == {uid_a, uid_b, uid_c}
    store.rename_person(a, "Anna Virtanen")                       # renaming keeps it
    assert store.person(a)["uid"] == uid_a and store.person_by_uid(uid_a) == a
    store.label_faces(ids[:1], "named", b)
    assert store.rename_person(b, "Anna Virtanen") == a            # merged: the old id means the one left
    assert store.person_by_uid(uid_b) == a and store.person(a)["uid"] == uid_a
    assert store.rename_person(a, "Bert") == c                     # merged again: both earlier ids follow
    assert {store.person_by_uid(u) for u in (uid_a, uid_b, uid_c)} == {c}
    assert store.add_person_alias("p-from-elsewhere", c) and not store.add_person_alias(uid_a, c)
    assert store.person_id("Carl", uid="p-carl") and store.person_by_uid("p-carl")
    assert store.person(store.person_id("Dora", uid=uid_a))["uid"] != uid_a   # a known id isn't reused
    store.delete_person(c)                                         # forgetting forgets the ids too
    assert all(store.person_by_uid(u) is None for u in (uid_a, uid_b, uid_c, "p-from-elsewhere"))


def test_ids_given_on_upgrade_and_kept(tmp_path):
    store = library_with_faces(tmp_path)
    store.person_id("Anna"), store.person_id("Bert")
    store.commit()
    annotator = store.annotator_id()
    assert annotator.startswith("a-")
    db = store.db_path
    store.close()
    # a version 10 database: no uid column, no annotator id
    import sqlite3
    conn = sqlite3.connect(db)
    conn.executescript("""
        DROP INDEX people_uid;
        CREATE TABLE people_v10 (id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE COLLATE NOCASE,
                                 created_at REAL NOT NULL, note TEXT);
        INSERT INTO people_v10 SELECT id, name, created_at, note FROM people;
        DROP TABLE people;
        ALTER TABLE people_v10 RENAME TO people;""")   # (DROP COLUMN fails on some SQLite builds)
    conn.execute("DELETE FROM meta WHERE key = 'annotator_id'")
    conn.execute("UPDATE meta SET value = '10' WHERE key = 'schema_version'")
    conn.commit()
    conn.close()
    store = Store(db)
    uids = [p["uid"] for p in store.people()]
    assert all(u and u.startswith("p-") for u in uids) and len(set(uids)) == 2
    new_annotator = store.annotator_id()
    assert new_annotator.startswith("a-")
    store.close()
    store = Store(db)                                              # opening again changes nothing
    assert [p["uid"] for p in store.people()] == uids and store.annotator_id() == new_annotator
