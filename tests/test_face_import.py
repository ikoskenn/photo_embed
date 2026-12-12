"""Importing face names from another index: matched by picture and box, never overwriting."""
import subprocess
import sys

import numpy as np
from PIL import Image

from photo_embed import faces
from photo_embed.face_import import import_faces, overlap
from photo_embed.store import Store


def vec(k):
    v = np.zeros(512, dtype=np.float32)
    v[k] = 1
    return v


def index(tmp_path, name, hashes):
    """An index whose library holds pictures with these content hashes."""
    photos = tmp_path / f"{name}-photos"
    photos.mkdir()
    store = Store(tmp_path / name / "index.sqlite")
    root = store.add_root("photos", str(photos))
    store.set_root_status(root.id, "online")
    for i, h in enumerate(hashes):
        Image.new("RGB", (60, 40), (i * 30, 90, 120)).save(photos / f"{h}.jpg")
        img = store.upsert_image(root_id=root.id, rel_path=f"{h}.jpg", size=1, mtime=0, content_hash=h)
        store.put_embedding(img, "m", np.eye(4, dtype=np.float32)[0])
    store.commit()
    return store


BOX_A, BOX_B = (0.1, 0.1, 0.2, 0.3), (0.6, 0.2, 0.2, 0.3)


def old_index(tmp_path):
    """Two people (a note, a group), named faces in three pictures, a stranger, a rejection."""
    old = index(tmp_path, "old", ["h1", "h2", "h3", "h4"])
    ids = {}
    for h in ["h1", "h2", "h3", "h4"]:
        a, b = old.put_faces(h, faces.MODEL, [(BOX_A, 0.9, vec(1)), (BOX_B, 0.8, vec(2))])
        ids[h] = (a, b)
    anna, bert = old.person_id("Anna Example"), old.person_id("Bert Example")
    old.update_person(anna, note="neighbour", groups=["sailing"])
    old.label_faces([ids["h1"][0], ids["h2"][0], ids["h3"][0]], "named", anna)
    old.label_faces([ids["h1"][1]], "named", bert)
    old.label_faces([ids["h2"][1]], "stranger")
    old.reject_faces([ids["h3"][1]], bert)
    for fid in (ids["h1"][0], ids["h3"][0]):   # face pictures, made when found
        p = faces.crop_path(old.data_dir, fid)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"crop%d" % fid)
    old.commit()
    return old, ids


def labels(store):
    return sorted(store.conn.execute(
        """SELECT f.content_hash, round(f.x, 2), f.status, p.name FROM faces f
           LEFT JOIN people p ON p.id = f.person_id WHERE f.status IS NOT NULL"""))


def test_overlap():
    assert abs(overlap(BOX_A, BOX_A) - 1) < 1e-9 and overlap(BOX_A, BOX_B) == 0
    assert 0.5 < overlap(BOX_A, (0.11, 0.1, 0.2, 0.3)) < 1


def test_import(tmp_path):
    old, ids = old_index(tmp_path)
    new = index(tmp_path, "new", ["h1", "h2", "h3", "h5"])   # h4 isn't in this library; h5 is new
    # h1 and h2 scanned here (boxes a little off); h3 not looked at yet
    new.put_faces("h1", faces.MODEL, [((0.61, 0.2, 0.2, 0.3), 0.8, vec(2)), ((0.11, 0.1, 0.2, 0.3), 0.9, vec(1))])
    new.put_faces("h2", faces.MODEL, [(BOX_A, 0.9, vec(1))])   # the stranger's face wasn't found here
    carl = new.person_id("Carl Example")
    h2a = new.conn.execute("SELECT id FROM faces WHERE content_hash = 'h2'").fetchone()[0]
    new.label_faces([h2a], "named", carl)                       # named here already: kept
    new.person_id("anna example")                               # the same person, typed in another case
    new.commit()

    dry = import_faces(new, old.db_path, dry_run=True)
    assert dry["labelled"] == 3 and labels(new) == [("h2", 0.1, "named", "Carl Example")]   # nothing changed

    st = import_faces(new, old.db_path)
    assert st == dry
    assert (st["people_new"], st["people_known"], st["notes"], st["groups"]) == (1, 1, 1, 1)
    assert (st["already"], st["not_here"], st["no_match"], st["copied_pictures"], st["copied_faces"]) == (1, 0, 1, 1, 2)
    assert labels(new) == [("h1", 0.11, "named", "anna example"), ("h1", 0.61, "named", "Bert Example"),
                           ("h2", 0.1, "named", "Carl Example"), ("h3", 0.1, "named", "anna example")]
    anna = new.person_id("Anna Example", create=False)
    assert new.person(anna)["note"] == "neighbour" and new.person(anna)["groups"] == ["sailing"]
    # h3 was taken as it was: both faces, marked as looked at, the rejection and the face picture with it
    assert new.face_stats(faces.MODEL)["pending"] == 1                              # only h5
    h3 = dict(new.conn.execute("SELECT round(x, 1), id FROM faces WHERE content_hash = 'h3'"))
    bert = new.person_id("Bert Example", create=False)
    assert new.conn.execute("SELECT face_id, person_id FROM face_rejects").fetchall() == [(h3[0.6], bert)]
    assert faces.crop_path(new.data_dir, h3[0.1]).read_bytes() == b"crop%d" % ids["h3"][0]

    again = import_faces(new, old.db_path)                     # nothing new the second time
    assert again["labelled"] == 0 and again["people_new"] == 0 and again["already"] == 4
    assert len(labels(new)) == 4 and new.conn.execute("SELECT count(*) FROM faces").fetchone()[0] == 5


def test_cli(tmp_path):
    old, _ = old_index(tmp_path)
    new = index(tmp_path, "new", ["h1"])
    new.put_faces("h1", faces.MODEL, [(BOX_A, 0.9, vec(1)), (BOX_B, 0.8, vec(2))])
    new.commit()
    run = lambda *a: subprocess.run([sys.executable, "-m", "photo_embed.cli", "faces", "import",  # noqa: E731
                                     "--data", str(new.data_dir), *a], capture_output=True, text=True)
    out = run(str(old.data_dir), "--dry-run")
    assert out.returncode == 0 and "Would import: 2 face labels, 2 new people" in out.stdout, out.stderr
    assert "labels are for photos not in this library" in out.stdout
    assert run(str(old.db_path)).stdout.startswith("Imported: 2 face labels")
    assert "cannot import" in run(str(tmp_path / "nowhere")).stderr
    assert "this index" in run(str(new.data_dir)).stderr


def test_import_keeps_permanent_person_ids(tmp_path):
    old, _ = old_index(tmp_path)
    anna_uid, bert_uid = (old.person(old.person_id(n, create=False))["uid"]
                          for n in ("Anna Example", "Bert Example"))
    new = index(tmp_path, "new", ["h1"])
    bert_here = new.person_id("Bert Example")                   # named here too, separately
    new.commit()
    import_faces(new, old.db_path)
    anna_here = new.person_id("Anna Example", create=False)
    assert new.person(anna_here)["uid"] == anna_uid                 # new here: keeps their id
    assert new.person(bert_here)["uid"] != bert_uid and new.person_by_uid(bert_uid) == bert_here
    old.rename_person(old.person_id("Anna Example", create=False), "Anna Renamed")
    old.commit()
    import_faces(new, old.db_path)                                   # found by id, not by the new name
    assert new.person_id("Anna Renamed", create=False) is None
