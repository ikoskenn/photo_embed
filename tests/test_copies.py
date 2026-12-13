"""Identical copies (the same picture in several folders): shown once, preferring folders that are
not backups; the copies' folder names still find the photo."""

import numpy as np
import pytest

from photo_embed import events
from photo_embed.search import run_search
from photo_embed.store import Store


class FakeEmbedder:
    key = "m"

    def embed_texts(self, texts):
        return np.array([[1, 0, 0, 0]] * len(texts), dtype=np.float32)


@pytest.fixture
def lib(tmp_path):
    """A backup folder indexed first (lower ids), then the main one. Picture "a" is in both;
    "b" only in the backup; "c" only in the main folder."""
    store = Store(tmp_path / "data" / "index.sqlite")
    backup = store.add_root("vanha-kone", str(tmp_path / "old"))
    main = store.add_root("kuvat", str(tmp_path / "photos"))
    ids = {}
    for name, root, rel, h, vec, taken in [
            ("a_backup", backup, "kopio 2019/IMG_1.jpg", "h-a", [1, 0, 0, 0], "2024-06-02 10:00:00"),
            ("b", backup, "Saaristo/IMG_2.jpg", "h-b", [0.9, 0.1, 0, 0], "2024-06-02 10:05:00"),
            ("a", main, "2024 kesä/IMG_1.jpg", "h-a", [1, 0, 0, 0], "2024-06-02 10:00:00"),
            ("c", main, "2024 kesä/IMG_3.jpg", "h-c", [0.8, 0.2, 0, 0], "2024-06-02 10:10:00")]:
        ids[name] = store.upsert_image(root_id=root.id, rel_path=rel, size=1, mtime=0, content_hash=h,
                                       taken_at=taken, date_source="exif")
        store.put_embedding(ids[name], "m", np.array(vec, dtype=np.float32) / np.linalg.norm(vec))
    store.commit()
    return store, ids, backup, main


def shown(store):
    return [m[0] for m in store.visible("m")[1]]


def test_one_row_per_picture(lib):
    store, ids, backup, main = lib
    assert len(store.images_count() if hasattr(store, "images_count") else ids) == 4
    assert sorted(shown(store)) == sorted([ids["a_backup"], ids["b"], ids["c"]])   # the oldest copy
    store.update_root(backup.id, backup=True)
    assert sorted(shown(store)) == sorted([ids["a"], ids["b"], ids["c"]])          # now from the main folder
    assert store.copy_aliases("m") == {ids["a_backup"]: ids["a"]}
    assert store.root(backup.id).backup and not store.root(main.id).backup
    counts = store.root_counts()
    assert counts[backup.id]["elsewhere"] == 1 and counts[main.id]["elsewhere"] == 1
    assert [(c["root"], c["rel_path"], c["backup"]) for c in store.copies(ids["a"])] == [
        ("vanha-kone", "kopio 2019/IMG_1.jpg", True)]
    assert [c["root"] for c in store.copies(ids["a_backup"])] == ["kuvat"]


def test_search_shows_each_picture_once(lib):
    store, ids, backup, _ = lib
    store.update_root(backup.id, backup=True)
    res = run_search(store, FakeEmbedder(), "sailing", 10)
    assert [h.image_id for h in res.hits] == [ids["a"], ids["b"], ids["c"]]       # no second "a"
    res = run_search(store, FakeEmbedder(), "kopio", 10)                          # the backup copy's folder
    assert res.hits[0].image_id == ids["a"] and res.mode == "boosted"
    assert len({h.image_id for h in res.hits}) == len(res.hits) == 3
    sim = store.search(np.array([1, 0, 0, 0], dtype=np.float32), "m", 10, exclude_id=ids["a_backup"])
    assert ids["a"] not in [h.image_id for h in sim]                              # "similar" to a copy


def test_events_count_pictures(lib):
    store, ids, backup, _ = lib
    store.update_root(backup.id, backup=True)
    ev = events.compute(store)
    members = [i for e in ev.events for i in e.image_ids]
    assert sorted(members) == sorted([ids["a"], ids["b"], ids["c"]])
    assert ids["a_backup"] not in ev.event_of


def test_backup_in_api_and_cli(lib, tmp_path, capsys):
    from starlette.testclient import TestClient

    from photo_embed.cli import main
    from photo_embed.server import ServerConfig, create_app

    store, ids, backup, _ = lib
    data = tmp_path / "data"
    main(["roots", "backup", "vanha-kone", "on", "--data", str(data)])
    assert "a backup" in capsys.readouterr().out
    main(["roots", "list", "--data", str(data)])
    out = capsys.readouterr().out
    assert "backup: its copies give way" in out and "1 photos also in other folders" in out
    app = create_app(ServerConfig(data_dir=data, model="m", pretrained="p", indexer=False))
    c = TestClient(app, base_url="http://localhost", client=("127.0.0.1", 5000))
    roots = {r["name"]: r for r in c.get("/api/library").json()["roots"]}
    assert roots["vanha-kone"]["backup"] is True and roots["vanha-kone"]["elsewhere"] == 1
    r = c.patch(f"/api/library/roots/{backup.id}", json={"backup": False}, headers={"X-Photo-Embed": "1"})
    assert r.status_code == 200 and r.json()["backup"] is False
    assert [x["root"] for x in c.get(f"/api/photos/{ids['a']}").json()["copies"]] == ["vanha-kone"]


def test_retry_failed_from_the_page(lib, tmp_path):
    from starlette.testclient import TestClient

    from photo_embed.server import ServerConfig, create_app

    store, _, backup, _ = lib
    store.enqueue(backup.id, ["broken.jpg"])
    store.conn.execute("UPDATE jobs SET status = 'failed', attempts = 3, error = 'image file is truncated'")
    store.commit()
    app = create_app(ServerConfig(data_dir=tmp_path / "data", model="m", pretrained="p", indexer=False))
    local = TestClient(app, base_url="http://localhost", client=("127.0.0.1", 5000))
    remote = TestClient(app, base_url="http://photos.lan", client=("192.168.0.10", 5000))
    H = {"X-Photo-Embed": "1"}
    assert remote.post("/api/retry", headers=H).status_code == 403                # this computer only
    assert local.post("/api/retry", headers=H).json() == {"queued": 1}
    assert store.conn.execute("SELECT status, attempts FROM jobs").fetchone() == ("pending", 0)


def test_search_matrix_reuses_vectors_but_sees_changes(tmp_path):
    """Rebuilt after every index change (often, while indexing): unchanged pictures keep their vectors,
    a new picture and a changed file (same image id, new content) are read again."""
    import numpy as np

    from photo_embed.store import Store

    store = Store(tmp_path / "index.sqlite")
    root = store.add_root("photos", str(tmp_path))
    store.set_root_status(root.id, "online")
    eye = np.eye(4, dtype=np.float32)
    a = store.upsert_image(root_id=root.id, rel_path="a.jpg", size=1, mtime=0, content_hash="ha")
    store.put_embedding(a, "m", eye[0])
    store.commit()
    mat, meta, _ = store.visible("m")
    assert [m[0] for m in meta] == [a] and (mat == eye[:1]).all()
    b = store.upsert_image(root_id=root.id, rel_path="b.jpg", size=1, mtime=0, content_hash="hb")
    store.put_embedding(b, "m", eye[1])
    store.upsert_image(root_id=root.id, rel_path="a.jpg", size=2, mtime=1, content_hash="ha2")   # a changed
    store.put_embedding(a, "m", eye[2])
    store.commit()
    mat, meta, _ = store.visible("m")
    assert [m[0] for m in meta] == [a, b] and (mat == eye[[2, 1]]).all()


def test_status_counts_pictures_and_files(tmp_path):
    """The status says how many pictures (copies once) and how many files."""
    from photo_embed.store import Store

    store = Store(tmp_path / "index.sqlite")
    root = store.add_root("photos", str(tmp_path))
    for name, h in [("a.jpg", "ha"), ("b.jpg", "hb"), ("copy-of-a.jpg", "ha"), ("new.jpg", None)]:
        store.upsert_image(root_id=root.id, rel_path=name, size=1, mtime=0, content_hash=h)
    store.commit()
    st = store.stats()
    assert (st["images"], st["pictures"]) == (4, 3)


def test_copies_list_missing_last_and_not_removed_folders(tmp_path):
    """One "Also in" list: copies missing from disk come last, marked; copies in removed folders
    aren't listed."""
    import numpy as np

    from photo_embed.store import Store

    store = Store(tmp_path / "index.sqlite")
    roots = {n: store.add_root(n, str(tmp_path / n)) for n in ("a", "b", "c", "gone")}
    ids = {n: store.upsert_image(root_id=r.id, rel_path="x.jpg", size=1, mtime=0, content_hash="h")
           for n, r in roots.items()}
    for i in ids.values():
        store.put_embedding(i, "m", np.eye(4, dtype=np.float32)[0])
    store.set_missing([ids["b"]])
    store.soft_remove_root(roots["gone"].id)
    store.commit()
    got = [(c["root"], bool(c["missing"])) for c in store.copies(ids["a"])]
    assert got == [("c", False), ("b", True)]
    assert "duplicates" not in store.photo(ids["a"])


def test_picked_person_with_probable_matches(lib):
    """Picking a person (as the profile's links do) with "Include probable matches" also finds the
    photos they are probably in, marked with "?"."""
    from photo_embed import faces
    from photo_embed.facets import Refine

    store, ids, backup, _ = lib
    store.update_root(backup.id, backup=True)
    v = np.eye(512, dtype=np.float32)[0]
    (named,) = store.put_faces("h-a", faces.MODEL, [((0.1, 0.1, 0.3, 0.4), 0.9, v)])
    store.put_faces("h-c", faces.MODEL, [((0.1, 0.1, 0.3, 0.4), 0.9, v)])   # unnamed, the same face
    anna = store.person_id("Anna")
    store.label_faces([named], "named", anna)
    store.commit()
    picked = Refine(people=[anna])
    assert [h.image_id for h in run_search(store, FakeEmbedder(), "", 10, refine=picked).hits] == [ids["a"]]
    res = run_search(store, FakeEmbedder(), "", 10, refine=picked, probable=True)
    assert sorted(h.image_id for h in res.hits) == sorted([ids["a"], ids["c"]])
    why = {h.image_id: h.why for h in res.hits}
    assert "Anna?" in str(why[ids["c"]]) and "Anna?" not in str(why[ids["a"]])


def test_folder_shows_pictures_whose_shown_copy_is_elsewhere(lib):
    """Browsing a folder ("All photos in this folder"): every picture in it, also those shown from a
    copy in another folder."""
    from photo_embed.facets import Refine

    store, ids, backup, _ = lib
    store.update_root(backup.id, backup=True)                 # "a" is shown from the main folder
    store.commit()

    def browse(folder):
        res = run_search(store, FakeEmbedder(), "", 100, refine=Refine(folders=[folder]))
        return sorted(h.image_id for h in res.hits)

    assert browse("vanha-kone/kopio 2019") == [ids["a"]]      # the backup's only picture, shown as its copy
    assert browse("vanha-kone/Saaristo") == [ids["b"]]
    assert browse("kuvat/2024 kesä") == sorted([ids["a"], ids["c"]])
