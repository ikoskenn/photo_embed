"""A person's profile: timeline, people often with, activities, places, events, photos per year."""
import numpy as np

from photo_embed import faces, profile
from photo_embed.store import Store


def library(tmp_path):
    """Anna in 6 photos over 2010-2020 (with Bert in 3 of them, a backup copy of one), Carl alone."""
    store = Store(tmp_path / "index.sqlite")
    main = store.add_root("photos", str(tmp_path / "p"))
    backup = store.add_root("old", str(tmp_path / "o"))
    store.update_root(backup.id, backup=True)
    v = np.eye(512, dtype=np.float32)
    shots = [("2010-06-01", "Kauklahti (near Espoo), Uusimaa, Finland", ["anna", "bert"]),
             ("2012-01-15", "Hanko, Uusimaa, Finland", ["anna"]),
             ("2014-07-01", "Hanko, Uusimaa, Finland", ["anna", "bert"]),
             ("2016-03-01", None, ["anna"]),
             ("2020-12-24", None, ["anna", "bert"]),
             (None, None, ["anna"]),
             ("2019-05-05", None, ["carl"])]
    ids = {}
    for i, (taken, place, who) in enumerate(shots):
        h = f"h{i}"
        ids[h] = store.upsert_image(root_id=main.id, rel_path=f"{i}.jpg", size=1, mtime=0, content_hash=h,
                                    width=1000, height=800, taken_at=taken)
        store.conn.execute("UPDATE images SET place = ? WHERE id = ?", (place, ids[h]))
        fids = store.put_faces(h, faces.MODEL, [((0.1 + 0.4 * k, 0.1, 0.3, 0.4), 0.9, v[k]) for k in range(len(who))])
        for fid, name in zip(fids, who):
            store.label_faces([fid], "named", store.person_id(name.title()))
    store.upsert_image(root_id=backup.id, rel_path="copy.jpg", size=1, mtime=0, content_hash="h0", taken_at="2010-06-01")
    store.commit()
    return store, ids


def test_profile(tmp_path):
    store, ids = library(tmp_path)
    anna = store.person_id("Anna", create=False)
    p = profile.profile(store, anna)
    assert p["person"]["photos"] == 6 and p["person"]["undated"] == 1          # the backup copy: not twice
    assert p["person"]["first"].startswith("2010") and p["person"]["last"].startswith("2020")
    assert {i for i in (pic["image_id"] for pic in profile.pictures(store, anna))} == {ids[f"h{i}"] for i in range(6)}
    tl = p["timeline"]
    assert [t["taken"][:4] for t in tl] == ["2010", "2012", "2014", "2016", "2020"]   # in order, the undated left out
    assert [(o["name"], o["photos"]) for o in p["together"]] == [("Bert", 3)]
    assert p["places"][0] == {"name": "Hanko, Finland", "photos": 2}
    assert [y["year"] for y in p["years"]] == list(range(2010, 2021)) and p["years"][0]["photos"] == 1
    assert p["activities"] == [] and p["events"] == []                          # no themes, no events given
    assert profile.profile(store, 999) is None


def test_timeline_spreads_over_time():
    pics = [dict(image_id=i, face_id=i, taken=f"{y}-06-01", date_source="exif", quality=q)
            for i, (y, q) in enumerate([(2000, 1), (2001, 5), (2001, 1), (2005, 1), (2009, 9), (2010, 1)])]
    tl = profile.timeline(pics, n=5)
    assert len(tl) <= 5 and tl[0]["taken"].startswith("2001") and [t["taken"][:4] for t in tl][-1] in ("2009", "2010")
    assert profile.timeline([dict(image_id=1, face_id=1, taken=None, date_source=None, quality=1)]) == []


def test_profile_api(tmp_path):
    from starlette.testclient import TestClient

    from photo_embed.server import ServerConfig, create_app

    store, _ = library(tmp_path)
    anna = store.person_id("Anna", create=False)
    store.conn.close()
    app = create_app(ServerConfig(data_dir=tmp_path, model="m", pretrained="p", indexer=False))
    with TestClient(app, base_url="http://localhost", client=("127.0.0.1", 5000)) as c:
        d = c.get(f"/api/people/{anna}/profile").json()
        assert d["person"]["name"] == "Anna" and all("box" in t and "image_id" in t for t in d["timeline"])
        assert c.get("/api/people/999/profile").status_code == 404


def test_profile_with_probable(tmp_path):
    """An unnamed face very like Anna counts with probable matches on, and is marked."""
    from photo_embed.people import Probable

    store, ids = library(tmp_path)
    anna = store.person_id("Anna", create=False)
    bert = store.person_id("Bert", create=False)
    v = np.eye(512, dtype=np.float32)
    store.upsert_image(root_id=1, rel_path="new.jpg", size=1, mtime=0, content_hash="hn", taken_at="2030-02-02")
    fa, fb = store.put_faces("hn", faces.MODEL, [((0.1, 0.1, 0.3, 0.4), 0.9, v[0]), ((0.5, 0.1, 0.3, 0.4), 0.9, v[1])])
    store.commit()
    prob = Probable({fa: (anna, 0.9, "hn"), fb: (bert, 0.9, "hn")})
    assert profile.profile(store, anna)["person"]["photos"] == 6
    p = profile.profile(store, anna, probable=prob)
    assert p["person"]["photos"] == 7 and p["person"]["probable"] == 1 and p["person"]["last"].startswith("2030")
    assert p["timeline"][-1]["probable"] and not p["timeline"][0]["probable"]
    assert [(o["name"], o["photos"]) for o in p["together"]] == [("Bert", 4)]   # probably together there too
    low = Probable({fa: (anna, 0.3, "hn")})                                    # too unsure: not counted
    assert profile.profile(store, anna, probable=low)["person"]["photos"] == 6
