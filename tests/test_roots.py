"""Library folders: overlap checks, skipped folders, pause, soft removal / restore / purge, API guards."""
import os
from pathlib import Path

import pytest

from photo_embed.library import check_new_path, list_dirs, preview_folder, scan_root
from photo_embed.store import Store


def touch(p: Path, data: bytes = b"x"):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)


@pytest.fixture
def env(tmp_path):
    photos = tmp_path / "photos"
    for rel in ["a/1.jpg", "a/2.jpg", "Screenshots/s.png", "b/private/p.jpg", "b/ok.jpg", "@eaDir/t.jpg"]:
        touch(photos / rel)
    data = tmp_path / "data"
    store = Store(data / "index.sqlite")
    return tmp_path, photos, data, store


def test_check_new_path(env):
    tmp, photos, data, store = env
    assert check_new_path(store, str(photos), str(data))["ok"]
    assert "not found" in check_new_path(store, str(tmp / "nope"), str(data))["error"]
    assert "own data folder" in check_new_path(store, str(data), str(data))["error"]
    r = store.add_root("photos", str(photos))
    assert "already in the library" in check_new_path(store, str(photos), str(data))["error"]
    assert "inside" in check_new_path(store, str(photos / "a"), str(data))["error"]
    assert "contains" in check_new_path(store, str(tmp), str(data))["error"]
    assert check_new_path(store, str(photos), str(data), editing=r)["ok"]          # editing itself is fine
    store.soft_remove_root(r.id)
    c = check_new_path(store, str(photos), str(data))
    assert not c["ok"] and c["restorable"] == r.id
    assert check_new_path(store, str(photos / "a"), str(data))["ok"]              # removed roots don't block subfolders


def test_skip_and_preview(env):
    tmp, photos, data, store = env
    assert preview_folder(str(photos)) == dict(images=5, complete=True)           # @eaDir left out
    assert preview_folder(str(photos), skip=["Screenshots", "b/private"])["images"] == 3
    r = store.add_root("photos", str(photos), skip_dirs="Screenshots\nb/private/")
    res = scan_root(store, store.root(r.id), "m", None)
    assert res.files == 3
    assert set(store.root_files(r.id, "m", None)) == set()  # queued only, not indexed
    listing = list_dirs(str(photos))
    assert [d["name"] for d in listing["dirs"]] == ["a", "b", "Screenshots"]


def test_pause_remove_restore_purge(env):
    tmp, photos, data, store = env
    r = store.add_root("photos", str(photos))
    scan_root(store, store.root(r.id), "m", None)
    store.upsert_image(root_id=r.id, rel_path="a/1.jpg", size=1, mtime=0, content_hash="h1")
    store.commit()
    assert store.stats()["images"] == 1
    assert store.job_counts().get("pending") == 5

    store.update_root(r.id, paused=True)
    assert store.claim_jobs(10) == [] and not store.root(r.id).active
    store.update_root(r.id, paused=False)

    gen = store.generation()
    store.soft_remove_root(r.id)
    assert store.generation() > gen                       # search caches invalidated
    assert store.roots() == [] and store.root(r.id).removed_at
    assert store.stats()["images"] == 0 and store.job_counts() == {}
    assert store.purge_removed_roots() == []              # within the buffer: kept
    store.restore_root(r.id)
    assert store.stats()["images"] == 1

    store.soft_remove_root(r.id)
    assert store.purge_removed_roots(older_than=0) == ["photos"]
    assert store.root(r.id) is None
    assert sorted(os.listdir(photos / "a")) == ["1.jpg", "2.jpg"]  # photo files untouched


def test_rename_conflict(env):
    tmp, photos, data, store = env
    store.add_root("one", str(photos / "a"))
    r = store.add_root("two", str(photos / "b"))
    with pytest.raises(ValueError):
        store.update_root(r.id, name="one")
    with pytest.raises(ValueError):
        store.add_root("one", str(photos / "Screenshots"))


# ---- API guards -------------------------------------------------------------------

@pytest.fixture
def client_factory(env):
    from starlette.testclient import TestClient

    from photo_embed.server import ServerConfig, create_app

    tmp, photos, data, store = env
    app = create_app(ServerConfig(data_dir=data, model="m", pretrained="p", indexer=False))

    def make(host="127.0.0.1", base="http://localhost"):
        return TestClient(app, base_url=base, client=(host, 5000))  # no `with`: the model isn't loaded
    return make, photos


def test_api_local_only_and_csrf(client_factory):
    make, photos = client_factory
    local, remote = make(), make(host="192.168.0.10", base="http://photos.lan")
    H = {"X-Photo-Embed": "1"}
    assert local.get("/api/library").status_code == 200
    assert remote.get("/api/library").status_code == 403
    assert remote.get("/api/fs/list").status_code == 403
    assert make(base="http://evil.example").get("/api/library").status_code == 403   # DNS rebinding
    assert remote.get("/api/status").json()["can_manage"] is False
    # changes need the header (blocks cross-site form posts)
    assert local.post("/api/library/roots", json={"path": str(photos)}).status_code == 403
    bad = local.post("/api/search", json={"query": {"v": 99}}, headers=H)            # structured search
    assert bad.status_code == 400 and "version" in bad.json()["detail"]
    bad = local.get("/api/search", params={"q": "boats", "refine": '{"period": "last summer"}'})
    assert bad.status_code == 400 and "period" in bad.json()["detail"]
    assert local.get("/api/search", params={"q": "boats", "refine": "{nope"}).status_code == 400
    r = local.post("/api/library/roots", json={"path": str(photos)}, headers=H)
    assert r.status_code == 200 and r.json()["name"] == "photos"
    assert local.post("/api/library/roots", json={"path": str(photos / "a")}, headers=H).status_code == 400
    rid = r.json()["id"]
    assert local.post(f"/api/library/roots/{rid}/remove", json={}, headers=H).json()["purged"] is False
    roots = local.get("/api/library").json()["roots"]
    assert roots[0]["removed_at"] and roots[0]["purge_at"]
    assert local.post(f"/api/library/roots/{rid}/restore", headers=H).status_code == 200
    chk = local.get("/api/fs/check", params={"path": str(photos), "root_id": rid}).json()
    assert chk["ok"] and chk["preview"]["images"] == 5


def test_faces_switch(client_factory, monkeypatch):
    from photo_embed import faces

    make, _ = client_factory
    local, remote = make(), make(host="192.168.0.10", base="http://photos.lan")
    H = {"X-Photo-Embed": "1"}
    assert remote.post("/api/faces", json={"enabled": True}, headers=H).status_code == 403   # this computer only
    monkeypatch.setattr(faces, "available", lambda: False)
    r = local.post("/api/faces", json={"enabled": True}, headers=H)
    assert r.status_code == 400 and "uv sync --extra faces" in r.json()["detail"]           # not installed
    monkeypatch.setattr(faces, "available", lambda: True)
    assert local.post("/api/faces", json={"enabled": True}, headers=H).json()["enabled"] is True
    assert local.get("/api/status").json()["faces"]["enabled"] is True
    assert local.post("/api/faces", json={"enabled": False}, headers=H).json()["enabled"] is False


def test_people_api(client_factory, env):
    import numpy as np

    from photo_embed import faces

    make, _ = client_factory
    tmp, photos, data, store = env
    c, H = make(), {"X-Photo-Embed": "1"}
    v = np.zeros(512, dtype=np.float32)
    v[0] = 1
    store.put_faces("h0", faces.MODEL, [((0.1, 0.1, 0.5, 0.5), 0.9, v)])
    store.put_faces("h1", faces.MODEL, [((0.1, 0.1, 0.5, 0.5), 0.9, v)])
    store.commit()
    g = c.get("/api/people/groups", params={"small": True}).json()
    assert g["total"] == 1 and g["groups"][0]["size"] == 2 and g["groups"][0]["suggest"] is None
    ids = [f["id"] for f in g["groups"][0]["faces"]]
    assert c.post("/api/people/label", json={"face_ids": ids, "status": "named"}, headers=H).status_code == 400
    r = c.post("/api/people/label", json={"face_ids": ids[:1], "status": "named", "name": "Anna",
                                          "leftover": ids[1:]}, headers=H).json()
    g = c.get("/api/people/groups", params={"small": True}).json()
    assert g["groups"][0]["suggest"]["name"] == "Anna"                       # the deselected one looks like Anna
    resp = c.get("/api/people/groups", params={"small": True, "hide_suggested": True})
    assert "total;dur=" in resp.headers["server-timing"]
    h = resp.json()
    assert h["total"] == 0 and h["hidden"] == 1                                # it is on Suggestions instead
    people = c.get("/api/people").json()
    assert people["people"][0]["name"] == "Anna" and people["counts"]["named"] == 1
    assert c.get(f"/api/people/{r['person_id']}/faces").json()["total"] == 1
    assert c.patch(f"/api/people/{r['person_id']}", json={"name": "Anna V (koulu)"}, headers=H).json()["merged"] is False
    p = c.patch(f"/api/people/{r['person_id']}", json={"note": "Venla's friend", "groups": ["school"]}, headers=H).json()
    assert p["person"].pop("uid").startswith("p-")
    assert p["person"] == dict(id=r["person_id"], name="Anna V (koulu)", note="Venla's friend", groups=["school"])
    people = c.get("/api/people").json()
    assert people["groups"] == [dict(name="school", count=1)] and people["splits"] == 1
    sp = c.get("/api/people/splits").json()["items"]
    assert sp[0]["new_name"] == "Anna V" and sp[0]["kind"] == "note"
    assert c.post("/api/people/splits", json={"items": [dict(id=r["person_id"], name="Anna V", group="koulu")]},
                  headers=H).json() == dict(split=1)
    assert c.get(f"/api/people/{r['person_id']}/faces").json()["person"]["groups"] == ["koulu", "school"]
    other = store.person_id("Ben")
    store.commit()
    assert c.post("/api/people/splits", json={"items": [dict(id=other, name="Anna V")]}, headers=H).status_code == 409
    assert c.get(f"/api/people/{other}/faces").json()["person"]["name"] == "Ben"
    assert c.delete(f"/api/people/{r['person_id']}", headers=H).status_code == 200
    assert c.get("/api/people").json()["counts"]["unnamed"] == 2
    assert c.get("/people").status_code == 200


def test_suggestions_and_photo_faces(client_factory, env):
    import numpy as np

    from photo_embed import faces

    make, _ = client_factory
    tmp, photos, data, store = env
    c, H = make(), {"X-Photo-Embed": "1"}
    root = store.add_root("p2", str(photos / "a"))
    img = store.upsert_image(root_id=root.id, rel_path="1.jpg", size=1, mtime=0, content_hash="h1")
    v = np.zeros(512, dtype=np.float32)
    v[0] = 1
    w = np.zeros(512, dtype=np.float32)
    w[0], w[1] = 0.8, 0.6                                     # like v (0.8): suggested
    named = store.put_faces("h0", faces.MODEL, [((0.1, 0.1, 0.2, 0.2), 0.9, v)])
    new = store.put_faces("h1", faces.MODEL, [((0.1, 0.1, 0.2, 0.2), 0.9, w), ((0.5, 0.1, 0.2, 0.2), 0.9, -v)])
    anna = store.person_id("Anna")
    store.label_faces(named, "named", anna)
    store.commit()
    sg = c.get("/api/people/suggestions").json()
    assert sg["people"] == [dict(id=anna, name="Anna", count=1, cover=new[0], **{"from": None})]
    assert [f["id"] for f in c.get(f"/api/people/{anna}/suggestions").json()["faces"]] == [new[0]]
    pf = c.get(f"/api/photos/{img}/faces").json()["faces"]
    assert [(f["id"], (f["suggest"] or {}).get("name")) for f in pf] == [(new[0], "Anna"), (new[1], None)]
    assert pf[0]["suggest"]["probable"] is True
    assert c.post("/api/people/reject", json={"face_ids": [new[0]], "person_id": anna}, headers=H).status_code == 200
    assert c.get("/api/people/suggestions").json()["people"] == []                 # not Anna: not suggested again
    assert c.get(f"/api/photos/{img}/faces").json()["faces"][0]["suggest"] is None
    c.post("/api/people/label", json={"face_ids": [new[1]], "status": "named", "name": "Ben"}, headers=H)
    pf = c.get(f"/api/photos/{img}/faces").json()["faces"]
    assert pf[1]["name"] == "Ben" and pf[1]["status"] == "named"


def test_settings(client_factory):
    make, _ = client_factory
    local, remote = make(), make(host="192.168.0.10", base="http://photos.lan")
    H = {"X-Photo-Embed": "1"}
    assert local.get("/api/status").json()["settings"]["sail_codes"] is False
    assert remote.post("/api/settings", json={"sail_codes": True}, headers=H).status_code == 403
    assert local.post("/api/settings", json={"sail_codes": True}, headers=H).json() == {"sail_codes": True,
                                                                                         "update_check": True}
    assert local.get("/api/status").json()["settings"]["sail_codes"] is True
    assert local.post("/api/settings", json={"update_check": False}, headers=H).json()["update_check"] is False
    st = local.get("/api/status").json()
    assert st["settings"]["update_check"] is False and st["update"] is None


def test_offline_check_is_retried(tmp_path, monkeypatch):
    """A share that is waking up (automount, disks spinning up) fails the first check only."""
    from photo_embed import library
    from photo_embed.store import Store

    (tmp_path / "photos").mkdir()
    (tmp_path / "photos" / "a.jpg").write_bytes(b"x")
    store = Store(tmp_path / "data" / "index.sqlite")
    r = store.add_root("photos", str(tmp_path / "photos"))
    calls = []
    real = library.check_online

    def waking(path):
        calls.append(path)
        return (False, "cannot read folder: timed out") if len(calls) == 1 else real(path)

    monkeypatch.setattr(library, "check_online", waking)
    monkeypatch.setattr(library, "RETRY_WAIT", 0.01)
    assert library.scan_root(store, store.root(r.id), "m", None).online and len(calls) == 2
    assert store.root(r.id).status == "online"


def test_events_api(client_factory, env):
    make, _ = client_factory
    tmp, photos, data, store = env
    c, H = make(), {"X-Photo-Embed": "1"}
    root = store.add_root("pics", str(photos / "a"))
    ids = []
    for n, taken in enumerate(["2025-04-01 10:00:00", "2025-04-01 11:00:00", "2025-04-01 12:00:00",
                               "2025-04-01 20:00:00"]):
        iid = store.upsert_image(root_id=root.id, rel_path=f"p{n}.jpg", size=1, mtime=0, content_hash=f"eh{n}")
        store.conn.execute("UPDATE images SET taken_at = ?, date_source = 'exif' WHERE id = ?", (taken, iid))
        ids.append(iid)
    store.commit()
    r = c.get("/api/events").json()
    assert [e["n"] for e in r["events"]] == [3, 1] and r["trips"] == [] and r["events"][1]["small"]
    assert r["themes_ready"] is False and r["events"][0]["themes"] == []                 # the model isn't loaded
    first = r["events"][0]["id"]
    e = c.patch(f"/api/events/{first}", json={"title": " Birthday "}, headers=H).json()
    assert e["title"] == "Birthday" and e["title_from"] == "user"
    assert c.post(f"/api/events/{first}/join-next", headers=H).json()["n"] == 4
    assert c.post(f"/api/events/{r['events'][1]['id']}/join-next", headers=H).status_code == 404  # joined away
    sp = c.post("/api/events/split", json={"image_id": ids[2]}, headers=H).json()
    assert (sp["before"]["n"], sp["before"]["title"], sp["after"]["n"]) == (2, "Birthday", 2)
    assert c.post("/api/events/split", json={"image_id": ids[0]}, headers=H).status_code == 400   # starts it already
    assert c.get(f"/api/photos/{ids[3]}").json()["event"]["id"] == sp["after"]["id"]
    j = c.post(f"/api/events/{sp['after']['id']}/join/{sp['before']['id']}", headers=H).json()     # either order
    assert j["n"] == 4 and j["title"] == "Birthday"
    assert c.post(f"/api/events/{j['id']}/join/{j['id']}", headers=H).status_code == 400
    assert c.patch("/api/events/e999999", json={}, headers=H).status_code == 404
    assert c.patch(f"/api/events/{first}", json={"title": "x"}).status_code == 403                 # needs the header
    assert c.get("/api/search", params={"q": ""}).status_code == 400                                 # nothing to browse
    assert c.get("/events").status_code == 200


def test_images_revalidate_between_indexes(tmp_path):
    """Two indexes served at the same address (an installed copy after a source checkout): photo 1
    is a different picture in each, so the browser must not reuse the first one's thumbnail."""
    from starlette.testclient import TestClient

    from photo_embed.server import ServerConfig, create_app

    def serve(name: str, content: bytes):
        data = tmp_path / name
        store = Store(data / "index.sqlite")
        root = store.add_root("photos", str(tmp_path / "photos"))
        thumb = data / "thumbs" / f"{name}.jpg"
        thumb.parent.mkdir(parents=True)
        thumb.write_bytes(content)
        assert store.upsert_image(root_id=root.id, rel_path="a.jpg", size=1, mtime=0, content_hash=name,
                                  thumb=str(thumb)) == 1
        store.commit()
        store.close()
        app = create_app(ServerConfig(data_dir=data, model="m", pretrained="p", indexer=False))
        return TestClient(app, base_url="http://localhost", client=("127.0.0.1", 5000))

    first = serve("sailing", b"sailing photo").get("/thumbs/1")
    assert first.content == b"sailing photo" and "no-cache" in first.headers["cache-control"]
    etag = first.headers["etag"]
    second = serve("baby", b"baby photo")
    again = second.get("/thumbs/1", headers={"If-None-Match": etag})   # what the browser kept
    assert again.status_code == 200 and again.content == b"baby photo"
    same = second.get("/thumbs/1", headers={"If-None-Match": again.headers["etag"]})
    assert same.status_code == 304 and same.content == b""


def test_new_index_opened_by_many_threads_at_once(tmp_path):
    """A new index opened at the same moment by several threads (the server's page and its background
    thread): none fails with "database is locked"."""
    import threading

    from photo_embed.store import Store

    db, errors, go = tmp_path / "new" / "index.sqlite", [], threading.Barrier(8)

    def open_it():
        try:
            go.wait()
            Store(db).stats()
        except Exception as e:   # noqa: BLE001
            errors.append(repr(e))

    threads = [threading.Thread(target=open_it) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []


def test_status_counts_follow_face_setting(client_factory, env):
    """Status counts are cached, but turning face finding on shows its counts at once."""
    make, _ = client_factory
    c, H = make(), {"X-Photo-Embed": "1"}
    assert c.get("/api/status").json()["faces"]["enabled"] is False
    from photo_embed import faces as faces_mod

    if not faces_mod.available():
        return
    assert c.post("/api/faces", json={"enabled": True}, headers=H).status_code == 200
    f = c.get("/api/status").json()["faces"]
    assert f["enabled"] is True and "scanned" in f


def test_home_screen_app_files(env):
    """The manifest and icons are served without the password (the phone fetches them on its own), pages are not."""
    import json

    from starlette.testclient import TestClient

    from photo_embed.server import ServerConfig, create_app

    _, _, data, _ = env
    app = create_app(ServerConfig(data_dir=data, model="m", pretrained="p", indexer=False, password="pw"))
    c = TestClient(app, base_url="http://192.168.1.5:8765", client=("192.168.1.9", 5000))
    r = c.get("/manifest.webmanifest")
    assert r.status_code == 200 and json.loads(r.text)["display"] == "standalone"
    assert c.get("/icon-192.png").headers["content-type"] == "image/png"
    assert c.get("/").status_code == 401 and c.get("/people").status_code == 401
    assert c.get("/", auth=("any", "pw")).status_code == 200
    assert c.get("/people", auth=("any", "pw")).status_code == 200


def test_people_api_with_shared_faces_only(client_factory, env):
    """A person known only from faces a family member shared (sharing.py): listed, suggested, browsable."""
    import numpy as np

    from photo_embed import faces

    make, _ = client_factory
    tmp, photos, data, store = env
    c = make()
    v = np.zeros(512, dtype=np.float32)
    v[0] = 1
    store.put_faces("h0", faces.MODEL, [((0.1, 0.1, 0.5, 0.5), 0.9, v)])
    pid = store.person_id("Venla")
    uid = store.person(pid)["uid"]
    src = store.conn.execute("INSERT INTO share_sources (annotator, name, imported_at) VALUES ('a-x', 'Anna', 0)").lastrowid
    store.conn.execute("INSERT INTO shared_people VALUES (?, ?, 'Venla', 'new')", (src, uid))
    store.conn.executemany("INSERT INTO shared_faces (source_id, uid, year, embedding) VALUES (?, ?, 2020, ?)",
                           [(src, uid, v.tobytes())] * 3)
    store._bump_faces()
    store.commit()
    people = c.get("/api/people").json()["people"]
    assert [(p["name"], p["faces"]) for p in people] == [("Venla", 0)]
    sugg = c.get("/api/people/suggestions").json()
    assert [(p["name"], p["count"]) for p in sugg["people"]] == [("Venla", 1)]
    assert c.get(f"/api/people/{pid}/suggestions").json()["total"] == 1
    for part in ("faces", "profile"):
        assert c.get(f"/api/people/{pid}/{part}").status_code == 200


def test_sharing_api(client_factory, env):
    """The Sharing tab: export + download, upload + check + import, the list, unshare; this computer only."""
    import numpy as np

    from photo_embed import faces, sharing
    from photo_embed.store import Store

    make, _ = client_factory
    tmp, photos, data, store = env
    local, remote = make(), make(host="192.168.0.10", base="http://photos.lan")
    H = {"X-Photo-Embed": "1"}

    def vec(k, seed):
        v = np.zeros(512, dtype=np.float32)
        v[k] = 1
        v += np.random.default_rng(seed).normal(0, 0.02, 512).astype(np.float32)
        return v / np.linalg.norm(v)

    (bert_face,) = store.put_faces("h0", faces.MODEL, [((0.1, 0.1, 0.5, 0.5), 0.9, vec(0, 1))])
    store.put_faces("h1", faces.MODEL, [((0.1, 0.1, 0.5, 0.5), 0.9, vec(3, 2))])   # looks like their Venla
    bert = store.person_id("Bert")
    store.label_faces([bert_face], "named", bert)
    store.commit()
    other = Store(tmp / "other" / "index.sqlite")
    for k in range(3):
        (fid,) = other.put_faces(f"o{k}", faces.MODEL, [((0.1, 0.1, 0.5, 0.5), 0.9, vec(3, 10 + k))])
        other.label_faces([fid], "named", other.person_id("Venla"))
    other.commit()
    bundle = tmp / "venla.pe-share.zip.age"
    sharing.export_looks(other, bundle, ["Venla"], from_name="Anna", passphrase="our long phrase")

    assert remote.get("/api/sharing").status_code == 403
    assert remote.post("/api/sharing/upload", content=b"x", headers=H).status_code == 403
    assert remote.post("/api/sharing/export", json={"person_ids": [bert]}, headers=H).status_code == 403
    assert remote.get("/api/people").json()["can_manage"] is False
    assert local.get("/api/people").json()["can_manage"] is True

    up = local.post("/api/sharing/upload", content=bundle.read_bytes(), headers=H).json()
    assert up["encrypted"] is True
    r = local.post("/api/sharing/import", json={"token": up["token"]}, headers=H)
    assert r.status_code == 400 and "passphrase" in r.json()["detail"]
    r = local.post("/api/sharing/import", json={"token": up["token"], "passphrase": "our long phrase"}, headers=H).json()
    assert r["new"] == ["Venla"] and "would be added" in r["text"]
    assert local.get("/api/sharing").json()["sources"] == []                        # only a check so far
    r = local.post("/api/sharing/import", json={"token": up["token"], "passphrase": "our long phrase", "dry_run": False},
                   headers=H).json()
    assert r["faces"] == 3
    src = local.get("/api/sharing").json()["sources"]
    assert [(s["name"], [p["label"] for p in s["people"]]) for s in src] == [("Anna", ["Venla"])]
    sugg = local.get("/api/people/suggestions").json()["people"]
    assert [(p["name"], p["from"]) for p in sugg] == [("Venla", "Anna")]
    assert {p["name"]: p["from"] for p in local.get("/api/people").json()["people"]} == {"Bert": None, "Venla": "Anna"}

    out = local.post("/api/sharing/export", json={"person_ids": [bert], "from_name": "Carl"}, headers=H).json()
    assert out["people"] == {"Bert": 1} and out["filename"].startswith("carl-") and out["filename"].endswith(".age")
    url = f"/api/sharing/export/{out['token']}/{out['filename']}"
    assert remote.get(url).status_code == 403
    got = local.get(url)
    assert got.status_code == 200 and got.content.startswith(sharing.AGE_MAGIC)
    assert "attachment" in got.headers["content-disposition"]
    assert local.get(f"/api/sharing/export/{'0' * 32}/x.pe-share.zip").status_code == 404

    assert local.delete(f"/api/sharing/sources/{src[0]['id']}", headers=H).json()["forgotten"] == "Anna"
    assert [p["name"] for p in local.get("/api/people").json()["people"]] == ["Bert"]
