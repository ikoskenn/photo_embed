"""Sharing what people look like with family: export, import, suggestions, taking it back."""
import json
import subprocess
import sys
import zipfile

import numpy as np
from PIL import Image

from photo_embed import faces, sharing
from photo_embed.people import Suggester, compute_probable
from photo_embed.store import Store


def face(k, seed, noise=0.02):
    """A face vector of person k (near axis k)."""
    v = np.zeros(512, dtype=np.float32)
    v[k] = 1
    v += np.random.default_rng(seed).normal(0, noise, 512).astype(np.float32)
    return v / np.linalg.norm(v)


def library(tmp_path, name, people):
    """A library with one photo per face: people = [(k, n named as NAME or None, years...)]."""
    photos = tmp_path / f"{name}-photos"
    photos.mkdir()
    store = Store(tmp_path / name / "index.sqlite")
    root = store.add_root("photos", str(photos))
    store.set_root_status(root.id, "online")
    n = 0
    for k, who, count in people:
        for j in range(count):
            h = f"{name}{n}"
            Image.new("RGB", (400, 300), (n * 5 % 255, 90, 120)).save(photos / f"{h}.jpg")
            img = store.upsert_image(root_id=root.id, rel_path=f"{h}.jpg", size=1, mtime=0, content_hash=h,
                                     width=400, height=300, taken_at=f"{2015 + j}-06-01 12:00:00")
            store.put_embedding(img, "m", np.eye(4, dtype=np.float32)[0])
            (fid,) = store.put_faces(h, faces.MODEL, [((0.3, 0.2, 0.3, 0.4), 0.9, face(k, seed=sum(map(ord, name)) * 100 + n))])
            if who:
                store.label_faces([fid], "named", store.person_id(who))
            n += 1
    store.commit()
    return store


def bundle(tmp_path, store, names, sender="Anna"):
    path = tmp_path / f"{sender}.pe-share.zip"
    sharing.export_looks(store, path, names, from_name=sender)
    return path


def suggested(store):
    """Unnamed faces' suggested names, by count."""
    names = dict(store.person_names())
    out = {}
    for pid, _, _ in compute_probable(store).by_face.values():
        out[names[pid]] = out.get(names[pid], 0) + 1
    return out


def test_export_holds_only_looks(tmp_path):
    a = library(tmp_path, "a", [(1, "Venla", 4), (2, "Kaisu", 3), (3, "Bert", 2), (4, None, 2)])
    path = bundle(tmp_path, a, ["Venla", "kaisu"])
    z = zipfile.ZipFile(path)
    m = json.loads(z.read("manifest.json"))
    assert m["format"] == sharing.FORMAT and m["annotators"] == {a.annotator_id(): "Anna"}
    assert m["face_model"] == f"insightface/{faces.MODEL}" and m["parts"] == ["looks"]
    people = [json.loads(x) for x in z.read("people.jsonl").decode().splitlines()]
    assert sorted(p["label"] for p in people) == ["Kaisu", "Venla"]          # not Bert, nobody unnamed
    records = [json.loads(x) for x in z.read("faces.jsonl").decode().splitlines()]
    assert sum(r["type"] == "face" for r in records) == 7
    assert not any(k in r for r in records for k in ("photo", "box", "crop"))   # no photo identity
    assert {r["year"] for r in records if r["type"] == "face"} == {2015, 2016, 2017, 2018}
    with z.open("vectors.npy") as f:
        assert np.load(f).shape == (7, 512)
    assert sharing.share_name(a) == "Anna"                                    # remembered


def test_import_suggests_names_from_shared_faces(tmp_path):
    a = library(tmp_path, "a", [(1, "Venla", 5), (2, "Kaisu", 4)])
    b = library(tmp_path, "b", [(1, None, 3), (2, None, 2), (3, "Bert", 3), (3, None, 1)])
    assert suggested(b) == {"Bert": 1}                                       # nobody knows Venla here
    stats = sharing.import_bundle(b, bundle(tmp_path, a, ["Venla", "Kaisu"]))
    assert stats["new"] == ["Kaisu", "Venla"] and stats["faces"] == 9 and not stats["pending"]
    venla = b.person_by_uid(a.person(a.person_id("Venla", create=False))["uid"])
    assert b.person(venla)["name"] == "Venla"                                # same permanent id as there
    assert suggested(b) == {"Venla": 3, "Kaisu": 2, "Bert": 1}
    p = compute_probable(b)
    assert venla not in p.by_person                                          # in searches only once named here
    assert p.by_person.get(b.person_id("Bert", create=False))
    sugg = Suggester.load(b)
    assert (sugg.ids < 0).sum() == 9 and sugg.own.get(venla, 0) == 0
    # confirming suggestions makes them the person's own; 3 own faces and searches use them
    b.label_faces([f for f, (pid, _, _) in p.by_face.items() if pid == venla], "named", venla)
    b.commit()
    assert b.person(venla)["name"] == "Venla" and "Venla" not in suggested(b)


def test_same_name_here_waits_for_a_decision(tmp_path):
    a = library(tmp_path, "a", [(1, "Venla", 4)])
    b = library(tmp_path, "b", [(1, "Venla", 1), (1, None, 2)])
    path = bundle(tmp_path, a, ["Venla"])
    stats = sharing.import_bundle(b, path)
    assert stats["pending"] == ["Venla"] and "--same \"Venla\"" in sharing.describe_import(stats, False)
    assert len(Suggester.load(b).ids) == 1                                   # their faces wait too
    stats = sharing.import_bundle(b, path, same=["venla"])
    assert stats["linked"] == ["Venla"] and stats["replaced"]
    here = b.person_id("Venla", create=False)
    assert b.person_by_uid(a.person(a.person_id("Venla", create=False))["uid"]) == here
    assert len(Suggester.load(b).ids) == 5                                   # one own + four shared, not eight
    sharing.forget_source(b, "Anna")                                         # back to as it was
    assert b.person_by_uid(a.person(a.person_id("Venla", create=False))["uid"]) is None
    assert b.person_id("Venla", create=False) == here and len(Suggester.load(b).ids) == 1


def test_separate_person_and_forgetting(tmp_path):
    a = library(tmp_path, "a", [(1, "Venla", 4), (2, "Kaisu", 3)])
    b = library(tmp_path, "b", [(5, "Venla", 2), (2, None, 2)])
    stats = sharing.import_bundle(b, bundle(tmp_path, a, ["Venla", "Kaisu"]), separate=["Venla"])
    assert sorted(stats["new"]) == ["Kaisu", "Venla (Anna)"]
    assert [s["name"] for s in sharing.sources(b)] == ["Anna"]
    kaisu = b.person_id("Kaisu", create=False)
    one = next(f for f, (pid, _, _) in compute_probable(b).by_face.items() if pid == kaisu)
    b.label_faces([one], "named", kaisu)                                     # named here: Kaisu stays
    b.commit()
    assert sharing.forget_source(b, "anna") == "Anna"
    assert b.person_id("Venla (Anna)", create=False) is None                 # made by the import: gone
    assert b.person_id("Kaisu", create=False) == kaisu
    assert b.person_id("Venla", create=False) and not sharing.sources(b)
    assert len(Suggester.load(b).ids) == 3


def test_withdrawn_and_newer_bundle_replaces(tmp_path):
    a = library(tmp_path, "a", [(1, "Venla", 4), (2, "Kaisu", 3)])
    b = library(tmp_path, "b", [(1, None, 1)])
    sharing.import_bundle(b, bundle(tmp_path, a, ["Venla", "Kaisu"]))
    sharing.import_bundle(b, bundle(tmp_path, a, ["Venla", "Kaisu"]))       # again: replaced, not doubled
    assert len(Suggester.load(b).ids) == 7
    # Kaisu asked to be taken out: the sender's next bundle says so
    path = bundle(tmp_path, a, ["Venla", "Kaisu"])
    kaisu_uid = a.person(a.person_id("Kaisu", create=False))["uid"]
    with zipfile.ZipFile(path, "a") as z:
        lines = z.read("people.jsonl").decode() + json.dumps(
            dict(type="withdrawn", person=kaisu_uid, by="x", at="2999-01-01T00:00:00Z")) + "\n"
    rewrite(path, "people.jsonl", lines)
    stats = sharing.import_bundle(b, path)
    assert stats["withdrawn"] == 1 and b.person_by_uid(kaisu_uid) is None
    assert len(Suggester.load(b).ids) == 4


def rewrite(path, name, text):
    with zipfile.ZipFile(path) as z:
        parts = {n: z.read(n) for n in z.namelist()}
    parts[name] = text.encode()
    with zipfile.ZipFile(path, "w") as z:
        for n, data in parts.items():
            z.writestr(n, data)


def test_bad_bundles(tmp_path):
    a = library(tmp_path, "a", [(1, "Venla", 2)])
    path = bundle(tmp_path, a, ["Venla"])

    def refused(p, text):
        try:
            sharing.import_bundle(a if p == path else b, p)
        except ValueError as e:
            assert text in str(e), e
        else:
            raise AssertionError("imported")

    b = library(tmp_path, "b", [])
    refused(path, "own export")
    junk = tmp_path / "junk.zip"
    junk.write_bytes(b"not a zip")
    refused(junk, "not a shared-faces bundle")
    m = json.loads(zipfile.ZipFile(path).read("manifest.json"))
    for change, text in ((dict(face_model="other/model"), "another face model"),
                         (dict(format="photo-embed-share/2"), "newer photo-embed")):
        p = tmp_path / f"{text}.zip"
        p.write_bytes(path.read_bytes())
        rewrite(p, "manifest.json", json.dumps({**m, **change}))
        refused(p, text)
    try:
        sharing.export_looks(a, tmp_path / "x.zip", ["Nobody"])
        raise AssertionError("exported")
    except ValueError as e:
        assert "Nobody" in str(e)


def test_encrypted_bundle(tmp_path):
    a = library(tmp_path, "a", [(1, "Venla", 3)])
    b = library(tmp_path, "b", [(1, None, 2)])
    phrase = sharing.new_passphrase()
    assert len(phrase) == 19 and phrase.count("-") == 3
    path = tmp_path / "x.pe-share.zip.age"
    sharing.export_looks(a, path, ["Venla"], from_name="Anna", passphrase=phrase)
    assert sharing.is_encrypted(path) and b"Venla" not in path.read_bytes()
    for wrong, text in ((None, "passphrase is needed"), ("not it", "wrong passphrase")):
        try:
            sharing.import_bundle(b, path, passphrase=wrong)
            raise AssertionError("imported")
        except ValueError as e:
            assert text in str(e)
    sloppy = phrase.lower().replace("-", " ")                               # as typed from a phone call
    assert sharing.import_bundle(b, path, passphrase=sloppy)["new"] == ["Venla"]


def test_cli(tmp_path):
    import os

    a = library(tmp_path, "a", [(1, "Venla", 3)])
    b = library(tmp_path, "b", [(1, None, 2)])

    def run(store, *args, phrase=None):
        env = {k: v for k, v in os.environ.items() if k != "PHOTO_EMBED_SHARE_PASSPHRASE"}
        if phrase:
            env["PHOTO_EMBED_SHARE_PASSPHRASE"] = phrase
        return subprocess.run([sys.executable, "-m", "photo_embed.cli", "faces", *args, "--data", str(store.data_dir)],
                              capture_output=True, text=True, env=env, input="", timeout=120)   # a pipe: not a terminal (NUL is one on Windows)

    out = run(a, "export", str(tmp_path / "family"), "--people", "Venla", "--from", "Anna")
    assert out.returncode == 0 and "Venla: 3 faces" in out.stdout, out.stderr
    phrase = out.stdout.split("Passphrase: ")[1].split()[0]                  # made up, shown once
    path = tmp_path / "family.pe-share.zip.age"
    assert sharing.is_encrypted(path)
    assert "it is encrypted" in run(b, "import", str(path)).stderr            # no terminal to ask in
    assert "wrong passphrase" in run(b, "import", str(path), phrase="nope nope nope").stderr
    out = run(b, "import", str(path), "--dry-run", phrase=phrase)
    assert "would be added" in out.stdout and not sharing.sources(b), out.stderr
    out = run(b, "import", str(path), phrase=phrase)
    assert "added (no faces named here yet): Venla" in out.stdout, out.stderr
    assert "Venla: 3 faces" in run(b, "shared").stdout
    assert "took away everything imported from Anna" in run(b, "unshare", "Anna").stdout
    assert "nothing shared" in run(b, "shared").stdout
    out = run(a, "export", str(tmp_path / "own"), "--people", "Venla", phrase="our own long phrase")
    assert "Passphrase:" not in out.stdout and "Venla" in run(b, "import", str(tmp_path / "own.pe-share.zip.age"),
                                                               phrase="our own long phrase").stdout
    out = run(a, "export", str(tmp_path / "plain"), "--people", "Venla", "--no-encrypt")
    assert "Not encrypted" in out.stdout and zipfile.is_zipfile(tmp_path / "plain.pe-share.zip")
