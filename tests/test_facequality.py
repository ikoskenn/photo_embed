"""How good a face picture is: the measures, the factor, typicality, the pass, covers."""
import numpy as np
from PIL import Image

from photo_embed import facequality as fq
from photo_embed import faces, profile
from photo_embed.store import Store

GOOD = dict(found=True, roll=2.0, yaw=0.02, pitch=0.56, bright=130.0, contrast=45.0, sharp=900.0)
# eyes level, nose half way down, mouth below: a face looking straight at the camera
STRAIGHT = np.array([[0.35, 0.4], [0.65, 0.4], [0.5, 0.52], [0.38, 0.62], [0.62, 0.62]])


def test_factor():
    assert fq.factor(GOOD) == 1.0
    assert fq.factor(None) == fq.UNKNOWN
    assert fq.factor(dict(GOOD, roll=90.0)) < 0.2                       # sideways
    assert 0.3 < fq.factor(dict(GOOD, roll=30.0)) < 1
    assert fq.factor(dict(GOOD, yaw=0.7)) <= 0.4                        # turned away
    assert fq.factor(dict(GOOD, pitch=0.25)) < 0.6                     # looking up
    assert fq.factor(dict(GOOD, bright=30.0)) < 0.5                    # dark
    assert fq.factor(dict(GOOD, sharp=50.0)) <= 0.4                    # blurred
    assert fq.factor(dict(GOOD, found=False)) == 0.5


def test_pitch():
    assert abs(fq.pitch(STRAIGHT) - 0.55) < 0.01
    down = STRAIGHT.copy(); down[2, 1] = 0.6
    assert fq.pitch(down) > 0.8
    turned = STRAIGHT @ np.array([[0, 1], [-1, 0]])                     # the whole face rotated 90°
    assert abs(fq.pitch(turned) - 0.55) < 0.01                          # pitch is in the face's own frame
    assert fq.pitch(None) is None


def test_typicality():
    rng = np.random.default_rng(1)
    base = rng.normal(size=512)
    vecs = np.stack([base + rng.normal(scale=0.5, size=512) for _ in range(9)] + [rng.normal(size=512)])
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    days = np.arange(10, dtype=float) * 10
    t = fq.typicality(vecs.astype(np.float32), days)
    assert t[-1] < t[:-1].min()                                         # the odd one out
    days[0] = np.nan
    assert fq.typicality(vecs.astype(np.float32), days)[0] > 0.5        # undated: against all of them


def test_measure():
    img = Image.new("RGB", (100, 120), (130, 120, 110))
    m = fq.measure(img, None)
    assert not m["found"] and m["kps"] is None and abs(m["bright"] - 121) < 2 and m["contrast"] < 1
    pts = STRAIGHT * [100, 120]
    m = fq.measure(img, lambda bgr: (np.array([[20, 24, 80, 96, 0.9]]), np.array([pts])))
    assert m["found"] and abs(m["roll"]) < 0.01 and abs(m["yaw"]) < 0.01 and m["kps"].shape == (5, 2)


def test_rate_faces_and_covers(tmp_path):
    store = Store(tmp_path / "index.sqlite")
    root = store.add_root("p", str(tmp_path / "p"))
    v = np.eye(512, dtype=np.float32)
    ids = []
    for i, taken in enumerate(["2010-01-01", "2024-01-01", "2024-02-01"]):
        store.upsert_image(root_id=root.id, rel_path=f"{i}.jpg", size=1, mtime=0, content_hash=f"h{i}",
                           width=1000, height=1000, taken_at=taken)
        ids += store.put_faces(f"h{i}", faces.MODEL, [((0.1, 0.1, 0.3, 0.3), 0.9, v[0])])
    anna = store.person_id("Anna")
    store.label_faces(ids, "named", anna)
    store.commit()
    rng = np.random.default_rng(0)
    for fid, light in zip(ids, (130, 130, 20)):      # the newest one is dark
        p = faces.crop_path(tmp_path, fid); p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.clip(rng.normal(light, 40, (120, 120, 3)), 0, 255).astype(np.uint8)).save(p)
    assert fq.rate_faces(store, tmp_path, None) == 3 and store.faces_needing_quality(10) == []
    q = store.face_quality(ids)
    assert q[ids[2]]["bright"] < 40 and fq.factor(q[ids[2]]) < fq.factor(q[ids[1]])
    assert profile.covers(store) == {anna: ids[1]}       # recent and well lit, not the old or the dark one
    store.delete_faces([ids[0]])
    assert store.conn.execute("SELECT count(*) FROM face_quality").fetchone()[0] == 2
