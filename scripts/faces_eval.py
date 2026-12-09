"""Compare face detection + recognition models on your own photos (step 0 of faces).

    uv run --with insightface --with onnxruntime python scripts/faces_eval.py extract [--per-year 80]
    uv run --with insightface --with onnxruntime python scripts/faces_eval.py label    # http://127.0.0.1:8790
    uv run --with insightface --with onnxruntime python scripts/faces_eval.py report

1. extract: a random sample of indexed photos per year (read-only from the
   library); every face found by any model is cropped and stored, with each
   model's own detection and embedding.
2. label: a page to name the faces. Faces are offered in groups of similar ones
   (by the first model); deselect the wrong ones, then type a name, or mark them
   "stranger" or "not a face". Names are only identities: the photo dates give
   the time, nothing else is annotated.
3. report: for each model, how many faces it finds, how well its embeddings tell
   people apart (pairs, nearest neighbour, grouping), and how that holds up
   over the years between two photos of the same person.

Models (downloaded on first use):
- insightface: RetinaFace/SCRFD + ArcFace (`buffalo_l`): the pretrained models
  are for non-commercial use only.
- opencv: YuNet + SFace (OpenCV model zoo; MIT / Apache 2.0). Files in
  DATA/faces_eval/models.

Everything stays in DATA/faces_eval (face crops included): it is local, in the
git-ignored data folder. The photo library is only read.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from photo_embed.images import decode  # noqa: E402

DATA = ROOT / "data"
EVAL = DATA / "faces_eval"
DB = EVAL / "faces.sqlite"
CROPS = EVAL / "crops"
MODELS_DIR = EVAL / "models"
IMAGE_SIZE = 1600        # long side the detectors see (small faces in sailing photos need detail)
CROP_SIZE = 160
MATCH_IOU = 0.4          # detections of different models with this overlap are the same face
MIN_FACE_PX = 20

SCHEMA = """
CREATE TABLE IF NOT EXISTS photos (id INTEGER PRIMARY KEY, path TEXT UNIQUE, taken TEXT, w INT, h INT, done INT);
CREATE TABLE IF NOT EXISTS faces (id INTEGER PRIMARY KEY, photo_id INT, x REAL, y REAL, w REAL, h REAL,
                                  label TEXT, labelled_at REAL);
CREATE TABLE IF NOT EXISTS dets (id INTEGER PRIMARY KEY, face_id INT, photo_id INT, model TEXT,
                                 x REAL, y REAL, w REAL, h REAL, score REAL, emb BLOB);
CREATE INDEX IF NOT EXISTS dets_face ON dets(face_id);
"""
STRANGER, NOT_FACE = "~stranger", "~notface"


def connect() -> sqlite3.Connection:
    EVAL.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB, check_same_thread=False)
    con.executescript(SCHEMA)
    return con


# ---- models -----------------------------------------------------------------------

class InsightFace:
    name = "insightface"

    def __init__(self, det_size: int = 1280):
        from insightface.app import FaceAnalysis

        self.app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "recognition"],
                                providers=["CoreMLExecutionProvider", "CPUExecutionProvider"])
        self.app.prepare(ctx_id=0, det_size=(det_size, det_size))

    def faces(self, bgr: np.ndarray) -> list[tuple[tuple[float, float, float, float], float, np.ndarray]]:
        out = []
        for f in self.app.get(bgr):
            x1, y1, x2, y2 = (float(v) for v in f.bbox)
            out.append(((x1, y1, x2 - x1, y2 - y1), float(f.det_score), f.normed_embedding.astype(np.float32)))
        return out


class OpenCVFaces:
    name = "opencv"
    DET = "face_detection_yunet_2023mar.onnx"
    REC = "face_recognition_sface_2021dec.onnx"
    URL = "https://github.com/opencv/opencv_zoo/raw/main/models/"

    def __init__(self):
        import cv2

        self.cv2 = cv2
        for name, sub in ((self.DET, "face_detection_yunet"), (self.REC, "face_recognition_sface")):
            path = MODELS_DIR / name
            if not path.exists():
                import urllib.request

                MODELS_DIR.mkdir(parents=True, exist_ok=True)
                urllib.request.urlretrieve(f"{self.URL}{sub}/{name}", path)
        self.det = cv2.FaceDetectorYN.create(str(MODELS_DIR / self.DET), "", (320, 320), 0.6, 0.3, 5000)
        self.rec = cv2.FaceRecognizerSF.create(str(MODELS_DIR / self.REC), "")

    def faces(self, bgr: np.ndarray):
        h, w = bgr.shape[:2]
        self.det.setInputSize((w, h))
        _, found = self.det.detect(bgr)
        out = []
        for f in (found if found is not None else []):
            emb = self.rec.feature(self.rec.alignCrop(bgr, f)).flatten().astype(np.float32)
            out.append(((float(f[0]), float(f[1]), float(f[2]), float(f[3])), float(f[14]), emb / np.linalg.norm(emb)))
        return out


MODELS = {"insightface": InsightFace, "opencv": OpenCVFaces}


# ---- extract ------------------------------------------------------------------------

def iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / (aw * ah + bw * bh - inter + 1e-9)


def sample_photos(per_year: int, seed: int) -> list[tuple[str, str]]:
    lib = sqlite3.connect(f"file:{DATA / 'index.sqlite'}?mode=ro", uri=True)
    rows = lib.execute("""SELECT r.path || '/' || i.rel_path, i.taken_at FROM images i JOIN roots r ON r.id = i.root_id
                          WHERE r.removed_at IS NULL AND i.missing_since IS NULL AND i.taken_at IS NOT NULL""").fetchall()
    by_year = defaultdict(list)
    for path, taken in rows:
        by_year[taken[:4]].append((path, taken))
    rnd = random.Random(seed)
    out = []
    for year in sorted(by_year):
        items = by_year[year]
        rnd.shuffle(items)
        out += items[:per_year]
    return out


def save_crop(img, box, face_id: int) -> None:
    x, y, w, h = box
    m = 0.35 * max(w, h)  # some margin: hair, chin
    crop = img.crop((max(0, x - m), max(0, y - m), min(img.width, x + w + m), min(img.height, y + h + m)))
    crop.thumbnail((CROP_SIZE, CROP_SIZE))
    CROPS.mkdir(parents=True, exist_ok=True)
    crop.save(CROPS / f"{face_id}.jpg", quality=85)


def cmd_extract(args) -> None:
    con = connect()
    models = [MODELS[m]() for m in args.models]
    photos = sample_photos(args.per_year, args.seed)
    for path, taken in photos:
        con.execute("INSERT OR IGNORE INTO photos (path, taken, done) VALUES (?, ?, 0)", (path, taken))
    con.commit()
    todo = con.execute("SELECT id, path FROM photos WHERE done = 0").fetchall()
    print(f"{len(todo)} photos to process ({len(photos)} sampled, {args.per_year} per year)")
    t0, n_faces = time.time(), 0
    for k, (pid, path) in enumerate(todo, 1):
        try:
            img, _ = decode(Path(path).read_bytes())
        except Exception as e:
            print(f"  skip {path}: {e}")
            con.execute("UPDATE photos SET done = -1 WHERE id = ?", (pid,))
            continue
        img.thumbnail((IMAGE_SIZE, IMAGE_SIZE))
        bgr = np.ascontiguousarray(np.asarray(img)[:, :, ::-1])
        W, H = img.size
        faces: list[tuple[int, tuple]] = []  # (face id, pixel box)
        for model in models:
            for box, score, emb in model.faces(bgr):
                if min(box[2], box[3]) < MIN_FACE_PX:
                    continue
                match = max(faces, key=lambda f: iou(f[1], box), default=None)
                if match is not None and iou(match[1], box) >= MATCH_IOU:
                    face_id = match[0]
                else:
                    face_id = con.execute("INSERT INTO faces (photo_id, x, y, w, h) VALUES (?, ?, ?, ?, ?)",
                                          (pid, box[0] / W, box[1] / H, box[2] / W, box[3] / H)).lastrowid
                    faces.append((face_id, box))
                    save_crop(img, box, face_id)
                con.execute("""INSERT INTO dets (face_id, photo_id, model, x, y, w, h, score, emb)
                               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                            (face_id, pid, model.name, box[0] / W, box[1] / H, box[2] / W, box[3] / H, score,
                             emb.tobytes()))
        n_faces += len(faces)
        con.execute("UPDATE photos SET w = ?, h = ?, done = 1 WHERE id = ?", (W, H, pid))
        if k % 20 == 0 or k == len(todo):
            con.commit()
            print(f"  {k}/{len(todo)} photos, {n_faces} faces, {(time.time() - t0) / k:.2f} s/photo", flush=True)
    con.commit()


# ---- data for labelling and the report --------------------------------------------------

def load(con, model: str):
    """face ids, embeddings (rows), labels, years: for faces this model detected."""
    rows = con.execute("""SELECT f.id, d.emb, f.label, p.taken FROM dets d JOIN faces f ON f.id = d.face_id
                          JOIN photos p ON p.id = f.photo_id WHERE d.model = ? ORDER BY f.id, d.score DESC""",
                       (model,)).fetchall()
    seen, ids, embs, labels, years = set(), [], [], [], []
    for fid, emb, label, taken in rows:
        if fid in seen:  # two detections of one face by the same model: keep the more confident one
            continue
        seen.add(fid)
        ids.append(fid)
        embs.append(np.frombuffer(emb, dtype=np.float32))
        labels.append(label)
        years.append(float(taken[:4]) + (int(taken[5:7]) - 1) / 12 if taken else np.nan)
    return np.array(ids), (np.stack(embs) if embs else np.zeros((0, 1), np.float32)), labels, np.array(years)


# ---- label (a small web page) --------------------------------------------------------------

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Faces: labelling</title><style>
body{font:14px system-ui;margin:16px;background:#fafafa} h2{margin:4px 0}
.grid{display:flex;flex-wrap:wrap;gap:6px;margin:10px 0} .f{position:relative;cursor:pointer;text-align:center;font-size:11px;color:#666}
.f img{width:110px;height:110px;object-fit:cover;border:3px solid #2a7;border-radius:6px;display:block}
.f.off img{border-color:#ccc;opacity:.35} .f a{position:absolute;top:2px;right:4px;text-decoration:none}
.bar{position:sticky;top:0;background:#fafafa;padding:8px 0;border-bottom:1px solid #ddd;display:flex;gap:8px;align-items:center;flex-wrap:wrap}
input{font-size:15px;padding:5px} button{font-size:14px;padding:5px 10px} .people span{margin-right:10px;cursor:pointer;text-decoration:underline}
.k{color:#777}</style></head><body>
<div class="bar"><b id="prog"></b>
 <input id="name" list="names" placeholder="Name for the selected faces" autocomplete="off">
 <datalist id="names"></datalist>
 <button id="ok">Save name ⏎</button><button id="str">Stranger (s)</button><button id="nf">Not a face (n)</button>
 <button id="skip">Skip group (k)</button><button id="none">Select none</button><button id="all">Select all</button></div>
<div class="k">Click a face to (de)select it; 🔍 shows the whole photo. Names are only identities: dates come from the photos.</div>
<h2 id="title"></h2><div class="grid" id="grid"></div>
<div class="people" id="people"></div>
<script>
let group = [], sel = new Set(), skipped = new Set(), reviewing = null;
const $ = id => document.getElementById(id);
async function api(u, o) { const r = await fetch(u, o); return r.json(); }
async function load() {
  const d = reviewing ? await api(`/api/person?name=${encodeURIComponent(reviewing)}`)
                      : await api(`/api/next?skip=${[...skipped].join(",")}`);
  group = d.faces; sel = new Set(reviewing ? [] : group.map(f => f.id));
  $("prog").textContent = `${d.labelled} of ${d.total} faces labelled`;
  $("title").textContent = reviewing ? `Faces named ${reviewing}: select wrong ones and rename (or mark)` :
    group.length ? `A group of ${group.length} similar faces` + (d.suggest ? ` – looks like ${d.suggest}` : "") : "All done!";
  if (!reviewing) $("name").value = d.suggest || "";
  $("names").innerHTML = d.names.map(n => `<option value="${n.name}">`).join("");
  $("people").innerHTML = "<b>Review:</b> " + d.names.map(n => `<span data-n="${n.name}">${n.name} (${n.count})</span>`).join("") +
    (reviewing ? ` <button id="back">Back to unlabelled</button>` : "");
  document.querySelectorAll("[data-n]").forEach(s => s.onclick = () => { reviewing = s.dataset.n; load(); });
  if ($("back")) $("back").onclick = () => { reviewing = null; load(); };
  $("grid").innerHTML = group.map(f => `<div class="f ${sel.has(f.id) ? "" : "off"}" data-id="${f.id}">
     <img src="/crop/${f.id}"><a href="/photo/${f.id}" target="_blank" title="Whole photo">🔍</a>${f.taken.slice(0, 7)}</div>`).join("");
  document.querySelectorAll(".f").forEach(e => e.onclick = ev => {
    if (ev.target.tagName === "A") return;
    const id = +e.dataset.id; sel.has(id) ? sel.delete(id) : sel.add(id); e.classList.toggle("off"); });
  $("name").focus();
}
async function label(value) {
  if (!sel.size) return;
  await api("/api/label", { method: "POST", headers: { "Content-Type": "application/json" },
                            body: JSON.stringify({ ids: [...sel], label: value }) });
  $("name").value = ""; load();
}
$("ok").onclick = () => { const v = $("name").value.trim(); if (v) label(v); };
$("name").onkeydown = e => { if (e.key === "Enter") $("ok").click(); };
$("str").onclick = () => label("~stranger"); $("nf").onclick = () => label("~notface");
$("skip").onclick = () => { group.forEach(f => skipped.add(f.id)); load(); };
$("none").onclick = () => { sel.clear(); document.querySelectorAll(".f").forEach(e => e.classList.add("off")); };
$("all").onclick = () => { group.forEach(f => sel.add(f.id)); document.querySelectorAll(".f").forEach(e => e.classList.remove("off")); };
document.onkeydown = e => { if (document.activeElement === $("name")) return;
  if (e.key === "s") $("str").click(); if (e.key === "n") $("nf").click(); if (e.key === "k") $("skip").click(); };
load();
</script></body></html>"""

class LabelIn(BaseModel):
    ids: list[int]
    label: str


GROUP_SIM = {"insightface": 0.45, "opencv": 0.40}  # cosine similarity for offering faces as one group
MAX_GROUP = 60


def cmd_label(args) -> None:
    import uvicorn
    from fastapi import FastAPI
    from fastapi.responses import HTMLResponse, Response

    con = connect()
    model = args.group_model
    app = FastAPI()

    def names():
        return [dict(name=n, count=c) for n, c in con.execute(
            "SELECT label, count(*) FROM faces WHERE label IS NOT NULL GROUP BY label ORDER BY count(*) DESC")]

    def counts():
        total, done = con.execute("SELECT count(*), count(label) FROM faces").fetchone()
        return dict(total=total, labelled=done, names=names())

    def face_json(fid):
        taken = con.execute("SELECT p.taken FROM faces f JOIN photos p ON p.id = f.photo_id WHERE f.id = ?",
                            (int(fid),)).fetchone()[0]
        return dict(id=int(fid), taken=taken or "")

    @app.get("/", response_class=HTMLResponse)
    def page():
        return PAGE

    @app.get("/api/next")
    def next_group(skip: str = ""):
        skipped = {int(x) for x in skip.split(",") if x}
        ids, embs, labels, _ = load(con, model)
        unl = [i for i, lab in enumerate(labels) if lab is None and int(ids[i]) not in skipped]
        if not unl:  # faces only the other model found
            rest = [r[0] for r in con.execute("SELECT id FROM faces WHERE label IS NULL") if r[0] not in skipped]
            return dict(faces=[face_json(f) for f in rest[:MAX_GROUP]], suggest=None, **counts())
        e = embs[unl]
        sims = e @ e.T
        t = GROUP_SIM.get(model, 0.45)
        best = int(np.argmax((sims >= t).sum(axis=1)))       # the face with the most look-alikes
        members = np.argsort(-sims[best])
        members = [m for m in members if sims[best, m] >= t][:MAX_GROUP]
        group = [unl[m] for m in members]
        named = [i for i, lab in enumerate(labels) if lab and not lab.startswith("~")]
        suggest = None
        if named:  # nearest named faces of the group's centre
            centre = embs[group].mean(axis=0)
            s = embs[named] @ centre / (np.linalg.norm(centre) + 1e-9)
            top = np.argsort(-s)[:5]
            if s[top[0]] >= t:
                votes = defaultdict(float)
                for j in top:
                    votes[labels[named[j]]] += float(s[j])
                suggest = max(votes, key=votes.get)
        return dict(faces=[face_json(ids[i]) for i in group], suggest=suggest, **counts())

    @app.get("/api/person")
    def person(name: str):
        rows = con.execute("SELECT id FROM faces WHERE label = ? ORDER BY id", (name,)).fetchall()
        return dict(faces=[face_json(r[0]) for r in rows], suggest=None, **counts())

    @app.post("/api/label")
    def label(body: LabelIn):
        con.executemany("UPDATE faces SET label = ?, labelled_at = ? WHERE id = ?",
                        [(body.label.strip() or None, time.time(), i) for i in body.ids])
        con.commit()
        return dict(ok=True)

    @app.get("/crop/{fid}")
    def crop(fid: int):
        return Response((CROPS / f"{fid}.jpg").read_bytes(), media_type="image/jpeg")

    @app.get("/photo/{fid}")
    def photo(fid: int):
        from PIL import ImageDraw

        path, x, y, w, h = con.execute("""SELECT p.path, f.x, f.y, f.w, f.h FROM faces f JOIN photos p
                                          ON p.id = f.photo_id WHERE f.id = ?""", (fid,)).fetchone()
        img, _ = decode(Path(path).read_bytes())
        img.thumbnail((IMAGE_SIZE, IMAGE_SIZE))
        W, H = img.size
        ImageDraw.Draw(img).rectangle([x * W, y * H, (x + w) * W, (y + h) * H], outline=(0, 255, 0), width=4)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        return Response(buf.getvalue(), media_type="image/jpeg")

    print(f"labelling page: http://127.0.0.1:{args.port}")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


# ---- report ------------------------------------------------------------------------------

def tar_at_far(same: np.ndarray, diff: np.ndarray, far: float) -> tuple[float, float]:
    """(true accept rate, threshold) at the given false accept rate."""
    if len(diff) == 0 or len(same) == 0:
        return float("nan"), float("nan")
    t = float(np.quantile(diff, 1 - far))
    return float((same > t).mean()), t


def cmd_report(args) -> None:
    con = connect()
    truth = {fid: lab for fid, lab in con.execute("SELECT id, label FROM faces WHERE label IS NOT NULL")}
    real = {f for f, lab in truth.items() if lab != NOT_FACE}
    people = {f for f, lab in truth.items() if not lab.startswith("~")}
    n_people = len({truth[f] for f in people})
    print(f"labelled faces: {len(truth)} ({len(people)} of {n_people} named people, "
          f"{sum(1 for v in truth.values() if v == STRANGER)} strangers, "
          f"{sum(1 for v in truth.values() if v == NOT_FACE)} not faces)\n")
    if not people:
        print("label some faces first: scripts/faces_eval.py label")
        return
    out = {}
    for model in args.models:
        ids, embs, _, years = load(con, model)
        if not len(ids):
            continue
        found = set(int(i) for i in ids)
        keep = [k for k, f in enumerate(ids) if int(f) in people]
        e, lab, yr = embs[keep], [truth[int(ids[k])] for k in keep], years[keep]
        sims = e @ e.T
        iu = np.triu_indices(len(keep), 1)
        same_mask = np.array([lab[a] == lab[b] for a, b in zip(*iu)])
        s = sims[iu]
        gaps = np.abs(yr[iu[0]] - yr[iu[1]])
        tar1, t1 = tar_at_far(s[same_mask], s[~same_mask], 0.01)
        tar01, _ = tar_at_far(s[same_mask], s[~same_mask], 0.001)
        # nearest neighbour among the other named faces (leave one out); and only among nearby years
        np.fill_diagonal(sims, -2)
        nn = np.argmax(sims, axis=1)
        rank1 = float(np.mean([lab[k] == lab[nn[k]] for k in range(len(keep))]))
        near = sims.copy()
        near[np.abs(yr[:, None] - yr[None, :]) > 2] = -2
        has = near.max(axis=1) > -2
        nn2 = np.argmax(near, axis=1)
        rank1_near = float(np.mean([lab[k] == lab[nn2[k]] for k in range(len(keep)) if has[k]])) if has.any() else float("nan")
        # strangers: how often one is closer than the threshold to some named face (would get a wrong name)
        stranger_rows = [k for k, f in enumerate(ids) if truth.get(int(f)) == STRANGER]
        false_name = float(np.mean((embs[stranger_rows] @ e.T).max(axis=1) > t1)) if stranger_rows else float("nan")
        by_gap = {}
        for lo, hi, name in ((0, 1, "<1 y"), (1, 3, "1-3 y"), (3, 6, "3-6 y"), (6, 99, "6+ y")):
            m = same_mask & (gaps >= lo) & (gaps < hi)
            by_gap[name] = (int(m.sum()), float((s[m] > t1).mean()) if m.any() else float("nan"))
        out[model] = dict(found=len(found & real) / max(1, len(real)), false=len(found - real & set(truth)),
                          tar1=tar1, tar01=tar01, t1=t1, rank1=rank1, rank1_near=rank1_near, false_name=false_name,
                          by_gap=by_gap, n=len(keep))
    print(f"{'':>12} " + " ".join(f"{m:>12}" for m in out))
    rows = [("faces found", "found", "{:.0%}"), ("non-faces", "false", "{}"),
            ("TAR@FAR1%", "tar1", "{:.1%}"), ("TAR@FAR0.1%", "tar01", "{:.1%}"), ("threshold", "t1", "{:.2f}"),
            ("nearest ok", "rank1", "{:.1%}"), ("... ±2 years", "rank1_near", "{:.1%}"),
            ("stranger named", "false_name", "{:.1%}")]
    for title, key, fmt in rows:
        print(f"{title:>14} " + " ".join(f"{fmt.format(v[key]):>12}" for v in out.values()))
    print("\nsame person found at the FAR 1% threshold, by years between the photos:")
    for gap in ("<1 y", "1-3 y", "3-6 y", "6+ y"):
        print(f"{gap:>14} " + " ".join(f"{v['by_gap'][gap][1]:>8.1%} ({v['by_gap'][gap][0]})" for v in out.values()))
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=2))


def cmd_import(args) -> None:
    """Copy the names given here to the library's own faces (People page). Only faces already found
    there (by the server's face pass) and not named yet; can be run again later for the rest."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from photo_embed.store import Store

    con = connect()
    store = Store(Path(args.db) if args.db else DATA / "index.sqlite")
    labelled = con.execute("""SELECT p.path, f.x, f.y, f.w, f.h, f.label FROM faces f
                              JOIN photos p ON p.id = f.photo_id WHERE f.label IS NOT NULL""").fetchall()
    done = waiting = unmatched = already = 0
    for path, x, y, w, h, label in labelled:
        row = store.conn.execute("""SELECT i.content_hash FROM images i JOIN roots r ON r.id = i.root_id
                                    WHERE r.path || '/' || i.rel_path = ? AND i.content_hash IS NOT NULL""",
                                 (path,)).fetchone()
        scanned = row and store.conn.execute("SELECT 1 FROM face_scans WHERE content_hash = ?", (row[0],)).fetchone()
        if not scanned:
            waiting += 1
            continue
        box = (x, y, w, h)  # both as 0..1 fractions of the upright photo
        cands = store.conn.execute("SELECT id, x, y, w, h, status FROM faces WHERE content_hash = ?", (row[0],)).fetchall()
        best = max(cands, key=lambda c: iou(box, c[1:5]), default=None)
        if best is None or iou(box, best[1:5]) < 0.4:
            unmatched += 1
            continue
        if best[5] is not None:
            already += 1
            continue
        if label == STRANGER:
            store.label_faces([best[0]], "stranger")
        elif label == NOT_FACE:
            store.label_faces([best[0]], "notface")
        else:
            store.label_faces([best[0]], "named", store.person_id(label))
        done += 1
    store.commit()
    print(f"{done} names copied, {already} already named there, {waiting} waiting for the face pass "
          f"(run this again later), {unmatched} not found by the library's face model")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pe = sub.add_parser("extract")
    pe.add_argument("--per-year", type=int, default=80)
    pe.add_argument("--seed", type=int, default=1)
    pe.add_argument("--models", nargs="*", default=list(MODELS))
    pe.set_defaults(func=cmd_extract)
    pl = sub.add_parser("label")
    pl.add_argument("--port", type=int, default=8790)
    pl.add_argument("--group-model", default="insightface")
    pl.set_defaults(func=cmd_label)
    pr = sub.add_parser("report")
    pr.add_argument("--models", nargs="*", default=list(MODELS))
    pr.add_argument("--json")
    pr.set_defaults(func=cmd_report)
    pi = sub.add_parser("import", help="copy the names given here to the library (People page)")
    pi.add_argument("--db", help="library database (default: data/index.sqlite)")
    pi.set_defaults(func=cmd_import)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
