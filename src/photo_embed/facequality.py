"""How good a face picture is, for choosing the faces shown (a person's timeline, the cover).

Measured on the saved face picture (faces/…/<id>.jpg), so nothing is read from the photo folders:
the light (brightness, contrast), sharpness, and with the five points the face finder places (eyes,
nose, mouth corners) how tilted the face is and how far it is turned. The points are kept for
lining faces up by the eyes later. A background pass fills this in after finding faces.

`factor()` turns the measures into a number from about 0.1 to 1 that multiplies the other
measures (face size, detection confidence); limits from the spread over a real library: half the
faces are tilted under 6° and one in ten over 21°; half are turned under 0.11 (nose off the eye
middle, in eye distances) and one in ten over 0.57; the nose is half way between the eyes and the
mouth at 0.48..0.64 (looking up: less, down: more).

`typicality()`: how like the person's other faces (from about the same time) a face is, from the
face recognition vectors; it catches what the measures don't: sunglasses, eyes closed, a grimace.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Callable

import numpy as np

UNKNOWN = 0.7          # not measured yet: between a good and a poor face
PITCH_USUAL = 0.56     # the nose this far from the eyes to the mouth (the middle of a real library)
REGION = 64            # the face is scaled to this for the light and sharpness measures


def _ramp(x: float, good: float, bad: float, worst: float) -> float:
    """1 up to `good`, falling linearly to `worst` at `bad` (either direction)."""
    if (x - good) * (bad - good) <= 0:
        return 1.0
    t = min(1.0, (x - good) / (bad - good))
    return 1.0 - t * (1.0 - worst)


def factor(q: dict | None) -> float:
    """From the measures of one face (a row of face_quality), a multiplier in about 0.1..1."""
    if not q:
        return UNKNOWN
    f = 1.0
    if q.get("found"):
        roll = abs(q["roll"])
        f *= _ramp(roll, 15, 45, 0.35) if roll <= 45 else _ramp(roll, 45, 80, 0.15 / 0.35) * 0.35
        f *= _ramp(abs(q["yaw"]), 0.15, 0.6, 0.4)
        if q.get("pitch") is not None:      # looking up or down: the nose off its usual height
            f *= _ramp(abs(q["pitch"] - PITCH_USUAL), 0.1, 0.3, 0.5)
    else:
        f *= 0.5                       # the face finder doesn't see a face in it: odd angle, blur
    f *= _ramp(q["bright"], 75, 25, 0.35) * _ramp(q["bright"], 185, 240, 0.4)
    f *= _ramp(q["contrast"], 30, 12, 0.6)
    sharp = math.log(max(q["sharp"], 1.0))
    f *= 0.4 + 0.6 * min(1.0, max(0.0, (sharp - math.log(80)) / (math.log(500) - math.log(80))))
    return f


def pitch(kps) -> float | None:
    """Where the nose is between the eyes (0) and the mouth (1), in the face's own frame."""
    if kps is None:
        return None
    k = np.asarray(kps, dtype=np.float64).reshape(5, 2)
    eye, mouth, across = (k[0] + k[1]) / 2, (k[3] + k[4]) / 2, k[1] - k[0]
    n = np.linalg.norm(across)
    if not n:
        return None
    down = np.array([-across[1], across[0]]) / n
    span = float(np.dot(mouth - eye, down))
    return float(np.dot(k[2] - eye, down) / span) if span > 0 else None


TYPICAL, ATYPICAL = 0.74, 0.5   # likeness to their mean face: the middle (real library), and low


def typicality_factor(t: float | None) -> float:
    return 1.0 if t is None else _ramp(t, TYPICAL, ATYPICAL, 0.6)


def typicality(vectors: np.ndarray, days: np.ndarray, window: float = 365) -> np.ndarray:
    """For faces of one person (L2-normalised vectors, day numbers, NaN when undated): the
    cosine to the mean of their faces within `window` days (undated: to the mean of all)."""
    n = len(vectors)
    out = np.zeros(n, dtype=np.float32)
    if not n:
        return out
    mean_all = vectors.mean(axis=0)
    dated = np.flatnonzero(~np.isnan(days))
    order = dated[np.argsort(days[dated])]
    d = days[order]
    csum = np.vstack([np.zeros((1, vectors.shape[1]), dtype=np.float64), np.cumsum(vectors[order], axis=0)])
    for j, i in enumerate(order):
        lo, hi = np.searchsorted(d, d[j] - window), np.searchsorted(d, d[j] + window, side="right")
        c = csum[hi] - csum[lo]
        out[i] = float(vectors[i] @ c / (np.linalg.norm(c) or 1.0))
    for i in np.flatnonzero(np.isnan(days)):
        out[i] = float(vectors[i] @ mean_all / (np.linalg.norm(mean_all) or 1.0))
    return out


def _lapvar(g: np.ndarray) -> float:
    lap = -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(lap.var())


def measure(img, detect: Callable | None) -> dict:
    """The measures of one face picture (PIL RGB). `detect(bgr) -> (boxes, points)`: the face
    finder (insightface's detector), or None to skip the face points."""
    W, H = img.size
    found, roll, yaw, kps = False, 0.0, 0.0, None
    x1, y1, x2, y2 = W * 0.2, H * 0.2, W * 0.8, H * 0.8   # without points: the middle (the margin around it)
    if detect is not None:
        boxes, points = detect(np.ascontiguousarray(np.asarray(img)[:, :, ::-1]))
        if len(boxes):
            centre = np.array([W / 2, H / 2])
            k = int(np.argmin([np.linalg.norm((b[:2] + b[2:4]) / 2 - centre) for b in boxes]))
            pts = np.asarray(points[k], dtype=np.float64)
            eyes = pts[1] - pts[0]
            d = float(np.linalg.norm(eyes))
            if d > 0:
                found = True
                roll = math.degrees(math.atan2(eyes[1], eyes[0]))
                yaw = float(np.dot(pts[2] - (pts[0] + pts[1]) / 2, eyes / d) / d)
                x1, y1, x2, y2 = (float(v) for v in boxes[k][:4])
                kps = (pts / [W, H]).astype(np.float32)        # 0..1 on the face picture
    box = (int(max(0, x1)), int(max(0, y1)), int(min(W, x2)), int(min(H, y2)))
    if box[2] - box[0] < 4 or box[3] - box[1] < 4:
        box = (0, 0, W, H)
    g = np.asarray(img.crop(box).convert("L").resize((REGION, REGION)), dtype=np.float32)
    return dict(found=found, roll=round(roll, 2), yaw=round(yaw, 3), bright=round(float(g.mean()), 1),
                contrast=round(float(g.std()), 1), sharp=round(_lapvar(g), 1), kps=kps)


def detector(model) -> Callable:
    """The face finder of a faces.FaceModel, for face pictures (small: a small input size)."""
    app = model._load()
    det = app.det_model

    def detect(bgr):
        with model._lock:
            return det.detect(bgr, input_size=(160, 160))
    return detect


def rate_faces(store, data_dir: Path, detect: Callable | None, should_stop: Callable[[], bool] = lambda: False,
               batch: int = 200) -> int:
    """Measure the faces not measured yet (with a saved picture); returns how many were done."""
    from PIL import Image

    from .faces import crop_path

    done = 0
    while not should_stop():
        ids = store.faces_needing_quality(batch)
        if not ids:
            break
        rows = []
        for fid in ids:
            path = crop_path(data_dir, fid)
            try:
                with Image.open(path) as im:
                    rows.append((fid, measure(im.convert("RGB"), detect)))
            except Exception:
                rows.append((fid, None))   # no picture (yet): not tried again until it changes
        store.put_face_quality(rows)
        store.commit()
        done += len(ids)
    return done
