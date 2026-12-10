"""Faces: finding them in photos (optional; off until turned on).

    photo-embed faces on        # after `uv sync --extra faces` (installed copy: run the installer again)
    photo-embed faces status
    photo-embed faces off       # stop looking for faces (keeps what was found)
    photo-embed faces forget --yes   # delete all face data

The server looks for faces in the background, after indexing: every photo
once (by content hash, so copies and moved files are not redone). Each face
gets its box, a detection score and a 512-number embedding, stored in the
database, and a small crop in DATA/faces/. Nothing leaves this computer.

Model: InsightFace `buffalo_l` (RetinaFace/SCRFD detection + ArcFace), chosen
with scripts/faces_eval.py on the user's own photos. Its pretrained models are
for non-commercial use only. Photos are read at 1600 px (long side) and
detected at 1280 px, so small faces (people on a boat) are found too.

Naming people (grouping, suggestions) and searching by person come next; this
module only finds and stores faces.
"""

from __future__ import annotations

import importlib.util
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np

from . import images

MODEL = "buffalo_l"
IMAGE_SIZE = 1600
DET_SIZE = 1280
MIN_FACE_PX = 20      # smaller faces can't be recognised anyway
CROP_SIZE = 160
CROP_MARGIN = 0.35    # around the box: hair, chin
RAW = "https://raw.githubusercontent.com/ikoskenn/photo_embed/main"


def install_command() -> str:
    """How to add face recognition: the installer again for an installed copy (a uv tool
    environment; it includes faces by default), `uv sync` in a source checkout."""
    if not (Path(sys.prefix) / "uv-receipt.toml").exists():
        return "uv sync --extra faces"
    if sys.platform.startswith("win"):
        return f'irm {RAW}/install.ps1 | iex'
    return f"curl -LsSf {RAW}/install.sh | sh"


def install_hint() -> str:
    return f"face recognition is not installed: run `{install_command()}`"


def available() -> bool:
    return all(importlib.util.find_spec(m) is not None for m in ("insightface", "onnxruntime"))


def providers(platform: str, available: list[str]) -> list[str]:
    """The ONNX Runtime back ends to use, best first, of those this installation has: CoreML only on
    a Mac (asking for it elsewhere failed on Windows: "failed to create a CoreML session"), CUDA with
    an NVIDIA GPU, else the processor."""
    wanted = (["CoreMLExecutionProvider"] if platform == "darwin" else []) + ["CUDAExecutionProvider"]
    return [p for p in wanted if p in available] + ["CPUExecutionProvider"]


class FaceModel:
    """InsightFace detection + recognition. Loads (and downloads, once) on first use."""

    def __init__(self):
        self._app = None
        self._lock = threading.Lock()

    def _load(self):
        if self._app is None:
            from insightface.app import FaceAnalysis

            import onnxruntime

            app = FaceAnalysis(name=MODEL, allowed_modules=["detection", "recognition"],
                               providers=providers(sys.platform, onnxruntime.get_available_providers()))
            app.prepare(ctx_id=0, det_size=(DET_SIZE, DET_SIZE))
            self._app = app
        return self._app

    def find(self, rgb) -> list[tuple[tuple[float, float, float, float], float, np.ndarray]]:
        """Faces in an upright RGB image: (box as 0..1 fractions x, y, w, h; score; embedding)."""
        with self._lock:
            app = self._load()
            bgr = np.ascontiguousarray(np.asarray(rgb)[:, :, ::-1])
            found = app.get(bgr)
        W, H = rgb.size
        out = []
        for f in found:
            x1, y1, x2, y2 = (float(v) for v in f.bbox)
            x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(W, x2), min(H, y2)
            if min(x2 - x1, y2 - y1) < MIN_FACE_PX:
                continue
            out.append(((x1 / W, y1 / H, (x2 - x1) / W, (y2 - y1) / H), float(f.det_score),
                        f.normed_embedding.astype(np.float32)))
        return out


def crop_path(data_dir: Path, face_id: int) -> Path:
    return Path(data_dir) / "faces" / str(face_id // 1000) / f"{face_id}.jpg"


def save_crop(rgb, box, dest: Path) -> None:
    W, H = rgb.size
    x, y, w, h = box[0] * W, box[1] * H, box[2] * W, box[3] * H
    m = CROP_MARGIN * max(w, h)
    crop = rgb.crop((max(0, x - m), max(0, y - m), min(W, x + w + m), min(H, y + h + m)))
    crop.thumbnail((CROP_SIZE, CROP_SIZE))
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    crop.save(tmp, format="JPEG", quality=85)
    tmp.replace(dest)


def _read(path: str):
    try:
        img, _ = images.decode(Path(path).read_bytes())
        img.thumbnail((IMAGE_SIZE, IMAGE_SIZE))
        return img
    except Exception:
        return None  # unreadable now: marked as scanned with no faces; a changed file is a new photo anyway


def scan_faces(store, data_dir: Path, model: FaceModel, should_stop: Callable[[], bool] = lambda: False,
               batch: int = 32, workers: int = 4, on_progress: Callable[[int, int], None] | None = None) -> int:
    """Look for faces in photos not scanned yet. Returns how many photos were scanned."""
    done = n_faces = 0
    with ThreadPoolExecutor(workers) as pool:  # reading and decoding overlap with detection
        while not should_stop():
            todo = store.images_needing_faces(batch, MODEL)
            if not todo:
                break
            for (content_hash, _), rgb in zip(todo, pool.map(_read, [p for _, p in todo])):
                found = model.find(rgb) if rgb is not None else []
                ids = store.put_faces(content_hash, MODEL, found)
                store.commit()   # at once: the next detection can take seconds (a processor), and
                #                  naming faces meanwhile has to be able to write
                for face_id, (box, _, _) in zip(ids, found):
                    save_crop(rgb, box, crop_path(data_dir, face_id))
                n_faces += len(found)
                done += 1
                if should_stop():
                    break
            if on_progress:
                on_progress(done, n_faces)
    return done


def delete_crops(data_dir: Path, ids: list[int]) -> None:
    for face_id in ids:
        crop_path(data_dir, face_id).unlink(missing_ok=True)


class FacePass:
    """Runs from the server loop when faces are turned on."""

    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self.model = FaceModel()
        self.error: str | None = None

    def pending(self, store) -> bool:
        return store.faces_enabled() and bool(store.images_needing_faces(1, MODEL) or store.faces_needing_quality(1))

    def run(self, store, should_stop: Callable[[], bool], on_progress=None, on_rating=None) -> int:
        orphans = store.orphan_face_ids()
        if orphans:
            delete_crops(self.data_dir, store.delete_faces(orphans))
            store.commit()
        if not available():
            self.error = install_hint()
            return 0
        try:
            n = scan_faces(store, self.data_dir, self.model, should_stop, on_progress=on_progress)
            if not should_stop():   # then how good each face picture is (for the timeline, covers)
                from .facequality import detector, rate_faces

                if on_rating is not None:
                    on_rating()
                rate_faces(store, self.data_dir, detector(self.model), should_stop)
            self.error = None
            return n
        except Exception as e:  # e.g. the model download failed: try again on the next round
            self.error = f"face detection failed: {type(e).__name__}: {e}"
            return 0
