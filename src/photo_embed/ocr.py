"""Text recognition (OCR) for photos, used to index sail numbers, signs, etc.

Backends, the first available one is used:
- Apple Vision (VNRecognizeTextRequest) on macOS: fast, on-device, robust to rotated and slanted text.
- RapidOCR (PaddleOCR PP-OCRv6 models on ONNX Runtime) elsewhere: on the processor, ~0.4 s a photo.
  Compared on a family library with Vision's text as the reference, it found 79% of Vision's words
  and 81% of the codes (sail numbers), plus words Vision missed; it is weaker on small, distant sail
  numbers. A larger detection size or the medium model found little more, with more false text.
`PHOTO_EMBED_OCR=vision|rapidocr|off` picks one. The engine name is stored with the text, so a
photo is read again only when the engine changes.
"""

from __future__ import annotations

import io
import os
import re
import sys
import threading
from dataclasses import dataclass

from PIL import Image

ENGINES = {"vision": "apple-vision-accurate-v1", "rapidocr": "rapidocr-ppocrv6-small-v1"}
ENGINE = ENGINES["vision"]   # (the engine of indexes made on a Mac)
MAX_SIDE = 4096  # Vision downsamples internally anyway; caps memory use
MIN_CONFIDENCE = 0.3
RAPID_MIN_SCORE = 0.5


@dataclass
class TextLine:
    text: str
    confidence: float
    box: tuple[float, float, float, float]  # x, y, w, h, normalised, origin bottom-left


def _has_vision() -> bool:
    if sys.platform != "darwin":
        return False
    try:
        import Vision  # noqa: F401
    except ImportError:
        return False
    return True


def _has_rapidocr() -> bool:
    try:
        import onnxruntime  # noqa: F401
        import rapidocr  # noqa: F401
    except ImportError:
        return False
    return True


def backend() -> str | None:
    """"vision", "rapidocr" or None (no OCR)."""
    want = os.environ.get("PHOTO_EMBED_OCR", "").strip().lower()
    if want in ("off", "none", "0"):
        return None
    if want == "vision":
        return "vision" if _has_vision() else None
    if want == "rapidocr":
        return "rapidocr" if _has_rapidocr() else None
    if _has_vision():
        return "vision"
    return "rapidocr" if _has_rapidocr() else None


def available() -> bool:
    return backend() is not None


def engine() -> str | None:
    """The name stored with the text read by the backend in use."""
    b = backend()
    return ENGINES[b] if b else None


def recognize(img: Image.Image, min_text_height: float = 0.01) -> list[TextLine]:
    """OCR an (already EXIF-rotated) RGB image with the backend in use."""
    b = backend()
    if b == "rapidocr":
        return _recognize_rapid(img)
    if b == "vision":
        return _recognize_vision(img, min_text_height)
    raise RuntimeError("no OCR backend available")


_RAPID = None
_RAPID_LOCK = threading.Lock()


def _recognize_rapid(img: Image.Image) -> list[TextLine]:
    """RapidOCR with its default models (downloaded on first use, ~20 MB)."""
    global _RAPID
    with _RAPID_LOCK:
        if _RAPID is None:
            from rapidocr import RapidOCR

            _RAPID = RapidOCR(params={"Global.log_level": "error"})
        out = _RAPID(img.convert("RGB"))
    w, h = img.size
    lines = []
    for box, text, score in zip(out.boxes if out.boxes is not None else (), out.txts or (), out.scores or ()):
        if score < RAPID_MIN_SCORE or not str(text).strip():
            continue
        xs, ys = [float(p[0]) for p in box], [float(p[1]) for p in box]
        x0, x1 = max(0.0, min(xs)) / w, min(float(w), max(xs)) / w
        y0, y1 = max(0.0, min(ys)) / h, min(float(h), max(ys)) / h
        # Vision's convention: normalised, origin bottom-left
        lines.append(TextLine(str(text), float(score), (x0, 1 - y1, x1 - x0, y1 - y0)))
    return lines


def _recognize_vision(img: Image.Image, min_text_height: float = 0.01) -> list[TextLine]:
    """Apple Vision. `min_text_height` is relative to image height; Vision's default (1/32)
    misses sail numbers on distant boats, so it's set lower."""
    import objc
    import Vision
    from Foundation import NSData

    if max(img.size) > MAX_SIDE:
        img = img.copy()
        img.thumbnail((MAX_SIDE, MAX_SIDE))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=92)
    raw = buf.getvalue()

    with objc.autorelease_pool():
        data = NSData.dataWithBytes_length_(raw, len(raw))
        handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(data, None)
        req = Vision.VNRecognizeTextRequest.alloc().init()
        req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
        # Language correction "fixes" codes like FIN 2748 into words; keep raw.
        req.setUsesLanguageCorrection_(False)
        req.setMinimumTextHeight_(min_text_height)
        ok, err = handler.performRequests_error_([req], None)
        if not ok:
            raise RuntimeError(f"Vision OCR failed: {err}")
        lines = []
        for obs in req.results() or []:
            cands = obs.topCandidates_(1)
            if not cands:
                continue
            cand = cands[0]
            if cand.confidence() < MIN_CONFIDENCE:
                continue
            bb = obs.boundingBox()
            lines.append(TextLine(str(cand.string()), float(cand.confidence()),
                                  (bb.origin.x, bb.origin.y, bb.size.width, bb.size.height)))
        return lines


_BOUNDARY = re.compile(r"(?<=[^\W\d_])(?=\d)|(?<=\d)(?=[^\W\d_])")  # letter|digit, any alphabet
_NON_WORD = re.compile(r"[\W_]+")


def normalize(text: str) -> str:
    """Canonical token string for indexing and querying.

    Upper-cases, splits letter/digit boundaries ("FIN2748" -> "FIN 2748") and
    drops punctuation and underscores ("FIN-2748", "FIN_2748" -> "FIN 2748"), so the same code matches
    however it was written on the sail or typed in the query.
    """
    text = _BOUNDARY.sub(" ", text)
    return " ".join(t for t in _NON_WORD.split(text.upper()) if t)
