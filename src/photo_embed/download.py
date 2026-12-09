"""Progress of a model download from Hugging Face, for the status display.

The first start downloads the image model (~4.5 GB) inside `open_clip`, which reports nothing.
`Progress` watches the bytes arriving instead, in the repo's folder of the Hugging Face cache (the
files are written there as `*.incomplete` while downloading). That needs the classic download: Xet
keeps a file in memory until it is complete, so the server turns Xet off for a first download
(HF_HUB_DISABLE_XET). The growth of the Xet chunk cache is counted too, in case it is used anyway.
The total comes from the Hub's file list when it can be fetched (else only the amount so far).
"""

from __future__ import annotations

import os
import threading
from pathlib import Path

from .config import _hf_cache_dir

GB = 1e9   # decimal, as file managers show sizes


def _size(path: Path) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.stat(os.path.join(root, f)).st_size   # not following links: blobs only once
            except OSError:
                pass
    return total


def _xet_dir() -> Path:
    if os.environ.get("HF_XET_CACHE"):
        return Path(os.environ["HF_XET_CACHE"])
    return _hf_cache_dir().parent / "xet"


def weights_cached(repo_id: str) -> bool:
    """The model's weights are downloaded (not only its small config: a download cut off midway)."""
    snaps = _hf_cache_dir() / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    names = ("open_clip_model.safetensors", "open_clip_pytorch_model.bin")
    return snaps.is_dir() and any((d / n).exists() for d in snaps.iterdir() for n in names)


def repo_total(repo_id: str) -> int | None:
    """Bytes of the files open_clip downloads (the weights in safetensors, the config, the tokenizer)."""
    try:
        from huggingface_hub import HfApi

        files = {s.rfilename: s.size or 0 for s in HfApi().model_info(repo_id, files_metadata=True).siblings}
    except Exception:
        return None
    weights = files.get("open_clip_model.safetensors") or files.get("open_clip_pytorch_model.bin")
    if not weights:
        return None
    return weights + sum(n for f, n in files.items() if f.endswith(".json"))


class Progress:
    """Watches a download in a thread; `text()` and `as_json()` describe it so far."""

    def __init__(self, repo_id: str, what: str = "the image model", interval: float = 2.0):
        self.repo_id, self.what, self.interval = repo_id, what, interval
        self.repo_dir = _hf_cache_dir() / f"models--{repo_id.replace('/', '--')}"
        self.total: int | None = None
        self.done = 0
        self._xet_start = _size(_xet_dir()) if _xet_dir().is_dir() else 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def measure(self) -> int:
        xet = _xet_dir()
        grown = max(0, _size(xet) - self._xet_start) if xet.is_dir() else 0
        self.done = max(_size(self.repo_dir) if self.repo_dir.is_dir() else 0, grown)
        if self.total:
            self.done = min(self.done, self.total)
        return self.done

    def start(self) -> Progress:
        def run():
            self.total = repo_total(self.repo_id)
            while not self._stop.wait(self.interval):
                self.measure()

        self._thread = threading.Thread(target=run, name="download-progress", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def percent(self) -> int | None:
        return min(99, int(100 * self.done / self.total)) if self.total else None

    def text(self) -> str:
        got = f"{self.done / GB:.1f}"
        if self.total:
            return f"downloading {self.what} (first start only): {got} of {self.total / GB:.1f} GB ({self.percent()}%)"
        return f"downloading {self.what} (first start only): {got} GB so far"

    def as_json(self) -> dict:
        return dict(what=self.what, done=self.done, total=self.total, percent=self.percent())
