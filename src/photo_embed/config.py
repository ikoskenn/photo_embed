"""Model names and Hugging Face offline handling.

Kept free of heavy imports: `use_offline_if_cached` must run before
huggingface_hub / transformers / open_clip are imported, because they read
HF_HUB_OFFLINE once at import time.
"""

from __future__ import annotations

import os
from pathlib import Path

# 256px is ~2.5x faster than the 384px variant with only a small retrieval-quality cost.
DEFAULT_MODEL = "ViT-SO400M-16-SigLIP2-256"
DEFAULT_PRETRAINED = "webli"

TRANSLATION_MODELS = {
    "fi": "Helsinki-NLP/opus-mt-fi-en",
    "sv": "Helsinki-NLP/opus-mt-sv-en",
}


def hf_repo_for(model_name: str) -> str:
    # open_clip loads SigLIP 2 weights from timm's Hugging Face repos.
    return f"timm/{model_name}"


def _hf_cache_dir() -> Path:
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    hf_home = os.environ.get("HF_HOME") or Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "huggingface"
    return Path(hf_home) / "hub"


def is_cached(repo_id: str) -> bool:
    snapshots = _hf_cache_dir() / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    if not snapshots.is_dir():
        return False
    if repo_id in TRANSLATION_MODELS.values():
        # Only their safetensors copy loads with current torch (see translate.py); until it
        # is cached, stay online so the first translation can fetch it.
        return any((p / "model.safetensors").is_file() for p in snapshots.iterdir())
    return any(p.is_dir() and any(p.iterdir()) for p in snapshots.iterdir())


def use_offline_if_cached(repo_ids: list[str]) -> bool:
    """Run without network access when every needed model is already downloaded.

    Avoids the per-run update check (and its "unauthenticated requests" warning).
    An explicit HF_HUB_OFFLINE in the environment always wins.
    """
    if "HF_HUB_OFFLINE" in os.environ:
        return os.environ["HF_HUB_OFFLINE"] not in ("", "0", "false", "False")
    if all(is_cached(r) for r in repo_ids):
        os.environ["HF_HUB_OFFLINE"] = "1"
        return True
    return False
