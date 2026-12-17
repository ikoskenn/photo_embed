"""Local query translation to English with Helsinki-NLP Opus-MT models."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from . import timing
from .config import TRANSLATION_MODELS as MODELS
from .config import _hf_cache_dir


@lru_cache(maxsize=None)
def _load(lang: str):
    from transformers import MarianMTModel, MarianTokenizer
    from transformers.utils import logging as hf_logging

    hf_logging.set_verbosity_error()
    hf_logging.disable_progress_bar()

    name = MODELS[lang]
    return MarianTokenizer.from_pretrained(name), _load_model(MarianMTModel, name).eval()


def _load_model(cls, name: str):
    """The Opus-MT repos hold only an old-format pytorch_model.bin on main, which newer torch
    refuses to unpickle. Their safetensors copy lives in a conversion pull request on the Hub:
    online, transformers finds it when asked for safetensors; offline (photo-embed's normal
    mode once models are downloaded) only a copy already in the cache can be used."""
    path = _cached_safetensors(name)
    if path is not None:
        model = _from_safetensors(cls, name, path)
        if model is not None:
            return model
    try:
        return cls.from_pretrained(name, use_safetensors=True)
    except OSError:
        return cls.from_pretrained(name)


def _cached_safetensors(name: str) -> Path | None:
    """model.safetensors from any cached revision of the repo (main or a pull request)."""
    repo = _hf_cache_dir() / f"models--{name.replace('/', '--')}"
    refs = repo / "refs"
    if not refs.is_dir():
        return None
    for ref in sorted(refs.rglob("*"), key=lambda r: r.name != "main"):
        if ref.is_file():
            path = repo / "snapshots" / ref.read_text().strip() / "model.safetensors"
            if path.is_file():
                return path
    return None


# Weights the safetensors copy leaves out because they share the embedding table.
_TIED = ("embed_tokens.weight", "lm_head.weight")


def _from_safetensors(cls, name: str, path: Path):
    from safetensors.torch import load_file

    model = cls(cls.config_class.from_pretrained(name))
    result = model.load_state_dict(load_file(str(path)), strict=False)
    if result.unexpected_keys or not all(k.endswith(_TIED) for k in result.missing_keys):
        return None
    model.tie_weights()
    return model


def to_english(text: str, lang: str) -> str:
    if lang == "en":
        return text
    if lang not in MODELS:
        raise ValueError(f"unsupported language {lang!r}; choose from en, {', '.join(MODELS)}")
    with timing.span("translate"):
        tokenizer, model = _load(lang)
        return _translate(tokenizer, model, text)


def _translate(tokenizer, model, text: str) -> str:
    import torch

    batch = tokenizer([text], return_tensors="pt", padding=True)
    with torch.inference_mode():
        out = model.generate(**batch, max_length=64, num_beams=4)
    english = tokenizer.decode(out[0], skip_special_tokens=True)
    # Opus-MT learned from subtitles: a lone word may come back as "♪ In the Hanko ♪"
    return re.sub(r"\s+", " ", re.sub(r"[♪♫]", " ", english)).strip()


def warm() -> list[str]:
    """Load the translation models already downloaded (not the others: no download nobody asked for),
    so the first Finnish or Swedish search doesn't wait for it. Returns the languages loaded."""
    from .config import is_cached

    done = []
    for lang, name in MODELS.items():
        if is_cached(name):
            to_english("koira", lang)
            done.append(lang)
    return done
