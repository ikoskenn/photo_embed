"""Local query translation to English with Helsinki-NLP Opus-MT models."""

from __future__ import annotations

import re
from functools import lru_cache

from . import timing
from .config import TRANSLATION_MODELS as MODELS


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
    refuses to unpickle. Their safetensors copy (a conversion pull request on the Hub) is found
    only when asked for; offline that lookup fails, so fall back to the plain load."""
    try:
        return cls.from_pretrained(name, use_safetensors=True)
    except OSError:
        return cls.from_pretrained(name)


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
