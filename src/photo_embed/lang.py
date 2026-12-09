"""Which language a query is in: English, Finnish or Swedish (for translation).

Queries are short, so statistical language identification is unreliable here.
Instead:

- **Swedish**: an å, or a common Swedish word (och, med, på, utan, ...).
- **Finnish**: every word of three or more letters is a Finnish word according
  to Voikko (when installed), and there is no common English word. Short words
  are skipped: "on", "a" and "no" are words in both languages. Without Voikko:
  an ä or ö, or a common Finnish word.
- Otherwise **English**.

Codes, "quoted text" and `camera:` filters are ignored. Words that are both
English and Finnish ("auto", "sauna", "radio") count as Finnish; translating
them is harmless.
"""

from __future__ import annotations

import re

LANGS = ("en", "fi", "sv")

# Words that are Swedish but not English or Finnish
_SWEDISH = {"och", "med", "på", "utan", "inte", "från", "för", "vid", "ett", "det", "som", "är", "eller",
            "båt", "båtar", "flicka", "pojke", "barnen", "somras", "fjol", "vintras", "våras", "hösten", "sommar"}
_ENGLISH = {"the", "and", "with", "without", "of", "in", "at", "on", "from", "for", "to", "by", "near", "not",
            "or", "no", "is", "my", "our", "some", "photo", "photos", "picture", "pictures", "last", "this"}
_FINNISH = {"ja", "tai", "ei", "ilman", "kuva", "kuvat", "kuvia", "viime", "kesällä", "talvella", "keväällä",
            "syksyllä", "vuonna", "jossa", "missä", "kanssa", "mutta"}
_IGNORE = re.compile(r'"[^"]*"|(?:camera|kamera|cam):(?:"[^"]+"|\S+)', re.IGNORECASE)

def _spell():
    """Voikko's spell check, or None if Voikko is not installed."""
    from .morph import voikko

    v = voikko()
    return v.spell if v is not None else None


def detect(text: str, spell=None) -> str:
    """'en', 'fi' or 'sv'. `spell(word) -> bool` checks Finnish words (default: Voikko if installed)."""
    words = [w for w in re.findall(r"[^\W\d_]+", _IGNORE.sub(" ", text))]
    lower = [w.lower() for w in words]
    if not lower:
        return "en"
    if "å" in text.lower() or any(w in _SWEDISH for w in lower):
        return "sv"
    if any(w in _ENGLISH for w in lower):
        return "en"
    if any(w in _FINNISH for w in lower):
        return "fi"
    spell = spell if spell is not None else _spell()
    if spell is None:  # no analyzer: Finnish letters
        return "fi" if re.search("[äö]", text.lower()) else "en"
    long_words = [w for w in words if len(w) >= 3]
    # proper nouns are only accepted capitalised ("inkoossa" is typed lowercase too)
    if long_words and all(spell(w) or spell(w[:1].upper() + w[1:]) for w in long_words):
        return "fi"
    return "en"
