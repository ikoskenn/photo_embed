"""Place names in queries: "lokakuun veneretki Inkoossa", "boats near Lohja", "Paris".

A word is taken as a place when:

- several capitalised words, possibly joined by small words ("Riva del Garda",
  "Frankfurt am Main", "Castiglione della Pescaia"; the last word may be
  inflected: "Riva del Gardassa"), are the exact name of a place. These are
  tried first, longest first, anywhere in the query.
- Voikko analyses it as a place name ("Inkoossa" -> Inkoo). If it can also be an
  ordinary word ("lahdessa": in a bay, or in Lahti), only when capitalised.
- Voikko doesn't know it (or isn't installed), it is capitalised, and it follows
  "in", "at", "near" (or Swedish "i", "på", "nära", "vid"), or is the whole query
  ("Paris", "in Cesmessa"). Its inflected forms are guessed with the rules.

and the gazetteer (geo.py) knows a place of that name. Countries and Finnish
regions are left to name matching: a radius around their middle means little.
Only the first place in a query is used. The place word, and a preposition
before it or "lähellä" after it, are removed from the visual search.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .morph import RuleLemmatizer, voikko
from .negation import OR_WORDS
from .ocr import normalize

BEFORE = {"in", "at", "near", "around", "i", "på", "nära", "vid"}
AFTER = {"lähellä", "luona", "seudulla", "ympäristössä", "lähistöllä"}
_PROPER = {"paikannimi", "etunimi", "sukunimi", "nimi"}  # Voikko classes that are names
_TOKEN = re.compile(r'"[^"]*"|\S+')
# small words inside place names: "Riva del Garda", "Frankfurt am Main", "Stratford-upon-Avon" (one token)
JOINERS = {"del", "della", "delle", "dei", "di", "da", "de", "des", "du", "la", "le", "les", "el", "los", "las",
           "am", "an", "der", "im", "in", "op", "aan", "den", "upon", "on", "sur", "sul", "sous", "y", "e", "et", "of"}
MAX_PLACE_WORDS = 5
# generic words that are only a place as part of a longer name ("Lake Garda", "Mount Everest")
GENERIC = {"LAKE", "LAKES", "MOUNT", "MOUNTAIN", "MOUNTAINS", "RIVER", "BAY", "CAPE", "ISLAND", "ISLANDS", "SEA",
           "GULF", "COAST", "BEACH", "HARBOUR", "HARBOR", "PORT", "SAINT", "NORTH", "SOUTH", "EAST", "WEST",
           "VALLEY", "GLACIER", "PARK", "NATIONAL"}
_rules = RuleLemmatizer()


@dataclass
class FoundPlace:
    located: object      # geo.Located
    source: str          # the part of the query it came from: "Inkoossa", "near Lohja"
    forms: list[str]     # normalised names it goes by in folder and tag names ("INKOO", "INKOOSSA")
    rest: str            # the query without it


def _candidates(word: str, first_word_alone: bool, after_preposition: bool,
                finnish: bool = True) -> tuple[set[str], set[str]] | None:
    """(names, guessed names), normalised, if `word` looks like a place name, else None.
    Inflected forms are guessed (Finnish word-ending rules) only in a Finnish query."""
    if normalize(word) in GENERIC:
        return None
    analyzer = voikko()
    analyses = analyzer.analyses(word) if analyzer is not None else []
    places = {normalize(base) for cls, base in analyses if cls == "paikannimi"}
    if places:
        ordinary = any(cls not in _PROPER for cls, _ in analyses)
        if ordinary and not word[:1].isupper():
            return None
        return places, set()
    if analyses:  # a known word, not a place
        return None
    if word[:1].isupper() and (after_preposition or first_word_alone):
        return {normalize(word)}, ({normalize(lemma) for lemma in _rules.lemmas(word)} if finnish else set())
    return None


def may_be_place(word: str) -> bool:
    """Could this word, as typed, name a place? Capitalised ("Hanko"), or lowercase but known
    only as a name ("inkoossa"). A lowercase word that is also ordinary ("hanko", a pitchfork)
    or unknown ("box") is not."""
    if word[:1].isupper():
        return True
    analyzer = voikko()
    analyses = analyzer.analyses(word) if analyzer is not None else []
    return bool(analyses) and all(cls in _PROPER for cls, _ in analyses)


def _clean(tok: str) -> str:
    return tok.strip(",.;:!?()")


def _multi_word(toks: list[tuple[int, int, str]], geocoder, countries: set[str], finnish: bool = True):
    """The longest run of capitalised words (and joiners between them) that is a place name:
    (located, first token, last token, forms), or None."""
    words = [_clean(t) for _, _, t in toks]

    def capital(w: str) -> bool:
        return w[:1].isupper() and w.replace("-", "").replace("'", "").isalpha()

    best = None
    for a in range(len(words)):
        if not capital(words[a]):
            continue
        for b in range(min(len(words) - 1, a + MAX_PLACE_WORDS - 1), a, -1):
            if not capital(words[b]) or not all(capital(w) or w.lower() in JOINERS for w in words[a + 1:b]):
                continue
            head = " ".join(words[a:b])
            names = {normalize(f"{head} {words[b]}")}
            guesses = {normalize(f"{head} {lemma}") for lemma in _rules.lemmas(words[b])} if finnish else set()
            if (names | guesses) & countries:
                continue
            located = geocoder.find(names) or geocoder.find(guesses)
            if located and (best is None or b - a > best[2] - best[1]):
                best = (located, a, b, sorted(names | {normalize(located.name)}))
                break
    return best


def find_place(text: str, geocoder, lang: str = "fi") -> FoundPlace | None:
    """The first place name in the query, if any (a name of several words before single words)."""
    finnish = lang == "fi"
    if geocoder is None or not geocoder.available():
        return None
    toks = [(m.start(), m.end(), m.group()) for m in _TOKEN.finditer(text)]
    words = [t for _, _, t in toks]
    multi = _multi_word(toks, geocoder, geocoder.country_names(), finnish)
    if multi:
        located, a, b, forms = multi
        if a and words[a - 1].lower() in BEFORE:
            a -= 1
        if b + 1 < len(words) and words[b + 1].lower() in AFTER:
            b += 1
        rest = re.sub(r"\s+", " ", text[:toks[a][0]] + " " + text[toks[b][1]:]).strip()
        return FoundPlace(located, text[toks[a][0]:toks[b][1]], forms, rest)
    countries = None
    for n, (start, end, tok) in enumerate(toks):
        word = tok.strip(",.;:!?()")
        if len(word) < 3 or not word.isalpha() or tok.startswith('"'):
            continue
        if any(w.lower() in OR_WORDS for w in words[max(0, n - 1):n + 2]):  # "Inkoo or Lohja": not supported
            continue
        prev = words[n - 1].lower() if n else ""
        cands = _candidates(word, len(words) == 1 or (n == 1 and prev in BEFORE and len(words) == 2),
                            prev in BEFORE, finnish)
        if not cands:
            continue
        if countries is None:
            countries = geocoder.country_names()
        names, guesses = cands
        if (names | guesses) & countries:
            continue
        located = geocoder.find(names) or geocoder.find(guesses)
        if located is None:
            continue
        a, b = n, n
        if prev in BEFORE:
            a = n - 1
        if n + 1 < len(words) and words[n + 1].lower() in AFTER:
            b = n + 1
        source = text[toks[a][0]:toks[b][1]]
        rest = re.sub(r"\s+", " ", text[:toks[a][0]] + " " + text[toks[b][1]:]).strip()
        forms = sorted(names | {normalize(word), normalize(located.name)})
        return FoundPlace(located, source, forms, rest)
    return None
