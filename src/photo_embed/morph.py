"""Word endings: matching inflected query words to names ("Espoossa" -> Espoo).

Only one thing is needed from morphology here: map a query word onto words that
already exist in the name vocabulary (folder, place and tag names). That
vocabulary is closed, so a lemmatizer only has to propose base forms; the
vocabulary decides which of them are real. This also helps with rare proper
nouns an analyzer doesn't know.

    Lemmatizer.lemmas(word) -> base forms (lowercase); may be empty
    NameIndex(vocabulary, lemmatizer).match(word) -> vocabulary tokens

A query word matches a vocabulary token when they share a form: the word
itself or one of its lemmas ("Turkissa" ~ "TURKKI"; also "lumi" ~ a folder
named "Lunta", since both have the lemma "lumi").

Implementations (compare them with scripts/compare_lemmatizers.py):

- RuleLemmatizer: no dependencies; strips Finnish endings and undoes common
  consonant gradation, producing many candidates for the vocabulary to filter.
- VoikkoLemmatizer: libvoikko (`brew install libvoikko`, `pip install libvoikko`).
- UralicLemmatizer: UralicNLP (`pip install uralicNLP`, model downloaded once).
- Fallback(a, b): a's lemmas, or b's when a doesn't know the word.

Another analyzer (e.g. a commercial service) only needs `name` and `lemmas()`.

In search, `name_index(store)` is used: Voikko when it is installed, with the
rules for query words it doesn't know; otherwise the rules alone.
`PHOTO_EMBED_MORPH=voikko|rules|off` picks one explicitly.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from collections import defaultdict
from collections.abc import Iterable
from typing import Protocol

from .ocr import normalize


class Lemmatizer(Protocol):
    name: str

    def lemmas(self, word: str) -> set[str]:
        """Possible base forms of `word`, lowercase. Empty if the word is unknown."""
        ...


class NameIndex:
    """Maps query words to tokens of a name vocabulary through their lemmas."""

    def __init__(self, vocabulary: Iterable[str], lemmatizer: Lemmatizer, query_fallback: Lemmatizer | None = None):
        """`query_fallback` guesses lemmas for query words `lemmatizer` doesn't know. It is not
        used for the vocabulary: guesses on both sides would match unrelated words."""
        self.lemmatizer, self.query_fallback = lemmatizer, query_fallback
        self.tokens = {t.upper() for t in vocabulary}
        self.by_form: dict[str, set[str]] = defaultdict(set)
        for token in self.tokens:
            for form in self._forms(token, self.lemmatizer):
                self.by_form[form].add(token)

    @staticmethod
    def _forms(word: str, lemmatizer: Lemmatizer) -> set[str]:
        return {word.upper()} | NameIndex._lemma_forms(word, lemmatizer)

    @staticmethod
    def _lemma_forms(word: str, lemmatizer: Lemmatizer) -> set[str]:
        forms: set[str] = set()
        for lemma in lemmatizer.lemmas(word.lower()):
            forms.update(normalize(lemma).split()[:1])  # "Espoo/Esbo"-style lemmas: first word
        return forms

    def match(self, word: str) -> set[str]:
        known = self._lemma_forms(word, self.lemmatizer)
        out: set[str] = set()
        for form in {word.upper()} | known:
            out |= self.by_form.get(form, set())
        if not known and self.query_fallback is not None:  # unknown word: guess its base forms
            # A guess matches a name only as written, not through the name's own analyses: an
            # English "marine" is guessed as "mari", which Voikko also finds in "Marina" (also
            # "as Mari", an inflected Mari); "Kauklahdessa" -> "kauklahti" still matches a folder "Kauklahti".
            out |= self._lemma_forms(word, self.query_fallback) & self.tokens
        return out


class Exact:
    """No morphology: the baseline."""
    name = "exact"

    def lemmas(self, word: str) -> set[str]:
        return set()


class Fallback:
    """The first lemmatizer's lemmas, or the second's when the first doesn't know the word."""

    def __init__(self, first: Lemmatizer, second: Lemmatizer):
        self.first, self.second = first, second
        self.name = f"{first.name}+{second.name}"

    def lemmas(self, word: str) -> set[str]:
        return self.first.lemmas(word) or self.second.lemmas(word)


# ---- rule-based Finnish ----------------------------------------------------------

_V = "aeiouyäö"
# Case and number endings, longest first. Each may leave a stem that still needs fixing (below).
_ENDINGS = sorted({
    "issa", "issä", "ista", "istä", "illa", "illä", "ilta", "iltä", "ille", "iksi", "ina", "inä", "ineen",
    "ien", "iden", "itten", "jen", "ihin", "ita", "itä", "ja", "jä",
    "ssa", "ssä", "sta", "stä", "lla", "llä", "lta", "ltä", "lle", "ksi", "tta", "ttä", "na", "nä",
    "seen", "siin", "hin", "han", "hen", "hon", "hun", "hyn", "hän", "hön",
    "aan", "ään", "een", "iin", "oon", "uun", "yyn", "öön",
    "ta", "tä", "a", "ä", "n", "t", "ne", "en", "in",
}, key=len, reverse=True)
_CLITICS = ("kin", "kaan", "kään", "ko", "kö", "pa", "pä")
_POSSESSIVES = ("mme", "nne", "nsa", "nsä", "ni", "si", "an", "än")
# Consonant gradation, weak -> strong (applied to the last occurrence before the final vowels).
_STRONG = [("ng", "nk"), ("mm", "mp"), ("nn", "nt"), ("ll", "lt"), ("rr", "rt"), ("d", "t"), ("v", "p"),
           ("k", "kk"), ("p", "pp"), ("t", "tt")]
_MIN_STEM = 3


def _strip(word: str) -> set[str]:
    """The word without a case ending (and without a clitic or possessive suffix first)."""
    bases = {word}
    for suffixes in (_CLITICS, _POSSESSIVES):
        bases |= {b[:-len(s)] for b in bases for s in suffixes if b.endswith(s) and len(b) - len(s) >= _MIN_STEM}
    stems = set(bases)
    for b in bases:
        for e in _ENDINGS:
            if b.endswith(e) and len(b) - len(e) >= _MIN_STEM:
                stems.add(b[:-len(e)])
    return stems


def _gradation(stem: str) -> set[str]:
    """Undo consonant gradation in the last syllable: helsingi -> helsinki, majaka -> majakka."""
    m = re.search(rf"([^{_V}]+)([{_V}]+)$", stem)  # the last consonant cluster and the vowels after it
    if not m:
        return set()
    head, cluster, tail = stem[:m.start()], m.group(1), m.group(2)
    out = set()
    for weak, strong in _STRONG:
        if cluster.endswith(weak) and not (weak in ("k", "p", "t") and cluster.endswith(weak * 2)):
            out.add(head + cluster[:-len(weak)] + strong + tail)
    out.add(head + cluster + "k" + tail)                              # k deleted: turu -> turku
    if re.search(rf"[{_V}]{{2}}$", stem):
        out.add(stem[:-1] + "k" + stem[-1])                           # joe -> joke (-> joki)
    return out


def _endings_fixed(stem: str) -> set[str]:
    """Stems that end differently from the base form: e -> i, -ise -> -inen, long vowel -> -t."""
    out = {stem}
    if stem.endswith("e"):
        out.add(stem[:-1] + "i")                                      # kirkkonumme -> kirkkonummi
    for s in ("ise", "isi"):
        if stem.endswith(s):
            out.add(stem[:-len(s)] + "inen")                          # paraise -> parainen
    if re.search(rf"([{_V}])\1$", stem):
        out.add(stem[:-1])                                            # tamperee -> tampere
        out.add(stem[:-1] + "t")                                      # kevää -> kevät
    if stem.endswith("de"):
        out.add(stem[:-2] + "ti")                                     # lahde -> lahti
    if stem.endswith("kse"):
        out.add(stem[:-3] + "s")                                      # ylläkse -> ylläs, ratsastukse -> ratsastus
    for weak, base in (("ude", "us"), ("yde", "ys")):
        if stem.endswith(weak):
            out.add(stem[:-3] + base)                                 # raskaude -> raskaus
    return out


class RuleLemmatizer:
    """Candidate base forms from Finnish suffix rules. Generous on purpose: the
    vocabulary check in NameIndex throws away candidates that aren't real names."""
    name = "rules"

    def lemmas(self, word: str) -> set[str]:
        word = word.lower()
        if not word.isalpha() or len(word) < 4:
            return set()
        out = set()
        for stem in _strip(word):
            for s in {stem} | _gradation(stem):
                out |= _endings_fixed(s)
        out.discard(word)
        return {w for w in out if len(w) >= _MIN_STEM}


# ---- analyzers (optional dependencies) ----------------------------------------------

class VoikkoLemmatizer:
    name = "voikko"

    def __init__(self, library_dir: str | None = None, dictionary_dir: str | None = None):
        import libvoikko

        lib = library_dir or next((d for d in ("/opt/homebrew/lib", "/usr/local/lib")
                                   if os.path.exists(os.path.join(d, "libvoikko.1.dylib"))), None)
        if lib:
            libvoikko.Voikko.setLibrarySearchPath(lib)
        dict_path = dictionary_dir or next((p for p in ("/opt/homebrew/lib/voikko", "/usr/local/lib/voikko")
                                            if os.path.isdir(p)), None)
        self.voikko = libvoikko.Voikko("fi", path=dict_path) if dict_path else libvoikko.Voikko("fi")
        self._lock = threading.Lock()  # one Voikko handle is not safe to share between threads

    def lemmas(self, word: str) -> set[str]:
        return {base.lower() for _, base in self.analyses(word)}

    def analyses(self, word: str) -> list[tuple[str, str]]:
        """(word class, base form) pairs: ("paikannimi", "Inkoo") for "inkoossa"."""
        with self._lock:
            found = self.voikko.analyze(word)
        return [(a.get("CLASS", ""), a["BASEFORM"]) for a in found if a.get("BASEFORM")]

    def spell(self, word: str) -> bool:
        with self._lock:
            return bool(self.voikko.spell(word))


class UralicLemmatizer:
    name = "uralic"

    def __init__(self, download: bool = False):
        from uralicNLP import uralicApi

        self.api = uralicApi
        try:
            self.api.lemmatize("koira", "fin")
        except Exception:
            if not download:
                raise RuntimeError("UralicNLP Finnish model not installed (uralicApi.download('fin'))") from None
            uralicApi.download("fin")

    def lemmas(self, word: str) -> set[str]:
        # proper nouns are only recognised capitalised ("Espoossa", not "espoossa")
        found = set(self.api.lemmatize(word, "fin")) | set(self.api.lemmatize(word.capitalize(), "fin"))
        return {lemma.lower() for lemma in found}


# ---- the index used by search ------------------------------------------------------

log = logging.getLogger(__name__)
REFRESH_SECONDS = 300  # re-read the vocabulary at least this often (tag edits may not change the fingerprint)


def default_lemmatizers(choice: str | None = None) -> tuple[Lemmatizer, Lemmatizer | None]:
    """(lemmatizer, query fallback) for search."""
    choice = (choice or os.environ.get("PHOTO_EMBED_MORPH") or "auto").lower()
    if choice == "off":
        return Exact(), None
    if choice in ("auto", "voikko"):
        v = voikko()
        if v is not None:
            return v, RuleLemmatizer()
        if choice == "voikko":
            VoikkoLemmatizer()  # raises the reason
    return RuleLemmatizer(), None  # without an analyzer, rules on both sides find more (see the comparison)


_voikko: VoikkoLemmatizer | None = None
_voikko_tried = False
_voikko_lock = threading.Lock()


def voikko() -> VoikkoLemmatizer | None:
    """The shared Voikko instance, or None if Voikko is not installed."""
    global _voikko, _voikko_tried
    with _voikko_lock:
        if not _voikko_tried:
            _voikko_tried = True
            try:
                _voikko = VoikkoLemmatizer()
            except Exception as e:
                log.info("Voikko not available (%s); using rules for Finnish word endings", e)
    return _voikko


_lemmatizers: tuple[Lemmatizer, Lemmatizer | None] | None = None
_indexes: dict[str, tuple[tuple, float, NameIndex]] = {}
_lock = threading.Lock()


def name_index(store) -> NameIndex:
    """A NameIndex over the store's folder, place and tag names, rebuilt when they change."""
    global _lemmatizers
    key = str(store.db_path)
    version = store.text_version()
    with _lock:
        if _lemmatizers is None:
            _lemmatizers = default_lemmatizers()
        cached = _indexes.get(key)
        if cached and cached[0] == version and time.monotonic() - cached[1] < REFRESH_SECONDS:
            return cached[2]
        index = NameIndex(store.name_vocabulary(), _lemmatizers[0], query_fallback=_lemmatizers[1])
        _indexes[key] = (version, time.monotonic(), index)
        return index


def analyzer_name() -> str:
    lem, fallback = _lemmatizers or default_lemmatizers()
    return lem.name + (f" + {fallback.name}" if fallback else "")
