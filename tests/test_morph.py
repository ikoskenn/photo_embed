"""Word endings: matching inflected query words to name tokens (morph.py)."""
from pathlib import Path

import pytest

from photo_embed.morph import Exact, NameIndex, RuleLemmatizer, VoikkoLemmatizer

CASES = Path(__file__).parent / "data" / "fi_names.tsv"


def load():
    for line in CASES.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            parts = line.split("\t") + ["", ""]
            yield parts[0], {t for t in parts[1].split(",") if t}, {t for t in parts[2].split(",") if t}


def score(index):
    cases = list(load())
    correct, wrong = 0, []
    for query, expected, forbidden in cases:
        got = index.match(query)
        correct += (bool(got & expected) if expected else True) and not (got & forbidden)
        wrong += [query] if got & forbidden else []
    return correct / len(cases), wrong


def vocabulary():
    return {t for _, e, f in load() for t in e | f} | {"LAVIA", "PORT", "ESPOON", "KISA"}


def test_rules_without_dependencies():
    ratio, wrong = score(NameIndex(vocabulary(), RuleLemmatizer()))
    assert ratio >= 0.9, ratio
    assert wrong == ["Lahdessa"]           # known: the rules also find the Estonian LAHDE
    assert score(NameIndex(vocabulary(), Exact()))[0] < 0.1


def test_fallback_only_for_unknown_query_words():
    class Known:
        name = "known"

        def lemmas(self, word):
            return {"espoo"} if word.startswith("espoo") else set()

    index = NameIndex({"ESPOO", "CESME", "ESPO"}, Known(), query_fallback=RuleLemmatizer())
    assert index.match("Espoossa") == {"ESPOO"}       # known: no guessing (ESPO is not matched)
    assert index.match("Espoo") == {"ESPOO"}          # known, though its lemma is the word itself
    assert index.match("Cesmessa") == {"CESME"}       # unknown: the rules guess
    assert NameIndex({"CESME"}, Known()).match("Cesmessa") == set()


def test_voikko_if_installed():
    try:
        voikko = VoikkoLemmatizer()
    except Exception:
        pytest.skip("libvoikko not installed")
    ratio, wrong = score(NameIndex(vocabulary(), voikko, query_fallback=RuleLemmatizer()))
    assert ratio == 1.0 and wrong == []


def test_guess_matches_names_only_as_written():
    """A guessed base form of a word the analyzer doesn't know ("marine" -> "mari") matches a name
    as written, not through the name's own analyses ("Marina", also an inflected "Mari")."""
    from photo_embed.morph import NameIndex, RuleLemmatizer

    class Known:   # stands in for Voikko: knows the names, not the English word
        name = "known"
        LEMMAS = {"marina": {"marina", "mari"}, "kauklahti": {"kauklahti"}}

        def lemmas(self, word):
            return self.LEMMAS.get(word, set())

    idx = NameIndex(["MARINA", "KAUKLAHTI"], Known(), query_fallback=RuleLemmatizer())
    assert idx.match("marine") == set()
    assert idx.match("marina") == {"MARINA"}
    assert idx.match("kauklahdessa") == {"KAUKLAHTI"}   # an unknown inflected name: still found
