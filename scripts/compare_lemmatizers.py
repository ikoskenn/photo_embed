"""Compare ways of matching inflected Finnish query words to name tokens.

    uv run --with libvoikko --with uralicNLP --with snowballstemmer \\
        python scripts/compare_lemmatizers.py [--folders dirs.txt ...]

The vocabulary is what a real library would have: folder, place and tag words
from the index (data/index.sqlite), Finnish place names and country names from
the GeoNames data (data/geo/places.json), folder paths listed in --folders
files, plus every token the test set mentions. Test cases: tests/data/fi_names.tsv.

A method scores a case when the query word matches one of the expected tokens
and none of the forbidden ones. Other matches are counted as "extra": they are
not necessarily wrong (Espoo also matches ESBO's lemma... ) but worth a look.
To try another analyzer, add a class with `name` and `lemmas(word)` to METHODS.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from photo_embed.morph import (Exact, Fallback, NameIndex, RuleLemmatizer, UralicLemmatizer,  # noqa: E402
                               VoikkoLemmatizer)
from photo_embed.ocr import normalize  # noqa: E402


class Snowball:
    """A stemmer, not a lemmatizer: both sides are stemmed and compared."""
    name = "snowball"

    def __init__(self):
        import snowballstemmer

        self.stemmer = snowballstemmer.stemmer("finnish")

    def lemmas(self, word: str) -> set[str]:
        return {self.stemmer.stemWord(word.lower())}


def load_tests(path: Path) -> list[tuple[str, set[str], set[str]]]:
    cases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split("\t") + ["", ""]
        expected = {t for t in parts[1].split(",") if t}
        forbidden = {t for t in parts[2].split(",") if t}
        cases.append((parts[0], expected, forbidden))
    return cases


def tokens(text: str) -> set[str]:
    return {t for t in normalize(text).split() if t.isalpha() and len(t) >= 2}


def load_vocabulary(db: Path, geo: Path, folder_files: list[Path]) -> set[str]:
    vocab: set[str] = set()
    if db.exists():
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        con.execute("CREATE VIRTUAL TABLE temp.v USING fts5vocab(main, 'text_fts', 'col')")
        vocab |= {t for (t,) in con.execute("SELECT term FROM temp.v WHERE col IN ('path', 'notes', 'place')")
                  if t.isalpha()}
    if geo.exists():
        data = json.loads(geo.read_text(encoding="utf-8"))
        for _lat, _lon, _pop, cc, admin1, names in data["places"]:
            if cc == "FI":
                for name in names + [admin1]:
                    vocab |= tokens(name)
        for names in data["countries"].values():
            for name in names:
                vocab |= tokens(name)
    for f in folder_files:
        vocab |= tokens(f.read_text(encoding="utf-8").replace("/", " "))
    return vocab


METHODS = {
    "exact": Exact,
    "snowball": Snowball,
    "rules": RuleLemmatizer,
    "voikko": VoikkoLemmatizer,
    "uralic": UralicLemmatizer,
    "voikko+rules": lambda: Fallback(VoikkoLemmatizer(), RuleLemmatizer()),
    "uralic+rules": lambda: Fallback(UralicLemmatizer(), RuleLemmatizer()),
    # rules only for query words the analyzer doesn't know (not for the vocabulary)
    "voikko+rules(q)": lambda: (VoikkoLemmatizer(), RuleLemmatizer()),
    "rules(q)": lambda: (Exact(), RuleLemmatizer()),  # the default without Voikko
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", type=Path, default=ROOT / "data" / "index.sqlite")
    ap.add_argument("--geo", type=Path, default=ROOT / "data" / "geo" / "places.json")
    ap.add_argument("--tests", type=Path, default=ROOT / "tests" / "data" / "fi_names.tsv")
    ap.add_argument("--folders", type=Path, nargs="*", default=[], help="files listing folder paths")
    ap.add_argument("--methods", nargs="*", default=list(METHODS))
    ap.add_argument("-v", "--verbose", action="store_true", help="list misses and extra matches")
    args = ap.parse_args()

    cases = load_tests(args.tests)
    vocab = load_vocabulary(args.db, args.geo, args.folders)
    for _, expected, forbidden in cases:
        vocab |= expected | forbidden
    print(f"{len(cases)} test cases, vocabulary of {len(vocab)} tokens\n")
    print(f"{'method':<16} {'correct':>9} {'wrong':>6} {'extra':>6} {'build s':>8} {'ms/word':>8}")

    for name in args.methods:
        try:
            lemmatizer = METHODS[name]()
        except Exception as e:  # missing optional dependency
            print(f"{name:<16} skipped: {type(e).__name__}: {e}")
            continue
        fallback = None
        if isinstance(lemmatizer, tuple):
            lemmatizer, fallback = lemmatizer
        t0 = time.perf_counter()
        index = NameIndex(vocab, lemmatizer, query_fallback=fallback)
        build = time.perf_counter() - t0
        correct = wrong = extra = 0
        misses, extras = [], []
        t0 = time.perf_counter()
        for query, expected, forbidden in cases:
            got = index.match(query)
            bad = got & forbidden
            ok = (bool(got & expected) if expected else True) and not bad
            correct += ok
            wrong += bool(bad)
            more = got - expected - {query.upper()}
            extra += len(more)
            if not ok:
                misses.append(f"{query} -> {sorted(got) or '-'}")
            if more:
                extras.append(f"{query}: {', '.join(sorted(more)[:6])}")
        per_word = (time.perf_counter() - t0) / len(cases) * 1000
        print(f"{name:<16} {correct:>4}/{len(cases):<4} {wrong:>6} {extra:>6} {build:>8.2f} {per_word:>8.2f}")
        if args.verbose:
            for m in misses:
                print(f"    miss  {m}")
            for x in extras:
                print(f"    extra {x}")


if __name__ == "__main__":
    main()
