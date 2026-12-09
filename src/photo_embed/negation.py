"""Negations in a query: "girl with no sunglasses", "boats NOT in Espoo", "-FIN2716".

A negation applies to the ONE word after it, or to a "quoted phrase":

    -word   -"two words"
    not / no / without / except  (also NOT, NO, ...)     in English
    ei / ilman                                           in Finnish
    inte / utan                                          in Swedish

"in/at/from/near" and articles after the trigger are skipped ("not in the Espoo"),
and a joining word right before it is dropped ("girl with no sunglasses" -> "girl").
"no sunglasses or hats" negates both (neither sunglasses nor hats).
How the negated term is applied is decided in search.py (text, name or visual).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

TRIGGERS = {"not", "no", "without", "except", "ei", "ilman", "inte", "utan"}
OR_WORDS = {"or", "tai", "eller"}
_SKIP = {"in", "at", "from", "near", "on", "by", "a", "an", "the", "any"}
_JOINERS = {"with", "and", "but", "ja", "mutta", "med", "och", "men"}
_TOKEN = re.compile(r'-?"[^"]*"|\S+')
_TRAIL = ",.;:!?"


@dataclass
class Negation:
    term: str      # the negated word or phrase, without quotes
    quoted: bool   # was written in quotes: match as exact text
    source: str    # the part of the query it came from, e.g. "with no sunglasses"


def _unquote(tok: str) -> tuple[str, bool]:
    tok = tok.rstrip(_TRAIL) if not tok.endswith('"') else tok
    if len(tok) >= 2 and tok[0] == tok[-1] == '"':
        return tok[1:-1].strip(), True
    return tok.strip('"'), False


def split_negations(query: str) -> tuple[str, list[Negation]]:
    """(the query without its negations, the negations)."""
    toks = [(m.start(), m.end(), m.group()) for m in _TOKEN.finditer(query)]
    keep: list[int] = []  # indexes of tokens that stay in the query
    negs: list[Negation] = []
    i = 0
    while i < len(toks):
        start, end, tok = toks[i]
        word = tok.lower().rstrip(_TRAIL)
        if tok.startswith("-") and len(tok) > 1 and tok[1] not in "-":
            term, quoted = _unquote(tok[1:])
            first, last = i, i
        elif word in TRIGGERS:
            j = i + 1
            while j < len(toks) and toks[j][2].lower() in _SKIP:
                j += 1
            if j >= len(toks) or toks[j][2].lower().rstrip(_TRAIL) in TRIGGERS | OR_WORDS:
                keep.append(i)  # nothing to negate: leave the word alone
                i += 1
                continue
            term, quoted = _unquote(toks[j][2])
            first, last = i, j
        else:
            keep.append(i)
            i += 1
            continue
        terms = [(term, quoted)]
        while (not tok.startswith("-") and last + 2 < len(toks)       # "no sunglasses or hats", not "-a or b"
               and toks[last + 1][2].lower() in OR_WORDS):
            last += 2
            terms.append(_unquote(toks[last][2]))
        if keep and keep[-1] == first - 1 and toks[keep[-1]][2].lower() in _JOINERS:
            first = keep.pop()
        source = query[toks[first][0]:toks[last][1]]
        negs += [Negation(t, q, source) for t, q in terms if t]
        i = last + 1
    return " ".join(toks[k][2] for k in keep), negs
