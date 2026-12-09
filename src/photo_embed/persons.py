"""Finding the names of people (named on the People page) in a query.

    "Venla purjehtimassa"        -> person Venla, rest "purjehtimassa"
    "Venlan ja Kaisun kanssa"    -> Venla and Kaisu (both in the photo)
    "Venla or Kaisu at the beach" -> Venla or Kaisu
    "Sakari Kauston"             -> the full name, last word inflected

Only names the user has given count, so word forms can be matched generously:
a word matches a name if it is the name, Voikko's base form of it, or one of
the rule-based base forms ("Kaisun" -> Kaisu, even if Voikko doesn't know the
name), or the English/Swedish possessive ("Venla's", "Venlas"). A first name
alone matches everyone with that first name. A lowercase word that is also
an ordinary word ("onni" = happiness, "kirsi" = frost) needs a capital to
count as a name.

Groups given on the People page ("purjehdus", "family") work like a name that fits all their people
(any of them), but only with a capital: "Purjehdus", "Futiksen kanssa". Group labels are often
ordinary words, and in lowercase they keep their ordinary meaning ("purjehdus" = sailing, seen in
the picture).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from . import morph
from .ocr import normalize

AND_WORDS = {"and", "&", "ja", "och", "with", "kanssa", "med", "+"}
OR_WORDS = {"or", "tai", "eller"}
WITH_BEFORE = {"with", "med"}       # "with Venla"
WITH_AFTER = {"kanssa"}             # "Venlan kanssa"
_NAME_CLASSES = {"etunimi", "sukunimi", "paikannimi", "nimi"}
_TOKEN = re.compile(r"[^\s,]+")


@dataclass
class FoundPeople:
    person_ids: list[int]
    names: list[str]
    match: str          # all | any (of the groups)
    groups: list[list[int]]  # one per name typed: a first name may fit several people (any of them)
    source: str         # the part of the query (with "and", "kanssa"...)
    rest: str
    labels: list[str | None] | None = None  # per group: the People page group it came from, if one


def _key(word: str) -> str:
    return normalize(word).replace(" ", "")


def _join_glued(found: list[FoundPeople], cut: list[tuple[int, int]], glued: list[bool]):
    """Names typed next to each other all have to be there: "Venla Kaisu" is one group of both,
    but "Kaisu tai Venla Jarmo tai Marjo" is (Kaisu or Venla) and (Jarmo or Marjo), two groups."""
    out, spans = [], []
    for f, span, g in zip(found, cut, glued):
        prev = out[-1] if out else None
        if g and prev and prev.match == "all" and f.match == "all":
            prev.person_ids += [p for p in f.person_ids if p not in prev.person_ids]
            prev.names += [n for n in f.names if n not in prev.names]
            prev.labels = (prev.labels or [None] * (len(prev.groups))) + (f.labels or [None] * len(f.groups))
            prev.groups += f.groups
            prev.source += " " + f.source
            spans[-1] = (spans[-1][0], span[1])
        else:
            out.append(f)
            spans.append(span)
    return out, spans


class PersonNames:
    """The user's names, for matching query words."""

    def __init__(self, people: list[tuple[int, str]], spell=None, analyses=None, rules=None,
                 groups: dict[str, list[int]] | None = None):
        self.full: dict[tuple[str, ...], list[int]] = {}
        self.first: dict[str, list[int]] = {}
        self.name = dict(people)
        self.groups: dict[tuple[str, ...], tuple[str, list[int]]] = {}   # words -> (group, its people)
        for g, ids in (groups or {}).items():
            words = tuple(k for k in (_key(w) for w in g.split()) if k)
            ids = [p for p in ids if p in self.name]
            if words and ids:
                self.groups[words] = (g, ids)
        for pid, name in people:
            words = tuple(k for k in (_key(w) for w in name.split()) if k)
            if not words:
                continue
            self.full.setdefault(words, []).append(pid)
            self.first.setdefault(words[0], []).append(pid)
        self._analyses = analyses
        self._rules = rules

    @classmethod
    def load(cls, store) -> PersonNames:
        v = morph.voikko()
        return cls(store.person_names(), analyses=v.analyses if v else None, rules=morph.RuleLemmatizer(),
                   groups=store.group_members())

    def forms(self, word: str) -> set[str]:
        """Possible base forms of a typed word (as name keys)."""
        w = word.strip(".:;!?\"'()")
        out = {_key(w)}
        for suffix in ("'s", "’s", "'", "’"):
            if w.lower().endswith(suffix):
                out.add(_key(w[: -len(suffix)]))
        if w.lower().endswith("s") and len(w) > 3:
            out.add(_key(w[:-1]))                         # Swedish genitive: "Venlas"
        if self._analyses:
            out |= {_key(base) for _, base in self._analyses(w)}
        if self._rules:
            out |= {_key(base) for base in self._rules.lemmas(w)}
        return {k for k in out if k}

    def ordinary(self, word: str) -> bool:
        """Is this (lowercase) word also an ordinary word?"""
        if not self._analyses:
            return False
        return any(cls not in _NAME_CLASSES for cls, _ in self._analyses(word))

    def _match_at(self, toks: list[str], i: int) -> tuple[int, list[int], str | None] | None:
        """(number of words, person ids, group or None) of a name or group starting at word i."""
        def at(words) -> bool:
            n = len(words)
            return i + n <= len(toks) and all(_key(toks[i + j]) == words[j] for j in range(n - 1)) \
                and words[-1] in self.forms(toks[i + n - 1])

        for words, pids in sorted(self.full.items(), key=lambda kv: -len(kv[0])):
            if len(words) >= 2 and at(words):
                return len(words), pids, None
        tok = toks[i]
        capital = tok[:1].isupper()
        for words, (g, pids) in sorted(self.groups.items(), key=lambda kv: -len(kv[0])):
            if len(words) >= 2 and capital and at(words):
                return len(words), pids, g
        if tok[:1].islower() and self.ordinary(tok):
            return None
        forms = self.forms(tok)
        for k in forms:
            if k in self.first:
                return 1, self.first[k], None
            if (k,) in self.full:
                return 1, self.full[(k,)], None
        if capital:
            for k in forms:
                if (k,) in self.groups:
                    g, pids = self.groups[(k,)]
                    return 1, pids, g
        return None

    def find(self, text: str) -> list[FoundPeople]:
        """Groups of names next to each other ("Venla ja Kaisu"), each with the words joining them."""
        if not self.first:
            return []
        spans = [(m.start(), m.end(), m.group()) for m in _TOKEN.finditer(text)]
        toks = [t for _, _, t in spans]
        found: list[FoundPeople] = []
        i = 0
        cut: list[tuple[int, int]] = []
        glued: list[bool] = []  # follows the previous group with no word between ("Venla Kaisu")
        nxt_glued = False
        while i < len(toks):
            hit = self._match_at(toks, i)
            if not hit:
                i += 1
                nxt_glued = False
                continue
            start = i
            glued.append(nxt_glued)
            nxt_glued = False
            if start > 0 and toks[start - 1].lower() in WITH_BEFORE:
                start -= 1
            ids, groups, names, labels, any_of = [], [], [], [], False
            j = i
            while True:
                n, pids, label = hit
                ids += [p for p in pids if p not in ids]
                groups.append(list(pids))
                labels.append(label)
                names.append(" ".join(toks[j:j + n]))
                j += n
                if j < len(toks) and toks[j].lower() in WITH_AFTER:
                    j += 1
                if j + 1 < len(toks) and toks[j].lower() in AND_WORDS | OR_WORDS:
                    nxt = self._match_at(toks, j + 1)
                    if nxt:
                        any_of |= toks[j].lower() in OR_WORDS
                        j += 1
                        hit = nxt
                        continue
                if j < len(toks) and self._match_at(toks, j):  # "Venla Kaisu": both
                    nxt_glued = True                         # (a group of its own, joined below)
                break
            a, b = spans[start][0], spans[j - 1][1]
            found.append(FoundPeople(ids, [self.name[p] for p in ids], "any" if any_of else "all", groups,
                                     text[a:b], "", labels if any(labels) else None))
            cut.append((a, b))
            i = j
        found, cut = _join_glued(found, cut, glued)
        for f in found:  # "Venla ja Purjehdus": someone from the group other than Venla
            if f.match == "all" and f.labels:
                named = {g[0] for g, lb in zip(f.groups, f.labels) if not lb and len(g) == 1}
                f.groups = [[p for p in g if p not in named] or g if lb else g for g, lb in zip(f.groups, f.labels)]
        rest = text
        for a, b in reversed(cut):
            rest = rest[:a] + " " + rest[b:]
        rest = re.sub(r"\s+", " ", rest).strip()
        for f in found:
            f.rest = rest
        return found
