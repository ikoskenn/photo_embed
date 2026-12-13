"""Running a search from a Query (see query.py; typed queries are turned into one by interpret.py).

The hard conditions in `where` decide which photos can appear. The ranking:

- **Codes** (a top-level `text` condition: sail numbers, "quoted text"): only
  photos with all the tokens, those where the text is *visible* (OCR/tags) first,
  then those matching only through a folder name; exact matches before numbers
  found inside a slightly longer one ("30587" in OCR'd "030587": see
  Store.number_variants); then by how many other query words match; then by
  similarity. A NOT on text matches exactly. If no photo has the text, the codes are
  dropped and the visual matches shown, with a note.
- **Boost words** in folder, place or tag names put those photos first.
- Otherwise **similarity** to `visual`; a query without one (e.g. only a date)
  lists photos in chronological order.

A `looks_like` condition is a guess from the picture: a photo looks like
"sunglasses" when "<visual> with sunglasses" fits it better than "<visual>"
alone (or not much worse, see VISUAL_NOT_MARGIN). Unlike a raw similarity
score, this difference has a natural zero, so one cut-off works for rare things
(sunglasses) and common ones (people). Photos left out by a not-looks-like are
returned separately so the user can see what the guess removed.

Each result gets a few hints of what matched (`Hit.why`): text in the photo,
a tag or caption, a folder name, the place, or which visual alternative fitted
best. Hints that would be the same for every result (the date filter) are left out.

A `near` condition without a radius takes the smallest of NEAR_RADII_KM that
leaves some photos (with the other conditions); each result then carries its
distance from the place.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date

import os
import re

import numpy as np

from . import facets, themes
from .facets import Refine
from .geo import distance_km
from .interpret import STOPWORDS, interpret
from .ocr import normalize
from .query import All, Any, Camera, Cond, Date, LooksLike, Name, Near, Not, Person, Query, Text, walk
from .store import GUESS_WINDOW_H, Hit, Store

# Hide a photo when "<query> with <thing>" scores at least this much higher than "<query>".
# Slightly below zero: small things (sailors in a distant boat) raise the score only a little.
# Tuned by eye on a family library: sunglasses, hats, people, wine.
VISUAL_NOT_MARGIN = -0.005
HIDDEN_SHOWN = 60  # visually hidden photos returned for review
NEAR_RADII_KM = (10, 20, 30, 50, 75, 100, 150, 200)  # "near Inkoo": the first that finds photos


@dataclass
class NearMatch:
    mask: np.ndarray      # photos passing
    radius: float         # km used
    km: np.ndarray        # distance per photo (GPS or guessed; NaN: unknown)
    named: np.ndarray     # without a location, but a folder or tag name matches
    guessed: np.ndarray   # passing by a location guessed from a photo taken close in time
    unknown: np.ndarray   # location unknown (passing only when the condition includes them)


UNLOCATED_PENALTY = 0.01  # photos of unknown location rank this much lower (cosine) in a place search


@dataclass
class NegationResult:
    term: str
    source: str   # the part of the query it came from (the UI removes it to undo)
    kind: str     # text | name | visual | other | ignored
    removed: int = 0
    meaning: str | None = None  # English translation of a Finnish/Swedish term, or the name forms matched


@dataclass
class SearchResult:
    hits: list[Hit]
    note: str | None = None
    date_label: str | None = None      # how the date part was understood
    camera_label: str | None = None    # camera filter, e.g. "Canon EOS R5"
    undated_excluded: int = 0          # photos left out of a date search because they have no date
    semantic_text: str | None = None   # what the embedding searched for (dates removed, translated)
    mode: str = "similarity"           # text | boosted | similarity | dates
    negations: list[NegationResult] = field(default_factory=list)
    hidden: list[Hit] = field(default_factory=list)  # photos a visual NOT left out, best matches first
    hidden_total: int = 0
    query: Query | None = None         # what was searched
    near: dict | None = None           # {"place", "label", "radius_km", "found", "no_location"}
    people: list[dict] = field(default_factory=list)  # person filters: {"names", "match", "found", "source"}
    facets: dict | None = None         # who / when / where / folder of the results (facets.compute)
    refine: Refine | None = None       # what was picked from them
    event: dict | None = None          # when looking at one event or trip: {"id", "label", "description"}


def _snippet(text: str, wanted: set[str], width: int = 6) -> str:
    """The tokens around the first matching token."""
    toks = text.split()
    for i, t in enumerate(toks):
        if t in wanted:
            lo = max(0, i - width // 2)
            part = toks[lo:lo + width]
            return ("… " if lo > 0 else "") + " ".join(part) + (" …" if lo + width < len(toks) else "")
    return " ".join(toks[:width])


def _snippets(text: str, groups: list[list[str]], width: int = 6) -> str:
    """Pieces of text around each group's tokens ("… 263 EAS 583 MIFIN … FIN ST 2716 Q MIT …")."""
    toks = text.split()
    spans: list[tuple[int, int]] = []
    for group in groups:
        at = next((i for i, t in enumerate(toks) if t in group), None)
        if at is not None:
            lo = max(0, at - width // 2)
            spans.append((lo, min(len(toks), lo + width)))
    spans.sort()
    merged: list[list[int]] = []
    for a, b in spans:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    if not merged:
        return " ".join(toks[:width])
    out = " … ".join(" ".join(toks[a:b]) for a, b in merged)
    return ("… " if merged[0][0] > 0 else "") + out + (" …" if merged[-1][1] < len(toks) else "")


def date_mask(taken: np.ndarray, ranges: list[tuple[str, str]], every: list[dict] = ()) -> np.ndarray:
    """Boolean mask over images whose capture date falls in any of the [from, to) ranges, or in
    one of the `every` months (of any year, or of the years given)."""
    mask = np.zeros(len(taken), dtype=bool)
    dated = taken != ""
    for a, b in ranges:
        mask |= dated & (taken >= a) & (taken < b)
    if every:
        month = np.array([int(t[5:7]) if len(t) >= 7 else 0 for t in taken])
        year = np.array([int(t[:4]) if len(t) >= 4 else 0 for t in taken])
        for e in every:
            m = dated & np.isin(month, e.get("months") or [])
            if e.get("years"):
                m &= (year >= e["years"][0]) & (year <= e["years"][1])
            mask |= m
    return mask


class _Conditions:
    """Evaluates conditions to boolean masks over the visible photos."""

    def __init__(self, store: Store, embedder, mat: np.ndarray, ids: np.ndarray, taken: np.ndarray,
                 scores: np.ndarray | None, visual: list[str], template: str | None,
                 forms: dict[str, list[str]] | None = None, aliases: dict[int, int] | None = None):
        self.forms = forms or {}
        self.aliases = aliases or {}  # an identical copy left out -> the photo shown for it
        self.store, self.embedder, self.mat, self.ids, self.taken = store, embedder, mat, ids, taken
        self.scores, self.visual, self.template = scores, visual, template
        self.camera_names: list[str] = []
        self._base: np.ndarray | None = None

    def _embed(self, text: str) -> np.ndarray:
        if self.template:
            text = self.template.format(text)
        return self.embedder.embed_texts([text])[0].astype(np.float32)

    def near(self, c: Near, base: np.ndarray) -> NearMatch:
        lat, lon = self.store.coordinates(self.ids)
        located = ~np.isnan(lat)
        guesses = self.store.guessed_positions()
        if guesses:
            g = np.array([guesses.get(int(i), (np.nan, np.nan, 0))[:2] for i in self.ids], dtype=np.float64)
            guess = ~located & ~np.isnan(g[:, 0])
            lat, lon = np.where(guess, g[:, 0], lat), np.where(guess, g[:, 1], lon)
        else:
            guess = np.zeros(len(self.ids), dtype=bool)
        known = located | guess
        km = np.full(len(self.ids), np.nan)
        km[known] = distance_km(lat[known], lon[known], c.lat, c.lon)
        named = ~known & self._ids(i for i, (tags, names) in self.store.word_matches(c.names).items()
                                   if set(c.names) & set(f"{tags} {names}".split()))
        unknown = ~known & ~named
        radii = [c.radius_km] if c.radius_km else list(NEAR_RADII_KM)
        for radius in radii:  # the radius is chosen by the photos known to be there
            mask = (known & (km <= radius)) | named
            if (mask & base).any():
                break
        if c.unlocated:
            mask = mask | unknown
        return NearMatch(mask, radius, km, named, guess & mask, unknown)

    def _ids(self, found) -> np.ndarray:
        """Rows of these image ids; a match in a copy (its folder name, say) counts for the photo shown."""
        return np.isin(self.ids, [self.aliases.get(i, i) for i in found])

    def mask(self, c: Cond) -> np.ndarray:
        if isinstance(c, All):
            out = np.ones(len(self.ids), dtype=bool)
            for item in c.items:
                out &= self.mask(item)
            return out
        if isinstance(c, Any):
            out = np.zeros(len(self.ids), dtype=bool)
            for item in c.items:
                out |= self.mask(item)
            return out
        if isinstance(c, Not):
            if isinstance(c.item, Text):  # leave out only what was asked: exact numbers
                return ~self._ids(self.store.text_matches(c.item.tokens, soft=False))
            return ~self.mask(c.item)
        if isinstance(c, Date):
            return date_mask(self.taken, c.ranges, c.every)
        if isinstance(c, Camera):
            found, names = self.store.camera_ids(c.match)
            self.camera_names += names
            return self._ids(found)
        if isinstance(c, Text):
            return self._ids(self.store.text_matches(c.tokens))
        if isinstance(c, Name):  # every word, or another form of it ("Espoossa" ~ ESPOO)
            alts = [{w, *self.forms.get(w, [])} for w in c.words]
            return self._ids(i for i, (tags, names) in self.store.word_matches(sorted(set().union(*alts))).items()
                             if all(a & set(f"{tags} {names}".split()) for a in alts))
        if isinstance(c, Person):
            extra = None
            if c.probable:
                from .people import probable

                extra = probable(self.store).by_person
            return self._ids(self.store.images_with_people(c.id_groups(), c.match, extra))
        if isinstance(c, Near):  # nested (e.g. under not): a fixed radius
            return self.near(c, np.ones(len(self.ids), dtype=bool))[0]
        if isinstance(c, LooksLike):
            # "girl" vs "girl with sunglasses": which one fits each photo better?
            if self._base is None:
                self._base = self.scores if self.scores is not None else self.mat @ self._embed("a photo")
            with_it = np.max([self.mat @ self._embed(f"{v} with {c.text}") for v in self.visual or ["a photo"]], axis=0)
            return with_it - self._base >= VISUAL_NOT_MARGIN
        raise ValueError(f"unknown condition {type(c).__name__}")


def _probable_rows(store: Store, meta: list, person_ids: list[int]) -> dict[int, np.ndarray]:
    """Rows (of `meta`) of the photos these people are probably in, not named yet."""
    if not person_ids:
        return {}
    from .people import probable

    by_person = probable(store).by_person
    wanted = {h for pid in person_ids for h in by_person.get(pid, ())}
    if not wanted:
        return {}
    row_of = {m[0]: i for i, m in enumerate(meta)}
    rows_of_hash: dict[str, list[int]] = {}
    for iid, h in store.conn.execute("SELECT id, content_hash FROM images WHERE content_hash IS NOT NULL"):
        if h in wanted and iid in row_of:
            rows_of_hash.setdefault(h, []).append(row_of[iid])
    return {pid: np.array([r for h in by_person.get(pid, ()) for r in rows_of_hash.get(h, ())], dtype=np.int64)
            for pid in person_ids}


MAX_HINTS = 4
_HINT_ORDER = ("person", "text", "tag", "folder", "place", "visual")


def _add_hints(store: Store, q: Query, hits: list[Hit], code_alternatives: list[list[list[str]]],
               visual: list[str], alt_scores: np.ndarray | None, row_of: dict, near: bool,
               picked: tuple = (), probable: bool = False) -> None:
    """Fill `Hit.why`: what in each photo matched the query."""
    if not hits:
        return
    texts = store.match_texts([h.image_id for h in hits])
    negated = {id(x) for n in walk(q.where) if isinstance(n, Not) for x in walk(n.item)}
    wanted = [pid for c in walk(q.where) if isinstance(c, Person) and id(c) not in negated for pid in c.person_ids]
    wanted += [pid for pid in picked if pid not in wanted]          # picked in the filter
    people = store.people_in_images([h.image_id for h in hits]) if wanted else {}
    maybe: dict[int, list[tuple[int, str]]] = {}   # image id -> people it probably shows (not named yet)
    if wanted and (any(isinstance(c, Person) and c.probable for c in walk(q.where)) or picked and probable):
        from .people import probable

        guess = probable(store).by_hash
        names = dict(store.person_names())
        for iid, h in store.content_hashes([x.image_id for x in hits]).items():
            sure = {p for p, _ in people.get(iid, [])}
            maybe[iid] = [(p, names[p]) for p in guess.get(h, {}) if p not in sure and p in names]
    codes = [toks for alts in code_alternatives for toks in alts]
    variants = {t: set(store.text_variants(t)) for toks in codes for t in toks}
    words = [w for w in dict.fromkeys(q.boost) if len(w) >= 2 and w not in STOPWORDS]
    for h in hits:
        ocr, notes, folders, places, label = texts.get(h.image_id, ("",) * 5)
        found: dict[str, list[str]] = {}  # kind -> matched words

        def add(kind: str, toks) -> None:
            found.setdefault(kind, [])
            found[kind] += [t for t in toks if t not in found[kind]]

        ocr_t, notes_t, folder_t, place_t = (set(x.split()) for x in (ocr, notes, folders, places))
        in_ocr: list[list[str]] = []
        for toks in codes:  # sail numbers, "quoted text": where they are visible first
            for kind, have in (("text", ocr_t), ("tag", notes_t), ("folder", folder_t)):
                # each token as typed, or the longer number it was found in ("30587" -> "030587")
                seen = [t if t in have else next(iter(sorted(variants.get(t, set()) & have)), None) for t in toks]
                if all(seen):
                    add(kind, seen)
                    if kind == "text":
                        in_ocr.append(seen)
                    break
        if "text" in found:  # the other words of the query in the same text: "FIN" (or "MITFIN") by the number
            add("text", sorted(f for w in words for f in {w, *q.forms.get(w, [])} & ocr_t))
        for w in words:
            forms = {w, *q.forms.get(w, [])}
            for kind, have in (("tag", notes_t), ("folder", folder_t), ("place", place_t)):
                if kind == "place" and w in q.not_places:
                    continue
                if forms & have:
                    add(kind, sorted(forms & have))
                    break
        why = []
        for kind in _HINT_ORDER:
            if kind == "person":
                here = [(p, n) for p, n in people.get(h.image_id, [])] + [(p, f"{n}?") for p, n in maybe.get(h.image_id, [])]
                if here:  # the people searched for first, then the others named in the photo; "Venla?": probably
                    here = sorted(here, key=lambda p: p[0] not in wanted)
                    shown = [n for _, n in here]
                    hint = dict(kind="person", text=", ".join(shown[:4]) + (f" +{len(shown) - 4}" if len(shown) > 4 else ""),
                                match=[n for p, n in here if p in wanted])
                    if maybe.get(h.image_id):
                        hint["title"] = "a name with ? is a guess: a very similar face, not named yet"
                    why.append(hint)
                continue
            if kind == "visual":
                if alt_scores is not None and h.image_id in row_of:
                    best = visual[int(np.argmax(alt_scores[row_of[h.image_id]]))]
                    why.append(dict(kind="visual", text=best, match=[]))
                continue
            if kind == "place" and (near or kind in found) and label:
                short = label.split(",")[0]
                why.append(dict(kind="place", text=short + (f" · {h.km:g} km" if h.km is not None else ""),
                                title=label, match=found.get("place", [])))
                continue
            if kind not in found:
                continue
            match = found[kind]
            if kind == "text":
                why.append(dict(kind=kind, text=_snippets(ocr, in_ocr), match=match))
            elif kind == "tag":
                why.append(dict(kind=kind, text=_snippet(notes, set(match)).lower(), match=match))
            elif kind == "folder":
                parts = re.split(r"[\\/]", os.path.dirname(h.path))
                name = next((p for p in reversed(parts) if set(normalize(p).split()) & set(match)), None)
                why.append(dict(kind=kind, text=name or " ".join(match).lower(), match=match))
        h.why = why[:MAX_HINTS]


def run_search(store: Store, embedder, query: str, k: int, *, lang: str | None = None, text_only: bool = False,
               use_dates: bool = True, template: str | None = None, today: date | None = None,
               probable: bool = False, refine: Refine | None = None, unlocated: bool = False) -> SearchResult:
    q = interpret(query, store, lang=lang, text_only=text_only, use_dates=use_dates, today=today, probable=probable,
                  unlocated=unlocated)
    return execute(store, embedder, q, k, template=template, refine=refine, probable=probable)


def execute(store: Store, embedder, q: Query, k: int, *, template: str | None = None,
            refine: Refine | None = None, probable: bool = False) -> SearchResult:
    """`probable`: people picked in `refine` also count where they are probably (not named yet)."""
    mat, meta, taken = store.visible(embedder.key)
    aliases = store.copy_aliases(embedder.key)
    result = SearchResult(hits=[], query=q, refine=refine or None)
    result.negations = [NegationResult(i.term, i.source, "ignored") for i in q.ignored if i.what == "not"]
    if not meta:
        result.note = "the index is empty (or was built with a different model)"
        return result
    ids = np.array([m[0] for m in meta])
    notes: list[str] = [f"{i.reason}: “{i.source}”" for i in q.ignored if i.what != "not"]

    scores = alt_scores = None
    visual = (q.visual.alternatives or [q.visual.text]) if q.visual else []
    if visual:
        texts = [template.format(v) for v in visual] if template else visual
        result.semantic_text = " / ".join(texts)
        sims = mat @ embedder.embed_texts(texts).astype(np.float32).T
        scores = np.max(sims, axis=1)  # best alternative
        alt_scores = sims if len(visual) > 1 else None
    conds = _Conditions(store, embedder, mat, ids, taken, scores, visual, template, q.forms, aliases)

    def forms(w: str) -> set[str]:
        return {w, *q.forms.get(w, [])}

    # Top-level codes ("2716", "583 or 947") decide the ranking (below); every other condition filters.
    top = q.where.items
    code_conds = [c for c in top if isinstance(c, Text)
                  or (isinstance(c, Any) and c.items and all(isinstance(i, Text) for i in c.items))]
    alternatives = [[c.tokens] if isinstance(c, Text) else [i.tokens for i in c.items] for c in code_conds]
    required = [t for alts in alternatives for toks in alts for t in toks]
    code_label = " ".join(" ".join(alts[0]) if len(alts) == 1 else "(" + " or ".join(" ".join(t) for t in alts) + ")"
                          for alts in alternatives)
    filters = [c for c in top if not any(c is cc for cc in code_conds)]
    guessed = [isinstance(c, Not) and isinstance(c.item, LooksLike) for c in filters]
    masks = [None if isinstance(c, Near) else conds.mask(c) for c in filters]
    km = None
    near_match: NearMatch | None = None
    for n, c in enumerate(filters):  # the radius is chosen so that something passes the other conditions
        if isinstance(c, Near):
            base = np.ones(len(meta), dtype=bool)
            for m, g in zip(masks, guessed):
                if m is not None and not g:
                    base &= m
            nm = conds.near(c, base)
            masks[n], radius, km, named = nm.mask, nm.radius, nm.km, nm.named
            near_match = nm
            no_location = int((nm.unknown & base).sum())
            within = masks[n] & base & ~nm.unknown
            n_guessed = int((nm.guessed & base).sum())
            result.near = dict(place=c.place, label=c.label, radius_km=radius, found=int(within.sum()),
                               no_location=no_location, guessed=n_guessed, unlocated=c.unlocated, source=c.source)
            if within.any():
                msg = f"{int(within.sum())} photo(s) within {radius:g} km of {c.place}"
                extra = []
                if (named & base).any():
                    extra.append(f"{int((named & base).sum())} without GPS, by folder or tag name")
                if n_guessed:
                    extra.append(f"{n_guessed} placed by a photo taken within {GUESS_WINDOW_H} h or on the same trip")
                if extra:
                    msg += f" (incl. {'; '.join(extra)})"
            else:
                msg = f"no photos within {radius:g} km of {c.place}"
            if no_location:
                msg += (f"; and {no_location} photo(s) without location, ranked a little lower" if c.unlocated
                        else f"; {no_location} photo(s) without location not included")
            notes.append(msg)
    sure = np.ones(len(meta), dtype=bool)        # passes everything except the guesses
    for m, g in zip(masks, guessed):
        if not g:
            sure &= m
    finf = facets.info(store, meta, aliases)
    pt = themes.compute(store, embedder)
    if refine:  # picked from the facets
        picked = facets.mask(refine, finf, taken, _probable_rows(store, meta, refine.people) if probable else None)
        if refine.themes:
            picked &= themes.mask(pt, refine.themes, len(meta))
        sure &= picked
        for n, (c, m) in enumerate(zip(filters, masks)):
            if isinstance(c, Not):
                masks[n] = m | ~picked  # count only what a NOT left out of the refined photos
    allowed = sure.copy()
    for m, g in zip(masks, guessed):
        if g:
            allowed &= m
    # Facets describe every photo passing the conditions; a search only by looks matches every photo,
    # so then they describe the results shown (also after picking from them).
    narrowed = any(not isinstance(c, Not) for c in filters) or (scores is None and bool(refine))

    running = np.ones(len(meta), dtype=bool)
    for c, m in zip(filters, masks):
        if isinstance(c, Date):
            running &= m
            result.date_label = c.label
            result.undated_excluded = int((taken == "").sum())
            notes.append(f"{int(running.sum())} photos from {c.label}")
        elif isinstance(c, Person):
            sure_only = running & conds.mask(replace(c, probable=False)) if c.probable else None
            running &= m
            joined = c.label()
            found = int(running.sum())
            extra = found - int(sure_only.sum()) if sure_only is not None else 0
            result.people.append(dict(names=c.names, match=c.match, label=joined, found=found, source=c.source,
                                      probable=c.probable, probable_found=extra))
            msg = (f"{found} photo(s) with {joined}" if found else f"no photos with {joined} (named on the People page)")
            notes.append(msg + (f" (incl. {extra} probably, not named yet)" if c.probable and found else ""))
        elif isinstance(c, Camera) or (isinstance(c, Any) and c.items and all(isinstance(i, Camera) for i in c.items)):
            running &= m
            matches = [i.match for i in ([c] if isinstance(c, Camera) else c.items)]
            names = list(dict.fromkeys(conds.camera_names))
            result.camera_label = ", ".join(names) or " / ".join(matches)
            notes.append(f"{int(running.sum())} photos taken with {result.camera_label}" if names
                         else f"no photos taken with a camera matching “{' / '.join(matches)}”")

    negations: list[tuple[NegationResult, np.ndarray]] = []  # with the photos only it left out
    for n, (c, m) in enumerate(zip(filters, masks)):
        if not isinstance(c, Not):
            continue
        others = np.ones(len(meta), dtype=bool)
        for j, other in enumerate(masks):
            if j != n:
                others &= other
        item = c.item
        kind = {Text: "text", Name: "name", LooksLike: "visual", Person: "person"}.get(type(item), "other")
        term = getattr(item, "term", None) or " ".join(getattr(item, "tokens", None) or
                                                       getattr(item, "words", None) or [c.source or "…"]).lower()
        res = NegationResult(term, c.source or "", kind)
        if isinstance(item, LooksLike) and item.text != item.term.lower():
            res.meaning = item.text
        elif isinstance(item, Name) and any(w in q.forms for w in item.words):  # "Espoossa" -> espoo
            res.meaning = " ".join("/".join(q.forms.get(w, [w])) for w in item.words).lower()
        elif isinstance(item, Person) and item.names != [item.term]:  # "Venlaa" -> Venla
            res.meaning = item.label()
        negations.append((res, (sure if kind == "visual" else others) & ~m))  # a guess counts all it hid
    result.negations = [r for r, _ in negations] + result.negations

    lower = (near_match.unknown if near_match is not None and result.near and result.near["unlocated"]
             else np.zeros(len(meta), dtype=bool))  # photos of unknown location rank a little lower

    def score(i: int) -> float:
        return float(scores[i]) - (UNLOCATED_PENALTY if lower[i] else 0.0) if scores is not None else 0.0

    def hit(i: int, text: str | None = None) -> Hit:
        d = None if km is None or np.isnan(km[i]) else round(float(km[i]), 1)
        located = None
        if near_match is not None:
            located = ("guessed" if near_match.guessed[i] else "unknown" if near_match.unknown[i]
                       else "gps" if d is not None else None)
        return Hit(*meta[i], score=score(i), text=text, km=d, located=located)

    def finish(hits: list[Hit], relevant: np.ndarray | None = None, pool: np.ndarray | None = None) -> SearchResult:
        """Report only left-out photos that would have been among these results."""
        if pool is None and narrowed:
            pool = np.flatnonzero(allowed)
        if pool is not None:
            result.facets = facets.compute(pool, finf, taken, "matching", refine.events if refine else (),
                                           refine.people if refine else ())
            result.facets["themes"] = themes.counts(pt, pool)
            if refine:
                notes.append(f"{len(pool)} of them as picked below" if notes else f"{len(pool)} photo(s)")
        else:
            shown_rows = np.array([row_of[h.image_id] for h in hits], dtype=np.int64)
            result.facets = facets.compute(shown_rows, finf, taken, "shown", refine.events if refine else (),
                                           refine.people if refine else ())
            result.facets["themes"] = themes.counts(pt, shown_rows)
        if refine and len(refine.events) == 1 and refine.events[0] in finf.events.by_id:
            u = finf.events.by_id[refine.events[0]]
            th, _ = themes.event_themes(pt, u.image_ids)
            result.event = dict(id=u.id, label=u.label(), description=themes.describe(u, th, pt))
        if relevant is None:
            relevant = np.ones(len(meta), dtype=bool)
            if scores is not None and len(hits) >= k:  # below the last result: would not have been shown
                relevant = scores >= min(h.score for h in hits)
        for res, out in negations:
            res.removed = int((out & relevant).sum()) if res.kind == "visual" else int(out.sum())
        order = np.flatnonzero(sure & ~allowed & relevant)
        if scores is not None:
            order = order[np.argsort(-scores[order])]
        result.hidden_total = len(order)
        result.hidden = [hit(int(i)) for i in order[:HIDDEN_SHOWN]]
        for res in result.negations:
            if res.kind not in ("ignored", "other"):
                what = {"text": "with text", "name": "in", "visual": "that seem to show", "person": "with"}[res.kind]
                label = f"“{res.meaning or res.term}”"
                if res.kind == "person":
                    label = res.meaning or res.term
                if res.kind == "name":  # "in “Espoossa” (espoo)"
                    label = f"“{res.term}”" + (f" ({res.meaning})" if res.meaning else "")
                notes.append(f"{res.removed} photo(s) {what} {label} left out")
        result.hits = hits
        _add_hints(store, q, hits + result.hidden, alternatives, visual, alt_scores, row_of,
                   result.near is not None, tuple(refine.people) if refine else (), probable)
        result.note = "; ".join(notes) or None
        return result

    row_of = {m[0]: i for i, m in enumerate(meta)}
    row_of.update({c: row_of[r] for c, r in aliases.items() if r in row_of})  # copies: the photo shown
    ranked: list[tuple] = []  # (sort key, row, snippet)

    def once(ranked: list[tuple]) -> list[tuple]:
        """Sorted, each photo once (a copy may have matched as well)."""
        seen: set[int] = set()
        return [r for r in sorted(ranked, key=lambda r: r[0]) if not (r[1] in seen or seen.add(r[1]))]
    optional = q.boost

    if required:
        matches: dict[int, tuple[str, str, str]] = {}  # photos with every code (one of each OR group)
        for n, alts in enumerate(alternatives):
            found: dict[int, tuple[str, str, str]] = {}
            for toks in alts:
                found.update(store.text_matches(toks))
            matches = found if n == 0 else {i: v for i, v in matches.items() if i in found}
        variants = {t: set(store.text_variants(t)) for t in required}
        soft_seen: list[str] = []
        for image_id, (ocr, tags, folders) in matches.items():
            i = row_of.get(image_id)
            if i is None or not allowed[i]:
                continue
            shown = set(ocr.split()) | set(tags.split())
            exact = all(any(all(t in shown for t in toks) for toks in alts) for alts in alternatives)
            visible = exact or all(any(all(t in shown or variants.get(t, set()) & shown for t in toks) for toks in alts)
                                   for alts in alternatives)
            if visible and not exact:
                soft_seen += [v for t in required for v in variants.get(t, set()) & shown if v not in soft_seen]
            bonus = sum(bool(forms(t) & (shown | set(folders.split()))) for t in optional)
            wanted = (set(required) | {f for t in optional for f in forms(t)}
                      | {v for t in required for v in variants.get(t, set())})
            text = _snippet(" ".join(x for x in (tags, ocr) if x), wanted) if visible else None
            ranked.append(((not visible, not exact, -bonus, -score(i)), i, text))
        if ranked:
            ranked = once(ranked)
            n_visible = sum(1 for key, _, _ in ranked if not key[0])
            n_soft = sum(1 for key, _, _ in ranked if not key[0] and key[1])
            msg = f"{n_visible} photo(s) with text {code_label}"
            if n_soft:
                msg += (f" ({n_soft} of them inside a longer number: "
                        f"{', '.join(soft_seen[:3])}{'…' if len(soft_seen) > 3 else ''})")
            if len(ranked) > n_visible:
                msg += f", {len(ranked) - n_visible} more in folders named so"
            notes.append(msg)
            result.mode = "text"
            return finish([hit(i, text) for _, i, text in ranked[:k]], conds._ids(matches),
                          np.array([i for _, i, _ in ranked], dtype=np.int64))
        if scores is None:
            notes.append(f"no photos with text {code_label}")
            result.mode = "text"
            return finish([], conds._ids(matches), np.zeros(0, dtype=np.int64))
        notes.append(f"no photos with text {code_label}; showing visual matches")

    words = [w for w in optional if len(w) >= 3 and w not in STOPWORDS]
    if words and scores is not None and not required:
        matched: set[str] = set()
        every = set().union(*(forms(w) for w in words))
        for image_id, (tags, folders, places) in store.name_matches(sorted(every)).items():
            i = row_of.get(image_id)
            if i is None or not allowed[i]:
                continue
            toks, place_toks = set(tags.split()) | set(folders.split()), set(places.split())
            found = [w for w in words if forms(w) & (toks if w in q.not_places else toks | place_toks)]
            if found:
                matched.update(found)
                text = _snippet(tags, every) if every & set(tags.split()) else None
                ranked.append(((-len(found), -score(i)), i, text))
        if ranked:
            ranked = once(ranked)
            shown = ", ".join(w.lower() + (f" ({'/'.join(q.forms[w]).lower()})" if w in q.forms else "")
                              for w in words if w in matched)
            notes.append(f"{len(ranked)} photo(s) with “{shown}” in folder, place or tag names first")
            result.mode = "boosted"

    first = {i for _, i, _ in ranked}
    hits = [hit(i, text) for _, i, text in ranked[:k]]
    if len(hits) < k:
        candidates = np.flatnonzero(allowed)
        if scores is not None and q.order == "relevance":
            order = candidates[np.argsort(-(scores[candidates] - UNLOCATED_PENALTY * lower[candidates]))]
            if result.mode != "boosted":
                result.mode = "similarity"
        else:  # no visual part (e.g. only a date): chronological
            order = candidates[np.argsort(taken[candidates], kind="stable")]
            order = order[np.argsort(lower[order], kind="stable")]  # unknown locations after the rest
            result.mode = "dates"
        for i in order:
            if i in first:
                continue
            hits.append(hit(int(i)))
            if len(hits) >= k:
                break
    return finish(hits)
