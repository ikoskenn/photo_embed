"""The search format: the fixed link between what the user typed and what is searched.

    text query --interpret.py--> Query --search.py--> results

Anything that understands queries (the rule parser now; maybe a small local
language model, saved searches or chip editing later) produces a Query, and the
search runs only from a Query. It has three parts:

- `visual`: what to rank by (embedding similarity), in English; with
  `alternatives` ("sunset boats" / "sunset ships"), the best-matching one counts;
- `where`: hard conditions, a tree of all / any / not over condition types;
- `boost`: words that put photos with them in folder, place or tag names first;
  `not_places` lists those typed as ordinary words (lowercase, not a known place
  name: "kids in a box"), which match folder and tag names but not place names.

`forms` maps a query word to other words in folder, place and tag names that
are forms of it ("ESPOOSSA": ["ESPOO", "ESPOON"]; found with morph.py). Name
conditions and boost words also match these.

Condition types (each knows its `source`: the part of the query it came from):

    date        capture date in one of the [from, to) ranges, or in one of the
                `every` months of any year ({"months": [10], "years": [2020, 2026] or null})
    camera      camera or lens name matches (from the start of a word)
    text        all tokens appear in the photo's OCR text, tags or folder names
    name        all words appear in folder, place or tag names
    looks_like  the picture seems to show it: "<visual> with <text>" fits better
                than "<visual>" alone (a guess)
    near        taken within `radius_km` of a place (GPS); photos without GPS
                match by `names` in folder or tag names. No radius: the smallest
                of search.NEAR_RADII_KM that finds photos
    person      faces named on the People page (only faces the user named). Each
                name typed is a group of person ids (a first name may fit several
                people: any of them); `match` "all": a person of every group in
                the photo, "any": a person of some group. `probable`: also unnamed
                faces that very closely match them (people.PROBABLY_SIM).
                `labels`: per group, the People page group it stands for
                ("Purjehdus" typed: its people), for display

A new data source is a new condition type here, a rule in interpret.py and a
case in search.py.

The JSON form (`to_json` / `from_json`) is versioned:

    {"v": 1, "visual": {"text": "girl", "original": "tyttö"}, "order": "relevance",
     "where": {"type": "all", "items": [
        {"type": "date", "ranges": [["2025-06-01", "2025-09-01"]], "label": "summer 2025"},
        {"type": "not", "item": {"type": "looks_like", "text": "sunglasses", "term": "aurinkolaseja"}}]},
     "boost": ["TYTTÖ"], "forms": {"TYTTÖ": ["TYTÖT"]}}
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields

VERSION = 1


@dataclass(kw_only=True)
class Cond:
    source: str | None = None  # the part of the query it came from (the UI removes it to undo)


@dataclass(kw_only=True)
class Date(Cond):
    ranges: list[tuple[str, str]]  # ISO dates, half-open [from, to)
    label: str
    every: list[dict] = field(default_factory=list)  # recurring months: "any October"


@dataclass(kw_only=True)
class Camera(Cond):
    match: str


@dataclass(kw_only=True)
class Text(Cond):
    tokens: list[str]  # normalised (ocr.normalize)
    term: str | None = None  # as typed, for display


@dataclass(kw_only=True)
class Name(Cond):
    words: list[str]   # normalised
    term: str | None = None  # as typed, for display


@dataclass(kw_only=True)
class LooksLike(Cond):
    text: str          # English, for the model
    term: str          # as typed


@dataclass(kw_only=True)
class Near(Cond):
    place: str                   # as typed, base form: "Inkoo"
    label: str                   # "Inkoo (Ingå), Uusimaa, Finland"
    lat: float
    lon: float
    names: list[str] = field(default_factory=list)  # normalised: "INKOO", "INKOOSSA"
    radius_km: float | None = None                   # None: grow until photos are found
    term: str | None = None
    unlocated: bool = False      # also photos whose location is unknown (ranked a little lower)


@dataclass(kw_only=True)
class Person(Cond):
    person_ids: list[int]            # everyone in `groups`
    names: list[str]                 # their names, in the same order
    match: str = "all"               # all | any
    groups: list[list[int]] = field(default_factory=list)  # one per name typed; empty: each id is a group
    probable: bool = False           # also "probably them" (unnamed, very similar faces)
    term: str | None = None          # as typed
    labels: list[str | None] | None = None  # per group: a People page group it stands for ("someone from X")

    def id_groups(self) -> list[list[int]]:
        return self.groups or [[p] for p in self.person_ids]

    def label(self) -> str:
        """For display, e.g. '(Marjo Lahtinen or Marjo Karhu) and Jarmo'."""
        name = dict(zip(self.person_ids, self.names))
        groups = self.id_groups()
        labels = self.labels if self.labels and len(self.labels) == len(groups) else [None] * len(groups)
        parts = [f"someone from {lb}" if lb else " or ".join(name.get(p, "?") for p in g) for g, lb in zip(groups, labels)]
        if len(groups) > 1:  # "(Marjo Lahtinen or Marjo Karhu) and Jarmo"
            parts = [f"({p})" if len(g) > 1 and not lb else p for p, g, lb in zip(parts, groups, labels)]
        return (" or " if self.match == "any" else " and ").join(parts)


@dataclass(kw_only=True)
class All(Cond):
    items: list[Cond] = field(default_factory=list)


@dataclass(kw_only=True)
class Any(Cond):
    items: list[Cond] = field(default_factory=list)


@dataclass(kw_only=True)
class Not(Cond):
    item: Cond


@dataclass
class Visual:
    text: str                     # English (for display when there are alternatives)
    original: str | None = None   # as typed, if it was translated
    alternatives: list[str] = field(default_factory=list)  # "boats OR ships": a photo scores its best match


@dataclass
class Ignored:
    term: str
    source: str
    reason: str
    what: str = "not"   # not | or


@dataclass
class Query:
    visual: Visual | None = None
    where: All = field(default_factory=All)
    boost: list[str] = field(default_factory=list)
    forms: dict[str, list[str]] = field(default_factory=dict)  # word -> other forms of it in names
    # boost words typed as ordinary words ("a box"): they match folder and tag names, not place names
    not_places: list[str] = field(default_factory=list)
    lang: str = "en"             # the language the query was typed in (en | fi | sv)
    order: str = "relevance"     # relevance | date
    ignored: list[Ignored] = field(default_factory=list)  # parts of the query that were not used


TYPES: dict[str, type[Cond]] = {
    "date": Date, "camera": Camera, "text": Text, "name": Name, "looks_like": LooksLike, "near": Near,
    "person": Person,
    "all": All, "any": Any, "not": Not,
}
_NAMES = {cls: name for name, cls in TYPES.items()}


def walk(cond: Cond):
    """Every condition in the tree, depth first."""
    yield cond
    if isinstance(cond, (All, Any)):
        for item in cond.items:
            yield from walk(item)
    elif isinstance(cond, Not):
        yield from walk(cond.item)


def cond_to_json(cond: Cond) -> dict:
    out: dict = {"type": _NAMES[type(cond)]}
    for f in sorted(fields(cond), key=lambda f: f.name == "source"):  # source last: easier to read
        value = getattr(cond, f.name)
        if value is None and f.name in ("source", "term"):
            continue
        if isinstance(value, Cond):
            value = cond_to_json(value)
        elif f.name == "items":
            value = [cond_to_json(c) for c in value]
        elif f.name == "ranges":
            value = [list(r) for r in value]
        out[f.name] = value
    return out


def cond_from_json(data: dict) -> Cond:
    if not isinstance(data, dict) or data.get("type") not in TYPES:
        raise ValueError(f"unknown condition: {data!r}")
    cls = TYPES[data["type"]]
    kwargs = {}
    for f in fields(cls):
        if f.name not in data:
            continue
        value = data[f.name]
        if f.name == "item":
            value = cond_from_json(value)
        elif f.name == "items":
            value = [cond_from_json(c) for c in value]
        elif f.name == "ranges":
            value = [(str(a), str(b)) for a, b in value]
        kwargs[f.name] = value
    try:
        return cls(**kwargs)
    except TypeError as e:
        raise ValueError(f"bad {data['type']} condition: {e}") from None


def to_json(q: Query) -> dict:
    return {
        "v": VERSION,
        "visual": vars(q.visual) if q.visual else None,
        "where": cond_to_json(q.where),
        "boost": q.boost,
        "forms": q.forms,
        "not_places": q.not_places,
        "lang": q.lang,
        "order": q.order,
        "ignored": [vars(i) for i in q.ignored],
    }


def from_json(data: dict) -> Query:
    if data.get("v") != VERSION:
        raise ValueError(f"unsupported query version {data.get('v')!r} (expected {VERSION})")
    where = cond_from_json(data.get("where") or {"type": "all"})
    if not isinstance(where, All):
        where = All(items=[where])
    visual = data.get("visual")
    order = data.get("order", "relevance")
    if order not in ("relevance", "date"):
        raise ValueError(f"unknown order {order!r}")
    forms = data.get("forms") or {}
    if not isinstance(forms, dict):
        raise ValueError("forms must map a word to a list of words")
    return Query(visual=Visual(**visual) if visual else None, where=where,
                 boost=[str(w) for w in data.get("boost", [])], order=order,
                 forms={str(w): [str(f) for f in fs] for w, fs in forms.items()},
                 not_places=[str(w) for w in data.get("not_places", [])],
                 lang=str(data.get("lang", "en")),
                 ignored=[Ignored(**i) for i in data.get("ignored", [])])
