"""Refining search results: who, when, where and which folder the matching photos are from.

`compute` counts these over a set of photos (the facets shown next to the results);
`Refine` is what the user picked from them, applied as extra conditions on the search.
"""

from __future__ import annotations

import os
import re
import threading
from dataclasses import dataclass, field

import numpy as np

TOP_PEOPLE = 40
TOP_GROUPS = 20
TOP_PLACES = 30
TOP_FOLDERS = 30
TOP_EVENTS = 30
_PERIOD = re.compile(r"^\d{4}(-\d{2}(-\d{2})?)?$")
DAYS_SPAN = 62  # the timeline shows days when the photos span at most this many days
_NEAR = re.compile(r"\(near ([^)]+)\)")
_KM_FROM = re.compile(r"^\d+(\.\d+)? km from ")

_CACHE: dict[str, tuple] = {}  # db path -> (key, Info)
_LOCK = threading.Lock()


@dataclass
class Refine:
    """Picked from the facets: every person and group, the period, and any of the places, folders and events."""

    people: list[int] = field(default_factory=list)
    groups: list[str] = field(default_factory=list)  # each: someone from the group (People page groups)
    period: str | None = None   # "2024", "2024-07" or "2024-07-15"
    places: list[str] = field(default_factory=list)
    folders: list[str] = field(default_factory=list)
    events: list[str] = field(default_factory=list)  # "e123" (an event) or "t123" (a trip)
    themes: list[str] = field(default_factory=list)  # every one of these (themes.py keys)

    def __post_init__(self):
        if self.period is not None and not _PERIOD.match(self.period):
            raise ValueError(f"period should be YYYY, YYYY-MM or YYYY-MM-DD, not {self.period!r}")
        for e in self.events:
            if not re.match(r"^[et]\d+$", e):
                raise ValueError(f"not an event id: {e!r}")

    def __bool__(self) -> bool:
        return bool(self.people or self.groups or self.period or self.places or self.folders or self.events
                    or self.themes)

    @classmethod
    def from_json(cls, d: dict | None) -> Refine:
        d = d or {}
        return cls(people=[int(p) for p in d.get("people") or []], groups=[str(g) for g in d.get("groups") or []],
                   period=d.get("period") or None,
                   places=[str(p) for p in d.get("places") or []], folders=[str(f) for f in d.get("folders") or []],
                   events=[str(e) for e in d.get("events") or []], themes=[str(t) for t in d.get("themes") or []])

    def to_json(self) -> dict:
        return dict(people=self.people, groups=self.groups, period=self.period, places=self.places, folders=self.folders,
                    events=self.events, themes=self.themes)


def town(place: str | None) -> str | None:
    """'Laajalahti (near Espoo), Uusimaa, Finland' -> 'Espoo, Finland'; 'Lohja, Uusimaa, Finland' -> 'Lohja, Finland';
    '30 km from Kittilä, Lapland, Finland' -> 'Kittilä, Finland'."""
    if not place:
        return None
    parts = [p.strip() for p in place.split(",")]
    near = _NEAR.search(parts[0])
    name = near.group(1) if near else _KM_FROM.sub("", parts[0])
    return f"{name}, {parts[-1]}" if len(parts) > 1 else name


@dataclass
class Info:
    """Per photo (in the order of Store.visible): place, folder and the people named in it."""

    towns: np.ndarray      # str, "" if none
    folders: np.ndarray    # "root/dir/sub"
    people: dict[int, np.ndarray]  # person id -> rows it is named in
    names: dict[int, str]
    groups: dict[str, list[int]] = field(default_factory=dict)   # group -> its people
    events: object = None  # events.Events
    event: np.ndarray | None = None  # event id per row ("" if none)
    unit: np.ndarray | None = None   # its trip, else its event
    copy_folders: dict[str, np.ndarray] = field(default_factory=dict)  # folder -> rows with an identical copy there


def info(store, meta: list[tuple], aliases: dict[int, int] | None = None) -> Info:
    """`aliases`: an identical copy left out of `meta` -> the photo shown for it (Store.copy_aliases),
    so a picture counts as in every folder it has a copy in."""
    from . import events

    ev = events.compute(store)
    key = (store.generation(), store.faces_version(), len(meta), meta[0][0] if meta else None,
           meta[-1][0] if meta else None, id(ev), len(aliases or {}))
    path = str(store.db_path.resolve())
    with _LOCK:
        hit = _CACHE.get(path)
        if hit and hit[0] == key:
            return hit[1]
    row_of = {m[0]: i for i, m in enumerate(meta)}
    towns = np.full(len(meta), "", dtype=object)
    folders = np.full(len(meta), "", dtype=object)
    copies: dict[str, set[int]] = {}
    for iid, root, rel, place in store.conn.execute(
            "SELECT i.id, r.name, i.rel_path, i.place FROM images i JOIN roots r ON r.id = i.root_id"):
        d = os.path.dirname(rel)
        folder = f"{root}/{d}" if d else root
        i = row_of.get(iid)
        if i is None:   # a copy left out: the photo shown for it is in this folder too
            shown = row_of.get((aliases or {}).get(iid))
            if shown is not None:
                copies.setdefault(folder, set()).add(shown)
            continue
        towns[i] = town(place) or ""
        folders[i] = folder
    rows: dict[int, set[int]] = {}
    for iid, pid in store.conn.execute(
            """SELECT DISTINCT i.id, f.person_id FROM images i JOIN faces f ON f.content_hash = i.content_hash
               WHERE f.status = 'named' AND f.person_id IS NOT NULL"""):
        i = row_of.get(iid)
        if i is not None:
            rows.setdefault(pid, set()).add(i)
    names = dict(store.conn.execute("SELECT id, name FROM people").fetchall())
    out = Info(towns.astype(str), folders.astype(str),
               {p: np.array(sorted(r), dtype=np.int64) for p, r in rows.items() if p in names}, names,
               store.group_members(), ev,
               np.array([ev.event_of.get(m[0], "") for m in meta], dtype=object).astype(str),
               np.array([ev.unit_of.get(m[0], "") for m in meta], dtype=object).astype(str),
               {f: np.array(sorted(r), dtype=np.int64) for f, r in copies.items()})
    with _LOCK:
        _CACHE[path] = (key, out)
    return out


def mask(refine: Refine, inf: Info, taken: np.ndarray, probably: dict | None = None) -> np.ndarray:
    """The photos passing what was picked. `probably`: person id -> rows where they are probably (not
    named yet), counted for the picked people too ("Include probable matches")."""
    m = np.ones(len(taken), dtype=bool)
    for pid in refine.people:
        has = np.zeros(len(taken), dtype=bool)
        has[inf.people.get(pid, np.zeros(0, dtype=np.int64))] = True
        if probably and pid in probably:
            has[probably[pid]] = True
        m &= has
    for g in refine.groups:
        m &= group_rows(inf, g, len(taken), refine.people)
    if refine.period:
        m &= np.char.startswith(taken.astype(str), refine.period)
    if refine.places:
        m &= np.isin(inf.towns, refine.places)
    if refine.folders:
        in_folder = np.isin(inf.folders, refine.folders)
        for f in refine.folders:
            in_folder[inf.copy_folders.get(f, np.zeros(0, dtype=np.int64))] = True
        m &= in_folder
    if refine.events:
        m &= np.isin(inf.event, refine.events) | np.isin(inf.unit, refine.events)
    return m


def group_rows(inf: Info, group: str, n: int, besides=()) -> np.ndarray:
    """Photos with someone from the group named in them; `besides`: people picked too, who don't count
    for the group (Venla and someone from her sailing group: someone other than Venla)."""
    has = np.zeros(n, dtype=bool)
    members = next((ids for g, ids in inf.groups.items() if g.lower() == group.lower()), [])
    members = [p for p in members if p not in set(besides)] or members
    for pid in members:
        has[inf.people.get(pid, np.zeros(0, dtype=np.int64))] = True
    return has


def _counts(values: np.ndarray, top: int) -> list[dict]:
    values = values[values != ""]
    if not len(values):
        return []
    names, counts = np.unique(values, return_counts=True)
    order = np.lexsort((names, -counts))[:top]
    return [dict(name=str(names[i]), count=int(counts[i])) for i in order]


def _events(rows: np.ndarray, inf: Info, picked: list[str]) -> list[dict]:
    """Trips and events of these photos, most photos first; inside a picked trip, its events."""
    if inf.unit is None or not len(rows):
        return []
    from .events import _date_label

    inside = np.isin(inf.unit[rows], picked)
    units = np.where(inside, inf.event[rows], inf.unit[rows])
    out = []
    for u in _counts(units, TOP_EVENTS):
        e = inf.events.by_id.get(u["name"])
        if e is None or (e.hidden and u["name"] not in picked):
            continue
        label = e.label()
        if getattr(e, "trip", None) in picked and e.title_from != "user":
            label = f"{_date_label(e.start, e.end)}, {e.start[11:16]}"  # a day of the trip being looked at
        out.append(dict(id=u["name"], label=label, count=u["count"], start=e.start[:10],
                        trip=u["name"].startswith("t"), dated=label.startswith(_date_label(e.start, e.end))))
    if inside.any():
        out.sort(key=lambda x: x["start"])          # the days of a trip in order
    return out


def compute(rows: np.ndarray, inf: Info, taken: np.ndarray, scope: str, picked: list[str] = (),
            picked_people: list[int] = ()) -> dict:
    """Counts over the photos at `rows`; scope says what they are ("matching" or "shown")."""
    pool = np.zeros(len(taken), dtype=bool)
    pool[rows] = True
    when = taken[rows]
    dated = when[when != ""]
    months = _counts(np.array([d[:7] for d in dated]), 10_000) if len(dated) else []
    days = []
    if len(dated):
        first, last = np.datetime64(min(dated)[:10]), np.datetime64(max(dated)[:10])
        if (last - first).astype(int) <= DAYS_SPAN:
            days = sorted((dict(day=d["name"], count=d["count"]) for d in
                           _counts(np.array([x[:10] for x in dated]), 10_000)), key=lambda d: d["day"])
    people = [dict(id=p, name=inf.names[p], count=n) for p, idx in inf.people.items()
              if (n := int(pool[idx].sum()))]
    people.sort(key=lambda x: (-x["count"], x["name"].lower()))
    groups = [dict(name=g, count=n, people=len(ids)) for g, ids in inf.groups.items()
              if (n := int((group_rows(inf, g, len(taken), picked_people) & pool).sum()))]
    groups.sort(key=lambda x: (-x["count"], x["name"].lower()))
    places = _counts(inf.towns[rows], TOP_PLACES)
    folders = _counts(inf.folders[rows], TOP_FOLDERS)
    for f in folders:
        root, _, d = f["name"].partition("/")
        f["label"] = d.rsplit("/", 1)[-1] if d else root
    return dict(scope=scope, total=int(len(rows)), undated=int(len(when) - len(dated)),
                months=sorted((dict(month=m["name"], count=m["count"]) for m in months), key=lambda m: m["month"]),
                days=days,
                people=people[:TOP_PEOPLE], people_more=max(0, len(people) - TOP_PEOPLE), groups=groups[:TOP_GROUPS],
                places=places, no_place=int((inf.towns[rows] == "").sum()), folders=folders,
                events=_events(rows, inf, list(picked)),
                picked_events={u: inf.events.by_id[u].label() for u in picked if inf.events and u in inf.events.by_id})
