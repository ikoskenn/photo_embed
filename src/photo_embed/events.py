"""Events and trips: photos taken close together in time (and place), found automatically.

An event is a run of photos with a camera clock time (EXIF) and no gap over GAP_H hours, also
split where consecutive GPS positions are over SPLIT_KM apart. Photos dated only by their file
name (WhatsApp images) are left out: such a date is when the image arrived, from anyone, anywhere.

A trip is a run of events away from home (over AWAY_KM from where most photos are taken) on at
least two days, with no event at home in between. Its events are its days and outings.

The user's changes are kept in `event_edits`, keyed by photo content hashes, so they survive
recomputing: "split" (an event starts at this photo), "join" (no break before this photo), and the
title / hidden flag of the event or trip containing a photo.
"""

from __future__ import annotations

import os
import threading
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

from . import timing
from .facets import town
from .geo import distance_km

GAP_H = 4            # hours without photos that end an event
SPLIT_KM = 30        # consecutive photos this far apart (and SPLIT_GAP_MIN apart in time) start a new event
SPLIT_GAP_MIN = 30
AWAY_KM = 50         # events this far from home can form a trip
TRIP_GAP_H = 60      # at most this long between the events of a trip
FOLDER_DAYS = 31     # a folder whose photos span at most this many days is named after an event
SMALL = 3            # events with fewer photos are "small" (hidden unless asked for)
COVERS = 4
TRIP_COVERS = 6

_CACHE: dict[str, tuple] = {}
_LOCK = threading.Lock()


@dataclass
class Event:
    id: str                      # "e<image id of its first photo>"
    start: str
    end: str
    image_ids: list[int]
    hashes: list[str]
    title: str | None = None     # the user's, or from a folder or place
    title_from: str | None = None  # user | folder | place
    hidden: bool = False
    places: list[tuple[str, int]] = field(default_factory=list)
    people: list[tuple[int, str, int]] = field(default_factory=list)
    covers: list[int] = field(default_factory=list)
    trip: str | None = None
    away: bool | None = None     # None: no GPS photos

    @property
    def n(self) -> int:
        return len(self.image_ids)

    def label(self) -> str:
        return self.title or _date_label(self.start, self.end)

    def to_json(self) -> dict:
        return dict(id=self.id, start=self.start, end=self.end, n=self.n, title=self.title,
                    title_from=self.title_from, label=self.label(), hidden=self.hidden, places=self.places,
                    people=[dict(id=p, name=nm, count=c) for p, nm, c in self.people], covers=self.covers,
                    trip=self.trip, small=self.n < SMALL)


@dataclass
class Trip:
    id: str                      # "t<image id of its first photo>"
    events: list[Event]
    title: str | None = None
    title_from: str | None = None
    hidden: bool = False
    places: list[tuple[str, int]] = field(default_factory=list)
    people: list[tuple[int, str, int]] = field(default_factory=list)
    covers: list[int] = field(default_factory=list)

    @property
    def start(self) -> str:
        return self.events[0].start

    @property
    def end(self) -> str:
        return self.events[-1].end

    @property
    def image_ids(self) -> list[int]:
        return [i for e in self.events for i in e.image_ids]

    @property
    def hashes(self) -> list[str]:
        return [h for e in self.events for h in e.hashes]

    def label(self) -> str:
        return self.title or _date_label(self.start, self.end)

    def to_json(self) -> dict:
        return dict(id=self.id, start=self.start, end=self.end, n=len(self.image_ids), title=self.title,
                    title_from=self.title_from, label=self.label(), hidden=self.hidden, places=self.places,
                    people=[dict(id=p, name=nm, count=c) for p, nm, c in self.people], covers=self.covers,
                    events=[e.id for e in self.events])


@dataclass
class Events:
    events: list[Event]
    trips: list[Trip]
    home: tuple[float, float] | None
    by_id: dict[str, Event | Trip] = field(default_factory=dict)
    unit_of: dict[int, str] = field(default_factory=dict)    # image id -> its trip, else its event
    event_of: dict[int, str] = field(default_factory=dict)   # image id -> its event

    def members(self, unit_id: str) -> list[int]:
        u = self.by_id.get(unit_id)
        return u.image_ids if u else []


_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _date_label(start: str, end: str) -> str:
    """'Sat 13 Jun 2021', '12–19 Jul 2025', '30 Jun – 2 Jul 2025'."""
    a, b = datetime.fromisoformat(start), datetime.fromisoformat(end)
    if a.date() == b.date():
        return f"{a:%a} {a.day} {_MONTHS[a.month - 1]} {a.year}"
    if (a.year, a.month) == (b.year, b.month):
        return f"{a.day}–{b.day} {_MONTHS[a.month - 1]} {a.year}"
    if a.year == b.year:
        return f"{a.day} {_MONTHS[a.month - 1]} – {b.day} {_MONTHS[b.month - 1]} {a.year}"
    return f"{a.day} {_MONTHS[a.month - 1]} {a.year} – {b.day} {_MONTHS[b.month - 1]} {b.year}"


def _home(lat: np.ndarray, lon: np.ndarray) -> tuple[float, float] | None:
    """Where most photos are taken: the busiest ~10 km cell, its median position."""
    ok = ~np.isnan(lat)
    if not ok.any():
        return None
    cells = Counter(zip(np.round(lat[ok] * 10).astype(int), np.round(lon[ok] * 5).astype(int)))
    (cy, cx), _ = cells.most_common(1)[0]
    inside = ok & (np.round(np.nan_to_num(lat) * 10).astype(int) == cy) & (np.round(np.nan_to_num(lon) * 5).astype(int) == cx)
    return float(np.median(lat[inside])), float(np.median(lon[inside]))


def _key(store) -> tuple:
    row = store.conn.execute(
        """SELECT count(*), max(indexed_at), count(lat), total(meta_version), count(place) FROM images
           WHERE missing_since IS NULL""").fetchone()
    ver = store.conn.execute("SELECT value FROM meta WHERE key = 'events_version'").fetchone()
    return (store.generation(), store.faces_version(), tuple(row), ver[0] if ver else 0)


def compute(store) -> Events:
    key = _key(store)
    path = str(store.db_path.resolve())
    with _LOCK:
        hit = _CACHE.get(path)
        if hit and hit[0] == key:
            return hit[1]
    with timing.span("events"):
        out = _compute(store)
    with _LOCK:
        _CACHE[path] = (key, out)
    return out


def _compute(store) -> Events:
    from .store import shown_copies

    rows = store.conn.execute(
        """SELECT i.id, i.content_hash, i.taken_at, i.lat, i.lon, i.place, r.name, i.rel_path
           FROM images i JOIN roots r ON r.id = i.root_id
           WHERE i.missing_since IS NULL AND r.removed_at IS NULL AND i.date_source = 'exif'
             AND length(i.taken_at) >= 16 AND i.content_hash IS NOT NULL
           ORDER BY r.backup, i.id""").fetchall()
    rows, _ = shown_copies(rows, hash_col=1)  # one per picture, as in search (Store.visible)
    rows.sort(key=lambda r: (r[2], r[0]))
    if not rows:
        return Events([], [], None)
    ids = [r[0] for r in rows]
    hashes = [r[1] for r in rows]
    taken = [r[2][:19] for r in rows]
    t = np.array([s.replace(" ", "T") for s in taken], dtype="datetime64[s]").astype(np.int64)
    lat = np.array([np.nan if r[3] is None else r[3] for r in rows], dtype=np.float64)
    lon = np.array([np.nan if r[4] is None else r[4] for r in rows], dtype=np.float64)
    towns = [town(r[5]) for r in rows]
    folders = [f"{r[6]}/{os.path.dirname(r[7])}" if os.path.dirname(r[7]) else "" for r in rows]
    edits = store.event_edits()
    splits = {h for kind, h, *_ in edits if kind == "split"}
    joins = {h for kind, h, *_ in edits if kind == "join"}

    # folders named after an event: their photos span a month at most
    span: dict[str, list[int]] = {}
    for f, ti in zip(folders, t):
        if f:
            s = span.setdefault(f, [ti, ti])
            s[0], s[1] = min(s[0], ti), max(s[1], ti)
    event_folders = {f for f, (a, b) in span.items() if b - a <= FOLDER_DAYS * 86400}

    # ---- events
    bounds = [0]
    last_pos = (lat[0], lon[0])
    for i in range(1, len(rows)):
        gap = t[i] - t[i - 1]
        here = (lat[i], lon[i])
        moved = (not np.isnan(here[0]) and not np.isnan(last_pos[0]) and gap >= SPLIT_GAP_MIN * 60
                 and distance_km(here[0], here[1], last_pos[0], last_pos[1]) > SPLIT_KM)
        brk = gap > GAP_H * 3600 or moved
        if hashes[i] in splits:
            brk = True
        elif hashes[i] in joins:
            brk = False
        if brk:
            bounds.append(i)
            last_pos = here
        elif not np.isnan(here[0]):
            last_pos = here
    bounds.append(len(rows))
    home = _home(lat, lon)

    pos = {iid: i for i, iid in enumerate(ids)}
    people_of = _people(store)
    names = dict(store.conn.execute("SELECT id, name FROM people").fetchall())

    def summary(idx: range | list[int], away: bool = True, n_covers: int = COVERS):
        """title (a folder named after it, or the place when away from home), its title source, places,
        people, cover photos."""
        idx = list(idx)
        tc = Counter(towns[i] for i in idx if towns[i])
        fc = Counter(folders[i] for i in idx if folders[i] in event_folders)
        pc = Counter(p for i in idx for p in people_of.get(hashes[i], ()))
        title = title_from = None
        if fc and fc.most_common(1)[0][1] * 2 >= len(idx):
            title, title_from = fc.most_common(1)[0][0].rsplit("/", 1)[-1], "folder"
        elif tc and away:
            title, title_from = tc.most_common(1)[0][0].split(",")[0], "place"
        step = max(1, len(idx) // n_covers)
        covers = [ids[i] for i in idx[::step][:n_covers]]
        people = [(p, names[p], c) for p, c in pc.most_common() if p in names][:8]
        return title, title_from, tc.most_common(3), people, covers

    events: list[Event] = []
    for a, b in zip(bounds, bounds[1:]):
        ok = ~np.isnan(lat[a:b])
        away = None
        if home and ok.any():
            mid = (float(np.median(lat[a:b][ok])), float(np.median(lon[a:b][ok])))
            away = bool(distance_km(mid[0], mid[1], home[0], home[1]) > AWAY_KM)
        title, tf, places, people, covers = summary(range(a, b), away=bool(away))
        events.append(Event(f"e{ids[a]}", taken[a], taken[b - 1], ids[a:b], hashes[a:b], title, tf,
                            places=places, people=people, covers=covers, away=away))

    # ---- trips: away events on two or more days, nothing at home in between
    trips: list[Trip] = []
    run: list[Event] = []

    def close_run():
        while run and run[-1].away is not True:   # trailing events without GPS don't belong to it
            run.pop()
        if run and run[0].start[:10] != run[-1].end[:10]:
            idx = [pos[i] for e in run for i in e.image_ids]
            title, tf, places, people, covers = summary(idx, n_covers=TRIP_COVERS)
            trip = Trip(f"t{run[0].image_ids[0]}", list(run), title, tf, places=places, people=people, covers=covers)
            for e in run:
                e.trip = trip.id
            trips.append(trip)
        run.clear()

    def ts(s: str) -> float:
        return datetime.fromisoformat(s).timestamp()

    for e in events:
        if run and ts(e.start) - ts(run[-1].end) > TRIP_GAP_H * 3600:
            close_run()
        if e.away is True:
            run.append(e)
        elif e.away is None and run:
            run.append(e)                         # no GPS: may belong to the trip
        else:
            close_run()
    close_run()

    # ---- the user's names and hidden flags (the most recent edit touching a unit wins)
    named: dict[tuple[str, str], tuple] = {(kind, h): (title, hidden, at) for kind, h, title, hidden, at in edits
                                           if kind in ("event", "trip")}
    for kind, units in (("event", events), ("trip", trips)):
        for u in units:
            found = [named[(kind, h)] for h in u.hashes if (kind, h) in named]
            if found:
                title, hidden, _ = max(found, key=lambda x: x[2])
                if title:
                    u.title, u.title_from = title, "user"
                u.hidden = bool(hidden)

    out = Events(events, trips, home)
    for e in events:
        out.by_id[e.id] = e
        for i in e.image_ids:
            out.event_of[i] = e.id
            out.unit_of[i] = e.trip or e.id
    for tr in trips:
        out.by_id[tr.id] = tr
    return out


def _people(store) -> dict[str, set[int]]:
    out: dict[str, set[int]] = {}
    for h, pid in store.conn.execute(
            "SELECT content_hash, person_id FROM faces WHERE status = 'named' AND person_id IS NOT NULL"):
        out.setdefault(h, set()).add(pid)
    return out


def first_hash(ev: Events, unit_id: str) -> str | None:
    u = ev.by_id.get(unit_id)
    return u.hashes[0] if u else None


def next_event(ev: Events, event_id: str) -> Event | None:
    for a, b in zip(ev.events, ev.events[1:]):
        if a.id == event_id:
            return b
    return None
