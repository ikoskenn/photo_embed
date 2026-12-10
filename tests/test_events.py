"""Events and trips: found from camera times and GPS; the user's edits survive recomputing."""

import numpy as np
import pytest

from photo_embed import events
from photo_embed.store import Store

HOME = (60.20, 24.70)       # Espoo
AWAY = (45.88, 10.84)       # Riva del Garda


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "index.sqlite")
    root = s.add_root("photos", str(tmp_path / "photos"))
    s.root_id = root.id
    s.n = 0
    return s


def add(s, taken, pos=None, folder="", source="exif", place=None):
    s.n += 1
    rel = f"{folder}/p{s.n}.jpg" if folder else f"p{s.n}.jpg"
    iid = s.upsert_image(root_id=s.root_id, rel_path=rel, size=1, mtime=0, content_hash=f"h{s.n}")
    s.put_embedding(iid, "m", np.eye(4, dtype=np.float32)[0])
    s.conn.execute("UPDATE images SET taken_at = ?, date_source = ?, lat = ?, lon = ?, place = ? WHERE id = ?",
                   (taken, source, pos[0] if pos else None, pos[1] if pos else None, place, iid))
    return iid


def at_home(s, n=8):
    """Earlier photos at home: home is where most photos are taken."""
    for k in range(n):
        add(s, f"2025-03-{k + 1:02d} 12:00:00", HOME)


def labels(ev):
    return [(e.start[:16], e.n, e.trip is not None) for e in ev.events]


def test_events_and_trips(store):
    s = store
    at_home(s)
    for h in (10, 11, 13):                                         # a day at home
        add(s, f"2025-04-01 {h}:00:00", HOME, place="Espoo, Uusimaa, Finland")
    add(s, "2025-04-01 20:00:00", HOME)                            # 7 h later: another event
    add(s, "2025-04-01", None, source="filename")                  # a WhatsApp image: not in events
    for day in (12, 13, 14):                                       # a trip: 3 days away
        for h in (9, 10):
            add(s, f"2025-04-{day} {h:02d}:00:00", AWAY, folder="Garda", place="Riva del Garda, Trentino, Italy")
    add(s, "2025-04-13 18:00:00")                                  # no GPS, during the trip
    add(s, "2025-04-20 12:00:00", HOME)                            # back home
    s.commit()
    ev = events.compute(s)
    assert labels(ev)[8:] == [("2025-04-01 10:00", 3, False), ("2025-04-01 20:00", 1, False),
                          ("2025-04-12 09:00", 2, True), ("2025-04-13 09:00", 2, True), ("2025-04-13 18:00", 1, True),
                          ("2025-04-14 09:00", 2, True), ("2025-04-20 12:00", 1, False)]
    assert ev.home == pytest.approx(HOME)
    trip = ev.trips[0]
    assert len(ev.trips) == 1 and len(trip.image_ids) == 7 and trip.title == "Garda" and trip.title_from == "folder"
    assert ev.events[8].title is None and ev.events[8].label() == "Tue 1 Apr 2025"   # at home: by its date
    assert ev.events[8].places == [("Espoo, Finland", 3)]
    assert trip.label() == "Garda" and events._date_label(trip.start, trip.end) == "12–14 Apr 2025"

    # moving far within the gap limit starts a new event
    add(s, "2025-05-01 10:00:00", HOME)
    add(s, "2025-05-01 11:30:00", (60.25, 24.06))                  # Lohja, ~36 km
    s.commit()
    assert [e.n for e in events.compute(s).events[-2:]] == [1, 1]

    # the user's edits: rename, hide, join, split; kept when the events are computed again
    ev = events.compute(s)
    first, second = ev.events[8], ev.events[9]
    s.set_event_name("event", first.hashes, "Marjo's birthday", False)
    s.set_event_break(second.hashes[0], "join")
    ev = events.compute(s)
    assert ev.events[8].n == 4 and ev.events[8].title == "Marjo's birthday" and ev.events[8].title_from == "user"
    s.set_event_break(ev.events[8].hashes[2], "split")             # split after the second photo
    ev = events.compute(s)
    assert [e.n for e in ev.events[8:10]] == [2, 2] and ev.events[8].title == "Marjo's birthday"
    assert ev.events[9].title is None
    s.set_event_name("trip", ev.trips[0].hashes, None, True)
    add(s, "2025-04-12 08:30:00", AWAY, folder="Garda")            # a new photo, first of the trip
    s.commit()
    ev = events.compute(s)
    assert ev.trips[0].hidden and ev.trips[0].events[0].n == 3     # still the same (hidden) trip
    s.set_event_name("event", ev.events[8].hashes, "", False)      # back to automatic
    assert events.compute(s).events[8].title is None


def test_refine_by_event_and_browse(store):
    from photo_embed.facets import Refine
    from photo_embed.search import run_search

    s = store
    at_home(s)
    a = [add(s, f"2025-04-01 1{h}:00:00", HOME) for h in range(3)]
    b = [add(s, f"2025-04-12 0{h}:00:00", AWAY, folder="Garda") for h in range(3)]
    add(s, "2025-04-13 09:00:00", AWAY, folder="Garda")
    s.commit()
    ev = events.compute(s)
    trip = ev.trips[0]

    class Emb:
        key = "m"

        def embed_texts(self, texts):
            return np.array([np.eye(4, dtype=np.float32)[0]])

    day = ev.events[8]
    res = run_search(s, Emb(), "", 10, refine=Refine(events=[day.id]))              # browsing an event
    assert sorted(h.image_id for h in res.hits) == a and res.mode == "dates" and res.facets["total"] == 3
    res = run_search(s, Emb(), "", 10, refine=Refine(events=[trip.id]))             # a trip: its days listed
    assert len(res.hits) == 4 and [e["id"] for e in res.facets["events"]] == [ev.events[9].id, ev.events[10].id]
    assert res.facets["picked_events"] == {trip.id: "Garda"}
    res = run_search(s, Emb(), "april 2025", 20)                                    # events among results
    assert [(e["id"], e["count"], e["trip"]) for e in res.facets["events"]] == [(trip.id, 4, True), (day.id, 3, False)]
    assert set(b) < {h.image_id for h in res.hits}
    with pytest.raises(ValueError):
        Refine(events=["x1"])


def test_trip_photos_without_gps_get_the_trip_place(store):
    s = store
    at_home(s)
    for day in (12, 13, 14):                                       # a trip: 3 days away
        add(s, f"2025-04-{day} 09:00:00", AWAY)
    lone = add(s, "2025-04-13 18:00:00")                           # 9 h from any GPS photo, during the trip
    home_cam = add(s, "2025-03-05 20:00:00")                       # 8 h after a photo at home: not on a trip
    s.commit()
    g = s.guessed_positions()
    assert g[lone][:2] == pytest.approx(AWAY) and g[lone][2] == 9 * 60
    assert home_cam not in g


def test_copies_share_gps(store):
    """A copy without GPS (another copy had it added) takes the position: the trip is found from it."""
    s = store
    at_home(s)
    days = []
    for day in (12, 13, 14):
        shown = add(s, f"2025-04-{day} 09:00:00")                  # the copy shown: no GPS
        h = s.conn.execute("SELECT content_hash FROM images WHERE id = ?", (shown,)).fetchone()[0]
        other = s.upsert_image(root_id=s.root_id, rel_path=f"copy/p{day}.jpg", size=2, mtime=0, content_hash=h)
        s.conn.execute("UPDATE images SET taken_at = ?, date_source = 'exif', lat = ?, lon = ?, place = ?, "
                       "place_version = 1 WHERE id = ?",
                       (f"2025-04-{day} 09:00:00", *AWAY, "Riva del Garda, Trentino, Italy", other))
        days.append(shown)
    s.commit()
    assert not events.compute(s).trips                             # the copies shown have no position
    assert s.positions_to_share()                                  # the server loop runs the pass for this
    assert s.share_positions() == 3
    s.commit()
    row = s.conn.execute("SELECT lat, lon, place FROM images WHERE id = ?", (days[0],)).fetchone()
    assert row[:2] == pytest.approx(AWAY) and row[2].startswith("Riva del Garda")
    assert len(events.compute(s).trips) == 1 and s.share_positions() == 0 and not s.positions_to_share()
