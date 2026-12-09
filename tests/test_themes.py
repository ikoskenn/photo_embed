"""Themes from the image embeddings: photos, events (with descriptions), and refining by theme."""

import numpy as np
import pytest

from photo_embed import events, themes
from photo_embed.store import Store

AXES = {"sailboat": 0, "birthday": 1, "paper document": 2}


class Emb:
    """Prompts about sailing, birthdays or documents point to their own axis; the rest nowhere."""
    key = "m"

    def calibration(self):
        return 10.0, -5.0          # cos 1 -> 0.99, cos 0 -> 0.007 (below the threshold)

    def embed_texts(self, texts):
        out = []
        for t in texts:
            v = np.zeros(4, dtype=np.float32)
            axis = next((a for w, a in AXES.items() if w in t), None)
            if axis is not None:
                v[axis] = 1
            out.append(v)
        return np.array(out)


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "index.sqlite")
    root = s.add_root("photos", str(tmp_path / "photos"))
    n = 0

    def add(taken, axis, pos=(60.2, 24.7), place="Espoo, Uusimaa, Finland"):
        nonlocal n
        n += 1
        iid = s.upsert_image(root_id=root.id, rel_path=f"p{n}.jpg", size=1, mtime=0, content_hash=f"h{n}")
        s.put_embedding(iid, "m", np.eye(4, dtype=np.float32)[axis])
        s.conn.execute("UPDATE images SET taken_at = ?, date_source = 'exif', lat = ?, lon = ?, place = ? WHERE id = ?",
                       (taken, pos[0], pos[1], place, iid))
        return iid

    s.add = add
    return s


def test_photo_and_event_themes(store):
    s = store
    for k in range(8):
        s.add(f"2025-03-0{k + 1} 12:00:00", 3)                                  # home: nothing in particular
    party = [s.add(f"2025-04-01 1{h}:00:00", 1) for h in range(3)] + [s.add("2025-04-01 13:30:00", 3)]
    docs = [s.add(f"2025-04-02 1{h}:00:00", 2) for h in range(3)]
    trip = [s.add(f"2025-04-1{d} 1{h}:00:00", 0, pos=(45.88, 10.84), place="Riva del Garda, Trentino, Italy")
            for d in (2, 3) for h in range(2)]
    s.commit()
    pt = themes.compute(s, Emb())
    assert pt.of(party[0])[0][0] == "birthday" and pt.of(party[3]) == []
    assert {k for k, _ in pt.of(trip[0])} == {"sailing", "rigging"}          # both prompts mention a sailboat
    assert themes.compute(s, Emb()) is pt                                       # cached
    assert themes.compute(s, object()) is None                                  # no probabilities: no themes

    ev = events.compute(s)
    by_first = {e.image_ids[0]: e for e in ev.events}
    th, is_docs = themes.event_themes(pt, by_first[party[0]].image_ids)
    assert th[0]["key"] == "birthday" and th[0]["share"] == 0.75 and not is_docs
    assert themes.event_themes(pt, by_first[docs[0]].image_ids)[1] is True      # mostly documents
    text = themes.describe(by_first[party[0]], th, pt)
    assert text == "Tue 1 Apr 2025, 10:00–13:30 in Espoo: 4 photos. Mostly birthday."
    party_ev = by_first[party[0]]
    party_ev.people = [(1, "Eino K. (purjehdus)", 3), (2, "Helmi R.", 2)]       # notes dropped; no "R.."
    assert themes.describe(party_ev, th, pt) == \
        "Tue 1 Apr 2025, 10:00–13:30 in Espoo: 4 photos with Eino K. and Helmi R. Mostly birthday."
    party_ev.people = []
    t = ev.trips[0]
    text = themes.describe(t, themes.event_themes(pt, t.image_ids)[0], pt)
    assert text.startswith("Trip to Riva del Garda (Italy), 12–13 Apr 2025: 4 photos over 2 days.")


def test_refine_by_theme(store):
    from photo_embed.facets import Refine
    from photo_embed.search import run_search

    s = store
    a = [s.add(f"2025-04-01 1{h}:00:00", 1) for h in range(3)]
    s.add("2025-04-01 14:00:00", 3)
    s.commit()
    res = run_search(s, Emb(), "april 2025", 10)
    assert res.facets["themes"][0] == dict(key="birthday", name="birthday", count=3)
    res = run_search(s, Emb(), "april 2025", 10, refine=Refine(themes=["birthday"]))
    assert sorted(h.image_id for h in res.hits) == a and res.facets["total"] == 3
    ev = events.compute(s)
    res = run_search(s, Emb(), "", 10, refine=Refine(events=[ev.events[0].id]))   # an event: its description
    assert res.event["id"] == ev.events[0].id and "Mostly birthday" in res.event["description"]
