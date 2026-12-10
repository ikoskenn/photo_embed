"""A person's profile: their photos over time, who they are often with, what they do and where.

Computed when asked, from what the index has: the faces named as the person, the photos' dates and
places, the events and trips they belong to and each photo's themes (from its embedding).

    timeline   up to TIMELINE faces spread evenly over the time they appear in, the best face of each
               stretch (large, clearly detected, few other faces in the photo)
    together   the people most often named in the same photos
    activities their most frequent activities and occasions (themes), marked when more common than
               for people in general
    places     the towns of their photos (GPS), most photos first
    events     the trips and events they are in, most photos first
    years      photos per year
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime

import numpy as np

TIMELINE = 10
TOGETHER = 8
ACTIVITIES = 6
PLACES = 6
EVENTS = 6
MIN_PHOTOS = 3                                   # an activity: in at least this many of their photos
MORE = 1.5                                       # "more than others": this much more common than in
#                                                  photos of people in general
GOOD_PX = 200                                    # a face this large (pixels) is large enough


def _year_fraction(taken: str) -> float | None:
    """'2019-07-14 12:00:00' -> 2019.53 (for spacing the timeline)."""
    try:
        d = datetime.strptime(taken[:10], "%Y-%m-%d")
    except ValueError:
        return None
    return d.year + (d.timetuple().tm_yday - 1) / 366


def pictures(store, person_id: int) -> list[dict]:
    """The person's photos, one per picture (a copy in a backup folder gives way, as in search):
    image id, date, date source, place and the best face of the person in it."""
    faces = store.conn.execute(
        """SELECT f.id, f.content_hash, f.score,
                  (SELECT count(*) FROM faces g WHERE g.content_hash = f.content_hash
                    AND coalesce(g.status, '') NOT IN ('notface')) AS n
           FROM faces f WHERE f.person_id = ? AND f.status = 'named'""", (person_id,)).fetchall()
    if not faces:
        return []
    px = store.face_px([f[0] for f in faces])
    best: dict[str, tuple] = {}
    for fid, h, score, n in faces:
        quality = score * min(px.get(fid, 0), GOOD_PX) / (1 + 0.15 * max(0, n - 1))
        if h not in best or quality > best[h][1]:
            best[h] = (fid, quality)
    hashes = list(best)
    shown: dict[str, tuple] = {}
    for k in range(0, len(hashes), 900):
        chunk = hashes[k:k + 900]
        for iid, h, taken, source, place in store.conn.execute(
                f"""SELECT i.id, i.content_hash, i.taken_at, i.date_source, i.place FROM images i
                    JOIN roots r ON r.id = i.root_id
                    WHERE i.content_hash IN ({",".join("?" * len(chunk))}) AND i.missing_since IS NULL
                      AND r.removed_at IS NULL ORDER BY r.backup, i.id""", chunk):
            shown.setdefault(h, (iid, taken, source, place))
    return [dict(image_id=shown[h][0], hash=h, taken=shown[h][1], date_source=shown[h][2], place=shown[h][3],
                 face_id=best[h][0], quality=best[h][1]) for h in hashes if h in shown]


def timeline(pics: list[dict], n: int = TIMELINE) -> list[dict]:
    """Up to n faces spread evenly over the time the person appears in: the span is cut into n
    stretches of equal length and the best face of each is taken, preferring the middle of the
    stretch (so two picks don't sit side by side at a border); a stretch without photos is skipped."""
    dated = [(t, p) for p in pics if p["taken"] and (t := _year_fraction(p["taken"])) is not None]
    if not dated:
        return []
    lo, hi = min(t for t, _ in dated), max(t for t, _ in dated)
    width = (hi - lo) / n or 1.0
    slots: dict[int, tuple[float, dict]] = {}
    for t, p in dated:
        k = min(n - 1, int((t - lo) / width))
        off = abs(t - (lo + (k + 0.5) * width)) / (width / 2)   # 0 in the middle, 1 at the border
        score = p["quality"] * (1 - 0.6 * min(1.0, off))
        if k not in slots or score > slots[k][0]:
            slots[k] = (score, p)
    return [dict(face_id=p["face_id"], image_id=p["image_id"], taken=p["taken"], date_source=p["date_source"])
            for _, (_, p) in sorted(slots.items())]


def _cover(store, person_id: int) -> int | None:
    """The face shown for a person (as on the People page: the clearest, largest)."""
    row = store.conn.execute("""SELECT id FROM faces WHERE person_id = ? AND status = 'named'
                                ORDER BY score * w DESC LIMIT 1""", (person_id,)).fetchone()
    return row[0] if row else None


def together(store, person_id: int, pics: list[dict], n: int = TOGETHER) -> list[dict]:
    """The people most often named in the same photos: [{id, name, photos, share, cover}]."""
    if not pics:
        return []
    hashes = [p["hash"] for p in pics]
    counts: Counter = Counter()
    for k in range(0, len(hashes), 900):
        chunk = hashes[k:k + 900]
        for pid, c in store.conn.execute(
                f"""SELECT person_id, count(DISTINCT content_hash) FROM faces
                    WHERE content_hash IN ({",".join("?" * len(chunk))}) AND status = 'named' AND person_id != ?
                    GROUP BY person_id""", (*chunk, person_id)):
            counts[pid] += c
    names = dict(store.person_names())
    return [dict(id=pid, name=names[pid], photos=c, share=round(c / len(pics), 3), cover=_cover(store, pid))
            for pid, c in counts.most_common() if pid in names][:n]


def activities(store, pt, pics: list[dict], n: int = ACTIVITIES) -> list[dict]:
    """The person's most frequent activities and occasions (themes), at least MIN_PHOTOS photos each:
    [{key, label, photos, share, lift, more}]. `lift`: how much more common than in photos of people in
    general (the photos with anyone named), so "more than others" can be shown; not a filter, as a
    library full of one activity (sailing) would hide it from everyone."""
    from .themes import DOCUMENT_KEYS, LABEL, MINOR, VOCAB

    if pt is None or not len(pt.ids):
        return []
    rows = [pt.row_of[p["image_id"]] for p in pics if p["image_id"] in pt.row_of]
    if not rows:
        return []
    named = {h for (h,) in store.conn.execute("SELECT DISTINCT content_hash FROM faces WHERE status = 'named'")}
    people_rows = [r for i, h in store.conn.execute("SELECT id, content_hash FROM images WHERE missing_since IS NULL")
                   if h in named and (r := pt.row_of.get(i)) is not None]
    base = pt.tags[people_rows].mean(axis=0) if people_rows else pt.tags.mean(axis=0)
    mine = pt.tags[rows].sum(axis=0)
    out = []
    for j in np.flatnonzero(mine >= MIN_PHOTOS):
        key, group = VOCAB[j][0], VOCAB[j][3]
        if group not in ("activity", "occasion") or key in DOCUMENT_KEYS or key in MINOR:
            continue
        share = mine[j] / len(rows)
        lift = float(share / base[j]) if base[j] else None
        out.append(dict(key=key, label=LABEL[key], photos=int(mine[j]), share=round(float(share), 3),
                        lift=round(lift, 1) if lift else None, more=bool(lift and lift >= MORE)))
    return sorted(out, key=lambda a: -a["photos"])[:n]


def places(pics: list[dict], n: int = PLACES) -> list[dict]:
    from .facets import town

    counts = Counter(t for p in pics if (t := town(p["place"])))
    return [dict(name=t, photos=c) for t, c in counts.most_common(n)]


def events(ev, pics: list[dict], n: int = EVENTS) -> list[dict]:
    """The trips and events with the most of the person's photos: [{id, title, start, end, photos}]."""
    if ev is None:
        return []
    counts = Counter(u for p in pics if (u := ev.unit_of.get(p["image_id"])))
    out = []
    for uid, c in counts.most_common():
        u = ev.by_id.get(uid)
        if u is None or u.hidden:
            continue
        evs = getattr(u, "events", None) or [u]
        out.append(dict(id=uid, title=u.title, start=evs[0].start, end=evs[-1].end, photos=c,
                        trip=hasattr(u, "events")))
        if len(out) == n:
            break
    return out


def years(pics: list[dict]) -> list[dict]:
    counts = Counter(p["taken"][:4] for p in pics if p["taken"] and p["taken"][:4].isdigit())
    if not counts:
        return []
    lo, hi = int(min(counts)), int(max(counts))
    return [dict(year=y, photos=counts.get(str(y), 0)) for y in range(lo, hi + 1)]


def profile(store, person_id: int, pt=None, ev=None) -> dict | None:
    person = store.person(person_id)
    if person is None:
        return None
    pics = pictures(store, person_id)
    dates = sorted(p["taken"] for p in pics if p["taken"])
    return dict(
        person=dict(person, cover=_cover(store, person_id), photos=len(pics), first=dates[0] if dates else None,
                    last=dates[-1] if dates else None, undated=len(pics) - len(dates)),
        timeline=timeline(pics), together=together(store, person_id, pics), activities=activities(store, pt, pics),
        places=places(pics), events=events(ev, pics), years=years(pics))
