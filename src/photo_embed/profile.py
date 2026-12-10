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

from .facequality import factor as face_factor
from .facequality import typicality, typicality_factor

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


PROBABLE_WEIGHT = 0.8   # a probable face is picked for the timeline only when clearly better


def probable_faces(probable, person_id: int) -> list[int]:
    """Unnamed faces that are probably this person (as "Include probable matches" in search)."""
    from .people import PROBABLY_SIM

    if probable is None:
        return []
    return [f for f, (p, sim, _) in probable.by_face.items() if p == person_id and sim >= PROBABLY_SIM]


def pictures(store, person_id: int, extra: list[int] = ()) -> list[dict]:
    """The person's photos, one per picture (a copy in a backup folder gives way, as in search):
    image id, date, date source, place and the best face of the person in it. `extra`: unnamed faces
    probably theirs, counted too (`probable` marks the pictures only they bring)."""
    rows = store.conn.execute(
        """SELECT f.id, f.content_hash, f.score, f.status = 'named',
                  (SELECT count(*) FROM faces g WHERE g.content_hash = f.content_hash
                    AND coalesce(g.status, '') NOT IN ('notface')) AS n
           FROM faces f WHERE f.person_id = ? AND f.status = 'named'""", (person_id,)).fetchall()
    extra = [int(f) for f in extra]
    for k in range(0, len(extra), 900):
        chunk = extra[k:k + 900]
        rows += store.conn.execute(
            f"""SELECT f.id, f.content_hash, f.score, 0,
                       (SELECT count(*) FROM faces g WHERE g.content_hash = f.content_hash
                         AND coalesce(g.status, '') NOT IN ('notface')) AS n
                FROM faces f WHERE f.id IN ({",".join("?" * len(chunk))}) AND f.status IS NULL""", chunk).fetchall()
    if not rows:
        return []
    px = store.face_px([f[0] for f in rows])
    rated = store.face_quality([f[0] for f in rows])
    best: dict[str, tuple] = {}
    named_in: set[str] = set()
    for fid, h, score, named, n in rows:
        quality = (score * min(px.get(fid, 0), GOOD_PX) / (1 + 0.15 * max(0, n - 1)) * (1 if named else PROBABLE_WEIGHT)
                   * face_factor(rated.get(fid)))   # light, sharpness, tilt and turn
        if named:
            named_in.add(h)
        if h not in best or quality > best[h][1]:
            best[h] = (fid, quality, bool(named))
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
    pics = [dict(image_id=shown[h][0], hash=h, taken=shown[h][1], date_source=shown[h][2], place=shown[h][3],
                 face_id=best[h][0], quality=best[h][1], probable=h not in named_in, face_named=best[h][2])
            for h in hashes if h in shown]
    # how like their other faces of the time each is (sunglasses, eyes closed, a grimace: less)
    typ = typicality(store.face_embeddings([p["face_id"] for p in pics]), np.array([_day(p["taken"]) for p in pics]))
    for p, t in zip(pics, typ):
        p["quality"] *= typicality_factor(float(t))
    return pics


def _day(taken) -> float:
    try:
        return float(datetime.fromisoformat(str(taken)[:10]).toordinal())
    except (TypeError, ValueError):
        return float("nan")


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
    return [dict(face_id=p["face_id"], image_id=p["image_id"], taken=p["taken"], date_source=p["date_source"],
                 probable=not p.get("face_named", True))
            for _, (_, p) in sorted(slots.items())]


RECENT_DAYS = 2 * 365   # a cover from their last two years (how they look now) when one is good enough
OLDER_WEIGHT = 0.55     # older faces count this much (by 6 years older; less before that)


def covers(store, person_ids=None) -> dict[int, int]:
    """person id -> the face shown for them: a good face picture (size, confidence, light,
    sharpness, straight on; see facequality), preferring recent photos."""
    from datetime import date

    where, args = "", ()
    if person_ids is not None:
        person_ids = [int(p) for p in person_ids]
        if not person_ids:
            return {}
        where, args = f" AND f.person_id IN ({','.join('?' * len(person_ids))})", tuple(person_ids)
    rows = store.conn.execute(
        f"""SELECT f.id, f.person_id, f.score,
                   (SELECT max(i.taken_at) FROM images i WHERE i.content_hash = f.content_hash)
            FROM faces f WHERE f.status = 'named'{where}""", args).fetchall()
    px = store.face_px([r[0] for r in rows])
    rated = store.face_quality([r[0] for r in rows])

    def day(t):
        try:
            return date.fromisoformat(t[:10]).toordinal()
        except (TypeError, ValueError):
            return None

    last: dict[int, int] = {}
    days = {}
    for fid, pid, _, taken in rows:
        days[fid] = d = day(taken)
        if d is not None and d > last.get(pid, 0):
            last[pid] = d
    typ: dict[int, float] = {}
    by_person: dict[int, list[int]] = {}
    for fid, pid, _, _ in rows:
        by_person.setdefault(pid, []).append(fid)
    for pid, fids in by_person.items():
        t = typicality(store.face_embeddings(fids),
                       np.array([np.nan if days[f] is None else float(days[f]) for f in fids]))
        typ.update(zip(fids, (float(x) for x in t)))
    best: dict[int, tuple[float, int]] = {}
    for fid, pid, score, _ in rows:
        q = score * min(px.get(fid, 0), GOOD_PX) * face_factor(rated.get(fid)) * typicality_factor(typ.get(fid))
        d = days[fid]
        if d is None:
            q *= OLDER_WEIGHT
        elif pid in last and last[pid] - d > RECENT_DAYS:
            years = (last[pid] - d - RECENT_DAYS) / 365
            q *= max(OLDER_WEIGHT, 1 - (1 - OLDER_WEIGHT) * years / 4)
        if pid not in best or q > best[pid][0]:
            best[pid] = (q, fid)
    return {pid: fid for pid, (_, fid) in best.items()}


def _cover(store, person_id: int) -> int | None:
    return covers(store, [person_id]).get(int(person_id))


def together(store, person_id: int, pics: list[dict], n: int = TOGETHER, probable=None) -> list[dict]:
    """The people most often in the same photos (named there, and with `probable` also probably
    there): [{id, name, photos, share, cover}]."""
    if not pics:
        return []
    hashes = [p["hash"] for p in pics]
    present: dict[str, set[int]] = {h: set() for h in hashes}
    for k in range(0, len(hashes), 900):
        chunk = hashes[k:k + 900]
        for h, pid in store.conn.execute(
                f"""SELECT content_hash, person_id FROM faces
                    WHERE content_hash IN ({",".join("?" * len(chunk))}) AND status = 'named'""", chunk):
            present[h].add(pid)
    if probable is not None:
        for h in hashes:
            present[h].update(probable.by_hash.get(h, {}))
    counts: Counter = Counter(pid for who in present.values() for pid in who if pid != person_id)
    names = dict(store.person_names())
    top = [(pid, c) for pid, c in counts.most_common() if pid in names][:n]
    cover = covers(store, [pid for pid, _ in top])
    return [dict(id=pid, name=names[pid], photos=c, share=round(c / len(pics), 3), cover=cover.get(pid))
            for pid, c in top]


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


def profile(store, person_id: int, pt=None, ev=None, probable=None) -> dict | None:
    """`probable` (people.Probable): also count the unnamed faces that are probably them, and the
    people probably in the same photos."""
    person = store.person(person_id)
    if person is None:
        return None
    pics = pictures(store, person_id, probable_faces(probable, person_id))
    dates = sorted(p["taken"] for p in pics if p["taken"])
    return dict(
        person=dict(person, cover=_cover(store, person_id), photos=len(pics), first=dates[0] if dates else None,
                    last=dates[-1] if dates else None, undated=len(pics) - len(dates),
                    probable=sum(p["probable"] for p in pics)),
        timeline=timeline(pics), together=together(store, person_id, pics, probable=probable),
        activities=activities(store, pt, pics),
        places=places(pics), events=events(ev, pics), years=years(pics))
