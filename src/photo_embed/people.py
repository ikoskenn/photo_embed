"""People: grouping similar unnamed faces so they can be named together, and suggesting names.

Faces come from faces.py. Grouping is greedy, the same way as in the model
comparison (scripts/faces_eval.py): the face with the most look-alikes and
its look-alikes form a group, then the next one among the rest, and so on.
A group is therefore "faces like this one", not a chain of faces each like
the next, so one wrong face can't pull in a whole other person.

The thresholds are for InsightFace (ArcFace) embeddings and come from the
comparison on the user's own photos.
"""

from __future__ import annotations

import re
import threading
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import timing

GROUP_SIM = 0.45      # cosine similarity for "looks like the same person" when grouping
SUGGEST_SIM = 0.40    # group ↔ named person, for pre-filling the name
MIN_PX = 40           # smaller faces (background people) are left out of groups unless asked for
REGROUP_SECONDS = 60  # while faces are still being found, group again at most this often
CHUNK = 512


def plain_name(name: str) -> str:
    """The name without the owner's note: "Eino K. (sailing)" -> "Eino K." (for descriptions, not for telling people apart)."""
    return re.sub(r"\s*\([^)]*\)", "", name).strip() or name


def group(emb: np.ndarray, threshold: float = GROUP_SIM) -> list[np.ndarray]:
    """Group rows of `emb` (L2-normalised): lists of row indices, biggest group first, each ordered from
    its most typical face to the least similar one (handy for deselecting the odd ones out)."""
    n = len(emb)
    if n == 0:
        return []
    neighbours: list[np.ndarray] = []
    sims: list[np.ndarray] = []
    for s in range(0, n, CHUNK):
        block = emb[s:s + CHUNK] @ emb.T
        for row in block:
            idx = np.flatnonzero(row >= threshold)
            neighbours.append(idx)
            sims.append(row[idx])
    counts = np.array([len(x) for x in neighbours])
    taken = np.zeros(n, dtype=bool)
    groups = []
    for i in np.argsort(-counts, kind="stable"):
        if taken[i]:
            continue
        idx, sim = neighbours[i], sims[i]
        keep = ~taken[idx]
        members = idx[keep][np.argsort(-sim[keep], kind="stable")]
        taken[members] = True
        groups.append(members)
    groups.sort(key=len, reverse=True)
    return groups


def without(groups: list[np.ndarray], face_ids) -> tuple[list[np.ndarray], int]:
    """`groups` with these faces taken out (empty groups dropped, biggest first again), and how many
    were taken out."""
    if not groups:
        return [], 0
    out = np.fromiter((int(f) for f in face_ids), dtype=np.int64)
    sizes = [len(g) for g in groups]
    keep = ~np.isin(np.concatenate(groups), out)
    parts = np.split(keep, np.cumsum(sizes)[:-1])
    left = [g[k] for g, k in zip(groups, parts) if k.any()]
    left.sort(key=len, reverse=True)
    return left, int((~keep).sum())


class Suggester:
    """Who an unnamed face or group most likely is, among the named people."""

    def __init__(self, ids: np.ndarray, emb: np.ndarray, person_ids: np.ndarray, rejects: dict,
                 own: dict[int, int] | None = None):
        self.emb, self.person_ids, self.rejects = emb, person_ids, rejects
        self.people = np.unique(person_ids)
        self.ids = ids                       # face ids; -1 for faces shared by family members (sharing.py)
        self.own = own if own is not None else {int(p): int(n) for p, n in zip(*np.unique(person_ids, return_counts=True))}
        self.decided: dict[int, tuple[int, int]] = {}   # face id -> (person id, source): named by a family member

    @classmethod
    def load(cls, store) -> Suggester:
        """The named faces here, and the faces family members shared of people known here."""
        ids, emb = store.face_vectors("status = 'named'")
        owner = dict(store.conn.execute("SELECT id, person_id FROM faces WHERE status = 'named'").fetchall())
        person_ids = np.array([owner[int(i)] for i in ids], dtype=np.int64)
        own = {int(p): int(n) for p, n in zip(*np.unique(person_ids, return_counts=True))}
        shared_pids, shared_emb = store.shared_face_vectors()
        if len(shared_pids):
            ids = np.concatenate([ids, np.full(len(shared_pids), -1, dtype=np.int64)])
            emb = np.concatenate([emb, shared_emb])
            person_ids = np.concatenate([person_ids, shared_pids])
        rejects = defaultdict(set)
        for fid, pid in store.conn.execute("SELECT face_id, person_id FROM face_rejects"):
            rejects[fid].add(pid)
        sugg = cls(ids, emb, person_ids, rejects, own)
        if store.conn.execute("SELECT 1 FROM shared_decisions LIMIT 1").fetchone():
            from .sharing import decided_faces

            sugg.decided, theirs_not = decided_faces(store)   # family members' decisions about photos here
            for fid, pids in theirs_not.items():
                rejects[fid] |= pids
        return sugg

    def best(self, emb: np.ndarray, face_ids=(), top: int = 3) -> tuple[int, float] | None:
        """(person id, similarity) for faces `emb` (one group), or None if nobody is close enough."""
        if not len(self.emb) or not len(emb):
            return None
        center = emb[: min(len(emb), 20)].mean(axis=0)
        center /= np.linalg.norm(center) or 1.0
        sims = self.emb @ center
        refused = set().union(*(self.rejects.get(int(f), set()) for f in face_ids)) if len(face_ids) else set()
        best = None
        for pid in self.people:
            if int(pid) in refused:
                continue
            s = np.sort(sims[self.person_ids == pid])[-top:].mean()
            if best is None or s > best[1]:
                best = (int(pid), float(s))
        return best if best and best[1] >= SUGGEST_SIM else None


class Groups:
    """Groups of unnamed faces, kept between requests. Naming only removes faces from them; they are
    formed again when new faces have been found (at most every REGROUP_SECONDS) or named faces become
    unnamed again."""

    def __init__(self):
        self._lock = threading.Lock()
        self._key = None
        self._groups: list[np.ndarray] = []   # face ids
        self._ids: set[int] = set()
        self._at = 0.0
        self._small = 0

    def get(self, store, min_px: int = MIN_PX, force: bool = False) -> tuple[list[np.ndarray], int]:
        """(groups of still unnamed face ids, number of small faces left out)."""
        with self._lock:
            unnamed = {r[0] for r in store.conn.execute("SELECT id FROM faces WHERE status IS NULL")}
            new = unnamed - self._ids
            stale = (self._key != min_px or force
                     or (new and (min(new) <= max(self._ids, default=0)          # unnamed again
                                  or time.time() - self._at > REGROUP_SECONDS)))  # newly found
            if stale:
                self._regroup(store, min_px)
            still = np.fromiter(unnamed, dtype=np.int64, count=len(unnamed))
            groups = [g[np.isin(g, still)] for g in self._groups]
            return [g for g in groups if len(g)], self._small

    def split_off(self, face_ids) -> None:
        """These faces don't belong to the group they were in (deselected when naming it): each becomes a
        group of its own, at the end, until faces are grouped again."""
        out = np.array([int(i) for i in face_ids], dtype=np.int64)
        with self._lock:
            groups = [g[~np.isin(g, out)] for g in self._groups]
            self._groups = [g for g in groups if len(g)] + [np.array([i]) for i in out if int(i) in self._ids]

    def _regroup(self, store, min_px: int) -> None:
        with timing.span("grouping"):
            self._regroup_now(store, min_px)

    def _regroup_now(self, store, min_px: int) -> None:
        ids, emb = store.face_vectors("status IS NULL")
        px = store.face_px(ids)
        keep = np.array([px.get(int(i), 0) >= min_px for i in ids], dtype=bool) if len(ids) else np.zeros(0, bool)
        self._small = int((~keep).sum())
        self._groups = [ids[keep][g] for g in group(emb[keep])]
        self._ids = {int(i) for i in ids}
        self._key, self._at = min_px, time.time()


# ---- "probably": unnamed faces that very closely match someone named ------------------------

PROBABLY_SIM = 0.50   # measured on the user's faces: 98% of named faces found, 1 of 400 strangers named
PROBABLY_REFRESH = 120  # while faces are still being found, recompute at most this often
MIN_OWN_FOR_SEARCH = 3  # a person's "probably them" photos count in searches once this many faces are named
                        # here: until then, matches found only through faces shared by others are suggestions
REVIEW_SIM = 0.45     # suggestions to confirm (People page, photo view): 3 of 400 strangers got a name here

_probable_lock = threading.Lock()
_probable_cache: dict = {}   # db path -> (labels version, top face id, time, result)


class Probable:
    """Who each unnamed face most likely is. `by_face`: every face close enough to review (REVIEW_SIM);
    `by_hash` / `by_person`: only the "probably them" ones (PROBABLY_SIM), for search."""

    def __init__(self, by_face: dict[int, tuple[int, float, str]], not_searched: set[int] = frozenset(),
                 faces_not_searched: set[int] = frozenset(), decided: dict[int, int] | None = None):
        self.by_face = by_face                      # face id -> (person id, similarity, content hash)
        self.decided = decided or {}                # face id -> share source: named so by a family member
        self.by_hash: dict[str, dict[int, float]] = {}
        self.by_person: dict[int, set[str]] = defaultdict(set)
        for fid, (pid, sim, h) in by_face.items():
            if sim >= PROBABLY_SIM and pid not in not_searched and fid not in faces_not_searched:
                self.by_hash.setdefault(h, {})
                self.by_hash[h][pid] = max(self.by_hash[h].get(pid, 0.0), sim)
                self.by_person[pid].add(h)

    def for_person(self, person_id: int) -> list[tuple[int, float]]:
        """(face id, similarity) suggested for this person, most similar first."""
        return sorted(((f, sim) for f, (p, sim, _) in self.by_face.items() if p == person_id), key=lambda x: -x[1])


def compute_probable(store, threshold: float = None, top: int = 3, chunk: int = 2048) -> Probable:
    """Each unnamed face's most likely person: the mean similarity to their `top` most similar named
    faces, kept if at least `threshold`. That mean is never above the single most similar face, so it
    is only worked out where that one alone reaches the threshold (the result is the same, much faster)."""
    threshold = REVIEW_SIM if threshold is None else threshold
    with timing.span("probable"):
        sugg = Suggester.load(store)
        hashes = dict(store.conn.execute("SELECT id, content_hash FROM faces WHERE status IS NULL").fetchall())
        if not len(sugg.emb):
            return _with_decisions({}, sugg, hashes, set())
        ids, emb = store.face_vectors("status IS NULL")
        order = np.argsort(sugg.person_ids, kind="stable")   # each person's named faces side by side
        ref, owner = sugg.emb[order], sugg.person_ids[order]
        starts = np.flatnonzero(np.r_[True, owner[1:] != owner[:-1]])
        ends = np.r_[starts[1:], len(owner)]
        persons = owner[starts]                              # ascending, as before: ties go to the lowest id
        column = {int(p): j for j, p in enumerate(persons)}
        refused = defaultdict(list)                          # face -> columns of people it isn't
        for fid, pids in sugg.rejects.items():
            refused[fid] = [column[p] for p in pids if p in column]
        by_face: dict[int, tuple[int, float, str]] = {}
        for s in range(0, len(ids), chunk):
            part = ids[s:s + chunk]
            sims = emb[s:s + chunk] @ ref.T
            closest = np.maximum.reduceat(sims, starts, axis=1)          # faces x people
            for row, fid in enumerate(part.tolist()):
                if fid in refused:
                    closest[row, refused[fid]] = -1.0
            score = np.full(closest.shape, -1.0)
            rows, cols = np.nonzero(closest >= threshold)
            for j in np.unique(cols):
                r = rows[cols == j]
                k = min(top, int(ends[j] - starts[j]))
                block = sims[r, starts[j]:ends[j]]
                score[r, j] = -np.partition(-block, k - 1, axis=1)[:, :k].mean(axis=1)
            best = score.max(axis=1)
            who = persons[score.argmax(axis=1)]
            for row in np.flatnonzero(best >= threshold):
                fid = int(part[row])
                by_face[fid] = (int(who[row]), round(float(best[row]), 3), hashes[fid])
        # people known here mostly from faces others shared: their matches are only suggestions for now
        shared = {int(p) for p in np.unique(sugg.person_ids[sugg.ids < 0])}
        return _with_decisions(by_face, sugg, hashes, {p for p in shared if sugg.own.get(p, 0) < MIN_OWN_FOR_SEARCH})


DECIDED_SIM = 0.99   # shown for a face a family member named on the same photo


def _with_decisions(by_face: dict, sugg: Suggester, hashes: dict, not_searched: set[int]) -> Probable:
    """Faces family members named on photos they share with this library: suggested as they named them
    (before any look-alike), unless someone here said it isn't them. Suggestions only: not searched."""
    decided = {}
    for fid, (pid, source) in sugg.decided.items():
        if fid in hashes and pid not in sugg.rejects.get(fid, ()):
            by_face[fid] = (pid, DECIDED_SIM, hashes[fid])
            decided[fid] = source
    return Probable(by_face, not_searched, set(decided), decided)


def probable(store) -> Probable:
    """compute_probable(), cached: again after any naming, and every PROBABLY_REFRESH s while new faces
    come. One computation at a time: a request arriving meanwhile waits for it (and gets its result)."""
    top, labels = store.faces_version().split(":")
    with _probable_lock:
        hit = _probable_cache.get(str(store.db_path))
        if hit and hit[0] == labels and (hit[1] == top or time.time() - hit[2] < PROBABLY_REFRESH):
            return hit[3]
        result = compute_probable(store)
        _probable_cache[str(store.db_path)] = (labels, top, time.time(), result)
        return result


_warming: dict[str, str] = {}     # db path -> "running" / "again"
_warm_lock = threading.Lock()


def warm(db_path) -> None:
    """Work the probable matches (and events) out again in the background now, after naming faces, so
    the next page that needs them doesn't wait for it. Asked again while running: once more when done."""
    from . import events
    from .store import Store

    path = str(db_path)
    with _warm_lock:
        if path in _warming:
            _warming[path] = "again"
            return
        _warming[path] = "running"

    def run():
        try:
            while True:
                s = Store(Path(path))
                try:
                    probable(s)
                    events.compute(s)           # events show who is in them: changed too
                finally:
                    s.close()
                with _warm_lock:
                    if _warming[path] != "again":
                        del _warming[path]
                        return
                    _warming[path] = "running"
        except Exception as e:                  # the next request computes them itself
            print(f"probable matches not worked out in the background: {e}", flush=True)
            with _warm_lock:
                _warming.pop(path, None)

    threading.Thread(target=run, name="probable-warm", daemon=True).start()
