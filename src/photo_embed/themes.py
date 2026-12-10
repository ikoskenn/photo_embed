"""Themes: what photos seem to show (activities, occasions, scenes), from the image embeddings.

Each theme is a text prompt; SigLIP gives a calibrated probability that a photo matches it,
sigmoid(cos * scale + bias). A photo gets the themes at THRESHOLD or above (at most
MAX_PER_PHOTO, most likely first). SigLIP's probabilities are conservative: on a family library,
photos at 0.01–0.1 were nearly all right (football, dinner, birthday, lake, screenshots), so the
threshold is low. Nothing is stored: themes are computed from the stored embeddings when needed.

Events and trips get the themes of at least EVENT_SHARE of their photos, and a short description
written from what is known (dates, places, people, themes): a template, not a language model.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from . import timing
from .people import plain_name

THRESHOLD = 0.02
MAX_PER_PHOTO = 3
EVENT_SHARE = 0.25
DOCUMENT_SHARE = 0.5   # events mostly of documents / screenshots are flagged (hidden by default)

# (key, label, prompt after "a photo of ", group)
VOCAB: list[tuple[str, str, str, str]] = [
    ("sailing", "sailing", "sailing a small sailboat", "activity"),
    ("regatta", "regatta", "a sailing regatta with many small dinghies", "activity"),
    ("rigging", "boats on shore", "rigging a sailboat on the shore", "activity"),
    ("motorboat", "motorboat", "riding a motorboat", "activity"),
    ("kayaking", "kayaking", "kayaking", "activity"),
    ("swimming", "swimming", "swimming", "activity"),
    ("skiing", "skiing", "downhill skiing", "activity"),
    ("xc_skiing", "cross-country skiing", "cross-country skiing", "activity"),
    ("skating", "skating", "ice skating", "activity"),
    ("sledding", "sledding", "sledding in the snow", "activity"),
    ("hiking", "hiking", "hiking in a forest", "activity"),
    ("cycling", "cycling", "cycling", "activity"),
    ("running", "running", "running a race", "activity"),
    ("football", "football", "playing football", "activity"),
    ("ball_games", "ball games", "playing a ball game", "activity"),
    ("gymnastics", "gymnastics", "gymnastics", "activity"),
    ("playground", "playground", "children at a playground", "activity"),
    ("playing", "children playing", "children playing", "activity"),
    ("camping", "camping", "camping with a tent", "activity"),
    ("fishing", "fishing", "fishing", "activity"),
    ("berries", "picking berries", "picking berries or mushrooms", "activity"),
    ("gardening", "gardening", "gardening", "activity"),
    ("cooking", "cooking", "cooking in a kitchen", "activity"),
    ("baking", "baking", "baking", "activity"),
    ("board_game", "board games", "playing a board game", "activity"),
    ("video_game", "video games", "playing video games", "activity"),
    ("crafts", "crafts", "children doing crafts", "activity"),
    ("music", "playing music", "playing a musical instrument", "activity"),
    ("reading", "reading", "reading a book", "activity"),
    ("building", "building or repairs", "a construction or repair job", "activity"),
    ("birthday", "birthday", "a birthday party with a cake", "occasion"),
    ("christmas", "Christmas", "Christmas with a Christmas tree", "occasion"),
    ("easter", "Easter", "Easter decorations", "occasion"),
    ("midsummer", "midsummer", "a midsummer bonfire", "occasion"),
    ("party", "party", "a party", "occasion"),
    ("wedding", "wedding", "a wedding", "occasion"),
    ("graduation", "graduation", "a graduation celebration", "occasion"),
    ("dinner", "dinner", "people eating dinner at a table", "occasion"),
    ("restaurant", "restaurant", "a restaurant", "occasion"),
    ("cafe", "café", "a cafe", "occasion"),
    ("concert", "concert", "a concert", "occasion"),
    ("show", "performance", "a stage performance", "occasion"),
    ("awards", "award ceremony", "an award ceremony with medals", "occasion"),
    ("meeting", "meeting", "a meeting or a lecture", "occasion"),
    ("school", "school", "a school classroom", "occasion"),
    ("group", "group photo", "a group photo of people", "occasion"),
    ("selfie", "selfie", "a selfie", "occasion"),
    ("travel", "travelling", "travelling with luggage", "occasion"),
    ("airport", "airport", "an airport", "place"),
    ("airplane", "airplane", "an airplane", "place"),
    ("train", "train", "a train", "place"),
    ("car", "car", "a car", "place"),
    ("hotel", "hotel room", "a hotel room", "place"),
    ("harbor", "harbor", "a harbor with boats", "place"),
    ("beach", "beach", "a beach", "place"),
    ("pool", "swimming pool", "a swimming pool", "place"),
    ("sauna", "sauna", "a sauna", "place"),
    ("cottage", "cottage", "a summer cottage", "place"),
    ("garden", "garden", "a garden", "place"),
    ("city", "city", "a city street", "place"),
    ("old_town", "old town", "an old town with historic buildings", "place"),
    ("church", "church", "a church", "place"),
    ("museum", "museum", "a museum exhibition", "place"),
    ("shop", "shopping", "shopping in a store", "place"),
    ("sports_hall", "sports hall", "an indoor sports hall", "place"),
    ("stadium", "stadium", "a stadium", "place"),
    ("home", "at home", "a living room at home", "place"),
    ("lake", "lake", "a lake landscape", "nature"),
    ("sea", "sea", "the sea", "nature"),
    ("forest", "forest", "a forest", "nature"),
    ("mountains", "mountains", "mountains", "nature"),
    ("snow", "snow", "a snowy landscape", "nature"),
    ("sunset", "sunset", "a sunset", "nature"),
    ("flowers", "flowers", "flowers", "nature"),
    ("dog", "dog", "a dog", "animal"),
    ("cat", "cat", "a cat", "animal"),
    ("horse", "horse", "a horse", "animal"),
    ("birds", "birds", "birds", "animal"),
    ("baby", "baby", "a baby", "people"),
    ("food", "food", "a plate of food", "thing"),
    ("cake", "cake", "a cake", "thing"),
    ("drawing", "drawing", "a child's drawing", "thing"),
    ("lego", "Lego", "lego bricks", "thing"),
    ("document", "document", "a paper document with text", "document"),
    ("screenshot", "screenshot", "a screenshot of a phone screen", "document"),
    ("screen", "screen", "a computer screen", "document"),
    ("receipt", "receipt", "a receipt", "document"),
    ("whiteboard", "whiteboard", "a whiteboard", "document"),
    ("map", "map", "a map", "document"),
]
KEYS = [v[0] for v in VOCAB]
LABEL = {v[0]: v[1] for v in VOCAB}
DOCUMENT_KEYS = {v[0] for v in VOCAB if v[3] == "document"}
MINOR = {"selfie", "group", "car", "home", "travel"}   # true, but say little about an event: not in descriptions

_TEXT: dict[str, np.ndarray] = {}            # model key -> prompt embeddings
_CACHE: dict[tuple, "PhotoThemes"] = {}      # (db path, model key) -> themes of every visible photo
_LOCK = threading.Lock()


@dataclass
class PhotoThemes:
    generation: int
    ids: np.ndarray        # image ids, in Store.visible order
    prob: np.ndarray       # (photos, themes) probabilities
    tags: np.ndarray       # (photos, themes) bool: the photo's themes
    row_of: dict[int, int]

    def of(self, image_id: int) -> list[tuple[str, float]]:
        """The photo's themes, most likely first: [(key, probability)]."""
        i = self.row_of.get(image_id)
        if i is None:
            return []
        js = np.flatnonzero(self.tags[i])
        return sorted(((KEYS[j], float(self.prob[i, j])) for j in js), key=lambda x: -x[1])

    def share(self, image_ids) -> dict[str, float]:
        """Fraction of these photos with each theme (only themes some have)."""
        rows = [self.row_of[i] for i in image_ids if i in self.row_of]
        if not rows:
            return {}
        frac = self.tags[rows].mean(axis=0)
        return {KEYS[j]: float(frac[j]) for j in np.flatnonzero(frac)}


def compute(store, embedder) -> PhotoThemes | None:
    """Themes of every visible photo; None if the model gives no probabilities (CLIP) or isn't loaded."""
    cal = getattr(embedder, "calibration", lambda: None)() if embedder is not None else None
    if cal is None:
        return None
    gen = store.generation()
    key = (str(store.db_path.resolve()), embedder.key)
    with _LOCK:
        hit = _CACHE.get(key)
        if hit and hit.generation == gen:
            return hit
    with timing.span("themes"):
        return _compute(store, embedder, cal, gen, key)


def _compute(store, embedder, cal, gen, key) -> PhotoThemes:
    with _LOCK:
        text = _TEXT.get(embedder.key)
    if text is None:
        text = embedder.embed_texts([f"a photo of {v[2]}" for v in VOCAB]).astype(np.float32)
        with _LOCK:
            _TEXT[embedder.key] = text
    mat, meta, _ = store.visible(embedder.key)
    if not len(meta):
        prob = np.zeros((0, len(VOCAB)), dtype=np.float32)
    else:
        scale, bias = cal
        prob = (1 / (1 + np.exp(-(mat @ text.T * scale + bias)))).astype(np.float32)
    tags = prob >= THRESHOLD
    if len(prob) and MAX_PER_PHOTO < len(VOCAB):   # keep each photo's most likely few
        kth = -np.partition(-prob, MAX_PER_PHOTO - 1, axis=1)[:, MAX_PER_PHOTO - 1:MAX_PER_PHOTO]
        tags &= prob >= kth
    ids = np.array([m[0] for m in meta], dtype=np.int64)
    out = PhotoThemes(gen, ids, prob, tags, {int(i): n for n, i in enumerate(ids)})
    with _LOCK:
        _CACHE[key] = out
    return out


def event_themes(pt: PhotoThemes | None, image_ids) -> tuple[list[dict], bool]:
    """(themes of at least EVENT_SHARE of the photos, most common first; mostly documents?)."""
    if pt is None:
        return [], False
    share = pt.share(image_ids)
    docs = sum(1 for i in image_ids if any(k in DOCUMENT_KEYS for k, _ in pt.of(i)))
    themes = [dict(key=k, label=LABEL[k], share=round(v, 2)) for k, v in sorted(share.items(), key=lambda x: -x[1])
              if v >= EVENT_SHARE and k not in DOCUMENT_KEYS and k not in MINOR]
    return themes[:4], bool(image_ids) and docs >= DOCUMENT_SHARE * len(image_ids)


def _and(words: list[str]) -> str:
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def _day(s: str) -> str:
    d = datetime.fromisoformat(s)
    return f"{d.day} {['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'][d.month - 1]}"


def describe(unit, themes: list[dict], pt: PhotoThemes | None = None) -> str:
    """A sentence or two from what is known: when, where, who, what. `unit` is an Event or a Trip."""
    from .events import Trip, _date_label

    trip = isinstance(unit, Trip)
    n = len(unit.image_ids)
    places = [p.split(",")[0] for p, _ in unit.places]
    country = unit.places[0][0].rsplit(",", 1)[-1].strip() if unit.places and "," in unit.places[0][0] else ""
    people = list(dict.fromkeys(plain_name(nm) for _, nm, _ in unit.people[:4]))
    when = _date_label(unit.start, unit.end)
    if trip:
        days = (datetime.fromisoformat(unit.end).date() - datetime.fromisoformat(unit.start).date()).days + 1
        where = f" to {places[0]}" + (f" ({country})" if country and country != "Finland" else "") if places else ""
        text = f"Trip{where}, {when}: {n} photos over {days} days"
    else:
        t0, t1 = unit.start[11:16], unit.end[11:16]
        text = f"{when}, {t0}" + (f"–{t1}" if t1 != t0 else "") + (f" in {places[0]}" if places else "") + f": {n} photo{'s' * (n != 1)}"
    if people:
        text += " with " + (", ".join(people) + " and others" if len(unit.people) > 4 else _and(people))
    if not text.endswith("."):   # a name can end in one: "Helmi R."
        text += "."
    if themes:
        words = [t["label"] for t in themes]
        text += f" Mostly {_and(words[:2])}" + (f"; also {_and(words[2:])}" if words[2:] else "") + "."
    if len(places) > 1:
        text += f" Also {_and(places[1:])}."
    if trip and pt is not None:
        text += _days(unit, pt)
    return text


def _days(trip, pt: PhotoThemes) -> str:
    """Day by day: the main theme of each day, consecutive days with the same theme together."""
    by_day: dict[str, list[int]] = {}
    for e in trip.events:
        by_day.setdefault(e.start[:10], []).extend(e.image_ids)
    runs: list[list] = []   # [first day, last day, theme]
    for day, ids in sorted(by_day.items()):
        share = {k: v for k, v in pt.share(ids).items() if k not in DOCUMENT_KEYS and k not in MINOR}
        top = max(share, key=share.get) if share and max(share.values()) >= EVENT_SHARE else None
        label = LABEL[top] if top else "–"
        if runs and runs[-1][2] == label:
            runs[-1][1] = day
        else:
            runs.append([day, day, label])
    if len(runs) < 2 or all(r[2] == "–" for r in runs):
        return ""
    def span(a: str, b: str) -> str:
        if a == b:
            return _day(a)
        return f"{a[8:10].lstrip('0')}–{_day(b)}" if a[:7] == b[:7] else f"{_day(a)} – {_day(b)}"

    parts = [f"{span(a, b)} {t}" for a, b, t in runs if t != "–"]
    return " Day by day: " + " · ".join(parts) + "."


def counts(pt: PhotoThemes | None, rows: np.ndarray) -> list[dict]:
    """Themes among these photos (rows of Store.visible), most common first."""
    if pt is None or not len(rows) or not len(pt.tags):
        return []
    c = pt.tags[rows].sum(axis=0)
    order = np.argsort(-c, kind="stable")
    return [dict(key=KEYS[j], name=LABEL[KEYS[j]], count=int(c[j])) for j in order if c[j]]


def mask(pt: PhotoThemes | None, keys: list[str], n: int) -> np.ndarray:
    """Photos with every one of these themes (all photos if none can be told)."""
    m = np.ones(n, dtype=bool)
    if pt is None or len(pt.tags) != n:
        return m
    for k in keys:
        if k in KEYS:
            m &= pt.tags[:, KEYS.index(k)]
    return m

