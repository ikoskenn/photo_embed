"""Automatic photo captions from a local vision-language model, told what is already known.

A generic captioner says "two girls on a boat". This one is given the facts the index has about a
photo: the people named in it (left to right, from the face boxes), when and where it was taken,
the event it belongs to when that has a real name, the text read from it (OCR) and the owner's own
caption. The model is asked to use those facts only where the photo supports them.

Everything runs locally (MLX on Apple Silicon); nothing leaves the machine.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .people import plain_name

IMAGE_SIZE = 1024        # longest side given to the model
MAX_TOKENS = 120
OCR_CHARS = 160
FACE_MIN_AREA = 0.002    # unnamed faces smaller than this (share of the image) are not counted

_MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
           "October", "November", "December"]


@dataclass
class Context:
    people: list[str] = field(default_factory=list)   # named, left to right
    others: int = 0                                    # faces not named
    when: str | None = None
    place: str | None = None
    event: str | None = None
    text: str | None = None
    caption: str | None = None
    tags: list[str] = field(default_factory=list)

    def facts(self) -> list[str]:
        out = []
        if self.people:
            who = ", ".join(self.people)
            out.append(f"Recognised people, left to right: {who}." if len(self.people) > 1
                       else f"Recognised person: {who}.")
        if self.others:
            out.append(f"{self.others} more {'person' if self.others == 1 else 'people'} not recognised."
                       if self.people else
                       f"{self.others} {'person' if self.others == 1 else 'people'}, not recognised.")
        if self.when:
            out.append(f"Taken: {self.when}.")
        if self.place:
            out.append(f"Place: {self.place}.")
        if self.event:
            out.append(f"Part of an album or event called \"{self.event}\".")
        if self.text:
            out.append(f"Text read from the photo: \"{self.text}\".")
        if self.caption:
            out.append(f"The owner's caption: \"{self.caption}\".")
        if self.tags:
            out.append(f"The owner's tags: {', '.join(self.tags)}.")
        return out


def _season(month: int, lat: float | None) -> str:
    south = lat is not None and lat < 0
    s = ["winter", "winter", "spring", "spring", "spring", "summer", "summer", "summer", "autumn",
         "autumn", "autumn", "winter"][month - 1]
    if south:
        s = {"winter": "summer", "summer": "winter", "spring": "autumn", "autumn": "spring"}[s]
    return s


def _when(taken: str | None, source: str | None, lat: float | None) -> str | None:
    if not taken or source != "exif":   # a date from a file name is when an image arrived, not when it was taken
        return None
    try:
        t = datetime.fromisoformat(taken[:19])
    except ValueError:
        return None
    s = f"{t:%A} {t.day} {_MONTHS[t.month - 1]} {t.year}"
    if len(taken) >= 16:
        h = t.hour
        s += ", " + ("night" if h < 5 else "morning" if h < 12 else "afternoon" if h < 17
                     else "evening" if h < 22 else "night")
    return f"{s} ({_season(t.month, lat)})"


def _place(store, iid: int, place: str | None, guesses: dict | None) -> str | None:
    if place:
        return place
    g = (guesses or {}).get(iid)
    if g:
        row = store.conn.execute(
            "SELECT place FROM images WHERE lat = ? AND lon = ? AND place IS NOT NULL LIMIT 1",
            (g[0], g[1])).fetchone()
        if row:
            return f"probably {row[0]} (from other photos taken around the same time)"
    return None


def _faces(store, content_hash: str) -> tuple[list[str], int]:
    named: list[tuple[float, str]] = []
    others = 0
    for x, w, h, status, name in store.conn.execute(
            """SELECT f.x, f.w, f.h, f.status, p.name FROM faces f LEFT JOIN people p ON p.id = f.person_id
               WHERE f.content_hash = ? AND coalesce(f.status, '') != 'notface'""", (content_hash,)):
        if status == "named" and name:
            name = plain_name(name)
            if name not in (n for _, n in named):
                named.append((x + w / 2, name))
        elif w * h >= FACE_MIN_AREA:
            others += 1
    return [n for _, n in sorted(named)], others


def _ocr(store, iid: int) -> str | None:
    got = store.ocr_lines(iid)
    if not got:
        return None
    words = [ln[0].strip() for ln in got[1] if len(ln) > 1 and ln[1] >= 0.5 and ln[0].strip()]
    s = " / ".join(words)
    if len(s.replace(" ", "")) < 3:
        return None
    return s if len(s) <= OCR_CHARS else s[:OCR_CHARS].rsplit(" ", 1)[0] + " …"


def context(store, image_id: int, ev=None, guesses: dict | None = None) -> Context:
    """What the index knows about a photo. ev: events.compute(store); guesses: store.guessed_positions()."""
    row = store.conn.execute(
        "SELECT content_hash, taken_at, date_source, lat, place FROM images WHERE id = ?", (image_id,)).fetchone()
    if not row:
        return Context()
    chash, taken, source, lat, place = row
    people, others = _faces(store, chash) if chash else ([], 0)
    c = Context(people=people, others=others, when=_when(taken, source, lat),
                place=_place(store, image_id, place, guesses), text=_ocr(store, image_id))
    if ev is not None:
        unit = ev.by_id.get(ev.event_of.get(image_id, ""))
        trip = ev.by_id.get(unit.trip) if unit is not None and unit.trip else None
        names = [u.title for u in (trip, unit) if u is not None and u.title and u.title_from in ("user", "folder")]
        if names:
            c.event = " – ".join(dict.fromkeys(names))
    if chash:
        c.caption = store.caption_for(chash) or store.conn.execute(   # else one written in the file
            "SELECT file_caption FROM images WHERE content_hash = ? AND file_caption IS NOT NULL LIMIT 1",
            (chash,)).fetchone()
        c.caption = c.caption[0] if isinstance(c.caption, tuple) else c.caption
        c.tags = [t["value"] for t in store.tags_for(chash) if t.get("kind") == "keyword"][:8]
    return c


INSTRUCTION = (
    "Describe this photo in one or two sentences for a searchable family photo archive: who is in it, "
    "what they are doing, where, and anything notable (objects, activities, text, the setting). "
    "Be concrete and factual. Don't describe the mood or the photo itself, and don't guess ages or "
    "relationships.")

NAMES = "Call the recognised people by name, matching them to the people you see from left to right. "
GUIDANCE = "Use a fact only if the photo is consistent with it; don't mention the date."


def prompt(ctx: Context | None) -> str:
    """The text given with the image; ctx None: no context (a plain caption)."""
    facts = ctx.facts() if ctx else []
    if not facts:
        return INSTRUCTION
    return INSTRUCTION + "\n\nWhat is known about this photo:\n" + "\n".join(f"- {f}" for f in facts) + \
        "\n\n" + (NAMES if ctx.people else "") + GUIDANCE


def load_image(path: str | os.PathLike, dest: Path, size: int = IMAGE_SIZE) -> Path:
    """The photo, EXIF-rotated and resized for the model, saved as JPEG at dest (kept as a cache)."""
    from . import images

    if not dest.exists():
        rgb, _ = images.open_rgb(Path(path))
        rgb.thumbnail((size, size))
        dest.parent.mkdir(parents=True, exist_ok=True)
        rgb.save(dest, quality=88)
    return dest


class Captioner:
    """A local vision-language model (mlx-vlm)."""

    def __init__(self, model_id: str):
        from mlx_vlm import load

        self.model_id = model_id
        self.model, self.processor = load(model_id)

    def caption(self, image: Path, text: str, max_tokens: int = MAX_TOKENS) -> str:
        from mlx_vlm import generate
        from mlx_vlm.prompt_utils import apply_chat_template

        p = apply_chat_template(self.processor, self.model.config, text, num_images=1)
        out = generate(self.model, self.processor, p, [str(image)], max_tokens=max_tokens,
                       temperature=0.0, verbose=False)
        return " ".join(getattr(out, "text", out).split())
