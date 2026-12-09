"""Caption context: what the index knows about a photo, as facts for a vision-language model."""

import numpy as np
import pytest

from photo_embed import captions, events
from photo_embed.store import Store


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "index.sqlite")
    s.root_id = s.add_root("photos", str(tmp_path / "photos")).id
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


def test_context_and_prompt(store):
    s = store
    iid = add(s, "2025-04-07 19:10:08", (60.2, 24.7), folder="Garda leiri", place="Espoo, Uusimaa, Finland")
    add(s, "2025-04-07 19:30:00", (60.2, 24.7), folder="Garda leiri")
    emb = np.ones(512, dtype=np.float32)
    ids = s.put_faces("h1", "f", [((0.6, 0.1, 0.1, 0.1), 0.9, emb), ((0.1, 0.1, 0.1, 0.1), 0.9, emb),
                                  ((0.4, 0.1, 0.1, 0.1), 0.9, emb), ((0.8, 0.8, 0.01, 0.01), 0.9, emb)])
    s.label_faces([ids[0]], "named", s.person_id("Venla"))
    s.label_faces([ids[1]], "named", s.person_id("Kaisu (purjehdus)"))
    s.conn.execute("INSERT INTO ocr VALUES (?, 'vision', ?, '')",
                   (iid, '[["FIN 2716", 0.9, [0,0,1,1]], ["x", 0.2, [0,0,1,1]]]'))
    s.set_caption("h1", "Rigging day")
    s.commit()

    c = captions.context(s, iid, events.compute(s), s.guessed_positions())
    assert c.people == ["Kaisu", "Venla"]          # left to right; the owner's note dropped
    assert c.others == 1                          # the tiny face is not counted
    assert c.when == "Monday 7 April 2025, evening (spring)"
    assert c.place == "Espoo, Uusimaa, Finland"
    assert c.event == "Garda leiri"
    assert c.text == "FIN 2716"                   # low-confidence OCR left out
    assert c.caption == "Rigging day"
    p = captions.prompt(c)
    assert "left to right: Kaisu, Venla." in p and "1 more person not recognised" in p
    assert "Call the recognised people by name" in p
    assert captions.prompt(None) == captions.INSTRUCTION


def test_context_without_camera_time(store):
    s = store
    add(s, "2025-06-01 12:00:00", (60.2, 24.7), place="Espoo, Uusimaa, Finland")
    nogps = add(s, "2025-06-01 13:00:00")                       # camera time, no GPS: place guessed
    wa = add(s, "2025-06-01", source="filename")                 # WhatsApp: no date, no place
    s.commit()
    g = s.guessed_positions()
    c = captions.context(s, nogps, None, g)
    assert c.place.startswith("probably Espoo")
    c = captions.context(s, wa, None, g)
    assert c.when is None and c.place is None and c.facts() == []
    assert captions.prompt(c) == captions.INSTRUCTION
