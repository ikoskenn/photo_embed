"""Captions that photo programs store in the file: read with the other metadata, filler ignored,
searchable, shown, re-read once for photos indexed before."""
import io
import struct

import numpy as np
import pytest
from PIL import Image

from photo_embed import images
from photo_embed.store import Store

DESC, XP_TITLE, XP_COMMENT, USER_COMMENT, EXIF_IFD = 0x010E, 0x9C9B, 0x9C9C, 0x9286, 0x8769


def jpeg(exif: dict | None = None, sub: dict | None = None, xmp: str | None = None, iptc: str | None = None) -> bytes:
    img = Image.new("RGB", (32, 24), (120, 90, 60))
    ex = Image.Exif()
    for k, v in (exif or {}).items():
        ex[k] = v
    if sub:
        ex.get_ifd(EXIF_IFD).update(sub)
    buf = io.BytesIO()
    kw = {"exif": ex.tobytes()} if (exif or sub) else {}
    if xmp:
        kw["xmp"] = xmp.encode()
    img.save(buf, "JPEG", **kw)
    data = buf.getvalue()
    if iptc:   # Photoshop APP13 with one IPTC record: 2:120 caption
        rec = b"\x1c\x02\x78" + struct.pack(">H", len(iptc.encode())) + iptc.encode()
        if len(rec) % 2:
            rec += b"\0"
        block = b"8BIM" + struct.pack(">H", 0x0404) + b"\0\0" + struct.pack(">I", len(rec)) + rec
        seg = b"Photoshop 3.0\0" + block
        data = data[:2] + b"\xff\xed" + struct.pack(">H", len(seg) + 2) + seg + data[2:]
    return data


def caption(data: bytes):
    with Image.open(io.BytesIO(data)) as img:
        return images.read_meta(img)["file_caption"]


XMP = ('<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
       '<rdf:Description xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:description><rdf:Alt>'
       '<rdf:li xml:lang="fi">Mökillä</rdf:li><rdf:li xml:lang="x-default">At the cottage &amp; sauna</rdf:li>'
       '</rdf:Alt></dc:description></rdf:Description></rdf:RDF></x:xmpmeta>')


def xp(text):   # Windows' XP* tags: UTF-16LE bytes, zero-terminated
    return tuple((text + "\0").encode("utf-16-le"))


@pytest.mark.parametrize("data, expected", [
    (jpeg(xmp=XMP), "At the cottage & sauna"),                                  # Lightroom, digiKam
    (jpeg(iptc="Regatta start, second race"), "Regatta start, second race"),    # Photoshop, agencies
    (jpeg({DESC: "Grandma's 80th birthday"}), "Grandma's 80th birthday"),
    (jpeg({XP_COMMENT: xp("Kesä mökillä")}), "Kesä mökillä"),                     # Windows Explorer
    (jpeg({XP_TITLE: xp("Sunset over the bay")}), "Sunset over the bay"),
    (jpeg(sub={USER_COMMENT: b"ASCII\0\0\0First day at school"}), "First day at school"),
    (jpeg(sub={USER_COMMENT: b"UNICODE\0" + "Juhannus".encode("utf-16-be")}), "Juhannus"),
    (jpeg({DESC: "OLYMPUS DIGITAL CAMERA         "}), None),                     # camera filler
    (jpeg({DESC: "DSC_0042.JPG"}), None),
    (jpeg({DESC: "SONY DSC"}), None),
    (jpeg({DESC: "DCIM\\100GOPRO\\GOPR0042.JPG"}), None),                         # a camera's folder
    (jpeg(sub={USER_COMMENT: b"\0" * 64}), None),
    (jpeg(sub={USER_COMMENT: b"METADATA-START\x8cUU\xde\xad\xbe\xef" + bytes(range(1, 40))}), None),
    (jpeg(sub={USER_COMMENT: b"ASCII\0\0\0" + "†".encode() * 20}), None),
    (jpeg({DESC: "Pysäköinti satamassa".encode()}), "Pysäköinti satamassa"),   # UTF-8 bytes (a phone)
    (jpeg({DESC: "Çeşme harbour".encode()}), "Çeşme harbour"),
    (jpeg({DESC: "Ääni".encode("latin-1")}), "Ääni"),                              # real Latin-1 stays
    (jpeg({DESC: "Muokattu Nokian muokkaussovelluksella"}), None),                 # a phone editor's note
    (jpeg({DESC: "Edited with Snapseed"}), None),
    (jpeg({DESC: "Muokattu kuva mökiltä".encode()}), "Muokattu kuva mökiltä"),             # a caption: kept
    (jpeg({DESC: "Made in heaven: our wedding"}), "Made in heaven: our wedding"),
    (jpeg(), None),
])
def test_read_caption(data, expected):
    assert caption(data) == expected


def test_caption_first_found_wins():
    """The XMP description (what current programs write) before the older EXIF one."""
    assert caption(jpeg({DESC: "Old text"}, xmp=XMP)) == "At the cottage & sauna"
    assert caption(jpeg({DESC: "OLYMPUS DIGITAL CAMERA"}, iptc="Finish line")) == "Finish line"


def library(tmp_path):
    photos = tmp_path / "photos"
    photos.mkdir()
    store = Store(tmp_path / "data" / "index.sqlite")
    root = store.add_root("photos", str(photos))
    store.set_root_status(root.id, "online")
    return store, root, photos


def test_stored_searchable_and_shown(tmp_path):
    store, root, photos = library(tmp_path)
    (photos / "a.jpg").write_bytes(jpeg({DESC: "Grandma's birthday party"}))
    meta = images.read_meta_file(str(photos / "a.jpg"))
    a = store.upsert_image(root_id=root.id, rel_path="a.jpg", size=1, mtime=0, content_hash="ha", meta=meta)
    copy = store.upsert_image(root_id=root.id, rel_path="copy.jpg", size=1, mtime=0, content_hash="ha", meta={})
    store.commit()
    assert store.photo(a)["file_caption"] == "Grandma's birthday party"
    assert store.photo(copy)["file_caption"] is None
    hits = {i for i, *_ in store.conn.execute(
        "SELECT image_id FROM text_fts WHERE text_fts MATCH 'notes : birthday'")}
    assert hits == {a, copy}                                   # the copy is found by it too


def test_photos_read_before_are_read_again(tmp_path):
    """Photos whose metadata was read before captions were: counted as pending, re-read by the pass."""
    from photo_embed.metadata import backfill_meta

    store, root, photos = library(tmp_path)
    (photos / "a.jpg").write_bytes(jpeg({DESC: "Regatta prize giving"}))
    a = store.upsert_image(root_id=root.id, rel_path="a.jpg", size=1, mtime=0, content_hash="ha", meta={})
    store.conn.execute("UPDATE images SET meta_version = 1 WHERE id = ?", (a,))
    store.put_embedding(a, "m", np.eye(4, dtype=np.float32)[0])
    store.commit()
    assert store.stats()["meta_pending"] == 1
    assert backfill_meta(store) == 1
    assert store.stats()["meta_pending"] == 0 and store.photo(a)["file_caption"] == "Regatta prize giving"
    assert store.conn.execute("SELECT count(*) FROM text_fts WHERE text_fts MATCH 'notes : prize'").fetchone()[0] == 1


def test_upgrade_reads_captioned_photos_again(tmp_path):
    """v10: photos with a caption are read again (captions are read better), the rest are not."""
    import sqlite3

    store, root, _ = library(tmp_path)
    a = store.upsert_image(root_id=root.id, rel_path="a.jpg", size=1, mtime=0, content_hash="ha",
                           meta={"file_caption": "PysÃ¤kÃ¶inti"})
    store.upsert_image(root_id=root.id, rel_path="b.jpg", size=1, mtime=0, content_hash="hb", meta={})
    store.commit()
    store.conn.close()
    conn = sqlite3.connect(tmp_path / "data" / "index.sqlite")
    conn.execute("UPDATE meta SET value = '9' WHERE key = 'schema_version'")
    conn.commit()
    conn.close()
    store = Store(tmp_path / "data" / "index.sqlite")
    pending = store.conn.execute("SELECT id FROM images WHERE meta_version IS NULL").fetchall()
    assert pending == [(a,)]


def test_upgrade_adds_the_column(tmp_path):
    import sqlite3

    store, root, _ = library(tmp_path)
    store.conn.close()
    conn = sqlite3.connect(tmp_path / "data" / "index.sqlite")
    conn.execute("ALTER TABLE images DROP COLUMN file_caption")
    conn.execute("UPDATE meta SET value = '8' WHERE key = 'schema_version'")
    conn.commit()
    conn.close()
    store = Store(tmp_path / "data" / "index.sqlite")
    assert "file_caption" in [r[1] for r in store.conn.execute("PRAGMA table_info(images)")]
