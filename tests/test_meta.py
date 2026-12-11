"""Camera/GPS metadata, offline place names, and searching by place and camera."""
import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from photo_embed import images
from photo_embed.geo import Geocoder
from photo_embed.metadata import assign_places, backfill_meta
from photo_embed.store import Store


def jpeg(path: Path | None = None, gps=None, make="Canon", model="Canon EOS R5", lens="RF100-500mm F4.5-7.1 L IS USM"):
    exif = Image.Exif()
    exif[images.MAKE], exif[images.MODEL] = make, model
    exif[images.EXIF_IFD] = {images.LENS_MODEL: lens, images.FOCAL_LENGTH: 363.0, images.F_NUMBER: 8.0,
                             images.EXPOSURE_TIME: 1 / 1600, images.ISO: 400}
    if gps:
        (lat, latref), (lon, lonref) = gps
        exif[images.GPS_IFD] = {1: latref, 2: lat, 3: lonref, 4: lon}
    buf = io.BytesIO()
    Image.new("RGB", (32, 24), (90, 140, 200)).save(buf, "JPEG", exif=exif)
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(buf.getvalue())
    return buf.getvalue()


HANKO = (((59.0, 49.0, 25.0), "N"), ((22.0, 58.0, 9.0), "E"))   # 59.8236 N, 22.9692 E
SOUTH_WEST = (((33.0, 52.0, 0.0), "S"), ((151.0, 12.0, 0.0), "W"))


def test_read_meta():
    m = images.meta_from_bytes(jpeg(gps=HANKO))
    assert (m["lat"], m["lon"]) == (pytest.approx(59.82361, abs=1e-4), pytest.approx(22.96917, abs=1e-4))
    assert m["camera"] == "Canon EOS R5" and m["lens"].startswith("RF100-500")
    assert (m["focal_mm"], m["fnumber"], m["iso"]) == (363.0, 8.0, 400)
    assert m["exposure_s"] == pytest.approx(1 / 1600)
    m = images.meta_from_bytes(jpeg(gps=SOUTH_WEST))
    assert m["lat"] < 0 and m["lon"] < 0
    assert images.meta_from_bytes(jpeg(gps=(((0.0, 0.0, 0.0), "N"), ((0.0, 0.0, 0.0), "E"))))["lat"] is None
    assert images.meta_from_bytes(jpeg())["lat"] is None


@pytest.mark.parametrize("make, model, name", [
    ("NIKON CORPORATION", "NIKON Z 8", "Nikon Z 8"), ("Canon", "Canon EOS R5", "Canon EOS R5"),
    ("motorola", "motorola edge 20", "Motorola edge 20"), ("SAMSUNG", "GT-I9505", "Samsung GT-I9505"),
    ("Apple", "iPhone 13", "Apple iPhone 13"), (None, "X100V", "X100V"), ("GoPro", None, "GoPro"),
])
def test_camera_name(make, model, name):
    assert images.camera_name(make, model) == name


# A tiny GeoNames extract: name, ascii, alternate names, lat, lon, country, admin1, population
PLACES = [
    ("Hanko", "Hanko", "Hangoe,Hangö,Khanko", 59.8236, 22.9497, "FI", "01", 8000),
    ("Tvärminne", "Tvaerminne", "", 59.8440, 23.2470, "FI", "01", 600),
    ("Espoo", "Espoo", "Esbo", 60.2052, 24.6522, "FI", "01", 290000),
    ("Kauklahti", "Kauklahti", "Köklax", 60.1910, 24.5960, "FI", "01", 900),
    ("Itä-Pakila", "Itae-Pakila", "Itä-Pakila 66", 60.2400, 24.9600, "FI", "01", 20000),
    ("Bangkok", "Bangkok", "Krung Thep", 13.7540, 100.5014, "TH", "40", 5000000),
    ("Riva del Garda", "Riva del Garda", "", 45.8858, 10.8412, "IT", "17", 17000),
    ("Rewa", "Rewa", "Riva", 24.5326, 81.2923, "IN", "35", 230000),
    ("Lakki", "Lakki", "", 32.6070, 70.9120, "PK", "03", 20000),
]


@pytest.fixture
def geo(tmp_path):
    lines = ["\t".join([str(i), n, a, alts, str(lat), str(lon), "P", "PPL", cc, "", a1, "", "", "", str(pop),
                        "", "", "", ""]) for i, (n, a, alts, lat, lon, cc, a1, pop) in enumerate(PLACES)]
    g = Geocoder(tmp_path / "data")
    g.dir.mkdir(parents=True)
    g._build("\n".join(lines), "FI.01\tUusimaa\tUusimaa\t1\nTH.40\tBangkok\tBangkok\t2\n")
    return g


def test_geocoder(geo):
    hanko, tvarminne, kauklahti, sea, bkk = geo.lookup(
        [(59.824, 22.97), (59.845, 23.25), (60.192, 24.597), (59.5, 22.0), (13.75, 100.5)])
    assert hanko.label == "Hanko, Uusimaa, Finland" and "Hangö" in hanko.names and "Suomi" in hanko.names
    assert tvarminne.label == "Tvärminne (near Hanko), Uusimaa, Finland" and "Hanko" in tvarminne.names
    assert "Espoo" in kauklahti.names and "Esbo" in kauklahti.names          # nearby city searchable
    assert "66" not in kauklahti.names.split()                                # no digit names
    assert sea.label.startswith("50 km from") or "km from" in sea.label
    assert bkk.country == "TH" and "Thaimaa" in bkk.names


def test_backfill_places_and_search(tmp_path, geo):
    from photo_embed.library import scan_root
    from photo_embed.search import run_search

    photos = tmp_path / "photos"
    jpeg(photos / "trip/hanko.jpg", gps=HANKO)
    jpeg(photos / "trip/espoo.jpg", gps=(((60.0, 11.0, 28.0), "N"), ((24.0, 35.0, 46.0), "E")),
         make="NIKON CORPORATION", model="NIKON Z 8", lens="")
    jpeg(photos / "trip/nogps.jpg")
    store = Store(tmp_path / "data" / "index.sqlite")
    root = store.add_root("photos", str(photos))
    scan_root(store, store.root(root.id), "m", None)
    ids = {}
    for name in ("hanko", "espoo", "nogps"):  # "indexed" by an older version: no metadata yet
        ids[name] = store.upsert_image(root_id=root.id, rel_path=f"trip/{name}.jpg", size=1, mtime=0,
                                       content_hash=f"h-{name}")
        store.put_embedding(ids[name], "m", np.eye(4, dtype=np.float32)[len(ids) - 1])
    store.commit()
    assert store.stats()["meta_pending"] == 3
    assert backfill_meta(store) == 3 and store.stats()["meta_pending"] == 0
    assert store.stats()["with_gps"] == 2
    assert assign_places(store, tmp_path / "data", download=False) == 2
    assert store.photo(ids["hanko"])["place"] == "Hanko, Uusimaa, Finland"
    assert store.photo(ids["espoo"])["camera"] == "Nikon Z 8"

    class FakeEmbedder:
        key = "m"

        def embed_texts(self, texts):
            return np.array([[0, 0, 1, 0]], dtype=np.float32)  # most similar: nogps

    emb = FakeEmbedder()
    res = run_search(store, emb, "boats in Hangö", 3)                  # a place: only photos close by
    assert [h.image_id for h in res.hits] == [ids["hanko"]] and res.hits[0].km < 2
    assert res.near["radius_km"] == 10 and res.near["no_location"] == 1
    assert res.query.where.items[0].place == "Hangö" and res.semantic_text == "boats"
    res = run_search(store, emb, "boats in Hangö", 3, unlocated=True)  # also photos of unknown location
    assert [(h.image_id, h.located) for h in res.hits] == [(ids["nogps"], "unknown"), (ids["hanko"], "gps")]
    assert res.hits[0].score == pytest.approx(1 - 0.01) and "ranked a little lower" in res.note
    assert [h.image_id for h in run_search(store, emb, "Hangö", 3, unlocated=True).hits] == [ids["hanko"], ids["nogps"]]
    # lowercase "hanko" is also an ordinary word (a pitchfork): it doesn't match the place name
    res = run_search(store, emb, "boats hanko", 3)
    assert "HANKO" in res.query.not_places and res.mode != "boosted"
    assert all(w["kind"] != "place" for h in res.hits for w in h.why)

    # a camera time close to a photo with GPS places it there; a date from the file name does not
    from photo_embed import store as store_mod

    for name, taken, source in [("hanko", "2024-06-01 12:00:00", "exif"), ("espoo", "2024-06-01 18:00:00", "exif"),
                                ("nogps", "2024-06-01 13:30:00", "filename")]:
        store.conn.execute("UPDATE images SET taken_at = ?, date_source = ? WHERE id = ?", (taken, source, ids[name]))
    store.commit()
    store_mod._GUESSES.clear()
    assert store.guessed_positions() == {}
    store.conn.execute("UPDATE images SET date_source = 'exif' WHERE id = ?", (ids["nogps"],))
    store_mod._GUESSES.clear()
    assert store.guessed_positions()[ids["nogps"]][2] == 90                 # 90 minutes from the Hanko photo
    res = run_search(store, emb, "boats in Hangö", 3)
    assert [(h.image_id, h.located) for h in res.hits] == [(ids["nogps"], "guessed"), (ids["hanko"], "gps")]
    assert res.near["guessed"] == 1 and res.near["no_location"] == 0 and "placed by a photo taken within 3 h" in res.note
    assert ids["nogps"] not in [h.image_id for h in run_search(store, emb, "boats in Esbo", 3).hits]  # placed elsewhere
    store.conn.execute("UPDATE images SET taken_at = '2024-06-01 16:30:00' WHERE id = ?", (ids["nogps"],))
    store_mod._GUESSES.clear()                                              # nearer the Espoo photo now
    assert ids["nogps"] in [h.image_id for h in run_search(store, emb, "boats in Esbo", 3).hits]
    store.conn.execute("UPDATE images SET taken_at = '2024-06-02 09:00:00' WHERE id = ?", (ids["nogps"],))
    store_mod._GUESSES.clear()                                              # 15 h from both: unknown again
    assert run_search(store, emb, "boats in Hangö", 3).near["no_location"] == 1
    res = run_search(store, emb, "boats in Tvärminne", 3)              # ~16 km away: the radius grows
    assert [h.image_id for h in res.hits] == [ids["hanko"]] and res.near["radius_km"] == 20
    assert 10 < res.hits[0].km < 20
    res = run_search(store, emb, "boats near Bangkok", 3)              # nothing within the largest radius
    assert res.hits == [] and "no photos within 200 km of Bangkok" in res.note
    res = run_search(store, emb, "Esbo", 3)
    assert res.hits[0].image_id == ids["espoo"]
    res = run_search(store, emb, "camera:z8", 10)
    assert [h.image_id for h in res.hits] == [ids["espoo"]] and res.camera_label == "Nikon Z 8"
    res = run_search(store, emb, 'boats camera:"EOS R5"', 10)
    assert {h.image_id for h in res.hits} == {ids["hanko"], ids["nogps"]}
    assert run_search(store, emb, "camera:on", 10).hits == []            # "canON EOS": not a word start
    assert len(run_search(store, emb, "camera:rf100", 10).hits) == 2     # lens names match too
    res = run_search(store, emb, "camera:leica", 10)
    assert res.hits == [] and "no photos" in res.note

    # metadata edited (e.g. GPS removed) -> the file is re-read and the place cleared
    store.upsert_image(root_id=root.id, rel_path="trip/hanko.jpg", size=2, mtime=1, content_hash="h-hanko",
                       meta=images.meta_from_bytes(jpeg()))
    store.commit()
    assign_places(store, tmp_path / "data", download=False)
    assert store.photo(ids["hanko"])["place"] is None
    assert run_search(store, emb, "Hanko", 3).mode != "boosted"


def test_place_words(geo):
    from photo_embed import morph
    from photo_embed.places import find_place

    def found(q):
        f = find_place(q, geo)
        return (f.located.name, f.source, f.rest) if f else None

    assert found("boats in Hangö") == ("Hangö", "in Hangö", "boats")
    assert found("Hanko") == ("Hanko", "Hanko", "")                   # the whole query
    assert found("boats Hanko or Espoo") is None                     # OR between places: not a place filter
    assert found("EM Suomi") is None                                  # countries: left to name matching
    # several words: the whole name before any one of its words ("Riva" is also Rewa, India)
    assert found("Kaisu sailing in Riva del Garda") == ("Riva del Garda", "in Riva del Garda", "Kaisu sailing")
    assert found("purjehdus Riva del Gardassa") == ("Riva del Garda", "Riva del Gardassa", "purjehdus")
    assert find_place("sunset at Lake Garda", geo, "en") is None      # "Lake" alone is no place (nor "Lakki")
    if morph.voikko() is None:
        pytest.skip("libvoikko not installed")
    assert found("veneretki hangossa") is None                        # also an ordinary word: needs a capital
    assert found("veneretki Hangossa") == ("Hanko", "Hangossa", "veneretki")
    assert found("lapset Espoon lähellä") == ("Espoo", "Espoon lähellä", "lapset")


def test_truncated_jpeg_is_decoded():
    """A JPEG cut short (the end replaced by zeros, as after a failed copy) is indexed, not failed."""
    import io

    from PIL import Image

    from photo_embed.images import decode

    buf = io.BytesIO()
    Image.new("RGB", (640, 480), (200, 30, 30)).save(buf, "JPEG", quality=95)
    data = buf.getvalue()
    cut = data[: len(data) * 3 // 4] + bytes(4096)
    rgb, _ = decode(cut)
    assert rgb.size == (640, 480) and rgb.getpixel((5, 5))[0] > 150   # the top is still the picture
    assert rgb.getpixel((5, 475)) == (128, 128, 128)                   # the missing end: grey
