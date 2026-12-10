"""Image decoding (incl. HEIC and EXIF orientation), thumbnails and previews."""

from __future__ import annotations

import html
import io
import re
from pathlib import Path

from PIL import Image, ImageFile, ImageOps

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:  # HEIC support is optional
    pass

THUMB_SIZE = 384
PREVIEW_SIZE = 2048

EXIF_IFD = 0x8769
DATETIME_ORIGINAL = 0x9003
DATETIME = 0x0132

Image.MAX_IMAGE_PIXELS = 300_000_000  # large panoramas are fine; decompression bombs are not
# A file cut short (a copy that failed partway, often ending in zero bytes) still has most of the
# picture: decode what is there, the rest is grey, as photo viewers show it, instead of failing.
ImageFile.LOAD_TRUNCATED_IMAGES = True


def _taken_at(img: Image.Image) -> str | None:
    try:
        exif = img.getexif()
        value = exif.get_ifd(EXIF_IFD).get(DATETIME_ORIGINAL) or exif.get(DATETIME)
    except Exception:
        return None
    if not value or not isinstance(value, str):
        return None
    # "YYYY:MM:DD HH:MM:SS" -> "YYYY-MM-DD HH:MM:SS"
    value = value.strip().replace("\x00", "")
    if len(value) >= 10 and value[4] == ":" and value[7] == ":":
        value = value[:4] + "-" + value[5:7] + "-" + value[8:]
    return value or None


# ---- camera metadata & GPS ------------------------------------------------------

META_VERSION = 2  # bump when read_meta extracts more, to re-read existing photos (2: captions)
GPS_IFD = 0x8825
MAKE, MODEL = 0x010F, 0x0110
EXPOSURE_TIME, F_NUMBER, ISO, FOCAL_LENGTH = 0x829A, 0x829D, 0x8827, 0x920A
LENS_MAKE, LENS_MODEL = 0xA433, 0xA434

_BRANDS = {"NIKON CORPORATION": "Nikon", "NIKON": "Nikon", "OLYMPUS IMAGING CORP.": "Olympus",
           "OLYMPUS CORPORATION": "Olympus", "OM DIGITAL SOLUTIONS": "OM System", "SAMSUNG": "Samsung",
           "SONY": "Sony", "FUJIFILM": "Fujifilm", "PENTAX CORPORATION": "Pentax", "RICOH IMAGING COMPANY, LTD.": "Ricoh",
           "EASTMAN KODAK COMPANY": "Kodak", "PANASONIC": "Panasonic", "HUAWEI": "Huawei", "LG ELECTRONICS": "LG",
           "MOTOROLA": "Motorola", "XIAOMI": "Xiaomi", "NOKIA": "Nokia", "HMD GLOBAL": "Nokia", "DJI": "DJI",
           "GOPRO": "GoPro", "APPLE": "Apple", "GOOGLE": "Google", "ONEPLUS": "OnePlus", "CANON": "Canon"}


def _text(v) -> str | None:
    if isinstance(v, bytes):
        v = v.decode("utf-8", "replace")
    if not isinstance(v, str):
        return None
    v = " ".join(v.replace("\x00", " ").split())
    return v or None


def _num(v) -> float | None:
    if isinstance(v, (tuple, list)):
        v = v[0] if v else None
    try:
        f = float(v)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    return f if f == f and f not in (float("inf"), float("-inf")) else None  # drop NaN/inf


def camera_name(make: str | None, model: str | None) -> str | None:
    """ "NIKON CORPORATION" + "NIKON Z 8" -> "Nikon Z 8"; "Canon" + "Canon EOS R5" -> "Canon EOS R5"."""
    make, model = _text(make), _text(model)
    if not model:
        return _BRANDS.get(make.upper(), make) if make else None
    if not make:
        return model
    brand = _BRANDS.get(make.upper()) or _BRANDS.get(make.split()[0].upper()) or make.split()[0]
    first = model.split()[0].upper()
    if first in (make.split()[0].upper(), brand.upper()):
        model = model.split(" ", 1)[1] if " " in model else model
        if model.upper() == brand.upper():
            return brand
    return f"{brand} {model}"


def _gps(exif) -> tuple[float, float, float | None] | None:
    try:
        g = exif.get_ifd(GPS_IFD)
    except Exception:
        return None
    if not g or 2 not in g or 4 not in g:
        return None

    def coord(value, ref, neg):
        try:
            d, m, s = (float(x) for x in value)
        except (TypeError, ValueError, ZeroDivisionError):
            return None
        c = d + m / 60 + s / 3600
        return -c if (_text(ref) or "").upper().startswith(neg) else c

    lat, lon = coord(g.get(2), g.get(1), "S"), coord(g.get(4), g.get(3), "W")
    if lat is None or lon is None or not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    if abs(lat) < 1e-6 and abs(lon) < 1e-6:  # 0,0: phones write this when they have no fix
        return None
    alt = _num(g.get(6))
    if alt is not None and g.get(5) in (1, b"\x01"):
        alt = -alt
    return round(lat, 6), round(lon, 6), round(alt, 1) if alt is not None else None


# ---- captions stored in the file -----------------------------------------------------------

IMAGE_DESCRIPTION, XP_TITLE, XP_COMMENT, USER_COMMENT = 0x010E, 0x9C9B, 0x9C9C, 0x9286
CAPTION_MAX = 2000
# what cameras and phones write by themselves (compared in lower case, spaces collapsed)
_FILLER = {"olympus digital camera", "sony dsc", "digital camera", "default", "exif_jpeg_picture",
           "exif jpeg picture", "image", "picture", "photo", "untitled", "no title", "none", "description",
           "samsung", "dcim", "user comments", "screenshot", "lg", "huawei", "kodak", "minolta dsc",
           "konica minolta digital camera", "camera", "hdr", "panorama", "processed with vsco", "vivo"}
_FILLER_START = ("lead technologies", "metadata-start",
                 "copyright", "(c)", "©", "<kenox", "<digimax", "jkjk", "dcim/", "dcim\\")   # dcim: a camera's folder


def _decode_text(v) -> str | None:
    """Text from an EXIF/IPTC value: str, bytes (UTF-8, else Latin-1) or Windows' UTF-16 bytes."""
    if isinstance(v, (tuple, list)):   # XP* tags: UTF-16LE as a sequence of byte values
        try:
            v = bytes(v)
        except (TypeError, ValueError):
            return None
        return _text(v.decode("utf-16-le", "ignore"))
    if isinstance(v, bytes):
        try:
            v = v.decode("utf-8")
        except UnicodeDecodeError:
            v = v.decode("latin-1")
    return _text(v)


def _user_comment(v) -> str | None:
    """EXIF UserComment: an 8-byte charset prefix, then text; cameras fill it with zeros, spaces or
    their own binary data."""
    if not isinstance(v, bytes):
        return _text(v)
    head, body = v[:8], v[8:]
    if head == b"ASCII\0\0\0":
        return _decode_text(body)
    if head == b"UNICODE\0":
        for enc in ("utf-16-be", "utf-16-le"):   # the byte order follows the file's, so try both
            t = body.decode(enc, "ignore")
            if t and sum(c.isprintable() for c in t) >= 0.95 * len(t):
                return _text(t)
        return None
    return None   # undefined or JIS: no way to tell text from binary


# notes a phone's or a program's editor adds: "Muokattu Nokian muokkaussovelluksella", "Edited with
# Snapseed", "Redigerad med Foton". Only that form ("edited with <an app>"): a caption that just
# starts with "Muokattu" is kept.
_EDITOR_NOTE = re.compile(
    r"(muokattu|käsitelty|tehty|luotu)\s+(\S+\s+){0,3}\S*(sovelluksella|ohjelmalla|ohjelmistolla|editorilla)"
    r"|(edited|created|processed|enhanced|retouched)\s+(with|using|in)\s+[a-z][\w.+-]*(\s+[\w.+-]+){0,3}"
    r"|(redigerad|bearbetad|skapad)\s+(med|i)\s+[a-zåäö][\w.+-]*(\s+[\w.+-]+){0,3}",
    re.IGNORECASE)


def fix_mojibake(text: str) -> str:
    """UTF-8 text read as Latin-1 or Windows-1252 ("PysÃ¤kÃ¶inti" -> "Pysäköinti"), as some phones'
    captions come out. Only changed when the bytes really are UTF-8: real Latin-1 text ("Ääni")
    isn't valid UTF-8 and stays as it is."""
    if text.isascii():
        return text
    for enc in ("latin-1", "cp1252"):
        try:
            fixed = text.encode(enc).decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
        return fixed
    return text


def is_caption(text: str | None) -> bool:
    """A person's words, not filler a camera wrote or binary data."""
    if not text:
        return False
    low = " ".join(text.lower().split())
    if low in _FILLER or low.startswith(_FILLER_START) or _EDITOR_NOTE.fullmatch(low):
        return False
    chars = [c for c in text if not c.isspace()]
    alnum = sum(c.isalnum() for c in chars)
    if alnum < 3 or alnum < 0.6 * len(chars):
        return False
    if any(not c.isprintable() for c in text):
        return False
    if re.fullmatch(r"(img|dsc[nf]?|pict?|dcp|cimg|sam|wp|pxl|p|_?mg)[_-]?\d[\d_-]*(\.\w{2,4})?", low):
        return False   # a camera's file name: "DSC_0042", "IMG_1234.JPG"
    return True


def _xmp_description(img: Image.Image) -> str | None:
    raw = img.info.get("xmp")
    if not raw:
        return None
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", "ignore")
    m = re.search(r"<dc:description>\s*<rdf:Alt>(.*?)</rdf:Alt>", raw, re.S)
    if not m:
        return None
    items = re.findall(r"<rdf:li([^>]*)>(.*?)</rdf:li>", m.group(1), re.S)
    pick = next((t for a, t in items if "x-default" in a), items[0][1] if items else None)
    return _text(html.unescape(pick)) if pick else None


def _iptc_caption(img: Image.Image) -> str | None:
    try:
        from PIL import IptcImagePlugin

        info = IptcImagePlugin.getiptcinfo(img) or {}
    except Exception:
        return None
    v = info.get((2, 120))
    if isinstance(v, list):
        v = v[0] if v else None
    return _decode_text(v)


def read_caption(img: Image.Image, exif=None) -> str | None:
    """A caption stored in the file by a photo program, or None. Looked for where programs keep it:
    XMP description (Lightroom, digiKam, Apple Photos), IPTC caption (Photoshop, newspapers), EXIF
    ImageDescription, Windows' title and comment, and EXIF UserComment when it holds text."""
    if exif is None:
        try:
            exif = img.getexif()
        except Exception:
            exif = {}
    try:
        sub = exif.get_ifd(EXIF_IFD) if exif else {}
    except Exception:
        sub = {}
    candidates = (
        lambda: _xmp_description(img),
        lambda: _iptc_caption(img),
        lambda: _decode_text(exif.get(IMAGE_DESCRIPTION)) if exif else None,
        lambda: _decode_text(exif.get(XP_COMMENT)) if exif else None,
        lambda: _decode_text(exif.get(XP_TITLE)) if exif else None,
        lambda: _user_comment(sub.get(USER_COMMENT)),
    )
    for get in candidates:
        try:
            text = get()
        except Exception:
            continue
        if text:
            text = fix_mojibake(text)
        if is_caption(text):
            return text[:CAPTION_MAX]
    return None


def read_meta(img: Image.Image) -> dict:
    """GPS position, camera, lens, exposure settings and a caption (missing values are None)."""
    meta = dict(lat=None, lon=None, alt=None, camera=None, lens=None, focal_mm=None, fnumber=None,
                exposure_s=None, iso=None, file_caption=None)
    try:
        exif = img.getexif()
    except Exception:
        exif = None
    meta["file_caption"] = read_caption(img, exif)
    if not exif:
        return meta
    gps = _gps(exif)
    if gps:
        meta["lat"], meta["lon"], meta["alt"] = gps
    meta["camera"] = camera_name(exif.get(MAKE), exif.get(MODEL))
    try:
        sub = exif.get_ifd(EXIF_IFD)
    except Exception:
        sub = {}
    lens = _text(sub.get(LENS_MODEL))
    if lens and lens.lower() not in ("unknown", "----"):
        meta["lens"] = lens
    focal, fnum, exp, iso = (_num(sub.get(t)) for t in (FOCAL_LENGTH, F_NUMBER, EXPOSURE_TIME, ISO))
    meta["focal_mm"] = round(focal, 1) if focal and focal > 0 else None
    meta["fnumber"] = round(fnum, 1) if fnum and fnum > 0 else None
    meta["exposure_s"] = exp if exp and exp > 0 else None
    meta["iso"] = int(iso) if iso and iso > 0 else None
    return meta


def read_meta_file(path: str) -> dict:
    """Metadata straight from a file: only the header is read, not the pixels."""
    with Image.open(path) as img:
        return read_meta(img)


def decode_with_meta(data: bytes) -> tuple[Image.Image, str | None, dict]:
    with Image.open(io.BytesIO(data)) as img:
        taken_at, meta = _taken_at(img), read_meta(img)
        img = ImageOps.exif_transpose(img)
        img.load()
        return img.convert("RGB"), taken_at, meta


def meta_from_bytes(data: bytes) -> dict:
    with Image.open(io.BytesIO(data)) as img:
        return read_meta(img)


def decode(data: bytes) -> tuple[Image.Image, str | None]:
    """Decode to an upright RGB image; also returns the EXIF capture time."""
    with Image.open(io.BytesIO(data)) as img:
        taken_at = _taken_at(img)
        img = ImageOps.exif_transpose(img)
        img.load()
        return img.convert("RGB"), taken_at


def open_rgb(path: Path) -> tuple[Image.Image, str | None]:
    return decode(Path(path).read_bytes())


def save_resized(rgb: Image.Image, dest: Path, size: int, quality: int = 82) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    t = rgb.copy()
    t.thumbnail((size, size))
    tmp = dest.with_name(dest.name + ".tmp")
    t.save(tmp, "JPEG", quality=quality)
    tmp.replace(dest)  # atomic: readers never see a half-written file


def thumb_rel_path(content_hash: str) -> str:
    """Thumbnails are named by content hash: duplicates share one, moves keep it."""
    digest = content_hash.split("-", 1)[-1]
    return f"thumbs/{digest[:2]}/{digest}.jpg"
