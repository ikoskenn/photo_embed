"""Image decoding (incl. HEIC and EXIF orientation), thumbnails and previews."""

from __future__ import annotations

import io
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

META_VERSION = 1  # bump when read_meta extracts more, to re-read existing photos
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


def read_meta(img: Image.Image) -> dict:
    """GPS position, camera, lens and exposure settings (missing values are None)."""
    meta = dict(lat=None, lon=None, alt=None, camera=None, lens=None, focal_mm=None, fnumber=None,
                exposure_s=None, iso=None)
    try:
        exif = img.getexif()
    except Exception:
        return meta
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
