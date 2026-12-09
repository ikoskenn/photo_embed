"""Stable photo identity: a hash of the *image data*, not the whole file.

Editing metadata (EXIF/XMP/IPTC captions, keywords, ratings) must not change a
photo's identity, otherwise annotations would detach from it. For JPEG we hash
every segment except the metadata ones (APP0–APP13, APP15, COM); APP14 (Adobe)
is kept because it affects how the pixels decode. Other formats fall back to a
hash of the whole file, which is still stable as long as the file isn't edited.

The prefix ("jpeg1-", "file1-") records the method, so it can evolve later.
"""

from __future__ import annotations

import hashlib

_JPEG_SKIP = set(range(0xE0, 0xEE)) | {0xEF, 0xFE}  # APP0..APP13, APP15, COM


def image_data_hash(data: bytes) -> str:
    if data[:2] == b"\xff\xd8":
        digest = _jpeg_image_data_digest(data)
        if digest:
            return "jpeg1-" + digest
    return "file1-" + hashlib.sha256(data).hexdigest()


def _jpeg_image_data_digest(data: bytes) -> str | None:
    """SHA-256 over the non-metadata JPEG segments; None if the file looks malformed."""
    h = hashlib.sha256(b"\xff\xd8")
    i, n = 2, len(data)
    while i + 4 <= n:
        if data[i] != 0xFF:
            return None
        marker = data[i + 1]
        if marker == 0xFF:  # fill byte
            i += 1
            continue
        if marker == 0x01 or 0xD0 <= marker <= 0xD8:  # standalone markers
            i += 2
            continue
        if marker == 0xD9:  # EOI before any scan: not a real image
            return None
        length = int.from_bytes(data[i + 2:i + 4], "big")
        if length < 2 or i + 2 + length > n:
            return None
        if marker == 0xDA:  # start of scan: header + entropy-coded data to the end
            h.update(data[i:])
            return h.hexdigest()
        if marker not in _JPEG_SKIP:
            h.update(data[i:i + 2 + length])
        i += 2 + length
    return None
