"""Library roots: scanning folders, detecting offline roots, queueing work.

Safety rules (photo folders may be network shares that come and go):
- A root that is missing, unreadable or *empty* is "offline", never "everything
  was deleted". Its images stay in the index (thumbnails are local, so they
  remain searchable) and nothing is marked missing.
- An error in the middle of a scan aborts the scan without marking anything.
- Files not found by a complete scan are only *marked* missing (hidden from
  search); deleting them from the index is a separate, explicit `prune`.
"""

from __future__ import annotations

import os
import time
import unicodedata
from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterator

if TYPE_CHECKING:
    from .store import Root, Store

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".tif", ".tiff", ".bmp", ".gif"}

# NAS/OS housekeeping folders: Synology (@eaDir thumbnails, #recycle, #snapshot),
# QNAP (.@__thumb, @Recycle), Windows, Linux. Hidden (dot) folders are skipped too.
EXCLUDED_DIRS = {"@eaDir", "#recycle", "#snapshot", "@Recycle", "@Recently-Snapshot",
                 "$RECYCLE.BIN", "System Volume Information", "lost+found"}

MTIME_TOLERANCE = 2.0  # seconds; SMB/NFS/FAT report mtimes with different precision


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def rel(path: str, root_path: str) -> str:
    """`path` relative to `root_path`, NFC, with "/" between folders on every system (stored in the index)."""
    return nfc(os.path.relpath(path, root_path)).replace(os.sep, "/")


def resolve_path(root_path: str, rel_path: str) -> str:
    """Absolute path for a stored (NFC) relative path.

    Files whose names contain e.g. ä/ö may be exposed in decomposed (NFD) form
    by some protocols (macOS SMB); try that spelling if the NFC one is absent.
    """
    p = os.path.join(root_path, rel_path)
    if not os.path.exists(p):
        alt = os.path.join(root_path, unicodedata.normalize("NFD", rel_path))
        if os.path.exists(alt):
            return alt
    return p


# A share that has been idle may need a moment: the Mac mounts it again (autofs) and the NAS spins
# its disks up. A failed check is therefore repeated once after this many seconds before going offline.
RETRY_WAIT = 10.0


def check_online(path: str) -> tuple[bool, str]:
    if not os.path.isdir(path):
        return False, "folder not found (share not mounted?)"
    try:
        with os.scandir(path) as it:
            if next(it, None) is None:
                return False, "folder is empty (share not mounted?)"
    except OSError as e:
        return False, f"cannot read folder: {e.strerror or e}"
    return True, "ok"


def _skip_sets(skip: list[str] | None) -> tuple[set[str], set[str]]:
    """Skip entries: a plain name skips folders with that name anywhere; "a/b" skips that relative path."""
    names, paths = set(), set()
    for x in skip or []:
        x = nfc(x.strip().replace("\\", "/").strip("/"))
        if x:
            (paths if "/" in x else names).add(x)
    return names, paths


def walk(root_path: str, exclude: str | None = None,
         skip: list[str] | None = None) -> Iterator[tuple[str, int, float]]:
    """Yield (nfc relative path, size, mtime) of image files. Raises OSError on read errors."""
    skip_names, skip_paths = _skip_sets(skip)
    stack = [root_path]
    while stack:
        current = stack.pop()
        with os.scandir(current) as it:
            for entry in it:
                name = entry.name
                if name.startswith("."):
                    continue
                if entry.is_dir(follow_symlinks=False):
                    if name in EXCLUDED_DIRS or (exclude and os.path.abspath(entry.path) == exclude):
                        continue
                    if skip_names or skip_paths:
                        if nfc(name) in skip_names or rel(entry.path, root_path) in skip_paths:
                            continue
                    stack.append(entry.path)
                elif os.path.splitext(name)[1].lower() in IMAGE_EXTS and entry.is_file():
                    st = entry.stat()
                    yield rel(entry.path, root_path), st.st_size, st.st_mtime


@dataclass
class ScanResult:
    root: str
    online: bool
    detail: str
    files: int = 0
    queued: int = 0
    missing: int = 0
    returned: int = 0
    seconds: float = 0.0


def scan_root(store: "Store", root: "Root", model: str, ocr_engine: str | None,
              exclude: str | None = None) -> ScanResult:
    """Compare a root's files with the index and queue work for anything new or incomplete."""
    t0 = time.time()
    online, detail = check_online(root.path)
    if not online and RETRY_WAIT:  # the first try may just have woken it up
        time.sleep(RETRY_WAIT)
        online, detail = check_online(root.path)
    if not online:
        store.set_root_status(root.id, "offline", detail)
        store.commit()
        return ScanResult(root.name, False, detail)

    known = store.root_files(root.id, model, ocr_engine)
    seen: set[str] = set()
    todo: list[str] = []
    try:
        for rel, size, mtime in walk(root.path, exclude=exclude, skip=root.skip_list):
            seen.add(rel)
            st = known.get(rel)
            if (st is None or st.size != size or abs(st.mtime - mtime) > MTIME_TOLERANCE
                    or st.content_hash is None or not st.has_embedding
                    or (ocr_engine and not st.has_ocr)):
                todo.append(rel)
    except OSError as e:
        detail = f"scan interrupted: {e.strerror or e}"
        store.set_root_status(root.id, "offline", detail)
        store.commit()
        return ScanResult(root.name, False, detail)

    if not seen and known:
        detail = "no images found but the index has some: treating as offline (not mounted?)"
        store.set_root_status(root.id, "offline", detail)
        store.commit()
        return ScanResult(root.name, False, detail)

    gone = [st.id for rel, st in known.items() if rel not in seen and st.missing_since is None]
    back = [st.id for rel, st in known.items() if rel in seen and st.missing_since is not None]
    store.set_missing(gone)
    store.clear_missing(back)
    queued = store.enqueue(root.id, todo)
    store.set_root_status(root.id, "online", None, files=len(seen))
    store.commit()
    return ScanResult(root.name, True, "ok", files=len(seen), queued=queued, missing=len(gone),
                      returned=len(back), seconds=time.time() - t0)


def default_root_name(store: "Store", path: str) -> str:
    base = os.path.basename(path.rstrip("/")) or "root"
    name, i = base, 2
    while store.root(name) is not None:
        name, i = f"{base}-{i}", i + 1
    return name


# ---- choosing folders (web UI) -------------------------------------------------------

def _real(p: str) -> str:
    return os.path.realpath(os.path.abspath(os.path.expanduser(p)))


def _inside(child: str, parent: str) -> bool:
    child, parent = os.path.normcase(child), os.path.normcase(parent).rstrip("/\\")
    return child == parent or child.startswith(parent + os.sep) or child.startswith(parent + "/")


def check_new_path(store: "Store", path: str, data_dir: str, editing: "Root | None" = None) -> dict:
    """Is `path` usable as a library folder? -> dict(path, ok, error, warning, restorable)."""
    path = os.path.abspath(os.path.expanduser(path.strip())) if path.strip() else ""
    out: dict = dict(path=path, ok=False, error=None, warning=None, restorable=None)
    if not path:
        out["error"] = "choose a folder"
        return out
    if not os.path.isdir(path):
        out["error"] = "folder not found" + (" (share not mounted?)" if path.startswith(("/Volumes/", "/nas/")) else "")
        return out
    try:
        with os.scandir(path) as it:
            next(it, None)
    except OSError as e:
        out["error"] = f"cannot read this folder: {e.strerror or e}"
        return out
    real, data = _real(path), _real(data_dir)
    if _inside(real, data):
        out["error"] = "this is photo-embed's own data folder"
        return out
    for r in store.roots(include_removed=True):
        if editing is not None and r.id == editing.id:
            continue
        other = _real(r.path)
        if real == other and r.removed_at is not None:
            out["error"] = f"this folder was removed recently as “{r.name}”: restore it instead"
            out["restorable"] = r.id
            return out
        if r.removed_at is not None:
            continue
        if real == other:
            out["error"] = f"already in the library as “{r.name}”"
            return out
        if _inside(real, other):
            out["error"] = f"already included: it is inside “{r.name}” ({r.path})"
            return out
        if _inside(other, real):
            out["error"] = (f"contains “{r.name}” ({r.path}). Remove that one first; its photos are recognised "
                            f"by content, so nothing has to be re-analysed")
            return out
    if _inside(data, real):
        out["warning"] = "photo-embed's data folder is inside this folder; it will be skipped"
    out["ok"] = True
    return out


def preview_folder(path: str, budget: float = 1.5, skip: list[str] | None = None) -> dict:
    """Count image files under `path`, stopping after `budget` seconds (slow network shares)."""
    t0, n, complete = time.time(), 0, True
    try:
        for _ in walk(path, skip=skip):
            n += 1
            if n % 200 == 0 and time.time() - t0 > budget:
                complete = False
                break
    except OSError:
        complete = False
    return dict(images=n, complete=complete)


def list_dirs(path: str) -> dict:
    """Sub-folders of `path` for the folder browser (hidden and NAS housekeeping folders left out)."""
    path = os.path.abspath(os.path.expanduser(path or "~"))
    dirs, images_here = [], 0
    with os.scandir(path) as it:
        for e in it:
            if e.name.startswith(".") or e.name in EXCLUDED_DIRS:
                continue
            try:
                if e.is_dir():
                    dirs.append(dict(name=nfc(e.name), path=e.path))
                elif os.path.splitext(e.name)[1].lower() in IMAGE_EXTS:
                    images_here += 1
            except OSError:
                continue
    dirs.sort(key=lambda d: d["name"].lower())
    parent = os.path.dirname(path) if path != "/" else None
    return dict(path=path, parent=parent, dirs=dirs, images_here=images_here)


def shortcuts() -> list[dict]:
    """Starting points for the folder browser: home, Pictures, mounted volumes and NAS shares."""
    home = os.path.expanduser("~")
    out = [dict(name="Home", path=home)]
    pics = os.path.join(home, "Pictures")
    if os.path.isdir(pics):
        out.append(dict(name="Pictures", path=pics))
    for base in ("/Volumes", "/nas", "/mnt", "/media"):
        try:
            entries = sorted(os.scandir(base), key=lambda e: e.name.lower())
        except OSError:
            continue
        for e in entries:
            if e.name.startswith(".") or os.path.realpath(e.path) == "/":  # skip "Macintosh HD" -> /
                continue
            out.append(dict(name=e.name, path=e.path))
    names = [d["name"] for d in out]
    for d in out:  # "shared" in both /Volumes and /nas -> "shared (/nas)"
        if names.count(d["name"]) > 1:
            d["name"] = f"{d['name']} ({os.path.dirname(d['path'])})"
    return out
