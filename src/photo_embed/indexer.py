"""Background indexing: turns queued jobs into hashes, thumbnails, embeddings and OCR.

Per batch of jobs:
  A. (threads) read each file once and hash its image data
  B. (main)    decide what is actually needed; reuse work done for identical
               content elsewhere (duplicates, moved files, migrated index)
  C. (threads) decode, thumbnail, preprocess and OCR only where needed
  D. (main)    one batched embedding forward pass, then write everything

Files that are unchanged except for their path or mtime (e.g. after moving a
root from SMB to NFS) cost one read + hash and no model work at all.
"""

from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import images
from .hashing import image_data_hash
from .library import resolve_path
from .store import Job, Store


@dataclass
class _Item:
    job: Job
    path: str
    size: int = 0
    mtime: float = 0.0
    data: bytes | None = None
    content_hash: str = ""
    image_id: int | None = None
    new_content: bool = True
    need_embed: bool = False
    need_ocr: bool = False
    need_thumb: bool = False
    copied_vec: object = None
    copied_ocr: list | None = None
    thumb: str | None = None
    width: int | None = None
    height: int | None = None
    taken_at: str | None = None
    date_source: str | None = None
    meta: dict | None = None       # camera / GPS (images.read_meta)
    tensor: object = None
    ocr_lines: list | None = None


@dataclass
class IndexStats:
    done: int = 0
    failed: int = 0
    embedded: int = 0
    ocrd: int = 0
    reused: int = 0
    seconds: float = 0.0
    errors: list[str] = field(default_factory=list)


class IndexerLock:
    """Only one process indexes a data dir at a time (server or CLI). Held while the process lives:
    the system lets go of it if the process dies."""

    def __init__(self, data_dir: Path):
        self.path = Path(data_dir) / "indexer.lock"
        self.fd: int | None = None

    def acquire(self) -> bool:
        self.fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            _lock(self.fd)
            return True
        except OSError:   # held by another process (BlockingIOError; PermissionError on Windows)
            os.close(self.fd)
            self.fd = None
            return False

    def release(self) -> None:
        if self.fd is not None:
            _unlock(self.fd)
            os.close(self.fd)
            self.fd = None


if sys.platform == "win32":
    import msvcrt

    def _lock(fd: int) -> None:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)   # the first byte; raises if another holds it

    def _unlock(fd: int) -> None:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
else:
    import fcntl

    def _lock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_UN)


class Indexer:
    def __init__(self, embedder, use_ocr: bool, workers: int = 6, batch: int = 16):
        from . import ocr

        self.embedder = embedder
        self.ocr_engine = ocr.engine() if use_ocr else None
        self.workers = workers
        self.batch = batch

    def run(self, store: Store, should_stop: Callable[[], bool] = lambda: False,
            on_batch: Callable[[IndexStats], None] | None = None) -> IndexStats:
        """Process pending jobs until the queue is empty (or should_stop())."""
        stats = IndexStats()
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            while not should_stop():
                jobs = store.claim_jobs(self.batch)
                if not jobs:
                    break
                self._batch(store, pool, jobs, stats)
                stats.seconds = time.time() - t0
                if on_batch:
                    on_batch(stats)
        stats.seconds = time.time() - t0
        return stats

    # -------------------------------------------------------------------

    def _fail(self, store: Store, item: _Item, e: Exception, stats: IndexStats) -> None:
        msg = f"{type(e).__name__}: {e}"
        store.fail_job(item.job.id, msg)
        stats.failed += 1
        if len(stats.errors) < 20:
            stats.errors.append(f"{item.path}: {msg}")

    def _batch(self, store: Store, pool: ThreadPoolExecutor, jobs: list[Job], stats: IndexStats) -> None:
        model = self.embedder.key
        roots = {r.id: r for r in store.roots()}
        items = [_Item(job=j, path=resolve_path(roots[j.root_id].path, j.rel_path)) for j in jobs]

        # A. read + hash
        def read(item: _Item) -> None:
            st = os.stat(item.path)
            item.size, item.mtime = st.st_size, st.st_mtime
            item.data = Path(item.path).read_bytes()
            item.content_hash = image_data_hash(item.data)

        ready: list[_Item] = []
        for item, fut in [(it, pool.submit(read, it)) for it in items]:
            try:
                fut.result()
                ready.append(item)
            except FileNotFoundError:
                store.finish_job(item.job.id)  # gone since the scan; the next scan marks it missing
            except Exception as e:
                self._fail(store, item, e, stats)
        store.commit()   # those marks now: decoding, reading text and embedding below take a while

        # B. decide what is needed, reuse existing work for identical content
        for item in ready:
            prev = store.image_state(item.job.root_id, item.job.rel_path)
            h = item.content_hash
            # Same content as already indexed? A migrated row has no hash yet: trust its
            # derived data only if the file size is unchanged too.
            same = prev is not None and prev.width is not None and (
                prev.content_hash == h or (prev.content_hash is None and prev.size == item.size))
            item.image_id = prev.id if prev else None
            item.new_content = not same
            has_emb = same and store.has_embedding(prev.id, model)
            has_ocr = same and (not self.ocr_engine or store.has_ocr(prev.id, self.ocr_engine))
            if not has_emb:
                item.copied_vec = store.embedding_for_hash(h, model)
                item.need_embed = item.copied_vec is None
            if self.ocr_engine and not has_ocr:
                item.copied_ocr = store.ocr_for_hash(h, self.ocr_engine)
                item.need_ocr = item.copied_ocr is None
            existing_thumb = prev.thumb if same and prev.thumb and (store.data_dir / prev.thumb).exists() else None
            item.thumb = existing_thumb or store.thumb_for_hash(h)
            item.need_thumb = item.thumb is None
            if item.copied_vec is not None or item.copied_ocr is not None:
                stats.reused += 1

        # C. decode / thumbnail / preprocess / OCR where needed
        def work(item: _Item) -> None:
            rgb, item.taken_at, item.meta = images.decode_with_meta(item.data)
            item.date_source = "exif" if item.taken_at else None
            if item.taken_at is None:
                from .dates import date_from_path

                item.taken_at = date_from_path(item.job.rel_path)
                item.date_source = "filename" if item.taken_at else None
            item.width, item.height = rgb.width, rgb.height
            if item.need_thumb:
                item.thumb = images.thumb_rel_path(item.content_hash)
                images.save_resized(rgb, store.data_dir / item.thumb, images.THUMB_SIZE)
            if item.need_embed:
                item.tensor = self.embedder.preprocess(rgb)
            if item.need_ocr:
                from . import ocr

                item.ocr_lines = [[ln.text, round(ln.confidence, 3), [round(v, 4) for v in ln.box]]
                                  for ln in ocr.recognize(rgb)]

        decoded: list[_Item] = []
        futures = [(it, pool.submit(work, it)) for it in ready
                   if it.new_content or it.need_embed or it.need_ocr or it.need_thumb]
        skip_decode = [it for it in ready if not (it.new_content or it.need_embed or it.need_ocr or it.need_thumb)]
        for item, fut in futures:
            try:
                fut.result()
                decoded.append(item)
            except Exception as e:
                self._fail(store, item, e, stats)
            finally:
                item.data = None
        for item in skip_decode:  # e.g. only metadata edited: re-read it (cheap: no pixels)
            try:
                item.meta = images.meta_from_bytes(item.data)
            except Exception:
                item.meta = None
            item.data = None
        store.commit()   # failures marked above: not held open while embedding

        # D. embed in one batch, then write
        to_embed = [it for it in decoded if it.need_embed]
        if to_embed:
            vecs = self.embedder.embed_tensors([it.tensor for it in to_embed])
            for it, vec in zip(to_embed, vecs):
                it.copied_vec, it.tensor = vec, None
            stats.embedded += len(to_embed)

        from .ocr import normalize

        for item in decoded + skip_decode:
            try:
                image_id = store.upsert_image(
                    root_id=item.job.root_id, rel_path=item.job.rel_path, size=item.size, mtime=item.mtime,
                    content_hash=item.content_hash, width=item.width, height=item.height,
                    taken_at=item.taken_at, date_source=item.date_source, thumb=item.thumb, meta=item.meta)
                if item.copied_vec is not None:
                    store.put_embedding(image_id, model, item.copied_vec)
                lines = item.ocr_lines if item.ocr_lines is not None else item.copied_ocr
                if self.ocr_engine and lines is not None:
                    norm = " ".join(normalize(t) for t, _, _ in lines).strip()
                    store.put_ocr(image_id, self.ocr_engine, lines, norm)
                    stats.ocrd += item.ocr_lines is not None
                store.finish_job(item.job.id)
                stats.done += 1
            except Exception as e:
                self._fail(store, item, e, stats)
        store.commit()
