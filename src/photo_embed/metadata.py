"""Background passes after indexing: camera/GPS metadata for photos indexed before it was read,
and place names for photos with a GPS position."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

from . import images
from .store import Store


def backfill_meta(store: Store, should_stop: Callable[[], bool] = lambda: False, workers: int = 8,
                  batch: int = 256, on_progress: Callable[[int], None] | None = None) -> int:
    """Read camera/GPS metadata from files that don't have it yet (headers only, no pixels)."""
    done = 0

    def read(path: str):
        try:
            return images.read_meta_file(path)
        except Exception:
            return None  # unreadable now (offline, corrupt): marked done; a changed file is re-read anyway

    with ThreadPoolExecutor(workers) as pool:  # network shares: overlap the round trips
        while not should_stop():
            todo = store.images_needing_meta(batch, images.META_VERSION)
            if not todo:
                break
            # read all first (over a network share that takes a while), then write at once: the
            # database stays free for others (naming faces) meanwhile
            metas = list(pool.map(read, [p for _, p in todo]))
            for (image_id, _), meta in zip(todo, metas):
                store.put_meta(image_id, meta, images.META_VERSION)
            store.commit()
            done += len(todo)
            if on_progress:
                on_progress(done)
    return done


def assign_places(store: Store, data_dir, should_stop: Callable[[], bool] = lambda: False,
                  batch: int = 2000, download: bool = True) -> int:
    """Name the place of every photo with a GPS position. Downloads the place data on first use."""
    from .geo import PLACE_VERSION, geocoder

    store.share_positions()   # copies of a picture without GPS take it from a copy that has it
    store.clear_places()
    store.commit()   # before a possible download of the place data
    if not store.images_needing_place(1, PLACE_VERSION):
        return 0
    geo = geocoder(data_dir)
    if not geo.available():
        if not download:
            return 0
        geo.download()
    done = 0
    while not should_stop():
        todo = store.images_needing_place(batch, PLACE_VERSION)
        if not todo:
            break
        for (image_id, _, _), place in zip(todo, geo.lookup([(lat, lon) for _, lat, lon in todo])):
            store.put_place(image_id, place.label, place.names, PLACE_VERSION)
        store.commit()
        done += len(todo)
    return done


class MetadataPasses:
    """Runs both passes from the server loop; retries a failed place-data download only daily."""

    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.next_download_try = 0.0
        self.error: str | None = None

    def run(self, store: Store, should_stop: Callable[[], bool], on_progress=None) -> tuple[int, int]:
        n_meta = backfill_meta(store, should_stop, on_progress=on_progress)
        n_place = 0
        allow = time.time() >= self.next_download_try
        try:
            n_place = assign_places(store, self.data_dir, should_stop, download=allow)
            self.error = None
        except Exception as e:  # e.g. offline: place names come later, everything else works
            self.error = f"place names unavailable: {e}"
            self.next_download_try = time.time() + 86400
        return n_meta, n_place
