"""Is a newer release out? Asks GitHub for the latest release of the public repository about once a
day (nothing about the library is sent: a plain request for public data). Turned off with
`photo-embed settings update-check off` or in the status panel. Failures are silent and retried later.
"""

from __future__ import annotations

import json
import re
import threading
import time
import urllib.request

REPO = "ikoskenn/photo_embed"
URL = f"https://api.github.com/repos/{REPO}/releases/latest"
EVERY = 24 * 3600     # seconds between checks
RETRY = 3600          # after a failed check (offline, rate limit)
TIMEOUT = 10


def parse(v: str | None) -> tuple[int, ...] | None:
    """'v0.1.22' or '0.1.22' -> (0, 1, 22); anything else (like 'dev') -> None."""
    m = re.fullmatch(r"v?(\d+(?:\.\d+)*)", (v or "").strip())
    return tuple(int(x) for x in m.group(1).split(".")) if m else None


def newer(latest: str | None, current: str | None) -> bool:
    a, b = parse(latest), parse(current)
    return bool(a and b and a > b)


def fetch_latest() -> tuple[str, str]:
    """(tag, release page URL) of the latest release."""
    req = urllib.request.Request(URL, headers={"Accept": "application/vnd.github+json",
                                               "User-Agent": "photo-embed"})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        d = json.load(r)
    return str(d["tag_name"]), str(d.get("html_url") or f"https://github.com/{REPO}/releases/latest")


class Checker:
    """Remembers the last answer; a check runs in the background when one is due, so asking costs
    nothing. `fetch` is replaceable for tests."""

    def __init__(self, current: str, fetch=None):
        self.current = current
        self.fetch = fetch or (lambda: fetch_latest())
        self._lock = threading.Lock()
        self._latest: tuple[str, str] | None = None
        self._next = 0.0
        self._running = False

    def status(self, enabled: bool = True) -> dict | None:
        """{"version", "url"} when a newer release is out (as of the last check), else None. Starts a
        check when one is due (only when `enabled`)."""
        if not enabled or parse(self.current) is None:      # a checkout ("dev"): nothing to compare
            return None
        with self._lock:
            if not self._running and time.time() >= self._next:
                self._running = True
                threading.Thread(target=self._check, name="update-check", daemon=True).start()
            latest = self._latest
        if latest and newer(latest[0], self.current):
            return dict(version=latest[0].lstrip("v"), url=latest[1])
        return None

    def _check(self) -> None:
        try:
            got = self.fetch()
            with self._lock:
                self._latest, self._next = got, time.time() + EVERY
        except Exception:
            with self._lock:
                self._next = time.time() + RETRY
        finally:
            with self._lock:
                self._running = False
