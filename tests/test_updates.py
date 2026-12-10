"""Telling when a newer release is out."""
import time

from photo_embed import updates
from photo_embed.store import Store


def wait_idle(c):
    for _ in range(100):
        if not c._running:
            return
        time.sleep(0.01)


def test_versions():
    assert updates.parse("v0.1.22") == (0, 1, 22) and updates.parse("0.1.9") == (0, 1, 9)
    assert updates.parse("dev") is None and updates.parse("") is None
    assert updates.newer("v0.1.10", "0.1.9") and not updates.newer("v0.1.9", "0.1.9")
    assert not updates.newer("v0.1.8", "0.1.9") and not updates.newer("v0.2.0", "dev")


def test_checker_says_when_newer_and_checks_once_a_day():
    calls = []

    def fetch():
        calls.append(1)
        return "v0.1.23", "https://example.invalid/r"

    c = updates.Checker("0.1.22", fetch=fetch)
    assert c.status(enabled=False) is None and not calls        # off: nothing asked
    c.status()                                                   # first ask starts the check
    wait_idle(c)
    assert c.status() == dict(version="0.1.23", url="https://example.invalid/r")
    wait_idle(c)
    assert len(calls) == 1                                       # not again until a day has passed
    same = updates.Checker("0.1.23", fetch=fetch)
    same.status(); wait_idle(same)
    assert same.status() is None                                 # up to date
    dev = updates.Checker("dev", fetch=fetch)
    assert dev.status() is None and len(calls) == 2              # a checkout doesn't ask


def test_failed_check_is_silent():
    def fetch():
        raise OSError("offline")

    c = updates.Checker("0.1.22", fetch=fetch)
    c.status(); wait_idle(c)
    assert c.status() is None and c._next > time.time() + updates.RETRY - 5


def test_setting(tmp_path):
    s = Store(tmp_path / "index.sqlite")
    assert s.update_check_enabled()                              # on unless turned off
    s.set_update_check(False)
    assert not s.update_check_enabled()
