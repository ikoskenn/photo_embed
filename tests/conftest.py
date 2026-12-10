import pytest


@pytest.fixture(autouse=True)
def no_offline_retry_wait(monkeypatch):
    """Offline folders are checked twice, 10 s apart; tests don't wait."""
    from photo_embed import library

    monkeypatch.setattr(library, "RETRY_WAIT", 0)


@pytest.fixture(autouse=True)
def no_update_check(monkeypatch):
    """Tests never ask GitHub for the latest release."""
    from photo_embed import updates

    def offline():
        raise OSError("no network in tests")

    monkeypatch.setattr(updates, "fetch_latest", offline)
