"""Every module imports on this system (Windows included: no Unix-only modules at the top)."""
import importlib
import pkgutil

import pytest

import photo_embed

OPTIONAL = {"insightface", "onnxruntime", "rapidocr", "rapidocr_onnxruntime"}   # extras that may be absent

MODULES = sorted(m.name for m in pkgutil.walk_packages(photo_embed.__path__, "photo_embed."))


@pytest.mark.parametrize("name", MODULES)
def test_imports(name):
    try:
        importlib.import_module(name)
    except ImportError as e:
        if e.name and e.name.split(".")[0] in OPTIONAL:
            pytest.skip(f"optional: {e.name}")
        raise


def test_indexer_lock(tmp_path):
    """One holder at a time; free again after release."""
    from photo_embed.indexer import IndexerLock

    a, b = IndexerLock(tmp_path), IndexerLock(tmp_path)
    assert a.acquire()
    assert not b.acquire()
    a.release()
    assert b.acquire()
    b.release()
