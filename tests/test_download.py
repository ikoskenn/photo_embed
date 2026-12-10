"""Download progress of the model on the first start (no network: a fake cache and total)."""

from photo_embed import download


def test_progress_and_cached_weights(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setenv("HF_XET_CACHE", str(tmp_path / "xet"))
    repo = "timm/Some-Model"
    p = download.Progress(repo)
    assert p.measure() == 0 and p.percent() is None
    assert p.text().endswith("0.0 GB so far")

    blobs = p.repo_dir / "blobs"
    blobs.mkdir(parents=True)
    (blobs / "abc.incomplete").write_bytes(b"x" * 300)              # arriving
    (snap := p.repo_dir / "snapshots" / "rev").mkdir(parents=True)
    (snap / "open_clip_config.json").write_text("{}")                # the small files come first
    p.total = 1000
    assert p.measure() == 302 and p.percent() == 30
    assert "(30%)" in p.text() and p.as_json()["total"] == 1000
    assert not download.weights_cached(repo)                         # an interrupted download: not cached

    (tmp_path / "xet").mkdir()
    (tmp_path / "xet" / "chunk").write_bytes(b"x" * 900)             # Xet-stored repos fill its cache first
    assert p.measure() == 900 and p.percent() == 90
    (tmp_path / "xet" / "chunk2").write_bytes(b"x" * 900)
    assert p.measure() == 1000 and p.percent() == 99                  # never 100% until loaded

    (snap / "open_clip_model.safetensors").write_bytes(b"w")
    assert download.weights_cached(repo)


def test_repo_total_from_file_list(monkeypatch):
    import huggingface_hub

    class Info:
        siblings = [type("S", (), dict(rfilename=f, size=n))() for f, n in [
            ("open_clip_model.safetensors", 4000), ("open_clip_pytorch_model.bin", 4001),
            ("open_clip_config.json", 10), ("tokenizer.json", 30), ("README.md", 5)]]

    monkeypatch.setattr(huggingface_hub.HfApi, "model_info", lambda self, repo, files_metadata: Info())
    assert download.repo_total("timm/x") == 4040                     # the weights once, plus the json files
    monkeypatch.setattr(huggingface_hub.HfApi, "model_info", lambda *a, **k: (_ for _ in ()).throw(OSError()))
    assert download.repo_total("timm/x") is None                     # offline: amount so far only


def test_model_import_failure_is_reported(tmp_path, monkeypatch):
    """PyTorch failing to load (e.g. a missing DLL on Windows) shows as a model error, not "starting"."""
    import sys
    import time

    from starlette.testclient import TestClient

    from photo_embed.server import ServerConfig, create_app

    monkeypatch.setitem(sys.modules, "photo_embed.embedder", None)   # its import fails, as PyTorch's would
    monkeypatch.setattr(download, "weights_cached", lambda repo: True)
    app = create_app(ServerConfig(data_dir=tmp_path, model="m", pretrained="p", indexer=False))
    with TestClient(app, base_url="http://localhost", client=("127.0.0.1", 5000)) as c:
        for _ in range(50):
            s = c.get("/api/status").json()
            if s["model_error"]:
                break
            time.sleep(0.05)
    assert "photo_embed.embedder" in s["model_error"] and s["phase"] == "error"


def test_indexer_start_failure_is_reported(tmp_path, monkeypatch):
    """A part of the indexer failing to start (seen on Windows) shows as an error, not "idle" forever."""
    import sys
    import time
    import types

    from starlette.testclient import TestClient

    from photo_embed.server import ServerConfig, create_app

    fake = types.ModuleType("photo_embed.embedder")
    fake.Embedder = lambda *a, **k: types.SimpleNamespace(key="m/p")
    monkeypatch.setitem(sys.modules, "photo_embed.embedder", fake)
    monkeypatch.setitem(sys.modules, "photo_embed.metadata", None)   # its import fails
    monkeypatch.setattr(download, "weights_cached", lambda repo: True)
    app = create_app(ServerConfig(data_dir=tmp_path, model="m", pretrained="p", use_ocr=False))
    with TestClient(app, base_url="http://localhost", client=("127.0.0.1", 5000)) as c:
        for _ in range(100):
            s = c.get("/api/status").json()
            if s["phase"] == "error":
                break
            time.sleep(0.05)
    assert s["model_ready"] and "the indexer failed to start" in s["last_error"] and "metadata" in s["last_error"]


def test_version_shown(tmp_path):
    """The version is in the status (shown in the status panel) and `photo-embed --version`."""
    import subprocess
    import sys
    from importlib.metadata import version

    from starlette.testclient import TestClient

    from photo_embed.server import ServerConfig, create_app

    v = version("photo-embed")
    app = create_app(ServerConfig(data_dir=tmp_path, model="m", pretrained="p", indexer=False))
    with TestClient(app, base_url="http://localhost", client=("127.0.0.1", 5000)) as c:
        assert c.get("/api/status").json()["version"] == v
    out = subprocess.run([sys.executable, "-m", "photo_embed.cli", "--version"], capture_output=True, text=True)
    assert out.stdout.strip() == f"photo-embed {v}"
