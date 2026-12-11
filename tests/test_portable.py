"""Running beyond macOS: choosing the OCR backend, RapidOCR's boxes, service files for Linux and Windows."""

import sys
import types
from pathlib import Path

import pytest
from PIL import Image

from photo_embed import ocr, service


def test_ocr_backend_choice(monkeypatch):
    monkeypatch.setattr(ocr, "_has_vision", lambda: False)
    monkeypatch.setattr(ocr, "_has_rapidocr", lambda: True)
    monkeypatch.delenv("PHOTO_EMBED_OCR", raising=False)
    assert ocr.backend() == "rapidocr" and ocr.engine() == "rapidocr-ppocrv6-small-v1"
    monkeypatch.setattr(ocr, "_has_vision", lambda: True)
    assert ocr.backend() == "vision" and ocr.engine() == ocr.ENGINE           # a Mac keeps Apple Vision
    monkeypatch.setenv("PHOTO_EMBED_OCR", "rapidocr")
    assert ocr.backend() == "rapidocr"
    monkeypatch.setenv("PHOTO_EMBED_OCR", "off")
    assert ocr.backend() is None and not ocr.available() and ocr.engine() is None
    monkeypatch.setattr(ocr, "_has_rapidocr", lambda: False)
    monkeypatch.setenv("PHOTO_EMBED_OCR", "rapidocr")
    assert ocr.backend() is None                                               # asked for, not installed


def test_rapidocr_boxes(monkeypatch):
    class Out:
        boxes = [[[20, 10], [120, 10], [120, 40], [20, 40]], [[0, 0], [5, 0], [5, 5], [0, 5]]]
        txts = ("FIN 2716", "x")
        scores = (0.9, 0.2)

    fake = types.ModuleType("rapidocr")
    fake.RapidOCR = lambda params=None: (lambda img: Out())
    monkeypatch.setitem(sys.modules, "rapidocr", fake)
    monkeypatch.setattr(ocr, "_RAPID", None)
    monkeypatch.setattr(ocr, "backend", lambda: "rapidocr")
    lines = ocr.recognize(Image.new("RGB", (200, 100)))
    assert [ln.text for ln in lines] == ["FIN 2716"]                           # low scores left out
    assert lines[0].box == pytest.approx((0.1, 0.6, 0.5, 0.3))                 # Vision's convention: origin bottom-left


def test_service_files(tmp_path, monkeypatch):
    data = tmp_path / "my data"
    data.mkdir()
    unit = service.systemd_unit(data, "127.0.0.1", 8765, 60)
    assert service._quote_systemd(str(data)) in unit and "--service" in unit and "Restart=on-failure" in unit
    assert "WantedBy=default.target" in unit and "PASSWORD" not in unit
    xml = service.task_xml(data, "0.0.0.0", 8765, 60)
    assert "<LogonTrigger>" in xml and "--service" in xml and "<ExecutionTimeLimit>PT0S" in xml
    xml = service.task_xml(data, "127.0.0.1", 8765, 60, user="PC\\anna")
    assert "<UserId>PC\\anna</UserId></LogonTrigger>" in xml                # this user's logon: no admin

    service._write_env(data, "s3cret")
    assert service.read_env(data) == {"PHOTO_EMBED_PASSWORD": "s3cret"}
    if sys.platform != "win32":
        assert (data / "service.env").stat().st_mode & 0o077 == 0              # only the user can read it
    service._write_env(data, None)
    assert service.read_env(data) == {}


def test_serve_as_service_reads_password(tmp_path, monkeypatch):
    from photo_embed import cli

    service._write_env(tmp_path, "pw")
    seen = {}
    monkeypatch.delenv("PHOTO_EMBED_PASSWORD", raising=False)
    monkeypatch.setattr(cli, "open_store", lambda args: types.SimpleNamespace(close=lambda: None))
    monkeypatch.setitem(sys.modules, "uvicorn", types.SimpleNamespace(run=lambda app, **kw: seen.update(kw)))
    monkeypatch.setattr("photo_embed.server.create_app", lambda cfg: seen.update(password=cfg.password))
    out, err = sys.stdout, sys.stderr
    try:
        cli.main(["serve", "--data", str(tmp_path), "--host", "0.0.0.0", "--service", "--no-indexer"])
    finally:
        log_file = sys.stdout
        sys.stdout, sys.stderr = out, err
        if log_file is not out:
            log_file.close()
    assert seen["password"] == "pw" and seen["host"] == "0.0.0.0"
    assert "photo-embed server on" in (Path(tmp_path) / "logs" / "server.log").read_text()


def test_default_data_dir(tmp_path, monkeypatch):
    from photo_embed.cli import default_data_dir

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PHOTO_EMBED_HOME", raising=False)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    user = default_data_dir()                                          # an installed copy: the user's folder
    assert user.name == "photo-embed" and user != Path("data")
    (tmp_path / "data").mkdir()
    assert default_data_dir() == user                                  # ./data without an index: not ours
    (tmp_path / "data" / "index.sqlite").touch()
    assert default_data_dir() == Path("data")                          # a source checkout keeps ./data
    monkeypatch.setenv("PHOTO_EMBED_HOME", str(tmp_path / "home"))
    assert default_data_dir() == tmp_path / "home"


def test_faces_install_hint(tmp_path, monkeypatch):
    from photo_embed import faces

    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    assert faces.install_command() == "uv sync --extra faces"                  # a source checkout
    (tmp_path / "uv-receipt.toml").touch()                                     # installed with the installer
    monkeypatch.setattr(sys, "platform", "linux")
    assert faces.install_command().endswith("/install.sh | sh")
    monkeypatch.setattr(sys, "platform", "win32")
    assert faces.install_command().startswith("irm ") and faces.install_command().endswith("install.ps1 | iex")


def test_launchd_reinstall_waits_for_the_old_service(tmp_path, monkeypatch):
    """bootout returns before launchd has let go of the old service; a bootstrap right away
    fails ("Bootstrap failed: 5: Input/output error"), so install waits and retries."""
    calls = []
    state = {"lingering": 3, "refuse": 1}

    def launchctl(*args):
        calls.append(args[0])
        ok = 0
        if args[0] == "print":
            ok = 0 if state["lingering"] > 0 else 113
            state["lingering"] -= 1
        elif args[0] == "bootstrap" and (state["lingering"] > 0 or state["refuse"] > 0):
            state["refuse"] -= 1
            ok = 5
        return types.SimpleNamespace(returncode=ok, stdout="", stderr="Bootstrap failed: 5" if ok else "")

    monkeypatch.setattr(service, "_launchctl", launchctl)
    monkeypatch.setattr(service, "PLIST", tmp_path / "test.plist")
    monkeypatch.setattr(service.time, "sleep", lambda s: None)
    monkeypatch.setattr(service.os, "getuid", lambda: 501, raising=False)
    out = service._install_launchd(tmp_path / "data", "127.0.0.1", 8799, None, 60)
    assert out.startswith("installed and started")
    assert calls == ["bootout", "print", "print", "print", "print", "bootstrap", "bootstrap"]


def test_windows_falls_back_to_run_entry(tmp_path, monkeypatch):
    """The Task Scheduler refuses (a managed PC): the per-user Run entry starts it at logon instead."""
    calls, entry = [], {}

    def run(*args):
        calls.append(args[:2])
        refused = args[:2] == ("schtasks", "/Create")
        return types.SimpleNamespace(returncode=1 if refused else 0, stdout="",
                                     stderr="ERROR: Käyttö estetty." if refused else "")

    def run_entry(value=None, remove=False):
        if remove:
            return entry.pop("v", None)
        if value is not None:
            entry["v"] = value
        return entry.get("v")

    started = []
    monkeypatch.setattr(service, "_run", run)
    monkeypatch.setattr(service, "_run_entry", run_entry)
    monkeypatch.setattr(service, "_start_detached", lambda *a: started.append(a))
    monkeypatch.setattr(service, "_run_entry_data_dir", lambda: None)
    out = service._install_task(tmp_path, "127.0.0.1", 8765, None, 60)
    assert "Käyttö estetty" in out and "Run" in out and started
    assert "--service" in entry["v"] and str(tmp_path) in entry["v"]
    assert ("schtasks", "/Run") not in calls
    assert service._status_task().startswith("not installed") is False
    monkeypatch.setattr(service, "_run", lambda *a: types.SimpleNamespace(returncode=1, stdout="", stderr=""))
    assert service._uninstall_task() == "stopped and removed the logon entry" and not entry


def test_run_entry_data_dir(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(service, "_run_entry", lambda *a, **k:
                        r'C:\py\pythonw.exe -m photo_embed.cli serve --data "C:\Users\a b\photo-embed" --port 8765')
    assert service._run_entry_data_dir() == Path(r"C:\Users\a b\photo-embed")


def test_reinstall_keeps_the_installed_settings(tmp_path, monkeypatch):
    """An update reinstalls the service with only --port: phone access and the rescan interval stay."""
    from photo_embed import cli

    data = tmp_path / "my data"
    data.mkdir()
    # each platform's service file read back
    unit = tmp_path / "photo-embed.service"
    unit.write_text(service.systemd_unit(data, "0.0.0.0", 8765, 30), encoding="utf-8")
    monkeypatch.setattr(service, "UNIT", unit)
    service._write_env(data, "pw")
    args, password = service._installed_systemd(data)
    assert service.settings_from_args(args) == {"host": "0.0.0.0", "rescan": 30.0} and password == "pw"
    (data / "service-task.xml").write_text(service.task_xml(data, "0.0.0.0", 8765, 30), encoding="utf-16")
    args, password = service._installed_task(data)
    assert service.settings_from_args(args) == {"host": "0.0.0.0", "rescan": 30.0} and password == "pw"
    assert args[args.index("--data") + 1] == str(data)

    installs = []
    monkeypatch.setattr(service, "install", lambda *a: installs.append(a) or "ok")
    monkeypatch.delenv("PHOTO_EMBED_PASSWORD", raising=False)
    before = {"host": "0.0.0.0", "rescan": 30.0, "password": "pw"}
    monkeypatch.setattr(service, "installed", lambda d: before)
    cli.main(["service", "install", "--data", str(data), "--port", "8765"])
    assert installs[-1][1:] == ("0.0.0.0", 8765, "pw", 30.0)                       # kept
    cli.main(["service", "install", "--data", str(data), "--host", "127.0.0.1"])
    assert installs[-1][1:] == ("127.0.0.1", 8765, None, 30.0)                     # back to this computer only
    before = {}
    cli.main(["service", "install", "--data", str(data)])
    assert installs[-1][1:] == ("127.0.0.1", 8765, None, 60)                       # a first install
    with pytest.raises(SystemExit):
        cli.main(["service", "install", "--data", str(data), "--host", "0.0.0.0"])  # LAN needs a password
