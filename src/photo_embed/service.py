"""Run the server as a per-user background service: launchd (macOS), systemd (Linux) or the
Task Scheduler (Windows), started at login and restarted if it stops.

A *user* service (not a system one) on purpose: the GPU, Apple Vision OCR and network mounts
belong to the logged-in session, and the index stays the user's own.
- macOS: a LaunchAgent. For 24/7 use, enable automatic login so it starts after a power cut.
- Linux: a systemd user unit. `loginctl enable-linger` (tried at install) keeps it running
  without a login and starts it at boot.
- Windows: a task run at the user's logon, restarted on failure. Where the Task Scheduler is
  refused (some managed PCs), the per-user "Run" registry entry instead: started at logon, but not
  restarted if it stops.
On Linux and Windows the password (if any) is kept in DATA/service.env (readable only by the
user), and the server writes its log to DATA/logs/server.log (`serve --service`).
"""

from __future__ import annotations

import os
import plistlib
import shutil
import subprocess
import sys
import time
from pathlib import Path

LABEL = "local.photo-embed.server"
PLIST = Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"
UNIT_NAME = "photo-embed.service"
UNIT = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "systemd" / "user" / UNIT_NAME
TASK = "photo-embed"
RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"   # HKEY_CURRENT_USER
ENV_FILE = "service.env"
PID_FILE = "server.pid"   # written by `serve --service`: lets uninstall stop a server started from RUN_KEY


def _platform() -> str:
    if sys.platform == "darwin":
        return "macos"
    if sys.platform.startswith("win"):
        return "windows"
    if sys.platform.startswith("linux"):
        return "linux"
    raise SystemExit(f"no background service support for {sys.platform}: run `photo-embed serve` yourself")


def _serve_args(data_dir: Path, host: str, port: int, rescan_minutes: float) -> list[str]:
    return ["-m", "photo_embed.cli", "serve", "--data", str(data_dir), "--host", host, "--port", str(port),
            "--rescan-interval", str(rescan_minutes)]


def _url(host: str, port: int) -> str:
    return f"http://{'127.0.0.1' if host in ('0.0.0.0', '::') else host}:{port}"


def _write_env(data_dir: Path, password: str | None) -> None:
    """The password for `serve --service`, readable only by the user."""
    path = data_dir / ENV_FILE
    path.unlink(missing_ok=True)
    if password:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(f"PHOTO_EMBED_PASSWORD={password}\n")


def read_env(data_dir: Path) -> dict[str, str]:
    path = Path(data_dir) / ENV_FILE
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        k, sep, v = line.partition("=")
        if sep and k.strip() and not k.lstrip().startswith("#"):
            out[k.strip()] = v.strip()
    return out


def _run(*args: str) -> subprocess.CompletedProcess:
    # console tools on Windows write in the OEM code page ("Käyttö estetty", not "K„ytt” estetty")
    enc = "oem" if sys.platform.startswith("win") else None
    return subprocess.run(list(args), capture_output=True, text=True, encoding=enc, errors="replace")


def install(data_dir: Path, host: str, port: int, password: str | None, rescan_minutes: float) -> str:
    data_dir = Path(data_dir).resolve()
    logs = data_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    return {"macos": _install_launchd, "linux": _install_systemd, "windows": _install_task}[_platform()](
        data_dir, host, port, password, rescan_minutes)


def installed(data_dir: Path) -> dict:
    """The settings of the installed service, if any: {"host", "rescan", "password"} (each only if found)."""
    try:
        args, password = {"macos": _installed_launchd, "linux": _installed_systemd,
                          "windows": _installed_task}[_platform()](Path(data_dir))
    except (OSError, ValueError, KeyError, plistlib.InvalidFileException, SystemExit):
        return {}
    return settings_from_args(args) | ({"password": password} if password else {})


def settings_from_args(args: list[str]) -> dict:
    def value(flag):
        return args[args.index(flag) + 1] if flag in args[:-1] else None
    out = {}
    if value("--host"):
        out["host"] = value("--host")
    if value("--rescan-interval"):
        out["rescan"] = float(value("--rescan-interval"))
    return out


def _installed_launchd(data_dir: Path) -> tuple[list[str], str | None]:
    with open(PLIST, "rb") as f:
        plist = plistlib.load(f)
    return plist["ProgramArguments"], plist.get("EnvironmentVariables", {}).get("PHOTO_EMBED_PASSWORD")


def _installed_systemd(data_dir: Path) -> tuple[list[str], str | None]:
    import shlex

    line = next(ln for ln in UNIT.read_text(encoding="utf-8").splitlines() if ln.startswith("ExecStart="))
    return shlex.split(line.removeprefix("ExecStart=")), read_env(data_dir).get("PHOTO_EMBED_PASSWORD")


def _installed_task(data_dir: Path) -> tuple[list[str], str | None]:
    import re
    from xml.sax.saxutils import unescape

    xml = (data_dir / "service-task.xml").read_text(encoding="utf-16")
    cmd = unescape(re.search(r"<Arguments>(.*?)</Arguments>", xml, re.S).group(1))
    return _split_windows(cmd), read_env(data_dir).get("PHOTO_EMBED_PASSWORD")


def _split_windows(cmd: str) -> list[str]:
    """Split a list2cmdline() command (our own: quotes only around arguments with spaces)."""
    parts = cmd.split('"')
    return [a for i, part in enumerate(parts) for a in ([part] if i % 2 else part.split())]


def uninstall() -> str:
    return {"macos": _uninstall_launchd, "linux": _uninstall_systemd, "windows": _uninstall_task}[_platform()]()


def status() -> str:
    return {"macos": _status_launchd, "linux": _status_systemd, "windows": _status_task}[_platform()]()


# ---- macOS: launchd ---------------------------------------------------------------------

def _launchctl(*args: str) -> subprocess.CompletedProcess:
    return _run("launchctl", *args)


def _install_launchd(data_dir: Path, host: str, port: int, password: str | None, rescan_minutes: float) -> str:
    logs = data_dir / "logs"
    env = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "PYTHONUNBUFFERED": "1"}
    if password:
        env["PHOTO_EMBED_PASSWORD"] = password
    plist = {
        "Label": LABEL,
        "ProgramArguments": [sys.executable, *_serve_args(data_dir, host, port, rescan_minutes)],
        "EnvironmentVariables": env,
        "WorkingDirectory": str(data_dir),
        "RunAtLoad": True,
        "KeepAlive": True,
        "ThrottleInterval": 30,           # restart at most every 30 s if it keeps crashing
        "ProcessType": "Standard",        # not "Background": that would throttle GPU/OCR heavily
        "StandardOutPath": str(logs / "server.log"),
        "StandardErrorPath": str(logs / "server.log"),
    }
    PLIST.parent.mkdir(parents=True, exist_ok=True)
    domain = f"gui/{os.getuid()}"
    _bootout_and_wait(domain)  # replace a previous install, if any
    with open(PLIST, "wb") as f:
        plistlib.dump(plist, f)
    os.chmod(PLIST, 0o600)  # may contain the password
    for attempt in range(5):  # "Bootstrap failed: 5" while launchd is still letting go of the old one
        r = _launchctl("bootstrap", domain, str(PLIST))
        if r.returncode == 0:
            break
        time.sleep(1 + attempt)
    else:
        raise SystemExit(f"launchctl bootstrap failed: {r.stderr.strip() or r.stdout.strip()}")
    return (f"installed and started {LABEL}\n  {_url(host, port)}\n"
            f"  logs: {logs / 'server.log'}\n  plist: {PLIST}")


def _bootout_and_wait(domain: str, timeout: float = 15) -> None:
    """Stop the loaded service, if any, and wait until launchd has removed it: bootout returns
    before that, and a bootstrap right after it fails."""
    if _launchctl("bootout", f"{domain}/{LABEL}").returncode != 0:
        return  # was not loaded
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and _launchctl("print", f"{domain}/{LABEL}").returncode == 0:
        time.sleep(0.3)


def _uninstall_launchd() -> str:
    _bootout_and_wait(f"gui/{os.getuid()}")
    existed = PLIST.exists()
    PLIST.unlink(missing_ok=True)
    return f"stopped and removed {LABEL}" if existed else "service was not installed"


def _status_launchd() -> str:
    if not PLIST.exists():
        return "not installed (photo-embed service install)"
    r = _launchctl("print", f"gui/{os.getuid()}/{LABEL}")
    if r.returncode != 0:
        return f"installed ({PLIST}) but not loaded"
    keep = ("state =", "pid =", "last exit code", "runs =")
    lines = list(dict.fromkeys(ln.strip() for ln in r.stdout.splitlines() if ln.strip().startswith(keep)))
    with open(PLIST, "rb") as f:
        args = plistlib.load(f)["ProgramArguments"]
    return "\n".join([f"{LABEL}", *[f"  {ln}" for ln in lines], f"  command: {' '.join(args[2:])}"])


# ---- Linux: systemd user unit -----------------------------------------------------------

def systemd_unit(data_dir: Path, host: str, port: int, rescan_minutes: float) -> str:
    cmd = " ".join(_quote_systemd(a) for a in [sys.executable, *_serve_args(data_dir, host, port, rescan_minutes),
                                                "--service"])
    return f"""[Unit]
Description=photo-embed photo search
After=network-online.target

[Service]
ExecStart={cmd}
WorkingDirectory={_quote_systemd(str(data_dir))}
Environment=PYTHONUNBUFFERED=1
Restart=on-failure
RestartSec=30

[Install]
WantedBy=default.target
"""


def _quote_systemd(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"' if any(c in s for c in ' "\\') else s


def _systemctl(*args: str) -> subprocess.CompletedProcess:
    if not shutil.which("systemctl"):
        raise SystemExit("systemctl not found: run `photo-embed serve` from your own startup script instead")
    return _run("systemctl", "--user", *args)


def _install_systemd(data_dir: Path, host: str, port: int, password: str | None, rescan_minutes: float) -> str:
    _write_env(data_dir, password)
    UNIT.parent.mkdir(parents=True, exist_ok=True)
    UNIT.write_text(systemd_unit(data_dir, host, port, rescan_minutes), encoding="utf-8")
    _systemctl("daemon-reload")
    r = _systemctl("enable", "--now", UNIT_NAME)
    if r.returncode != 0:
        raise SystemExit(f"systemctl --user enable failed: {r.stderr.strip() or r.stdout.strip()}")
    _systemctl("restart", UNIT_NAME)  # pick up a changed unit when it was running already
    linger = _run("loginctl", "enable-linger") if shutil.which("loginctl") else None
    note = ("  runs without a login and starts at boot (linger on)" if linger and linger.returncode == 0 else
            "  runs while you are logged in; for 24/7 use: sudo loginctl enable-linger $USER")
    return (f"installed and started {UNIT_NAME}\n  {_url(host, port)}\n{note}\n"
            f"  logs: {data_dir / 'logs' / 'server.log'}\n  unit: {UNIT}")


def _uninstall_systemd() -> str:
    existed = UNIT.exists()
    if existed:
        _systemctl("disable", "--now", UNIT_NAME)
        UNIT.unlink()
        _systemctl("daemon-reload")
    return f"stopped and removed {UNIT_NAME}" if existed else "service was not installed"


def _status_systemd() -> str:
    if not UNIT.exists():
        return "not installed (photo-embed service install)"
    r = _systemctl("status", "--no-pager", "--lines=0", UNIT_NAME)
    return (r.stdout or r.stderr).strip() or f"installed ({UNIT})"


# ---- Windows: Task Scheduler ------------------------------------------------------------

def _windows_user() -> str:
    dom, user = os.environ.get("USERDOMAIN"), os.environ.get("USERNAME") or ""
    return f"{dom}\\{user}" if dom else user


def _pythonw() -> Path:
    exe = Path(sys.executable)
    quiet = exe.with_name("pythonw.exe")   # no console window
    return quiet if quiet.exists() else exe


def task_xml(data_dir: Path, host: str, port: int, rescan_minutes: float, user: str | None = None) -> str:
    """At *this user's* logon: a logon trigger without a user (anyone's logon) needs admin rights."""
    from xml.sax.saxutils import escape

    user = escape(user or _windows_user())
    args = subprocess.list2cmdline([*_serve_args(data_dir, host, port, rescan_minutes), "--service"])
    return f"""<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <RegistrationInfo><Description>photo-embed photo search</Description></RegistrationInfo>
  <Triggers><LogonTrigger><Enabled>true</Enabled><UserId>{user}</UserId></LogonTrigger></Triggers>
  <Principals><Principal id="Author"><UserId>{user}</UserId><LogonType>InteractiveToken</LogonType><RunLevel>LeastPrivilege</RunLevel></Principal></Principals>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <ExecutionTimeLimit>PT0S</ExecutionTimeLimit>
    <RestartOnFailure><Interval>PT1M</Interval><Count>999</Count></RestartOnFailure>
    <Enabled>true</Enabled>
  </Settings>
  <Actions Context="Author">
    <Exec>
      <Command>{escape(str(_pythonw()))}</Command>
      <Arguments>{escape(args)}</Arguments>
      <WorkingDirectory>{escape(str(data_dir))}</WorkingDirectory>
    </Exec>
  </Actions>
</Task>
"""


def run_command(data_dir: Path, host: str, port: int, rescan_minutes: float) -> str:
    """The command line of the "Run" registry entry."""
    return subprocess.list2cmdline([str(_pythonw()), *_serve_args(data_dir, host, port, rescan_minutes), "--service"])


def _run_entry(value: str | None = None, remove: bool = False) -> str | None:
    """Read, set or remove photo-embed's value under HKCU\\...\\Run."""
    import winreg

    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, RUN_KEY) as key:
        if remove:
            try:
                winreg.DeleteValue(key, TASK)
            except FileNotFoundError:
                return None
            return "removed"
        if value is not None:
            winreg.SetValueEx(key, TASK, 0, winreg.REG_SZ, value)
            return value
        try:
            return winreg.QueryValueEx(key, TASK)[0]
        except FileNotFoundError:
            return None


def _start_detached(data_dir: Path, host: str, port: int, rescan_minutes: float) -> None:
    flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    subprocess.Popen([str(_pythonw()), *_serve_args(data_dir, host, port, rescan_minutes), "--service"],
                     cwd=str(data_dir), creationflags=flags, close_fds=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _stop_pid(data_dir: Path | None) -> None:
    """Stop a server started from the Run entry (its pid in DATA/server.pid)."""
    if data_dir is None:
        return
    pid_file = Path(data_dir) / PID_FILE
    try:
        pid = int(pid_file.read_text().strip())
    except (OSError, ValueError):
        return
    listed = _run("tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH").stdout.lower()
    if "python" in listed:  # not another program that got the number since
        _run("taskkill", "/PID", str(pid), "/F")
    pid_file.unlink(missing_ok=True)


def _run_entry_data_dir() -> Path | None:
    cmd = _run_entry() if sys.platform.startswith("win") else None
    if not cmd:
        return None
    args = _split_windows(cmd)
    return Path(args[args.index("--data") + 1]) if "--data" in args else None


def _install_task(data_dir: Path, host: str, port: int, password: str | None, rescan_minutes: float) -> str:
    _write_env(data_dir, password)
    _stop_pid(_run_entry_data_dir())       # a previous install by the Run entry
    _run_entry(remove=True)
    xml = data_dir / "service-task.xml"
    xml.write_text(task_xml(data_dir, host, port, rescan_minutes), encoding="utf-16")
    _run("schtasks", "/End", "/TN", TASK)
    r = _run("schtasks", "/Create", "/TN", TASK, "/XML", str(xml), "/F")
    if r.returncode == 0:
        _run("schtasks", "/Run", "/TN", TASK)
        return (f"installed and started the scheduled task “{TASK}” (starts when you log on)\n  {_url(host, port)}\n"
                f"  logs: {data_dir / 'logs' / 'server.log'}")
    refused = (r.stderr.strip() or r.stdout.strip())
    _run_entry(run_command(data_dir, host, port, rescan_minutes))
    _start_detached(data_dir, host, port, rescan_minutes)
    return (f"started; it starts again when you log on (the Task Scheduler refused: {refused}, so a "
            f"“Run” entry is used instead; it is not restarted if it stops)\n  {_url(host, port)}\n"
            f"  logs: {data_dir / 'logs' / 'server.log'}")


def _uninstall_task() -> str:
    _run("schtasks", "/End", "/TN", TASK)
    r = _run("schtasks", "/Delete", "/TN", TASK, "/F")
    data_dir = _run_entry_data_dir()
    _stop_pid(data_dir)
    had_entry = _run_entry(remove=True) is not None
    if r.returncode == 0:
        return f"stopped and removed the task “{TASK}”"
    return "stopped and removed the logon entry" if had_entry else "service was not installed"


def _status_task() -> str:
    r = _run("schtasks", "/Query", "/TN", TASK, "/V", "/FO", "LIST")
    if r.returncode != 0:
        cmd = _run_entry()
        return (f"started at logon from the Run registry entry:\n  {cmd}" if cmd
                else "not installed (photo-embed service install)")
    keep = ("Status:", "Last Run Time:", "Last Result:", "Next Run Time:")
    return "\n".join([TASK, *[f"  {ln.strip()}" for ln in r.stdout.splitlines() if ln.strip().startswith(keep)]])
