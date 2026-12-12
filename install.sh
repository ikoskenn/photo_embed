#!/bin/sh
# photo-embed installer for macOS and Linux. Installs (or updates) photo-embed, starts it as a
# background service at login and opens it in the browser:
#
#   curl -LsSf https://raw.githubusercontent.com/ikoskenn/photo_embed/main/install.sh | sh
#
# Run it again to update. Settings (environment variables):
#   PHOTO_EMBED_FACES=0        leave out face recognition (InsightFace; its models are for
#                              non-commercial use; it stays off until turned on in the web page)
#   PHOTO_EMBED_PORT=8765      the port of the web page
#   PHOTO_EMBED_SOURCE=...     a version (v0.2.0), a branch (main), an archive URL or a local folder;
#                              default: the latest release, else main
#   PHOTO_EMBED_NO_SERVICE=1   install only: no background service, no browser
#   PHOTO_EMBED_NO_BROWSER=1   don't open the browser
#   PHOTO_EMBED_TORCH=cpu      the PyTorch build (uv's --torch-backend: cpu, auto, cu128, ...);
#                              default: auto on a Mac or with an NVIDIA driver (cu126 for GPUs
#                              older than CUDA capability 7.5), else cpu
set -eu

REPO="ikoskenn/photo_embed"
PORT="${PHOTO_EMBED_PORT:-8765}"
URL="http://127.0.0.1:$PORT"

say() { printf '\033[1m==>\033[0m %s\n' "$*"; }
fail() { printf '\033[31merror:\033[0m %s\n' "$*" >&2; exit 1; }

case "$(uname -s)" in
    Darwin|Linux) ;;
    *) fail "this installer is for macOS and Linux; on Windows use install.ps1 (see the README)" ;;
esac
command -v curl >/dev/null 2>&1 || fail "curl is needed"

# 1. uv: installs Python and photo-embed's packages, kept apart from the rest of the system
ORIG_PATH="$PATH"
export PATH="${XDG_BIN_HOME:-$HOME/.local/bin}:$HOME/.cargo/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
    say "Installing uv (https://docs.astral.sh/uv)"
    curl -LsSf https://astral.sh/uv/install.sh | sh
    command -v uv >/dev/null 2>&1 || fail "uv was installed but is not on PATH; open a new terminal and run this again"
fi

# 2. what to install
SOURCE="${PHOTO_EMBED_SOURCE:-}"
if [ -z "$SOURCE" ]; then
    SOURCE=$(curl -fsSL "https://api.github.com/repos/$REPO/releases/latest" 2>/dev/null |
             sed -n 's/.*"tag_name": *"\([^"]*\)".*/\1/p' | head -n 1) || true
    SOURCE="${SOURCE:-main}"
fi
if [ -d "$SOURCE" ]; then
    SPEC="file://$(cd "$SOURCE" && pwd)"
    WHAT="$SOURCE"
else
    case "$SOURCE" in
        *://*) SPEC="$SOURCE" ;;
        v[0-9]*) SPEC="https://github.com/$REPO/archive/refs/tags/$SOURCE.zip" ;;
        *) SPEC="https://github.com/$REPO/archive/refs/heads/$SOURCE.zip" ;;
    esac
    WHAT="$SOURCE"
fi
EXTRA="[faces]"
[ "${PHOTO_EMBED_FACES:-1}" = "0" ] && EXTRA=""

# 3. an update: stop the running server first. It writes into the files being replaced (compiled
#    Python), so removing the old version can fail ("Directory not empty"). Set up again below.
TOOL_DIR="$(uv tool dir)/photo-embed"
running() { command -v pgrep >/dev/null 2>&1 && pgrep -f "$TOOL_DIR/" >/dev/null 2>&1; }
if [ -d "$TOOL_DIR" ] && running; then
    say "Stopping the running photo-embed to update it"
    # stop the service so it isn't restarted, but keep its file: the new install reads its settings
    # (address, password, rescan interval) from there
    if [ "$(uname -s)" = "Darwin" ]; then
        launchctl bootout "gui/$(id -u)/local.photo-embed.server" >/dev/null 2>&1 || true
    elif command -v systemctl >/dev/null 2>&1; then
        systemctl --user stop photo-embed.service >/dev/null 2>&1 || true
    fi
    pkill -f "$TOOL_DIR/" 2>/dev/null || true
    i=0
    while running && [ $i -lt 30 ]; do sleep 1; i=$((i + 1)); done
fi

# 4. photo-embed itself, with the PyTorch build for this computer: on a Mac the usual one (Apple
#    silicon uses its GPU); with an NVIDIA driver uv's choice (CUDA); else the much smaller CPU build.
#    Not uv's choice everywhere: it picks the Intel GPU build ("xpu") for Intel graphics, which
#    photo-embed doesn't use and which fails without Intel's GPU runtime.
if [ -n "${PHOTO_EMBED_TORCH:-}" ]; then TORCH="$PHOTO_EMBED_TORCH"
elif [ "$(uname -s)" = "Darwin" ]; then TORCH=auto
elif command -v nvidia-smi >/dev/null 2>&1; then
    # Newer CUDA builds leave out GPUs older than capability 7.5 (e.g. Pascal: GTX 10x0, Quadro P);
    # the CUDA 12.6 build still has them.
    CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d ' \r')
    if [ -n "$CAP" ] && awk -v c="$CAP" 'BEGIN { exit !(c + 0 > 0 && c + 0 < 7.5) }'; then TORCH=cu126
    else TORCH=auto
    fi
else TORCH=cpu
fi
if [ "$TORCH" != "xpu" ] && ls -d "$TOOL_DIR"/lib/python*/site-packages/torch-*+xpu.dist-info >/dev/null 2>&1; then
    say "Replacing the Intel GPU build of PyTorch that an earlier install chose"
    uv tool uninstall photo-embed >/dev/null 2>&1 || true
fi
say "Installing photo-embed$EXTRA ($WHAT, PyTorch: $TORCH); the first install downloads about 1 GB"
uv tool install --python 3.12 --torch-backend "$TORCH" --force \
    --reinstall-package photo-embed --reinstall-package torch "photo-embed$EXTRA @ $SPEC"
BIN="$(uv tool dir --bin)"
PE="$BIN/photo-embed"
[ -x "$PE" ] || fail "photo-embed was not installed"
case ":$ORIG_PATH:" in
    *":$BIN:"*) ;;
    *) uv tool update-shell >/dev/null 2>&1 || true ;;   # `photo-embed` on PATH in new terminals
esac

if [ "$(uname -s)" = "Linux" ] && ! (ldconfig -p 2>/dev/null | grep -q libvoikko); then
    say "Tip: for Finnish word forms in searches, install Voikko: sudo apt install libvoikko1 voikko-fi"
fi

if [ "${PHOTO_EMBED_NO_SERVICE:-}" = "1" ]; then
    say "Installed. Start it with: $PE serve"
    exit 0
fi

# 5. the background service (launchd on macOS, systemd on Linux), then the browser
say "Starting the background service"
if ! "$PE" service install --port "$PORT"; then
    say "The background service could not be set up. Start photo-embed yourself with: $PE serve"
    exit 0
fi
i=0
# any answer counts: with a password (--host for the phone) the page answers 401 until signed in
until [ "$(curl -s -o /dev/null -w '%{http_code}' "$URL/" 2>/dev/null)" != "000" ]; do
    i=$((i + 1))
    [ $i -ge 60 ] && fail "the server did not answer at $URL; see: $PE service status"
    sleep 1
done
say "photo-embed is running at $URL"
say "Add your photo folders on that page. Later: photo-embed service status | uninstall"
if [ "${PHOTO_EMBED_NO_BROWSER:-}" != "1" ]; then
    if command -v open >/dev/null 2>&1 && [ "$(uname -s)" = "Darwin" ]; then open "$URL"
    elif command -v xdg-open >/dev/null 2>&1; then xdg-open "$URL" >/dev/null 2>&1 || true
    fi
fi
