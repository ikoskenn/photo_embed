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
    "$(uv tool dir --bin)/photo-embed" service uninstall >/dev/null 2>&1 || true   # else it is restarted
    pkill -f "$TOOL_DIR/" 2>/dev/null || true
    i=0
    while running && [ $i -lt 30 ]; do sleep 1; i=$((i + 1)); done
fi

# 4. photo-embed itself. --torch-backend auto: the CUDA build of PyTorch with an NVIDIA driver,
#    else the (much smaller) CPU build; Apple silicon always uses its GPU.
say "Installing photo-embed$EXTRA ($WHAT); the first install downloads about 1 GB"
uv tool install --python 3.12 --torch-backend auto --force --reinstall-package photo-embed \
    "photo-embed$EXTRA @ $SPEC"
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
until curl -fs -o /dev/null "$URL/"; do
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
