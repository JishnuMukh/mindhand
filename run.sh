#!/usr/bin/env bash
# Launch the gesture controller, setting up (or repairing) its environment first.
#
# Every step is safe to re-run after an interruption or failure:
#   * the virtual environment is recreated if its interpreter is missing or broken;
#   * dependencies are (re)installed until an install completes, and again
#     whenever requirements.txt or constraints.txt change;
#   * each model is downloaded to a temporary file, checked against a pinned
#     SHA-256 and only then moved into place; a corrupt copy is replaced.
#
# Usage: ./run.sh [--setup-only] [app options...]
#   PYTHON=/path/to/python3.12 ./run.sh   use a specific interpreter for the venv
set -euo pipefail
cd "$(dirname "$0")"

# Keep in sync with gesture_controller/config.py (a test checks this).
MODEL_URL="https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
MODEL_SHA256="fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
MODEL_PATH="models/hand_landmarker.task"
FACE_MODEL_URL="https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
FACE_MODEL_SHA256="64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
FACE_MODEL_PATH="models/face_landmarker.task"
MIN_PYTHON="3.12"

VENV=".venv"
VPY="$VENV/bin/python"
STAMP="$VENV/.requirements.sha256"

die() { echo "run.sh: $*" >&2; exit 1; }
sha256() { shasum -a 256 "$1" | awk '{print $1}'; }

setup_only=0
if [ "${1:-}" = "--setup-only" ]; then
  setup_only=1
  shift
fi

# --------------------------------------------------------------- platform checks
[ "$(uname -s)" = "Darwin" ] || die "this app only runs on macOS."
# MediaPipe publishes macOS wheels for Apple silicon only.
[ "$(uname -m)" = "arm64" ] || die "Apple silicon (arm64) is required; MediaPipe has no Intel macOS wheel."

# ------------------------------------------------------------ virtual environment
venv_ok() {
  [ -x "$VPY" ] && "$VPY" -c 'import sys' >/dev/null 2>&1
}

if ! venv_ok; then
  base="${PYTHON:-python3}"
  command -v "$base" >/dev/null 2>&1 || die "'$base' not found. Install Python $MIN_PYTHON+ (e.g. from python.org)."
  "$base" -c "import sys; sys.exit(0 if sys.version_info >= tuple(map(int, '$MIN_PYTHON'.split('.'))) else 1)" \
    || die "Python $MIN_PYTHON or newer is required; '$base' is $("$base" -c 'import platform; print(platform.python_version())'). Set PYTHON=/path/to/python3.x."
  if [ -e "$VENV" ]; then
    echo "Virtual environment is incomplete or broken; recreating it..."
  else
    echo "Creating virtual environment..."
  fi
  rm -f "$STAMP"
  "$base" -m venv --clear "$VENV"
fi

# ------------------------------------------------------------------ dependencies
# The stamp is written only after pip succeeds, so an interrupted or failed
# install is retried on the next launch instead of being skipped.
want="$(cat requirements.txt constraints.txt | shasum -a 256 | awk '{print $1}')"
have="$(cat "$STAMP" 2>/dev/null || true)"
if [ "$want" != "$have" ]; then
  echo "Installing dependencies..."
  rm -f "$STAMP"
  # A venv whose creation was interrupted can lack pip.
  "$VPY" -m pip --version >/dev/null 2>&1 || "$VPY" -m ensurepip --upgrade \
    || die "could not install pip into $VENV. Delete $VENV and run ./run.sh again."
  "$VPY" -m pip install --disable-pip-version-check -r requirements.txt -c constraints.txt \
    || die "dependency installation failed. Fix the error above and run ./run.sh again; it will retry."
  echo "$want" > "$STAMP"
fi

# ------------------------------------------------------------------------- models
fetch_model() {  # fetch_model <description> <path> <url> <sha256>
  local what="$1" path="$2" url="$3" want_sha="$4" tmp="$2.part" got
  if [ -f "$path" ]; then
    [ "$(sha256 "$path")" = "$want_sha" ] && return 0
    echo "Existing $what model does not match the pinned checksum; downloading it again..."
    rm -f "$path"
  fi
  echo "Downloading MediaPipe $what model..."
  mkdir -p "$(dirname "$path")"
  rm -f "$tmp"
  curl -fL --retry 2 -o "$tmp" "$url" || { rm -f "$tmp"; die "$what model download failed; run ./run.sh again to retry."; }
  got="$(sha256 "$tmp")"
  if [ "$got" != "$want_sha" ]; then
    rm -f "$tmp"
    die "downloaded $what model has SHA-256 $got, expected $want_sha. Not using it."
  fi
  mv -f "$tmp" "$path"
}
fetch_model hand "$MODEL_PATH" "$MODEL_URL" "$MODEL_SHA256"
fetch_model face "$FACE_MODEL_PATH" "$FACE_MODEL_URL" "$FACE_MODEL_SHA256"

if [ "$setup_only" = "1" ]; then
  echo "Setup complete."
  exit 0
fi
exec "$VPY" main.py "$@"
