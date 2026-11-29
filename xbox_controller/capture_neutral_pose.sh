#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
DEFAULT_PORT=/dev/ttyACM0
if [[ "$(uname -s)" == Darwin ]]; then
  DEFAULT_PORT=/dev/cu.usbmodem5B3E0888091
fi
export HF_HOME="$PROJECT_DIR/.hf-home"
export HF_LEROBOT_HOME="$PROJECT_DIR/.lerobot"
cd "$SCRIPT_DIR"
source "$PROJECT_DIR/.venv/bin/activate"
exec python -u xbox_official_control.py capture-neutral --execute \
  --port "$DEFAULT_PORT" --robot-id my_follower "$@"
