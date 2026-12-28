#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
execute=
if [[ ${1:-} == "--execute" ]]; then
    execute=1
elif [[ $# -gt 0 ]]; then
    echo "Usage: $0 [--execute [--speed DEG_PER_S] [--seconds S]]" >&2
    exit 2
fi

top_device=${SO101_TOP_DEVICE:-/dev/v4l/by-path/pci-0000:03:00.0-usb-0:4.1:1.0-video-index0}
wrist_device=${SO101_WRIST_DEVICE:-/dev/v4l/by-path/pci-0000:03:00.0-usb-0:4.2:1.0-video-index0}
if [[ ! -c "$top_device" || ! -c "$wrist_device" || "$top_device" -ef "$wrist_device" ]]; then
    echo "Two distinct Top and Wrist video devices are required." >&2
    exit 2
fi
if systemctl --user is-active --quiet so101-preview; then
    echo "Stop the serial preview service before starting the policy follower." >&2
    exit 2
fi

set +u
source /opt/ros/jazzy/setup.bash
source .venv/bin/activate
source install/setup.bash
set -u
export OMP_NUM_THREADS=2
session=$(python3 -c 'import uuid; print(uuid.uuid4().hex)')
report="outputs/direct_preview/policy_$(date +%Y%m%d_%H%M%S).json"
# Background jobs in a script ignore INT, which ros2 launch needs to stop its camera node.
env --default-signal=INT ros2 launch so101_bringup so101.launch.py follower:=false xbox:=false \
    top_device:="$top_device" wrist_device:="$wrist_device" camera_fps:="${SO101_CAMERA_FPS:-30.0}" &
camera_pid=$!
follower_pid=
cleanup() {
    if [[ -n "$follower_pid" ]]; then
        kill -TERM "$follower_pid" 2>/dev/null || true
        wait "$follower_pid" || true
    fi
    # TERM would leave the camera node running with both cameras open.
    kill -INT "$camera_pid" 2>/dev/null || true
    wait "$camera_pid" || true
}
trap cleanup EXIT
trap 'exit 130' TERM
# Ctrl+C reaches the follower directly. It holds the arm first and releases it on the second press.
trap : INT
python3 -u -m vla.policy_follower --session "$session" "$@" &
follower_pid=$!
status=0
python3 -u -m vla.direct_preview --observe "$report" --policy-session "$session" || status=$?
if [[ -n "$execute" ]]; then
    # Ends the follower if the arm was never powered. Otherwise it holds until Ctrl+C.
    kill -USR1 "$follower_pid" 2>/dev/null || true
    while kill -0 "$follower_pid" 2>/dev/null; do
        wait "$follower_pid" || true
    done
fi
exit "$status"
