#!/usr/bin/env bash
# Full-arm leader teleoperation with both cameras for new policy demonstrations.
# Starts from any pose inside the calibrated range, like run_leader_teleop.sh.
set -eu
cd "$(dirname "$0")/.."
if fuser -s /dev/video* 2>/dev/null; then
  echo "相机正被另一个程序占用。先在旧的遥操终端按 Ctrl+C，再重新运行。" >&2
  exit 1
fi
exec ./scripts/run_leader_teleop.sh "$@" relative_fixed_start:=false \
  cameras:=true wrist_device:=/dev/v4l/by-path/pci-0000:03:00.0-usb-0:4.2:1.0-video-index0 \
  top_device:=/dev/v4l/by-path/pci-0000:03:00.0-usb-0:4.1:1.0-video-index0
