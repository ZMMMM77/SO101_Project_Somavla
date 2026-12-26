#!/usr/bin/env bash
# Full-arm leader teleoperation for new policy demonstrations. No auto-recovery.
set -eu
cd "$(dirname "$0")/.."
export SO101_POLICY_CAPTURE=1
exec ./scripts/run_leader_teleop.sh "$@" relative_fixed_start:=false relative_defer_wrist:=false \
  cameras:=true wrist_device:=/dev/v4l/by-path/pci-0000:03:00.0-usb-0:4.2:1.0-video-index0 \
  top_device:=/dev/v4l/by-path/pci-0000:03:00.0-usb-0:4.1:1.0-video-index0
