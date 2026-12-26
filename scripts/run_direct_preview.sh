#!/usr/bin/env bash
set -e
cd /home/zmmm/SO101_Project
source /opt/ros/jazzy/setup.bash
source install/setup.bash
export OMP_NUM_THREADS=2
report="outputs/direct_preview/$(date +%Y%m%d_%H%M%S).json"
.venv/bin/python install/so101_bringup/lib/so101_bringup/follower --ros-args \
  -r __ns:=/so101_eval -r __node:=policy_preview -p policy_mode:=preview -p enable_motion:=false &
receiver=$!
cleanup() {
    kill "$receiver" 2>/dev/null || true
    wait "$receiver" || true
}
trap cleanup EXIT
.venv/bin/python -u -m vla.direct_preview --observe "$report"
.venv/bin/python scripts/check_preview_delivery.py "$report"
