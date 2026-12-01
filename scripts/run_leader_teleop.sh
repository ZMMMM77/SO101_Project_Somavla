#!/usr/bin/env bash
set -e

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
robot_port=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B3E088809-if00

cd "$project_dir"
source /opt/ros/jazzy/setup.bash
source "$project_dir/.venv/bin/activate"
source "$project_dir/install/setup.bash"

exec ros2 launch so101_bringup so101.launch.py \
  teleop_source:=shared_bus_relative \
  enable_motion:=true \
  relative_fixed_start:=true \
  relative_defer_wrist:=true \
  cameras:=false \
  port:="$robot_port" \
  "$@"
