#!/usr/bin/env python3
"""Publish the two UVC cameras in USB stream startup order."""

from pathlib import Path
import subprocess
import time

import cv2
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

from common import init_ros


# Crop coordinates in the 640x360 reference top-camera frame (right and bottom excluded).
TOP_CROP = (154, 70, 520, 360)
FAILED_READS = 5  # Consecutive failures before the device is treated as disconnected.
RETRY_SECONDS = 1.0


def crop_top_frame(frame):
    height, width = frame.shape[:2]
    left, top, right, bottom = TOP_CROP
    return frame[
        top * height // 360 : bottom * height // 360,
        left * width // 640 : right * width // 640,
    ]


def resolve_camera_devices(devices):
    auto_views = [view for view in ("top", "wrist") if devices[view] == "auto"]
    if not auto_views:
        return devices

    assigned = {Path(device).resolve() for device in devices.values() if device != "auto"}
    candidates = []
    for device in Path("/dev").glob("video[0-9]*"):
        if device in assigned:
            continue
        info = subprocess.run(
            ["udevadm", "info", "--query=property", "--name", str(device)],
            capture_output=True,
            text=True,
            check=False,
        )
        if info.returncode:
            continue
        properties = dict(line.split("=", 1) for line in info.stdout.splitlines() if "=" in line)
        camera_id = (properties.get("ID_VENDOR_ID"), properties.get("ID_MODEL_ID"))
        if camera_id == ("0c45", "6366") and ":capture:" in properties.get("ID_V4L_CAPABILITIES", ""):
            candidates.append((properties.get("ID_PATH", str(device)), device))

    if len(candidates) != len(auto_views):
        found = ", ".join(str(device) for _, device in sorted(candidates)) or "none"
        raise RuntimeError(
            f"Expected {len(auto_views)} unassigned InnoMaker capture device(s), found {found}. "
            "Check the USB connections or set wrist_device and top_device explicitly."
        )

    for view, (_, device) in zip(auto_views, sorted(candidates)):
        devices[view] = str(device)
    return devices


class UvcCameras(Node):
    def __init__(self):
        super().__init__("cameras")
        devices = resolve_camera_devices({
            "wrist": self.declare_parameter("wrist_device", "auto").value,
            "top": self.declare_parameter("top_device", "auto").value,
        })
        if Path(devices["wrist"]).resolve() == Path(devices["top"]).resolve():
            raise ValueError("wrist_device and top_device must refer to different cameras")
        width = self.declare_parameter("width", 640).value
        height = self.declare_parameter("height", 360).value
        fps = self.declare_parameter("fps", 30.0).value
        fourcc = self.declare_parameter("fourcc", "MJPG").value
        if fps <= 0 or width <= 0 or height <= 0 or len(fourcc) != 4:
            raise ValueError("Invalid camera size, frame rate or pixel format")

        self.devices = devices
        self.mode = ((cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc)),
                     (cv2.CAP_PROP_FRAME_WIDTH, width), (cv2.CAP_PROP_FRAME_HEIGHT, height),
                     (cv2.CAP_PROP_FPS, fps))
        self.cameras = {}
        self.image_publishers = {}
        self.failures = dict.fromkeys(devices, 0)
        self.retry_at = {}
        try:
            for view, device in devices.items():
                if not self.open_camera(view):
                    raise RuntimeError(f"Cannot open {device}")
                self.image_publishers[view] = self.create_publisher(
                    Image, f"{view}/image_raw", qos_profile_sensor_data
                )
            self.create_timer(1.0 / fps, self.publish_frames)
        except BaseException:
            self.close()
            raise

    def open_camera(self, view):
        device = self.devices[view]
        cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        self.cameras[view] = cap
        if not cap.isOpened():
            return False
        for key, value in self.mode:
            cap.set(key, value)
        actual_format = int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little")
        actual_fourcc = actual_format.decode("ascii", errors="replace").rstrip("\0")
        actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = cap.get(cv2.CAP_PROP_FPS)
        self.get_logger().info(
            f"{view}: {device}, actual {actual_width}x{actual_height}, "
            f"{actual_fps:g} FPS, {actual_fourcc or 'unknown'}"
        )
        return True

    def reconnect(self, view):
        """Reopen a camera that left the USB bus. A by-path device name returns with it."""
        if time.monotonic() < self.retry_at[view]:
            return
        self.retry_at[view] = time.monotonic() + RETRY_SECONDS
        if Path(self.devices[view]).exists() and self.open_camera(view):
            del self.retry_at[view]
            self.failures[view] = 0
            self.get_logger().warning(f"{view}: camera reconnected. Discard the recording it dropped out of.")

    def publish_frames(self):
        for view in self.devices:
            if view in self.retry_at:
                self.reconnect(view)
                continue
            ok, frame = self.cameras[view].read()
            if not ok or frame is None:
                self.failures[view] += 1
                self.get_logger().warning(f"{view}: no video frame", throttle_duration_sec=5.0)
                if self.failures[view] >= FAILED_READS:
                    self.cameras[view].release()
                    self.retry_at[view] = time.monotonic() + RETRY_SECONDS
                    self.get_logger().error(f"{view}: camera disconnected. Check its USB cable.")
                continue
            self.failures[view] = 0
            if view == "top":
                frame = crop_top_frame(frame)
            message = Image()
            message.header.stamp = self.get_clock().now().to_msg()
            message.header.frame_id = f"{view}_camera_optical_frame"
            message.height, message.width = frame.shape[:2]
            message.encoding = "bgr8"
            message.step = message.width * 3
            message.data = frame.tobytes()
            self.image_publishers[view].publish(message)

    def close(self):
        for cap in self.cameras.values():
            cap.release()


def main():
    init_ros()
    node = None
    try:
        node = UvcCameras()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.close()
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
