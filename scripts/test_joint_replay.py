#!/usr/bin/env python3
"""Record a SO-101 follower demonstration and replay its measured joint trajectory."""

import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import signal
from subprocess import run
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B3E088809-if00"
CALIBRATION = ROOT / "config/my_follower.json"
ARM_AXES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
AXES = (*ARM_AXES, "gripper")
MOTOR_KEYS = tuple(f"{name}.pos" for name in AXES)
STOP = False


def request_stop(_signum, _frame):
    global STOP
    STOP = True


def calibration_signature():
    calibration = json.loads(CALIBRATION.read_text())
    encoded = json.dumps(calibration, sort_keys=True).encode()
    return hashlib.sha256(encoded).hexdigest()


def wait_until(deadline):
    while not STOP:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return True
        time.sleep(min(remaining, 0.05))
    return False


def record(path, seconds):
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.signals import SignalHandlerOptions
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Float64
    from so101_cartesian_control import model_rad_to_lerobot_deg

    path.parent.mkdir(parents=True, exist_ok=True)
    signature = calibration_signature()
    joints = []
    gripper = []

    def joint_sample(message):
        angles = dict(zip(message.name, message.position))
        if not all(name in angles for name in ARM_AXES):
            return
        stamp = message.header.stamp.sec * 10**9 + message.header.stamp.nanosec
        if stamp <= 0 or (joints and stamp <= joints[-1][0]):
            return
        degrees = model_rad_to_lerobot_deg([angles[name] for name in ARM_AXES])
        if np.isfinite(degrees).all():
            joints.append((stamp, time.monotonic_ns(), degrees.tolist()))
            if len(joints) == 1:
                print("Recording follower positions. Use Ctrl+C to finish.", flush=True)

    def grip_sample(message):
        if np.isfinite(message.data):
            gripper.append((time.monotonic_ns(), float(message.data)))

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("so101_joint_replay_record")
    try:
        node.create_subscription(JointState, "/so101/joint_states", joint_sample, qos_profile_sensor_data)
        node.create_subscription(Float64, "/so101/gripper_position", grip_sample, qos_profile_sensor_data)
        waiting_since = time.monotonic_ns()
        print("Waiting for the active follower's ROS topics.", flush=True)
        while not STOP:
            now = time.monotonic_ns()
            if seconds is not None and joints and now - joints[0][1] >= seconds * 10**9:
                break
            if not joints and now - waiting_since > 10**10:
                raise ValueError("No joint samples in 10 seconds. Start leader teleoperation first.")
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()

    if not gripper or len(joints) < 2:
        raise ValueError("Need at least two joint samples and matching gripper updates.")
    grip_times = np.asarray([received for received, _ in gripper], dtype=np.int64)
    frames = []
    for stamp, received, angles in joints:
        index = int(np.searchsorted(grip_times, received))
        nearest = min((max(0, index - 1), min(index, len(gripper) - 1)),
                      key=lambda i: abs(gripper[i][0] - received))
        if abs(gripper[nearest][0] - received) <= 100_000_000:
            frames.append((stamp, [*angles, gripper[nearest][1]]))
    if len(frames) < 2:
        raise ValueError("Joint and gripper samples did not line up in time.")
    first_stamp = frames[0][0]
    data = {
        "version": 1,
        "axes": list(AXES),
        "units": ["deg"] * len(ARM_AXES) + ["percent"],
        "calibration_sha256": signature,
        "samples": [[(stamp - first_stamp) / 10**9, *position] for stamp, position in frames],
    }
    with path.open("x") as output:
        json.dump(data, output, separators=(",", ":"))
        output.write("\n")
    print(f"Saved {len(frames)} samples over {data['samples'][-1][0]:.2f}s to {path}.")
    if len(frames) < len(joints):
        print(f"Skipped {len(joints) - len(frames)} samples without a recent gripper update.")


def load_motion(path):
    data = json.loads(path.read_text())
    if data.get("version") != 1 or data.get("axes") != list(AXES):
        raise ValueError("Unexpected recording format or joint order.")
    if data.get("calibration_sha256") != calibration_signature():
        raise ValueError("Follower calibration changed. Record a new demonstration.")
    frames = np.asarray(data["samples"], dtype=float)
    if frames.ndim != 2 or frames.shape[1] != 1 + len(AXES) or len(frames) < 2:
        raise ValueError("Recording needs time and six position values for each frame.")
    if not np.isfinite(frames).all():
        raise ValueError("Recording contains a nonfinite sample.")
    times, reference = frames[:, 0], frames[:, 1:]
    if times[0] != 0.0 or np.any(np.diff(times) <= 0):
        raise ValueError("Recording times must start at zero and increase.")
    if np.any(np.abs(np.diff(reference[:, :len(ARM_AXES)], axis=0)) > 180):
        raise ValueError("Recording crosses an encoder wrap. Record a smaller rotation.")
    calibration = json.loads(CALIBRATION.read_text())
    half_spans = np.array([
        (calibration[name]["range_max"] - calibration[name]["range_min"]) * 180 / 4095
        for name in ARM_AXES
    ])
    lower, upper = np.r_[-half_spans, 0.0], np.r_[half_spans, 100.0]
    slack = np.r_[np.repeat(720.0 / 4095, len(ARM_AXES)), 0.01]
    outside = np.argwhere((reference < lower - slack) | (reference > upper + slack))
    if len(outside):
        row, col = outside[0]
        raise ValueError(f"{AXES[col]} leaves the calibrated range at {times[row]:.3f}s. "
                         "Record again after all six axes are following.")
    return times, reference, np.clip(reference, lower, upper), lower, upper


def observation(controller):
    feedback = controller.follower.get_observation()
    position = np.array([feedback[key] for key in MOTOR_KEYS], dtype=float)
    if not np.isfinite(position).all():
        raise ValueError("Nonfinite follower position feedback.")
    return position


def send(controller, position):
    controller.follower.send_action(dict(zip(MOTOR_KEYS, position.tolist(), strict=True)))


def move_to_first(controller, current, first):
    delta = np.abs(first - current)
    rates = np.r_[np.repeat(15.0, len(ARM_AXES)), 25.0]
    duration = float(np.max(delta / rates))
    steps = max(1, int(np.ceil(duration / controller.period)))
    started = time.monotonic()
    for index in range(1, steps + 1):
        if not wait_until(started + index * duration / steps):
            return
        alpha = index / steps
        send(controller, (1.0 - alpha) * current + alpha * first)
    if not wait_until(time.monotonic() + 0.2):
        return
    error = np.abs(observation(controller) - first)
    if np.max(error[:-1]) > 5.0 or error[-1] > 12.0:
        raise ValueError("The follower did not settle near the first recorded pose.")


def run_timed_replay(controller, times, reference, targets, speed, write_row):
    offsets = times / speed
    started = time.monotonic()
    errors = []
    lateness = []
    for index, offset in enumerate(offsets):
        deadline = started + offset
        if not wait_until(deadline):
            break
        sent_at = time.monotonic()
        if index + 1 < len(offsets) and sent_at >= started + offsets[index + 1]:
            continue
        send(controller, targets[index])
        actual = observation(controller)
        read_at = time.monotonic() - started
        reference_time = min(read_at * speed, times[-1])
        expected = np.array([np.interp(reference_time, times, axis) for axis in reference.T])
        error = actual - expected
        lateness.append((sent_at - deadline) * 1000)
        errors.append(error)
        write_row([offset, sent_at - started, read_at, reference_time, *targets[index],
                   *expected, *actual, *error])
    return np.asarray(errors), np.asarray(lateness)


def replay(path, speed, port, execute, return_to_start):
    times, reference, targets, lower, upper = load_motion(path)
    print(f"{len(times)} samples, recorded {times[-1]:.2f}s, playback {times[-1] / speed:.2f}s.",
          flush=True)
    if not execute:
        print("Recording checks passed. Add --execute to replay on the follower.")
        return
    if not Path(port).is_char_device():
        raise ValueError(f"Serial device not found: {port}")
    if run(["fuser", port], capture_output=True).returncode == 0:
        raise ValueError("Serial port in use. Stop leader teleoperation and verify torque is off.")
    from so101_shared_bus import FOLLOWER_IDS, LEADER_IDS, SharedBusFollower
    from so101_shared_bus import positions_outside_calibration, validate_calibration

    controller = SharedBusFollower(port, "my_follower", ROOT / "config", True, 50.0)
    try:
        bus = controller.bus
        bus.connect(handshake=False)
        ids = set(bus.broadcast_ping() or {})
        if not FOLLOWER_IDS <= ids <= (FOLLOWER_IDS | LEADER_IDS):
            raise ValueError(f"Expected follower IDs 1–6 on the serial port. Detected {sorted(ids)}.")
        validate_calibration(controller.follower)
        if any(bus.sync_read("Torque_Enable", normalize=False, num_retry=2).values()):
            raise ValueError("Follower torque is already enabled.")
        raw = bus.sync_read("Present_Position", normalize=False, num_retry=2)
        if any(not 0 <= value <= 4095 for value in raw.values()):
            raise ValueError("Follower encoder is outside its single-turn range.")
        out_of_range = positions_outside_calibration(controller.follower, raw)
        if out_of_range and not return_to_start:
            raise ValueError("Put the follower inside its calibrated range. " + " | ".join(out_of_range))
        current = observation(controller)
        difference = np.abs(current - targets[0])
        if not return_to_start and (np.max(difference[:-1]) > 5 or difference[-1] > 12):
            print("Distance from recorded start", dict(zip(AXES, np.round(difference, 1).tolist())))
            raise ValueError("Place the follower close to the recorded start, or use --return-to-start once its path is clear.")
        if STOP:
            return
        # Keep the first powered goal inside the calibrated range even if the
        # unpowered arm has settled just beyond an endpoint.
        hold = raw.copy()
        if out_of_range:
            print("Returning from outside calibration: " + " | ".join(out_of_range), flush=True)
            for name, calibration in controller.follower.calibration.items():
                hold[name] = min(calibration.range_max, max(calibration.range_min, raw[name]))
        controller.enable_hold(raw, hold, stability_ticks=4)
        if out_of_range or np.max(difference) > 0.25:
            print("Moving to first recorded pose.", flush=True)
            move_to_first(controller, np.clip(current, lower, upper), targets[0])
        if STOP:
            return
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        report_path = path.with_name(f"{path.stem}_replay_{stamp}.csv")
        with report_path.open("x", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(["scheduled_s", "sent_s", "feedback_s", "reference_s", *(
                f"{kind}_{axis}" for kind in ("sent", "recorded", "measured", "error") for axis in AXES
            )])
            errors, late = run_timed_replay(controller, times, reference, targets, speed, writer.writerow)
        print(f"Replay report saved to {report_path}.")
        if len(errors):
            print(f"Samples {len(errors)}/{len(times)}, P95 dispatch delay {np.percentile(late, 95):.1f}ms.")
            print(f"{'Axis':<16} {'MAE':>7} {'RMSE':>7} {'Max':>7}")
            for name, error in zip(AXES, errors.T, strict=True):
                print(f"{name:<16} {np.mean(np.abs(error)):7.2f} "
                      f"{np.sqrt(np.mean(error**2)):7.2f} {np.max(np.abs(error)):7.2f}")
            print("Angles in degrees. Gripper errors in percentage points.")
        if not STOP:
            print("Replay complete. Support the follower, then press Ctrl+C to release torque.", flush=True)
            while not STOP:
                time.sleep(0.1)
    finally:
        controller.close()
        if controller.torque_requested:
            print("Follower torque off verified.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    record_parser = sub.add_parser("record", help="Record measured follower motion from ROS.")
    record_parser.add_argument("file", type=Path)
    record_parser.add_argument("--seconds", type=float, help="Optional duration. Default finishes on Ctrl+C.")
    replay_parser = sub.add_parser("replay", help="Validate a recording or replay it on the follower.")
    replay_parser.add_argument("file", type=Path)
    replay_parser.add_argument("--speed", type=float, default=1.0)
    replay_parser.add_argument("--port", default=DEFAULT_PORT)
    replay_parser.add_argument("--execute", action="store_true")
    replay_parser.add_argument("--return-to-start", action="store_true",
                               help="Allow a slow joint-space move to the first recorded pose.")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    try:
        path = args.file.expanduser().resolve()
        if args.command == "record":
            if args.seconds is not None and (not np.isfinite(args.seconds) or args.seconds <= 0):
                raise ValueError("--seconds must be positive.")
            if path.exists():
                raise FileExistsError(f"Recording already exists: {path}")
            record(path, args.seconds)
        else:
            if not np.isfinite(args.speed) or not 0 < args.speed <= 1.0:
                raise ValueError("--speed must be above zero and at most 1.0.")
            replay(path, args.speed, args.port, args.execute, args.return_to_start)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
