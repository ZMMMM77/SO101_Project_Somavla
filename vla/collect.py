"""Record, check, and build datasets from SO-101 demonstrations."""

import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time

from .interfaces import TOPIC_TYPES

DEFAULT_TASK = "Pick up the red-handled screwdriver and place it in the box."
RAW_DIR = Path("data/raw")
DATASET_DIR = Path("data/lerobot")
FPS = 10
MAX_SKEW_NS = 75_000_000
MAX_TRIM_SECONDS = 1.0
EPISODE = re.compile(r"leader_pick_place_(\d+)")
OUTCOMES = ("success", "retry", "failed", "unreviewed")
REPORT = "collection.json"


def wait_for_topics():
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.signals import SignalHandlerOptions
    from rosidl_runtime_py.utilities import get_message

    seen = {}

    def heard(_message, topic):
        seen[topic] = time.monotonic()

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("so101_collection_preflight")
    try:
        for topic, message_type in TOPIC_TYPES.items():
            node.create_subscription(
                get_message(message_type), topic,
                lambda message, name=topic: heard(message, name), qos_profile_sensor_data,
            )
        end = time.monotonic() + 5
        missing = list(TOPIC_TYPES)
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.1)
            now = time.monotonic()
            missing = [topic for topic in TOPIC_TYPES if now - seen.get(topic, 0.0) > 0.30]
            if not missing:
                print("All six topics are delivering fresh samples.", flush=True)
                return
        raise ValueError("No recent samples on " + ", ".join(missing)
                         + ". Check the preview and confirm all six axes are following.")
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def next_episode(raw_dir):
    numbers = [
        int(match.group(1)) for path in raw_dir.iterdir()
        if (match := EPISODE.fullmatch(path.name))
    ]
    return raw_dir / f"leader_pick_place_{max(numbers, default=0) + 1:03d}"


def record(raw_dir, task, policy_limits=False):
    wait_for_topics()
    raw_dir.mkdir(parents=True, exist_ok=True)
    directory = os.open(raw_dir, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(directory, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"A recording is already running in {raw_dir}.") from error
        path = next_episode(raw_dir)
        print(f"Recording {path}. Wait for all subscriptions before starting the demonstration.",
              flush=True)
        proc = subprocess.Popen(
            [sys.executable, "-m", "vla.record_episode", str(path)],
            stdin=subprocess.DEVNULL, start_new_session=True,
        )
        try:
            code = proc.wait()
        except KeyboardInterrupt:
            proc.send_signal(signal.SIGINT)
            code = proc.wait()
        if code != 0 or not (path / "metadata.yaml").is_file():
            raise ValueError(f"Recording did not finish cleanly. Check {path} (exit {code}).")
        report = inspect(path, task, policy_limits)
        if report["error"] is None:
            report["outcome"] = prompt_outcome()
        save_report(path, report)
        return 2 if report["error"] else 0
    finally:
        os.close(directory)


def prompt_outcome():
    try:
        result = input("抓放成功 [s] / 重试后成功 [r] / 失败 [f] / 暂不分类 [Enter] ").strip().lower()
    except (KeyboardInterrupt, EOFError):
        return "unreviewed"
    outcome = {"s": "success", "r": "retry", "f": "failed"}.get(result)
    if outcome is None and result:
        print("Saved as unreviewed. Use the check command with --outcome to classify it.")
    return outcome or "unreviewed"


def inspect(path, task, policy_limits=False):
    from collections import Counter

    import yaml
    from .convert_mcap import episode_frames

    if policy_limits:
        from so101_cartesian_control import (
            CartesianControlError, DEFAULT_URDF, SO101Kinematics, lerobot_deg_to_model_rad,
        )

        calibration = Path(__file__).resolve().parents[1] / "config/my_follower.json"
        kinematics = SO101Kinematics(DEFAULT_URDF, calibration)
    motion_violations = Counter()
    bad_frames = 0
    first_issue = None

    metadata = yaml.safe_load((path / "metadata.yaml").read_text())["rosbag2_bagfile_information"]
    duration = metadata["duration"]["nanoseconds"] / 1e9
    count = 0
    error = None
    try:
        for frame in episode_frames(path, task, FPS, MAX_SKEW_NS):
            count += 1
            if not policy_limits:
                continue
            action = frame["action"]
            q = lerobot_deg_to_model_rad(action[:-1])
            violations = kinematics.joint_limit_violations(q, tolerance_deg=0.0)
            if not 0 <= action[-1] <= 100:
                violations.append(f"gripper.pos: {action[-1]:.2f} outside [0, 100]")
            if not violations:
                try:
                    kinematics.check_workspace(kinematics.fk(q).xyz_m)
                except CartesianControlError as failure:
                    violations.append(f"workspace: {failure}")
            if violations:
                bad_frames += 1
                motion_violations.update(issue.split(":", 1)[0] for issue in violations)
                if first_issue is None:
                    first_issue = f"frame {count} ({(count - 1) / FPS:.1f}s after alignment): {violations[0]}"
        if count < 2:
            raise ValueError("Fewer than two synchronized frames.")
        if duration - count / FPS > MAX_TRIM_SECONDS:
            raise ValueError(f"Only {count / FPS:.1f}s of the {duration:.1f}s recording align. "
                             "Check camera startup and whether both streams reach the end.")
        if bad_frames:
            summary = ", ".join(f"{name}: {n}" for name, n in motion_violations.most_common())
            raise ValueError(
                f"Policy limits rejected {bad_frames}/{count} action frames ({summary}). First issue: {first_issue}"
            )
    except (RuntimeError, ValueError) as failure:
        error = str(failure)

    totals = {entry["topic_metadata"]["name"]: entry["message_count"]
              for entry in metadata["topics_with_message_count"]}
    print(f"{path.name}: {duration:.2f}s, {count} synchronized frames at {FPS} Hz")
    print(" | ".join(f"{key.removeprefix('/so101/')}: {totals.get(key, 0)}"
                     for key in TOPIC_TYPES))
    if error:
        print(f"REVIEW: {error}")
    else:
        print("PASS: continuous image and action alignment.")
        if policy_limits:
            print(f"PASS: all {count} targets satisfy the follower's joint and workspace limits.")
    return {
        "task": task, "outcome": "unreviewed", "fps": FPS, "frames": count,
        "policy_limits_checked": policy_limits,
        "max_skew_ms": MAX_SKEW_NS // 1_000_000, "error": error,
    }


def save_report(path, report):
    with tempfile.NamedTemporaryFile(mode="w", prefix=".collection-", dir=path, delete=False) as file:
        staged = Path(file.name)
        try:
            json.dump(report, file, ensure_ascii=False, indent=2)
            file.write("\n")
            file.close()
            staged.replace(path / REPORT)
        finally:
            staged.unlink(missing_ok=True)
    print(f"Saved {path / REPORT} (outcome: {report['outcome']}).")


def check(path, task, outcome, policy_limits=False):
    report_path = path / REPORT
    previous = json.loads(report_path.read_text()) if report_path.is_file() else {}
    report = inspect(path, task, policy_limits)
    if outcome is not None:
        report["outcome"] = outcome
    elif previous.get("task") == task:
        report["outcome"] = previous["outcome"]
    save_report(path, report)
    return 2 if report["error"] else 0


def build(raw_dir, output, task, include_retries):
    from .convert_mcap import write_dataset

    allowed = {"success", "retry"} if include_retries else {"success"}
    accepted = []
    for path in sorted(raw_dir.glob("leader_pick_place_*"), key=episode_sort_key):
        report_path = path / REPORT
        if not report_path.is_file():
            print(f"Skip {path.name}: run check with an outcome first.")
            continue
        report = json.loads(report_path.read_text())
        if report["task"] != task or report["outcome"] not in allowed:
            print(f"Skip {path.name}: outcome {report['outcome']} or different task.")
            continue
        if report["error"] or report["fps"] != FPS or report["max_skew_ms"] != MAX_SKEW_NS // 1_000_000:
            print(f"Skip {path.name}: quality check failed or settings changed.")
            continue
        # Recheck old reports as well. Never silently relabel recorded motor targets.
        if inspect(path, task, policy_limits=True)["error"]:
            print(f"Skip {path.name}: policy preflight failed.")
            continue
        accepted.append(path)
    if not accepted:
        raise ValueError("No successful episodes passed the quality check for this task.")
    if output.exists():
        raise FileExistsError(f"Dataset already exists at {output}. Choose a new output directory.")
    print("Building from " + ", ".join(path.name for path in accepted), flush=True)
    write_dataset(accepted, output, "local/so101", task, FPS, MAX_SKEW_NS)
    print(f"Saved dataset to {output.resolve()} ({len(accepted)} episodes at {FPS} Hz).")


def episode_sort_key(path):
    match = EPISODE.fullmatch(path.name)
    return int(match.group(1)) if match else -1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default=DEFAULT_TASK, help="Instruction shared by the episodes.")
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("record", help="Automatically number, record and check one demonstration.")
    capture.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    review = commands.add_parser("check", help="Validate or label an existing recording.")
    review.add_argument("episode", type=Path)
    review.add_argument("--outcome", choices=OUTCOMES)
    for command in (capture, review):
        command.add_argument("--policy-limits", action=argparse.BooleanOptionalAction, default=True,
                             help="Check every aligned action against the follower policy limits")
    convert = commands.add_parser("build", help="Build one LeRobot dataset from accepted demonstrations.")
    convert.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    convert.add_argument("--output", type=Path)
    convert.add_argument("--include-retries", action="store_true")
    args = parser.parse_args()
    task = args.task.strip()
    if not task:
        parser.error("Task must not be empty.")
    try:
        if args.command == "record":
            return record(args.raw_dir, task, args.policy_limits)
        if args.command == "check":
            return check(args.episode, task, args.outcome, args.policy_limits)
        output = args.output or DATASET_DIR / datetime.now().strftime("leader_pick_place_10hz_%Y%m%d_%H%M%S")
        build(args.raw_dir, output, task, args.include_retries)
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
