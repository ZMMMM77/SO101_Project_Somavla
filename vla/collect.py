"""Record, check, and build datasets from SO-101 demonstrations."""

import argparse
from contextlib import contextmanager
import ctypes
from datetime import datetime
import fcntl
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time

from . import buffer
from .interfaces import CAMERAS, DEFAULT_TASK, TOPIC_TYPES

RAW_DIR = Path("data/raw")
DATASET_DIR = Path("data/lerobot")
LIVE_DATASET = DATASET_DIR / "screwdriver_box_10hz"
FPS = 10
MAX_SKEW_NS = 75_000_000
MAX_TRIM_SECONDS = 1.0
MAX_STARTUP_SECONDS = 5.0  # The recorder can subscribe to the topics seconds apart.
EPISODE_NAME = "screwdriver_box"
EPISODE = re.compile(EPISODE_NAME + r"_(\d+)")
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
    return raw_dir / f"{EPISODE_NAME}_{max(numbers, default=0) + 1:03d}"


@contextmanager
def exclusive(raw_dir):
    raw_dir.mkdir(parents=True, exist_ok=True)
    directory = os.open(raw_dir, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(directory, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"Another collection command is already using {raw_dir}.") from error
        yield
    finally:
        os.close(directory)


def record(raw_dir, task, policy_limits=False, dataset=LIVE_DATASET, keep_raw=False):
    wait_for_topics()
    with exclusive(raw_dir):
        rescue(raw_dir)
        home = next_episode(raw_dir)
        path = buffer.BUFFER / home.name
        if buffer.free_bytes() < buffer.START_FREE:
            raise ValueError(f"Only {buffer.free_bytes() / 1e9:.1f} GB of memory is free. "
                             f"Recording needs {buffer.START_FREE / 1e9:.1f} GB. Close other programs first.")
        try:
            return record_in_memory(path, home, task, policy_limits, dataset, keep_raw)
        finally:
            if path.is_dir():
                if raw_files(path):
                    print(f"Writing the original recording to {home}. This can take 30 seconds.", flush=True)
                buffer.store(path, home)


def rescue(raw_dir):
    """Save recordings that an interrupted command left in memory."""
    for path in sorted(buffer.BUFFER.glob(f"{EPISODE_NAME}_*")):
        home = raw_dir / path.name
        if home.exists():
            home = next_episode(raw_dir)
        print(f"Saving an interrupted recording to {home}.", flush=True)
        buffer.store(path, home)


def stop_with_parent():
    """End the recorder when its terminal closes. Otherwise it would go on filling memory."""
    ctypes.CDLL(None).prctl(1, signal.SIGINT)  # PR_SET_PDEATHSIG


def record_in_memory(path, home, task, policy_limits, dataset, keep_raw):
    print(f"Recording {home.name}. Wait for all subscriptions before starting the demonstration.",
          flush=True)
    proc = subprocess.Popen(
        [sys.executable, "-m", "vla.record_episode", str(path)],
        stdin=subprocess.DEVNULL, start_new_session=True, preexec_fn=stop_with_parent,
    )
    try:
        while proc.poll() is None:
            if buffer.free_bytes() < buffer.STOP_FREE:
                print("Memory is nearly full. Stopping this recording now.", flush=True)
                proc.send_signal(signal.SIGINT)
                break
            time.sleep(0.5)
    except KeyboardInterrupt:
        proc.send_signal(signal.SIGINT)
    code = proc.wait()
    if code != 0 or not (path / "metadata.yaml").is_file():
        raise ValueError(f"Recording did not finish cleanly. Check {home} (exit {code}).")
    report = inspect(path, task, policy_limits)
    if report["error"] is None:
        report["outcome"] = prompt_outcome()
    save_report(path, report)
    if report["error"] is None and report["outcome"] == "success":
        return add_recording(path, report, dataset, keep_raw, home)
    if report["outcome"] == "retry":
        print(f"Not added. To include it, run: python -m vla.collect add {home}")
    elif (report["error"] or report["outcome"] == "failed") and not keep_raw:
        offer_removal(path, report, home)
    return 2 if report["error"] else 0


def add_recording(path, report, dataset, keep_raw, home=None):
    """Convert one checked recording and remove its MCAP only after the dataset is verified."""
    from .live_dataset import append_episode

    home = home or path  # Where the recording stays, for messages.
    if report["error"] or report["outcome"] not in ("success", "retry"):
        raise ValueError(f"{path.name} is not a checked success. Run the check command first.")
    if report.get("raw_deleted"):
        raise ValueError(f"{path.name} was already converted and its MCAP removed.")
    if not report.get("policy_limits_checked") and inspect(path, report["task"], True)["error"]:
        raise ValueError(f"{path.name} does not satisfy the policy limits, so it was not added. "
                         f"The original recording is kept in {home}.")
    try:
        print(f"Adding {path.name} to {dataset}. This takes about 20 seconds.", flush=True)
        index, frames = append_episode(path, dataset, report["task"], FPS, MAX_SKEW_NS)
    except Exception as error:
        print(f"Not added: {error}\nThe original recording is kept in {home}. "
              f"To try again, run: python -m vla.collect add {home}", flush=True)
        return 2
    report.update(dataset=str(dataset), episode_index=index)
    save_report(path, report)
    print(f"PASS: episode {index} matches the recording ({frames} frames).")
    if keep_raw:
        print(f"Kept the original recording in {home}.")
    else:
        remove_raw(path, report)
    return 0


def raw_files(path):
    return sorted(path.glob("*.mcap"))


def remove_raw(path, report):
    """Delete the MCAP. The folder keeps its number, metadata and report."""
    files = raw_files(path)
    size = sum(file.stat().st_size for file in files)
    os.sync()
    for file in files:
        file.unlink()
    report["raw_deleted"] = True
    save_report(path, report)
    print(f"Removed {size / 1e6:.0f} MB of raw video from {path.name}.")


def offer_removal(path, report, home):
    size = sum(file.stat().st_size for file in raw_files(path))
    try:
        answer = input(f"这条没有加入数据集。删除原始大文件（{size / 1e6:.0f} MB）？[y/N] ")
    except (KeyboardInterrupt, EOFError):
        answer = ""
    if answer.strip().lower() == "y":
        remove_raw(path, report)
    else:
        print(f"Keeping the original recording in {home}.")


def add(paths, task, dataset, keep_raw):
    result = 0
    for path in paths:
        if not (path / REPORT).is_file():
            raise ValueError(f"{path} has no {REPORT}. Run the check command first.")
        report = json.loads((path / REPORT).read_text())
        if report["task"] != task:
            raise ValueError(f"{path.name} was recorded for another task: {report['task']}")
        if report["fps"] != FPS or report["max_skew_ms"] != MAX_SKEW_NS // 1_000_000:
            raise ValueError(f"{path.name} was checked with other settings. Run the check command first.")
        with exclusive(path.resolve().parent):
            result = max(result, add_recording(path, report, dataset, keep_raw))
    return result


def prompt_outcome():
    try:
        result = input("抓放成功 [s] / 重试后成功 [r] / 失败 [f] / 暂不分类 [Enter] ").strip().lower()
    except (KeyboardInterrupt, EOFError):
        return "unreviewed"
    outcome = {"s": "success", "r": "retry", "f": "failed"}.get(result)
    if outcome is None and result:
        print("Saved as unreviewed. Use the check command with --outcome to classify it.")
    return outcome or "unreviewed"


def startup_seconds(path):
    """Time from the first message until every topic has delivered one."""
    from rosbag2_py import ConverterOptions, SequentialReader, StorageOptions

    reader = SequentialReader()
    reader.open(StorageOptions(uri=str(path), storage_id="mcap"), ConverterOptions("", ""))
    waiting, start = set(TOPIC_TYPES), None
    while waiting and reader.has_next():
        topic, _data, stamp = reader.read_next()
        start = stamp if start is None else start
        waiting.discard(topic)
    return 0.0 if start is None else (stamp - start) / 1e9


def inspect(path, task, policy_limits=False):
    from collections import Counter

    import yaml
    from .convert_mcap import episode_frames

    if policy_limits:
        from so101_cartesian_control import (
            ARM_JOINTS, CartesianControlError, DEFAULT_URDF, SO101Kinematics, lerobot_deg_to_model_rad,
        )

        calibration = Path(__file__).resolve().parents[1] / "config/my_follower.json"
        kinematics = SO101Kinematics(DEFAULT_URDF, calibration)
        # Teleoperation stops at the calibrated ends. Allow one encoder count of rounding.
        count_rad = math.radians(360 / 4095)
        lowest, highest = kinematics.hard_lower - count_rad, kinematics.hard_upper + count_rad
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
            violations = [f"{name}: {math.degrees(value):.2f} deg outside the calibrated range"
                          for name, value, low, high in zip(ARM_JOINTS, q, lowest, highest, strict=True)
                          if not low <= value <= high]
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
        usable = duration - min(startup_seconds(path), MAX_STARTUP_SECONDS)
        if usable - count / FPS > MAX_TRIM_SECONDS:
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
    if error:
        rates = {topic.split("/")[2]: totals.get(topic, 0) / duration for topic in CAMERAS if duration > 0}
        slow = [f"{view} {rate:.0f}" for view, rate in rates.items() if rate < 25]
        if slow:
            error += (f". Average camera rate: {', '.join(slow)} fps instead of about 30. "
                      "The camera probably disconnected. Check its USB cable.")
    print(f"{path.name}: {duration:.2f}s, {count} synchronized frames at {FPS} Hz")
    print(" | ".join(f"{key.removeprefix('/so101/')}: {totals.get(key, 0)}"
                     for key in TOPIC_TYPES))
    if error:
        print(f"REVIEW: {error}")
    else:
        print("PASS: continuous image and action alignment.")
        if policy_limits:
            print(f"PASS: all {count} targets stay inside the calibrated joint range and workspace.")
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
    print(f"Saved the report of {path.name} (outcome: {report['outcome']}).")


def check(path, task, outcome, policy_limits=False):
    report_path = path / REPORT
    previous = json.loads(report_path.read_text()) if report_path.is_file() else {}
    if previous.get("raw_deleted"):
        raise ValueError(f"The MCAP of {path.name} was removed, so it cannot be checked again.")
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
    for path in sorted(raw_dir.glob(f"{EPISODE_NAME}_*"), key=episode_sort_key):
        report_path = path / REPORT
        if not report_path.is_file():
            print(f"Skip {path.name}: run check with an outcome first.")
            continue
        report = json.loads(report_path.read_text())
        if report.get("raw_deleted"):
            print(f"Skip {path.name}: its MCAP was removed (see {report.get('dataset', 'no dataset')}).")
            continue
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
    capture = commands.add_parser(
        "record", help="Record and check one demonstration, then add a success to the growing dataset.")
    capture.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    include = commands.add_parser("add", help="Add checked recordings to the growing dataset.")
    include.add_argument("episodes", type=Path, nargs="+")
    for command in (capture, include):
        command.add_argument("--dataset", type=Path, default=LIVE_DATASET)
        command.add_argument("--keep-raw", action="store_true",
                             help="Keep the large MCAP after the dataset is verified")
    review = commands.add_parser("check", help="Validate or label an existing recording.")
    review.add_argument("episode", type=Path)
    review.add_argument("--outcome", choices=OUTCOMES)
    for command in (capture, review):
        command.add_argument("--policy-limits", action=argparse.BooleanOptionalAction, default=True,
                             help="Check every aligned action against the calibrated joint range and workspace")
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
            return record(args.raw_dir, task, args.policy_limits, args.dataset, args.keep_raw)
        if args.command == "add":
            return add(args.episodes, task, args.dataset, args.keep_raw)
        if args.command == "check":
            return check(args.episode, task, args.outcome, args.policy_limits)
        output = args.output or DATASET_DIR / datetime.now().strftime(f"{EPISODE_NAME}_10hz_%Y%m%d_%H%M%S")
        build(args.raw_dir, output, task, args.include_retries)
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
