"""Preview a live SO-101 observation with a model on another machine over SSH."""

import argparse
import base64
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from .collect import DEFAULT_TASK
from .infer_policy import POSITION_KEYS, live_frame, load_policy, predict_actions
from .interfaces import CAMERAS

OBSERVATION_KEYS = (*CAMERAS.values(), "observation.state")
PROJECT = Path(__file__).resolve().parents[1]
VM_COMMAND = (
    "cd /home/zmmm/SO101_Project && "
    "source /opt/ros/jazzy/setup.bash && source install/setup.bash && "
    "exec .venv/bin/python -m vla.remote_preview --serve"
)


def send(stream, value):
    stream.write(json.dumps(value) + "\n")
    stream.flush()


def receive(stream):
    line = stream.readline()
    if not line:
        raise RuntimeError("The other end closed the SSH preview before replying.")
    return json.loads(line)


def pack_observation(frame):
    data = {}
    for key in OBSERVATION_KEYS:
        tensor = frame[key].detach().cpu()
        array = tensor.numpy()
        # ROS observations use RGB bytes divided by 255 and already have a batch dimension.
        data[key] = np.rint(array * 255).astype(np.uint8) if key in CAMERAS.values() else array
    with BytesIO() as buffer:
        np.savez(buffer, **data)
        return base64.b64encode(buffer.getvalue()).decode("ascii")


def unpack_observation(packet):
    import torch

    with np.load(BytesIO(base64.b64decode(packet["observation"], validate=True)), allow_pickle=False) as data:
        frame = {key: torch.from_numpy(data[key]) for key in OBSERVATION_KEYS}
    for key in CAMERAS.values():
        frame[key] = frame[key].float() / 255
    frame.update(task=packet["task"], robot_type="so101_follower")
    return frame


def validate_preview(actions, state=None, *, include_targets=False):
    from so101_cartesian_control import (
        CartesianControlError, DEFAULT_URDF, SO101Kinematics, lerobot_deg_to_model_rad,
    )
    from .retarget_preview import retarget_actions

    if actions.ndim != 2 or actions.shape[1] != len(POSITION_KEYS) or not len(actions):
        raise ValueError("Expected one or more six-dimensional predicted targets.")
    if not np.isfinite(actions).all():
        raise ValueError("Predicted targets must be finite.")
    kin = SO101Kinematics(DEFAULT_URDF, PROJECT / "config/my_follower.json")

    def check(action):
        if isinstance(action, str):
            return action
        q = lerobot_deg_to_model_rad(action[:-1])
        violations = kin.joint_limit_violations(q, tolerance_deg=0.0)
        if violations:
            return violations[0]
        if not 0 <= action[-1] <= 100:
            return "Gripper target is outside the calibrated 0–100 range."
        try:
            kin.check_workspace(kin.fk(q).xyz_m)
        except CartesianControlError as error:
            return str(error)
        return None

    # Diagnostics only. The policy gate below still checks the full margin and workspace.
    q_all = np.stack([lerobot_deg_to_model_rad(a[:-1]) for a in actions])
    # Allow for float32 storage of measured endpoint angles in the dataset.
    eps = np.deg2rad(1e-5)
    hard = (q_all < kin.hard_lower - eps) | (q_all > kin.hard_upper + eps)
    soft = (q_all < kin.lower) | (q_all > kin.upper)
    grip = (actions[:, -1] < 0) | (actions[:, -1] > 100)
    outside = hard.any(axis=1) | grip
    startup = {}
    if state is not None:
        state = np.asarray(state, dtype=float).reshape(-1)
        if state.shape != (len(POSITION_KEYS),) or not np.isfinite(state).all():
            raise ValueError("Expected a finite six-axis start state")
        q = lerobot_deg_to_model_rad(state[:-1])
        startup["start_issues"] = kin.joint_limit_violations(q, tolerance_deg=0.0)
        if not 0 <= state[-1] <= 100:
            startup["start_issues"].append("Invalid gripper opening")
        try:
            kin.check_workspace(kin.fk(q).xyz_m)
        except CartesianControlError as exc:
            startup["start_issues"].append(str(exc))
    raw_issues = [check(action) for action in actions]
    corrected = retarget_actions(actions, PROJECT)
    corrected_issues = [check(action) for action in corrected]
    if include_targets:
        startup["adjusted_targets"] = [v.tolist() if issue is None else None
                                       for v, issue in zip(corrected, corrected_issues, strict=True)]
    return {
        **startup,
        "predicted_steps": len(actions),
        "outside_calibration_steps": int(outside.sum()),
        "inside_margin_band_steps": int((soft.any(axis=1) & ~outside).sum()),
        "outside_calibration_by_axis": dict(zip(
            POSITION_KEYS, [*hard.sum(axis=0).tolist(), int(grip.sum())], strict=True
        )),
        "first_raw_target_issue": raw_issues[0],
        "first_adjusted_target_issue": corrected_issues[0],
        "raw_targets_in_range": raw_issues.count(None),
        "adjusted_targets_in_range": corrected_issues.count(None),
        "first_raw_issue": next((error for error in raw_issues if error), None),
        "first_adjusted_issue": next((error for error in corrected_issues if error), None),
    }


def serve():
    import rclpy
    from .temporal import TemporalEnsemble
    rclpy.init()
    node = rclpy.create_node("so101_ssh_preview_observation")
    try:
        request = receive(sys.stdin)
        rounds = int(request.get("rounds", 1))
        if not 1 <= rounds <= 300:
            raise ValueError("Invalid preview length")
        ensemble = TemporalEnsemble()
        records = []
        for i in range(rounds+1):
            frame, stamp = live_frame(node, request["task"])
            send(sys.stdout, {"observation": pack_observation(frame), "task": frame["task"]})
            actions = np.asarray(receive(sys.stdin)["actions"], dtype=float)
            age_ms = (node.get_clock().now().nanoseconds - stamp) / 1e6
            if i == 0:
                continue
            state = frame["observation.state"].cpu().numpy().reshape(-1)
            avg = ensemble.update(stamp, actions)
            if rounds == 1:  # Compatibility with a single-shot client
                result = validate_preview(actions, state)
                result["first_target"] = dict(zip(POSITION_KEYS, actions[0].tolist(), strict=True))
                result["observation_to_return_ms"] = age_ms
                send(sys.stdout, result)
                return
            records.append((stamp, age_ms, state, actions, avg, ensemble.ready))
        send(sys.stdout, comparison(records))
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def comparison(records):
    # Do not slow down the observation loop with the preview-only IK solver.
    full = [r for r in records if r[-1]]
    result = {"rounds": len(records), "full_windows": len(full),
              "ages_ms": [round(r[1], 1) for r in records],
              "stamps_ns": [int(r[0]) for r in records],
              "states": [r[2].tolist() for r in records],
              "eligible_indices": [i for i,r in enumerate(records) if r[-1]]}
    if not full:
        return result
    for name, k in (("raw", 3), ("ensemble", 4)):
        first = np.stack([r[k][0] for r in full])
        common = np.concatenate([r[k][:len(r[4])] for r in full])
        result[name] = {"targets": first.tolist(), "first": validate_preview(first, full[-1][2]),
                        "overlap": validate_preview(common)}
    return result


def preview(checkpoint, host, device, task, rounds=25):
    import time
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this Python environment. Use the WSL training environment.")
    print(f"Loading fine-tuned SmolVLA on {device}...", file=sys.stderr, flush=True)
    model, pre, post = load_policy(checkpoint.resolve(), device)
    loaded_device = next(model.parameters()).device
    if loaded_device.type != device:
        raise RuntimeError(f"Requested {device}, but the policy loaded on {loaded_device}.")
    with subprocess.Popen(
        ["ssh", "-T", "-o", "ConnectTimeout=8", host, VM_COMMAND],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    ) as connection:
        try:
            send(connection.stdin, {"task": task, "rounds": rounds})
            print("Warming the model with one live observation...", file=sys.stderr, flush=True)
            warmup = unpack_observation(receive(connection.stdout))
            send(connection.stdin, {"actions": predict_actions(model, pre, post, warmup).tolist()})
            timings = []
            for _ in range(rounds):
                observation = unpack_observation(receive(connection.stdout))
                start = time.perf_counter()
                actions = predict_actions(model, pre, post, observation)
                timings.append(1000 * (time.perf_counter() - start))
                send(connection.stdin, {"actions": actions.tolist()})
            inference_ms = float(np.mean(timings))
            result = receive(connection.stdout)
        finally:
            connection.stdin.close()
        if connection.wait():
            raise RuntimeError("The virtual machine failed to complete the preview.")
    print("Preview returned to the virtual machine. No motor command was sent.")
    print(json.dumps({"device": str(loaded_device),
                      "inference_ms": round(inference_ms, 1), **result}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, nargs="?")
    parser.add_argument("--host", default="zmmm@192.168.146.135")
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--task", default=DEFAULT_TASK)
    parser.add_argument("--serve", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--rounds", type=int, default=25)
    args = parser.parse_args()
    if not 5 <= args.rounds <= 300:
        parser.error("Choose 5 to 300 live predictions")
    if args.serve:
        serve()
        return
    if args.checkpoint is None:
        parser.error("Specify the fine-tuned pretrained_model directory.")
    os.environ.setdefault("HF_HOME", str(PROJECT / ".hf-home"))
    os.environ.setdefault("HF_LEROBOT_HOME", str(PROJECT / ".lerobot"))
    preview(args.checkpoint, args.host, args.device, args.task, args.rounds)


if __name__ == "__main__":
    main()
