"""Compare the checkpoints of a training run on demonstrations that were held out of training."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

EXECUTED_STEPS = 10  # Execution replaces the plan several times a second and uses its first second.


def errors(predicted, recorded, padded, state):
    """Mean absolute errors of one predicted sequence: arm in degrees and gripper in points."""
    valid = ~padded
    near = valid & (np.arange(len(valid)) < EXECUTED_STEPS)
    miss, still = np.abs(predicted - recorded), np.abs(state - recorded)
    return {
        "arm_first_second": miss[near, :5].mean(), "gripper_first_second": miss[near, 5].mean(),
        "arm_full": miss[valid, :5].mean(), "arm_if_still": still[near, :5].mean(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Training output directory")
    parser.add_argument("--dataset", type=Path, help="Default: the dataset copy used for training")
    parser.add_argument("--episodes", type=int, nargs="+", help="Default: episodes held out of training")
    parser.add_argument("--exclude", type=int, nargs="+", default=[], metavar="EPISODE")
    parser.add_argument("--every", type=int, default=10, help="Use every nth frame")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()

    project = Path(__file__).resolve().parents[1]
    os.environ.setdefault("HF_HOME", str(project / ".hf-home"))
    os.environ.setdefault("HF_LEROBOT_HOME", str(project / ".lerobot"))
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from .infer_policy import load_policy, predict_actions
    from .interfaces import CAMERA_RENAME_MAP

    folders = sorted(path / "pretrained_model" for path in (args.run / "checkpoints").iterdir()
                     if path.name.isdigit())
    if not folders:
        parser.error(f"No checkpoints in {args.run}")
    config = json.loads((folders[0] / "train_config.json").read_text())["dataset"]
    root = args.dataset or Path(config["root"])
    info = json.loads((root / "meta" / "info.json").read_text())
    trained = config["episodes"]
    episodes = args.episodes
    if episodes is None:
        seen = range(info["total_episodes"]) if trained is None else trained
        episodes = [e for e in range(info["total_episodes"]) if e not in seen and e not in args.exclude]
    if not episodes:
        parser.error("No held-out episodes. Name some with --episodes")
    steps = json.loads((folders[0] / "config.json").read_text())["chunk_size"]
    data = LeRobotDataset(config["repo_id"], root=root, episodes=episodes, video_backend="pyav",
                          delta_timestamps={"action": [i / info["fps"] for i in range(steps)]})
    frames = range(0, len(data), args.every)
    print(f"Episodes {episodes}: {len(frames)} frames")
    print(f"{'checkpoint':>10} {'arm, 1st s':>11} {'gripper':>8} {'arm, 5 s':>9}")
    results = []
    for folder in folders:
        policy, pre, post = load_policy(folder, args.device)
        rows = []
        for index in frames:
            sample = data[index]
            frame = {key: sample[key] for key in (*CAMERA_RENAME_MAP, "observation.state", "task")}
            torch.manual_seed(index)  # The same noise for every checkpoint
            rows.append(errors(predict_actions(policy, pre, post, frame), sample["action"].numpy(),
                               sample["action_is_pad"].numpy(), sample["observation.state"].numpy()))
        mean = {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}
        results.append({"checkpoint": folder.parent.name, **mean})
        print(f"{folder.parent.name:>10} {mean['arm_first_second']:>10.1f}° {mean['gripper_first_second']:>8.1f} "
              f"{mean['arm_full']:>8.1f}°", flush=True)
        del policy
    best = min(results, key=lambda row: row["arm_first_second"])
    print(f"Lowest error: {best['checkpoint']}. Staying still would give {best['arm_if_still']:.1f}°.")
    print("This ranks checkpoints. Only trials on the robot show whether it can grasp.")
    (args.run / "comparison.json").write_text(json.dumps({"episodes": episodes, "results": results}, indent=2))


if __name__ == "__main__":
    main()
