"""Fine-tune the official SmolVLA base model on a local SO-101 dataset."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading

from .interfaces import CAMERA_RENAME_MAP

PROJECT = Path(__file__).resolve().parents[1]
PROBE_SIZES = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64)
CHECKPOINT_GB = 1.3
# Lighting changes only. Shifting or rotating the image would no longer match the recorded
# joint targets, and a hue change would hide the red handle.
IMAGE_TRANSFORMS = {
    "brightness": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"brightness": [0.7, 1.3]}},
    "contrast": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"contrast": [0.8, 1.2]}},
    "saturation": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"saturation": [0.8, 1.2]}},
    "sharpness": {"weight": 1.0, "type": "SharpnessJitter", "kwargs": {"sharpness": [0.5, 1.5]}},
}


def split_episodes(total, exclude=(), holdout_every=10):
    """Hold out every nth usable episode. Returns training and held-out episode numbers."""
    unknown = sorted(set(exclude) - set(range(total)))
    if unknown:
        raise ValueError(f"The dataset has episodes 0 to {total - 1}, not {unknown}")
    usable = [episode for episode in range(total) if episode not in set(exclude)]
    held_out = usable[holdout_every - 1::holdout_every] if holdout_every else []
    training = [episode for episode in usable if episode not in held_out]
    if not training:
        raise ValueError("No episodes are left for training")
    return training, held_out


def read_info(dataset):
    path = dataset / "meta" / "info.json"
    if not path.is_file():
        raise ValueError(f"LeRobot dataset metadata was not found: {path}")
    info = json.loads(path.read_text())
    for key in (*CAMERA_RENAME_MAP, "observation.state", "action"):
        if key not in info["features"]:
            raise ValueError(f"Dataset is missing feature {key}")
    return info


def episode_lengths(dataset):
    import pandas

    files = sorted((dataset / "meta" / "episodes").rglob("*.parquet"))
    table = pandas.concat(pandas.read_parquet(file, columns=["episode_index", "length"]) for file in files)
    return dict(zip(table["episode_index"].tolist(), table["length"].tolist(), strict=True))


def training_environment(device, precision):
    """Import LeRobot from the local environment, so a lost network mount cannot stop training."""
    import importlib.util

    env = dict(os.environ)
    source = PROJECT / "third_party" / "lerobot" / "src"
    if importlib.util.find_spec("lerobot") is None and source.is_dir():
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(source), env.get("PYTHONPATH"))))
    env.setdefault("HF_HOME", str(PROJECT / ".hf-home"))
    env.setdefault("HF_LEROBOT_HOME", str(PROJECT / ".lerobot"))
    env["ACCELERATE_MIXED_PRECISION"] = precision if device == "cuda" else "no"
    return env


def train_command(dataset, output, args, episodes, batch_size, steps):
    return [
        sys.executable, "-m", "lerobot.scripts.lerobot_train",
        f"--dataset.root={dataset}", f"--dataset.repo_id={args.repo_id}",
        "--dataset.video_backend=pyav", f"--dataset.episodes={json.dumps(episodes)}",
        f"--dataset.image_transforms.enable={'false' if args.no_augment else 'true'}",
        f"--dataset.image_transforms.tfs={json.dumps(IMAGE_TRANSFORMS)}",
        f"--policy.path={args.policy_path}", f"--policy.device={args.device}",
        "--policy.push_to_hub=false",
        f"--rename_map={json.dumps(CAMERA_RENAME_MAP)}",
        f"--output_dir={output}", f"--job_name={output.name}",
        f"--steps={steps}", f"--batch_size={batch_size}", f"--num_workers={args.workers}",
    ]


def watch_gpu_memory(done, peak):
    while not done.wait(0.5):
        try:
            result = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total",
                                     "--format=csv,noheader,nounits"], capture_output=True, text=True)
            used, total = (int(value) for value in result.stdout.splitlines()[0].split(","))
        except (OSError, ValueError, IndexError):
            return
        peak[:] = [max(used, peak[0] if peak else 0), total]


def probe(dataset, args, episodes, frames):
    """Time a few real training steps at growing batch sizes."""
    env = training_environment(args.device, args.precision)
    print(f"{'batch':>5} {'s/step':>7} {'frames/s':>9} {'GPU memory':>16} {'hours per 10 passes':>20}")
    best = 0.0
    for size in args.probe_sizes:
        with tempfile.TemporaryDirectory(prefix="so101-probe-") as folder:
            command = train_command(dataset, Path(folder) / "run", args, episodes, size, 12)
            done, peak = threading.Event(), []
            watcher = threading.Thread(target=watch_gpu_memory, args=(done, peak))
            watcher.start()
            try:
                result = subprocess.run([*command, "--save_checkpoint=false", "--log_freq=4"],
                                        cwd=folder, env=env, capture_output=True, text=True)
            finally:
                done.set()
                watcher.join()
        logs = re.findall(r"updt_s:([\d.]+) data_s:([\d.]+)", result.stdout + result.stderr)
        if result.returncode or not logs:
            reason = "out of GPU memory" if "out of memory" in result.stderr.lower() else "failed"
            print(f"{size:>5} {reason}")
            if reason == "failed":
                print(result.stderr[-1500:], file=sys.stderr)
            break
        seconds = sum(map(float, logs[-1]))
        rate = size / seconds
        memory = f"{peak[0]}/{peak[1]} MiB" if peak else "not measured"
        print(f"{size:>5} {seconds:>7.2f} {rate:>9.1f} {memory:>16} {10 * frames / rate / 3600:>20.1f}", flush=True)
        # Windows moves GPU memory to system memory instead of failing, which is far slower.
        if rate < 0.7 * best:
            print("Slower than the smaller batch. The GPU memory is probably full.")
            break
        best = max(best, rate)


def resume(output, args):
    config = output / "checkpoints" / "last" / "pretrained_model" / "train_config.json"
    if not config.is_file():
        raise ValueError(f"No checkpoint to resume in {output}")
    os.chdir(output)
    command = [sys.executable, "-m", "lerobot.scripts.lerobot_train", f"--config_path={config}", "--resume=true"]
    os.execve(sys.executable, command, training_environment(args.device, args.precision))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, nargs="?")
    parser.add_argument("--output", type=Path, help="New run directory, or the run to continue with --resume")
    parser.add_argument("--repo-id", default="local/so101")
    parser.add_argument("--policy-path", default="lerobot/smolvla_base")
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--save-every", type=int, help="Steps between checkpoints. Default: 10 per run")
    parser.add_argument("--holdout-every", type=int, default=10,
                        help="Keep every nth episode out of training for vla.compare_checkpoints. 0 keeps none out")
    parser.add_argument("--exclude", type=int, nargs="+", default=[], metavar="EPISODE",
                        help="Episodes to leave out completely")
    parser.add_argument("--no-augment", action="store_true", help="Do not vary the lighting of training images")
    parser.add_argument("--precision", choices=("bf16", "no"), default="bf16", help="Mixed precision on the GPU")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true", help="Continue an interrupted run")
    mode.add_argument("--probe", action="store_true", help="Measure speed and memory for growing batch sizes")
    parser.add_argument("--probe-sizes", type=int, nargs="+", default=PROBE_SIZES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.save_every or 1, *args.probe_sizes) < 1:
        parser.error("Steps, batch size and checkpoint interval must be positive")
    if args.holdout_every < 0 or args.holdout_every == 1 or args.workers < 0:
        parser.error("Choose 0 or at least 2 for --holdout-every, and no negative worker count")
    if (args.dataset is None) != args.resume:
        parser.error("Give a dataset, or --resume with --output")
    if args.output is None and not args.probe:
        parser.error("--output is required")

    try:
        output = args.output and args.output.expanduser().resolve()
        if args.resume:
            resume(output, args)
        dataset = args.dataset.expanduser().resolve()
        info = read_info(dataset)
        training, held_out = split_episodes(info["total_episodes"], args.exclude, args.holdout_every)
        lengths = episode_lengths(dataset)
        frames = sum(lengths[episode] for episode in training)
        if args.probe:
            probe(dataset, args, training, frames)
            return
        # The dataset may be on a network mount, and it grows with each recording.
        snapshot = output.with_name(f"{output.name}_dataset")
        for path in (output, snapshot):
            if path.exists():
                raise ValueError(f"{path} already exists. Choose a new output, or add --resume to continue")
    except ValueError as error:
        parser.error(str(error))

    save_every = args.save_every or max(1, args.steps // 10)
    checkpoints = -(-args.steps // save_every)
    print(f"Training on {len(training)} episodes ({frames} frames). Held out: {held_out or 'none'}.")
    print(f"{args.steps} steps x {args.batch_size} show each frame about "
          f"{args.steps * args.batch_size / frames:.0f} times. SmolVLA's guide uses 1.28 million samples, "
          f"which would be {1.28e6 / frames:.0f} times.")
    output.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(output.parent).free / 1e9
    print(f"{checkpoints} checkpoints need about {checkpoints * CHECKPOINT_GB:.0f} GB. {free:.0f} GB is free.",
          flush=True)
    if free < checkpoints * CHECKPOINT_GB + 2:
        parser.error("Not enough disk space. Raise --save-every")
    shutil.copytree(dataset, snapshot)
    os.chdir(output.parent)
    command = [*train_command(snapshot, output, args, training, args.batch_size, args.steps),
               f"--save_freq={save_every}"]
    os.execve(sys.executable, command, training_environment(args.device, args.precision))


if __name__ == "__main__":
    main()
