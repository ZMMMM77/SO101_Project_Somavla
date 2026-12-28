"""Append checked demonstrations to one growing LeRobot dataset."""

from contextlib import closing
import filecmp
import json
from pathlib import Path
import shutil
import tempfile

from . import buffer, convert_mcap
from .interfaces import CAMERAS

REPO_ID = "local/so101"
SOURCES = Path("meta/sources.json")  # Recording name of each episode, in episode order.
MAX_IMAGE_ERROR = 10.0  # Mean absolute 8-bit difference allowed after H.264.


def sources(root):
    path = root / SOURCES
    return json.loads(path.read_text()) if path.is_file() else []


def previous_copy(root):
    return root.with_name(f".{root.name}.previous")


def recover(root):
    """Finish or undo a swap that was cut short."""
    previous = previous_copy(root)
    if previous.exists():
        if root.exists():
            shutil.rmtree(previous)
        else:
            previous.rename(root)


def swap(staged, root):
    previous = previous_copy(root)
    if root.exists():
        root.rename(previous)
    try:
        staged.rename(root)
    finally:
        recover(root)


def open_dataset(root):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    return LeRobotDataset(REPO_ID, root=root, video_backend="pyav")


def append_episode(bag, root, task, fps, max_skew_ns):
    """Add one recording. The dataset at root changes only after the new copy is read back."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    bag, root = Path(bag).resolve(), Path(root).resolve()
    root.parent.mkdir(parents=True, exist_ok=True)
    recover(root)
    known = sources(root)
    if bag.name in known:
        raise ValueError(f"{bag.name} is already episode {known.index(bag.name)} of {root}.")
    with (tempfile.TemporaryDirectory(prefix="so101-append-", dir=buffer.BUFFER.parent) as memory,
          tempfile.TemporaryDirectory(prefix=".so101-append-", dir=root.parent) as staging):
        staged = Path(memory) / "dataset"  # Frames are written as PNG files before H.264.
        if root.exists():
            shutil.copytree(root, staged)
            dataset = LeRobotDataset.resume(REPO_ID, root=staged, video_backend="pyav", vcodec="h264")
            if dataset.num_episodes != len(known):
                raise ValueError(f"{root / SOURCES} lists {len(known)} recordings for "
                                 f"{dataset.num_episodes} episodes.")
            if dataset.fps != fps:
                raise ValueError(f"{root} uses {dataset.fps} Hz, not {fps} Hz.")
            with closing(convert_mcap.episode_frames(bag, task, fps, max_skew_ns)) as frames:
                for frame in frames:
                    dataset.add_frame(frame)
            dataset.save_episode()
            dataset.finalize()
        else:
            convert_mcap.write_dataset([bag], staged, REPO_ID, task, fps, max_skew_ns)
        (staged / SOURCES).write_text(json.dumps([*known, bag.name], indent=2) + "\n")
        saved = Path(staging) / "dataset"
        buffer.copy_tree(staged, saved)
        frames = verify(bag, root, saved, len(known), task, fps, max_skew_ns)
        swap(saved, root)
    return len(known), frames


def verify(bag, root, staged, episode, task, fps, max_skew_ns):
    """Compare every new frame with the recording and every earlier file with the old dataset."""
    import numpy as np

    if root.exists():
        for folder in ("data", "videos", "meta/episodes"):
            for old in (root / folder).rglob("*"):
                if old.is_file() and not filecmp.cmp(old, staged / old.relative_to(root), shallow=False):
                    raise ValueError(f"Appending changed an earlier file: {old.relative_to(root)}")
    dataset = open_dataset(staged)
    start = open_dataset(root).num_frames if root.exists() else 0
    count = 0
    with closing(convert_mcap.episode_frames(bag, task, fps, max_skew_ns)) as frames:
        for count, frame in enumerate(frames, 1):
            if start + count > dataset.num_frames:
                raise ValueError("The converted episode has too few frames.")
            saved = dataset[start + count - 1]
            if int(saved["episode_index"]) != episode or saved["task"] != task:
                raise ValueError(f"Frame {count} has the wrong episode or task.")
            for key in ("observation.state", "action"):
                if not np.array_equal(saved[key].numpy(), frame[key]):
                    raise ValueError(f"Frame {count}: {key} differs from the recording.")
            for key in CAMERAS.values():
                image = saved[key].numpy().transpose(1, 2, 0) * 255.0
                error = np.abs(image - frame[key]).mean() if image.shape == frame[key].shape else np.inf
                if not error <= MAX_IMAGE_ERROR:
                    raise ValueError(f"Frame {count}: {key} differs from the recording ({error:.1f}/255).")
    if count < 2 or dataset.num_frames != start + count or dataset.num_episodes != episode + 1:
        raise ValueError("The converted episode has the wrong number of frames.")
    return count
