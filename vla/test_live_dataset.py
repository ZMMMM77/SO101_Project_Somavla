import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from vla import live_dataset
from vla.convert_mcap import is_glitch
from vla.interfaces import CAMERAS

TASK = "Test task"


def fake_frames(bag, task, fps, max_skew_ns, count=12):
    """Smooth moving images and joint values that depend on the recording name."""
    seed = int(Path(bag).name[-3:])
    y, x = np.mgrid[:96, :128]
    for i in range(count):
        ramp = ((x + y + 5 * seed + 3 * i) % 256).astype(np.uint8)
        yield {
            **{key: np.dstack([ramp, ramp // 2, 255 - ramp]) for key in CAMERAS.values()},
            "observation.state": np.full(6, seed + i / 10, dtype=np.float32),
            "action": np.full(6, seed + i / 10 + 1, dtype=np.float32),
            "task": task,
        }


class LiveDatasetTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "live"
        patch = mock.patch("vla.convert_mcap.episode_frames", fake_frames)
        patch.start()
        self.addCleanup(patch.stop)

    def add(self, name):
        return live_dataset.append_episode(Path(name), self.root, TASK, 10, 75_000_000)

    def snapshot(self):
        return {p.relative_to(self.root): p.read_bytes() for p in self.root.rglob("*") if p.is_file()}

    def test_append_and_refuse_duplicate(self):
        self.assertEqual(self.add("run_001"), (0, 12))
        self.assertEqual(self.add("run_002"), (1, 12))
        self.assertEqual(live_dataset.sources(self.root), ["run_001", "run_002"])
        data = live_dataset.open_dataset(self.root)
        self.assertEqual((data.num_episodes, data.num_frames), (2, 24))
        self.assertAlmostEqual(float(data[13]["action"][0]), 3.1, places=5)
        before = self.snapshot()
        with self.assertRaisesRegex(ValueError, "already episode 0"):
            self.add("run_001")
        self.assertEqual(before, self.snapshot())

    def test_bad_conversion_leaves_dataset_untouched(self):
        self.add("run_001")
        before = self.snapshot()
        calls = []

        def drifting(bag, task, fps, skew):
            # The read-back pass sees different joint values from the ones written.
            calls.append(bag)
            for frame in fake_frames(bag, task, fps, skew):
                frame["action"] = frame["action"] + len(calls)
                yield frame

        with mock.patch("vla.convert_mcap.episode_frames", drifting):
            with self.assertRaisesRegex(ValueError, "action differs"):
                self.add("run_002")
        with mock.patch.object(live_dataset, "MAX_IMAGE_ERROR", 0.0):
            with self.assertRaisesRegex(ValueError, "images.* differs"):
                self.add("run_002")
        self.assertEqual(before, self.snapshot())
        self.assertEqual([p.name for p in self.root.parent.iterdir()], ["live"])

    def test_interrupted_swap_recovers(self):
        self.add("run_001")
        before = self.snapshot()
        self.root.rename(live_dataset.previous_copy(self.root))
        live_dataset.recover(self.root)
        self.assertEqual(before, self.snapshot())
        self.root.rename(live_dataset.previous_copy(self.root))
        self.assertEqual(self.add("run_002")[0], 1)

    def test_missing_provenance_is_rejected(self):
        self.add("run_001")
        (self.root / live_dataset.SOURCES).write_text(json.dumps([]))
        with self.assertRaisesRegex(ValueError, "lists 0 recordings"):
            self.add("run_002")


class GlitchTest(unittest.TestCase):
    def test_single_damaged_frame_only(self):
        y, x = np.mgrid[:72, :92]
        view = [np.dstack([(x + y + 4 * i) % 200] * 3).astype(np.int16) for i in range(3)]
        torn = view[1].copy()
        torn[48:] = np.random.default_rng(1).integers(0, 255, torn[48:].shape)
        self.assertFalse(is_glitch(*view))
        self.assertTrue(is_glitch(view[0], torn, view[2]))
        # A real scene change stays, because the next frame agrees with it.
        self.assertFalse(is_glitch(view[0], 255 - view[1], 255 - view[2]))


if __name__ == "__main__":
    unittest.main()
