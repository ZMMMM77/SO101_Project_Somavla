import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from . import buffer, collect


class BufferTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.memory, self.raw = Path(folder.name) / "memory", Path(folder.name) / "raw"
        self.raw.mkdir()
        self.enterContext(patch.object(buffer, "BUFFER", self.memory))

    def recording(self, name, size=1000):
        path = self.memory / name
        path.mkdir(parents=True)
        (path / f"{name}_0.mcap").write_bytes(os.urandom(size))
        (path / "metadata.yaml").write_text("version: 9")
        return path

    def test_store_moves_every_file(self):
        source = self.recording("screwdriver_box_020", 5_000_001)
        expected = {file.name: file.read_bytes() for file in source.iterdir()}
        buffer.store(source, self.raw / source.name)
        saved = {file.name: file.read_bytes() for file in (self.raw / source.name).iterdir()}
        self.assertEqual(saved, expected)
        self.assertFalse(source.exists())
        self.assertEqual([path.name for path in self.raw.iterdir()], [source.name])

    def test_failed_store_keeps_memory_copy(self):
        source = self.recording("screwdriver_box_020")
        with patch.object(buffer, "copy_tree", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                buffer.store(source, self.raw / source.name)
        self.assertTrue((source / "screwdriver_box_020_0.mcap").exists())

    def test_disk_writes_are_rate_limited(self):
        source = self.recording("screwdriver_box_020", 6_000_000)
        with patch.object(buffer, "BYTES_PER_SECOND", 20_000_000):
            started = time.monotonic()
            buffer.store(source, self.raw / source.name)
        self.assertGreater(time.monotonic() - started, 0.28)

    def test_rescue_never_overwrites_a_recording(self):
        self.recording("screwdriver_box_020")
        (self.raw / "screwdriver_box_020").mkdir()
        collect.rescue(self.raw)
        self.assertTrue((self.raw / "screwdriver_box_021" / "metadata.yaml").exists())
        self.assertEqual(list((self.raw / "screwdriver_box_020").iterdir()), [])

    def test_low_memory_refuses_to_record(self):
        with patch.object(collect, "wait_for_topics"), patch.object(buffer, "free_bytes", return_value=10**9):
            with self.assertRaisesRegex(ValueError, "memory is free"):
                collect.record(self.raw, "task")
        self.assertEqual(list(self.raw.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
