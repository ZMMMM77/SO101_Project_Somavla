"""Keep recordings in memory while the cameras run.

A burst of disk writes stalls every USB device of the VMware guest for up to half a second.
Both cameras and the servo bus stop together, and JPEG frames arrive damaged.
"""

import os
from pathlib import Path
import shutil
import time

BUFFER = Path("/dev/shm") / f"so101_recording_{os.getuid()}"
START_FREE = 2_500_000_000  # About 90 s of raw video, with room for conversion.
STOP_FREE = 1_300_000_000
CHUNK = 2_000_000
BYTES_PER_SECOND = 30_000_000


def free_bytes():
    """Memory that a recording can still use."""
    fields = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    available = int(fields["MemAvailable"].split()[0]) * 1024
    return min(available, shutil.disk_usage(BUFFER.parent).free)


def copy_file(source, target):
    """Write at a steady rate, so the page cache never flushes a large burst."""
    with open(source, "rb") as reader, open(target, "wb") as writer:
        while chunk := reader.read(CHUNK):
            started = time.monotonic()
            writer.write(chunk)
            writer.flush()
            os.fdatasync(writer.fileno())
            time.sleep(max(0.0, len(chunk) / BYTES_PER_SECOND - (time.monotonic() - started)))
    shutil.copystat(source, target)
    return target


def copy_tree(source, target):
    shutil.copytree(source, target, copy_function=copy_file)


def store(source, target):
    """Move one recording folder from memory to disk. The memory copy goes last."""
    partial = target.with_name(f".{target.name}.partial")
    shutil.rmtree(partial, ignore_errors=True)
    copy_tree(source, partial)
    partial.rename(target)
    shutil.rmtree(source)
