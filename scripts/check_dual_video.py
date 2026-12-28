"""Read two USB camera feeds at the project settings without touching ROS or motors."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import threading
import time
import cv2
import numpy as np


WARMUP = 1.5  # Seconds after the first frame. Opening either stream disturbs both.
FIRST_FRAME_LIMIT = 5.0


def capture(device, seconds, fps, together, max_gap):
    opened = time.monotonic()
    cap = cv2.VideoCapture(str(device), cv2.CAP_V4L2)
    stamps = []
    frame = None
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open {device}")
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)
        cap.set(cv2.CAP_PROP_FPS, fps)
        mode = int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode("ascii",errors="replace")
        dimensions = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        first = None
        while first is None or time.monotonic()-first < WARMUP:
            if cap.read()[0]:
                first = first or time.monotonic()
            elif time.monotonic()-opened > FIRST_FRAME_LIMIT:
                raise RuntimeError(f"No stable first frame from {device}")
        together.wait(timeout=30)
        started = time.monotonic()
        drops = 0
        while time.monotonic()-started < seconds:
            ok, frame_now = cap.read()
            if not ok:
                drops += 1
                time.sleep(.025)
                continue
            frame = frame_now
            stamps.append(time.monotonic())
        gaps = np.diff([started,*stamps,time.monotonic()])
        measured = len(stamps)/seconds
        longest = float(max(gaps))
        print(f"{device} {dimensions} {mode}, driver {cap.get(cv2.CAP_PROP_FPS):g} fps, "
              f"measured {measured:.1f} fps, first frame {(first-opened)*1000:.0f} ms, "
              f"max gap {longest*1000:.0f} ms, errors {drops}",flush=True)
        # Closing one stream stalls the other, so release only after both measurements.
        together.wait(timeout=30)
        if frame is None or mode != "MJPG" or measured < 0.78*fps or longest > max_gap or drops:
            raise RuntimeError(f"Unstable video stream: {device}")
        if not device.exists():
            raise RuntimeError(f"The capture device disappeared: {device}")
        return frame
    except Exception:
        together.abort()
        raise
    finally:
        cap.release()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("first",type=Path)
    p.add_argument("second",type=Path)
    p.add_argument("--seconds",type=float,default=20)
    p.add_argument("--fps",type=float,default=30)
    p.add_argument("--image",type=Path)
    p.add_argument("--max-gap-ms",type=float,default=400,help="Use 75 before recording demonstrations")
    a = p.parse_args()
    if not (a.first.is_char_device() and a.second.is_char_device()) or a.first.samefile(a.second):
        p.error("Two distinct video capture devices are required")
    if subprocess.run(["fuser","-s",str(a.first.resolve()),str(a.second.resolve())]).returncode == 0:
        raise SystemExit("FAIL 相机正被另一个程序占用。先托住从臂，在遥操终端按 Ctrl+C，再重新测试。")
    together = threading.Barrier(2)
    with ThreadPoolExecutor(2) as pool:
        jobs = []
        for device in (a.first,a.second):
            jobs.append(pool.submit(capture,device,a.seconds,a.fps,together,a.max_gap_ms/1000))
            time.sleep(.12)
    problems = [job.exception() for job in jobs if job.exception()]
    if problems:
        causes = [e for e in problems if not isinstance(e,threading.BrokenBarrierError)]
        raise SystemExit("FAIL " + " | ".join(str(e) or repr(e) for e in causes or problems))
    frames = [job.result() for job in jobs]
    if a.image:
        if not cv2.imwrite(str(a.image),np.hstack([cv2.resize(f,(300,169)) for f in frames])):
            raise OSError(f"Could not save {a.image}")


if __name__ == "__main__":
    main()

