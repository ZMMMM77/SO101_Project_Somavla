"""Bounded latest-plan queue for read-only 10 Hz SO101 preview."""
import threading
import time
import numpy as np

PERIOD = 100_000_000
MAX_AGE = 750_000_000


def sample(chunk, age):
    if age < 0 or age > MAX_AGE:
        return None
    i, rem = divmod(age, PERIOD)
    if i >= len(chunk) or (rem and i+1 >= len(chunk)):
        return None
    if not rem:
        return chunk[i]
    return chunk[i] + (chunk[i+1]-chunk[i])*(rem/PERIOD)


class PreviewQueue:
    """One immutable future trajectory. A fresh plan replaces all pending targets."""
    def __init__(self, on_preview=None):
        self.on_preview = on_preview
        from .remote_preview import validate_preview
        self.validate = validate_preview
        self.lock = threading.Lock()
        self.done = threading.Event()
        self.plan = None
        self.worker = None
        self.error = None
        self.rows = []
        # Load libraries before the first timed slot.
        self.validate(np.zeros((1,6)))

    def replace(self, stamp, chunk):
        if self.error:
            raise RuntimeError("Preview worker stopped") from self.error
        stamp = int(stamp)
        with self.lock:
            if chunk is None:
                self.plan = None
                return
            if self.plan and stamp <= self.plan[0]:
                raise ValueError("Out of order trajectory")
            values = np.asarray(chunk, dtype=float)
            if values.ndim != 2 or values.shape[1] != 6 or not len(values) or not np.isfinite(values).all():
                raise ValueError("Invalid trajectory")
            self.plan = (stamp, values.copy())
        if self.worker is None:
            self.worker = threading.Thread(target=self._run, name="preview-10hz")
            self.worker.start()

    def _run(self):
        try:
            deadline = time.monotonic_ns()
            while not self.done.wait(max(0,deadline-time.monotonic_ns())/1e9):
                now = time.monotonic_ns()
                # Never burst stale commands after a scheduling stall.
                while now >= deadline + PERIOD:
                    self.rows.append(dict(status="missed",due=deadline))
                    deadline += PERIOD
                with self.lock:
                    plan = self.plan
                row = dict(due=deadline, tick=now, status="empty")
                if plan is not None:
                    stamp, seq = plan
                    age = time.time_ns()-stamp
                    target = sample(seq,age)
                    row.update(stamp=stamp,age_ms=age/1e6,status="expired")
                    if target is not None:
                        r = self.validate(target[None,:], include_targets=True)
                        end = time.monotonic_ns()
                        final_age = time.time_ns()-stamp
                        status = "accepted" if r["adjusted_targets_in_range"] else "rejected"
                        if not 0 <= final_age <= MAX_AGE:
                            status = "expired"
                        elif end >= deadline+PERIOD:
                            status = "late"
                        row.update(end=end, final_age_ms=final_age/1e6, target=target.tolist(),
                                   raw_ok=bool(r["raw_targets_in_range"]),status=status,
                                   reason=r["first_adjusted_target_issue"])
                        if status == "accepted":
                            row["preview_target"] = r["adjusted_targets"][0]
                if self.on_preview and row["status"] == "accepted":
                    self.on_preview(row)
                self.rows.append(row)
                deadline += PERIOD
        except Exception as exc:
            self.error = exc
            self.done.set()

    def stop(self):
        self.done.set()
        if self.worker:
            self.worker.join()
        if self.error:
            raise RuntimeError("Preview validation failed") from self.error

    def report(self):
        from collections import Counter
        return dict(status_counts=dict(Counter(r["status"] for r in self.rows)),
                    period_ms=PERIOD/1e6,max_age_ms=MAX_AGE/1e6,rows=self.rows)

