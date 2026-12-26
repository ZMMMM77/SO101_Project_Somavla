"""Align SO101 10 Hz chunks to the newest observation (not the receive time)."""
from collections import deque
import numpy as np


class TemporalEnsemble:
    def __init__(self, window=5, fps=10):
        if window < 1 or not np.isfinite(fps) or fps <= 0:
            raise ValueError("Invalid window or trajectory frequency")
        self.history = deque(maxlen=window)
        self.fps = fps

    def update(self, stamp_ns, actions):
        x = np.asarray(actions, dtype=float)
        if x.ndim != 2 or x.shape[1] != 6 or not len(x) or not np.isfinite(x).all():
            raise ValueError("Expected finite (steps, 6) predictions")
        if self.history and stamp_ns <= self.history[-1][0]:
            raise ValueError("Observation times must increase")
        self.history.append((stamp_ns, x.copy()))
        while (stamp_ns - self.history[0][0]) * self.fps > (len(self.history[0][1])-1)*10**9:
            self.history.popleft()
        offsets = [(stamp_ns-t)*self.fps/1e9 for t, _ in self.history]
        # Only compare targets for which every retained prediction has support.
        n = min(len(chunk)-int(np.ceil(dt)) for dt, (_, chunk) in zip(offsets, self.history))
        aligned = []
        for dt, (_, chunk) in zip(offsets, self.history):
            k = int(dt)
            part = chunk[k:k+n]
            if dt > k:
                part = part + (dt-k)*(chunk[k+1:k+1+n]-part)
            aligned.append(part)
        return np.mean(aligned, axis=0)

    @property
    def ready(self):
        return len(self.history) == self.history.maxlen
