"""Streaming detector of AFM tip degradation (Challenge 3.10).

1. RowFeatures  21 numbers from the new row and the row before it
2. Memory       compares them with running records (means, maxima) of earlier rows
3. Network      probabilities of the five classes; p_deg = 1 - p(clean)
4. finalize     after the scan: tip radius and true surface (reconstruct.py)

Steps 1-3 use no later row. The weights in my_detector_weights.npz were trained
on simulated scans only. All lengths are in nm.
"""
from pathlib import Path

import numpy as np

from reconstruct import estimate_radius, estimate_surface

WEIGHTS = Path(__file__).with_name("my_detector_weights.npz")
N_CLASSES = 5
SCALES_NM = (2.0, 5.0, 10.0, 20.0, 40.0)


def mode_of(values):
    """Densest value: middle of the narrowest interval holding 30% of the values."""
    v = np.sort(values)
    k = max(2, int(0.3 * v.size))
    i = int(np.argmin(v[k:] - v[:-k]))
    return float(v[i + k // 2])


def runs_of(mask):
    """Number of runs of True (two samples or longer) and the length of the longest."""
    edge = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(np.int8), [0]])))
    length = edge[1::2] - edge[::2]
    length = length[length >= 2]
    return length.size, (int(length.max()) if length.size else 0)


class RowFeatures:
    """Features of one row, as log(1 + value) so that samples of any height compare."""

    def __init__(self, pixel_size_nm):
        self.pitch = float(pixel_size_nm)
        self.lags = [max(1, int(round(s / self.pitch))) for s in SCALES_NM]
        self.previous = None

    def __call__(self, row_trace, row_retrace):
        t = np.asarray(row_trace, dtype=np.float64)
        r = np.asarray(row_retrace, dtype=np.float64)
        d = t - r
        offset = np.median(d)
        d = d - offset
        sigma = 1.4826 * np.median(np.abs(d)) / np.sqrt(2.0)
        z = np.minimum(t, r + offset)          # drops the parachuting tail of a descent
        zs = np.convolve(np.pad(z, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")

        # Change from the previous row. A new tip raises many places in the same row.
        step = np.zeros_like(zs) if self.previous is None else zs - self.previous
        step = step - mode_of(step)
        self.previous = zs
        limit = max(5.0 * sigma, 0.3)
        up, down = step > limit, step < -limit
        n_up, long_up = runs_of(up)
        n_down, long_down = runs_of(down)
        base = np.percentile(zs, 20)
        high = zs > base + 3.0
        n_high, long_high = runs_of(high)
        slope = np.abs(np.diff(zs))
        values = [up.sum() * self.pitch, (step[up] - limit).sum() * self.pitch,
                  down.sum() * self.pitch, -(step[down] + limit).sum() * self.pitch,
                  n_up, n_down, long_up * self.pitch, long_down * self.pitch,
                  max(step.max(), 0.0), max(-step.min(), 0.0),
                  np.percentile(zs, 99) - base, high.mean() * 100.0,
                  n_high, long_high * self.pitch, slope.max(),
                  np.percentile(np.abs(d), 99)]
        # Sharpness of peaks. A tip of radius R cannot image more than R - sqrt(R^2 - w^2).
        for w in self.lags:
            c = zs[w:-w] - 0.5 * (zs[2 * w:] + zs[:-2 * w])
            values.append(max(np.partition(c, -3)[-3], 0.0))
        return np.log1p(np.array(values)).astype(np.float32)


class Memory:
    """Records of earlier rows. The last axis is the feature, so scans can be batched."""

    LAG = 48

    def __init__(self):
        self.n = 0
        self.ring = []

    def update(self, f):
        f = np.asarray(f, dtype=np.float32)
        if self.n == 0:
            self.ema = [f.copy() for _ in range(4)]
            self.peak = f.copy()
            self.old_peak = f.copy()
            self.old_mean = f.copy()
            self.last = f.copy()
        before = self.peak.copy()              # maximum up to the previous row
        self.peak = np.maximum(self.peak, f)
        for i, span in enumerate((4, 16, 64, 256)):
            rate = max(1.0 / span, 1.0 / (self.n + 1))
            self.ema[i] = self.ema[i] + rate * (f - self.ema[i])
        self.ring.append(f)
        if len(self.ring) > self.LAG:          # records that stop 48 rows back
            old = self.ring.pop(0)
            k = self.n - self.LAG + 1
            self.old_peak = np.maximum(self.old_peak, old)
            self.old_mean = self.old_mean + (old - self.old_mean) / k
        recent = np.max(self.ring[-6:], axis=0)
        recent32 = np.max(self.ring[-32:], axis=0)
        out = np.concatenate([f, self.last, f - before, recent - self.old_peak, recent32 - self.old_peak,
                              self.ema[0] - self.old_mean, self.ema[1] - self.old_mean,
                              self.ema[2] - self.old_mean, self.ema[3], self.old_mean,
                              self.peak - self.old_peak], axis=-1)
        self.last = f
        self.n += 1
        return out


def extras(y, pixel_size_nm, shape=()):
    v = np.array([np.log1p(y) / 7.0, float(pixel_size_nm > 2.5), min(y, 100) / 100.0], dtype=np.float32)
    return np.broadcast_to(v, (*shape, 3))


def forward(x, w):
    """Standardize, two hidden ReLU layers, softmax."""
    h = np.clip((x - w["mean"]) / w["std"], -8, 8)
    for i in (1, 2):
        h = np.maximum(h @ w[f"W{i}"] + w[f"b{i}"], 0.0)
    a = h @ w["W3"] + w["b3"]
    a = a - a.max(-1, keepdims=True)
    p = np.exp(a)
    return p / p.sum(-1, keepdims=True)


class MyDetector:
    def __init__(self, scan_info, weights=WEIGHTS):
        self.pitch = float(scan_info["pixel_size_nm"])
        with np.load(weights) as archive:
            self.w = {k: archive[k] for k in archive.files}
        self.features = RowFeatures(self.pitch)
        self.memory = Memory()
        self.alpha = float(scan_info.get("nominal_alpha_deg", 15.0))
        self.rows, self.row_features = [], []      # kept for finalize

    def step(self, y, row_trace, row_retrace):
        f = self.features(row_trace, row_retrace)
        self.rows.append(np.array([row_trace, row_retrace], dtype=np.float32))
        self.row_features.append(f)
        x = self.memory.update(f)
        p = forward(np.concatenate([x, extras(y, self.pitch)]), self.w).astype(np.float64)
        p = np.clip(p, 0.0, 1.0)
        p /= p.sum()
        return float(np.clip(1.0 - p[0], 0.0, 1.0)), p

    def finalize(self):
        """Called once after the scan: tip radius of every row and the deconvolved surface."""
        rows = np.array(self.rows)
        radius = estimate_radius(np.array(self.row_features), self.pitch, Memory)
        surface = estimate_surface(rows[:, 0], rows[:, 1], radius, self.pitch, self.alpha)
        return {"tip_radius_per_line": radius.astype(np.float32), "surface": surface.astype(np.float32)}
