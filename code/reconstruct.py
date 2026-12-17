"""Reconstruction after the scan: tip radius of every row and the true surface.

1. estimate_radius  summarizes the row features from both scan directions and
                    averages three small networks. A worn tip does not become
                    sharp again, so the result is made non-decreasing.
2. level_image      removes row offsets, tilt and bow
3. erode_rows       erodes the image with a round tip of the estimated radius

Steps 2 and 3 use functions of the organizers' baseline
(code/evaluation/baseline.py). Later rows may be used here because the scan is
over; nothing here feeds the alarm. The weights come from
training/train_radius.py. All lengths are in nm.
"""
from pathlib import Path

import numpy as np

from evaluation.baseline import erode_rows, isotonic_increasing, level_image

RADIUS_WEIGHTS = Path(__file__).with_name("my_detector_radius.npz")
N_MODELS = 3
MIN_RADIUS = 2.0      # radius of a new tip
DEPTH_NM = 40.0       # part of the tip used for erosion
RATIO = 1.15          # radii are rounded to this ratio to erode with fewer kernels


def radius_inputs(F, pixel_size_nm, memory_class, pick=None):
    """Network inputs from features F (scans, rows, 21).

    pick (scans, k) selects rows.
    """
    n, lines, _ = F.shape

    def summary(G):
        memory = memory_class()
        return np.stack([memory.update(G[:, y]) for y in range(lines)], 1).astype(np.float16)

    y = np.broadcast_to(np.arange(lines), (n, lines)) if pick is None else pick
    parts = []
    for backward in (False, True):
        x = summary(F[:, ::-1])[:, ::-1] if backward else summary(F)
        parts.append(np.take_along_axis(x, y[:, :, None], 1))
    coarse = np.broadcast_to((np.asarray(pixel_size_nm) > 2.5).reshape(-1, 1), y.shape)
    last = lines - 1
    parts.append(np.stack([y / last, np.minimum(y, 100) / 100, np.minimum(last - y, 100) / 100,
                           coarse], -1).astype(np.float16))
    return np.concatenate(parts, -1)


def standardize(x, mean, std):
    return np.clip((x.astype(np.float32) - mean) / std, -8, 8)


def radius_network(x, w, k):
    """Two hidden ReLU layers. The output is the radius in units of 10 nm."""
    for i in (1, 2):
        x = np.maximum(x @ w[f"W{i}_{k}"] + w[f"b{i}_{k}"], 0)
    return (x @ w[f"W3_{k}"] + w[f"b3_{k}"])[..., 0]


def estimate_radius(F, pixel_size_nm, memory_class, weights=RADIUS_WEIGHTS):
    """Radius of every row from the features (rows, 21) of one scan."""
    with np.load(weights) as archive:
        w = {k: archive[k] for k in archive.files}
    x = standardize(radius_inputs(F[None], [pixel_size_nm], memory_class)[0], w["mean"], w["std"])
    raw = np.mean([np.maximum(10 * radius_network(x, w, k), MIN_RADIUS)
                   for k in range(1, N_MODELS + 1)], axis=0)
    return isotonic_increasing(raw)          # closest non-decreasing curve


def estimate_surface(trace, retrace, radius, pixel_size_nm, half_angle_deg):
    image = level_image(trace, retrace)
    depth = min(DEPTH_NM, float(np.ptp(image)))
    if depth <= 0:
        return image
    tip = MIN_RADIUS * RATIO ** np.round(np.log(radius / MIN_RADIUS) / np.log(RATIO))
    return erode_rows(image, tip, pixel_size_nm, depth, half_angle_deg)
