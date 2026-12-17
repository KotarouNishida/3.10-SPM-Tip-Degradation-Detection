"""Simulate basic training scans and store the 21 features of every row.

    python training/generate.py 2600      # up to 2600 scans, skips finished files

Scans are saved to training/sim/ in files of 200, so a stopped run can resume.
Each scan number has its own random seeds, so the data are reproducible.
Arrays: F = features (scans, 1024 rows, 21), c = class, y = onset row (-1 if
clean), p = nm per pixel.
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
from my_detector import RowFeatures
from simulator.surfaces import SURFACE_KINDS, generate_surface
from simulator.tips import sample_tip_schedule
from simulator.twin import sample_confounders, simulate_scan

TYPES = ("clean", "gradual_blunting", "abrupt_fracture", "double_tip", "debris_pickup")
CHUNK = 200


def features_of(trace, retrace, pitch):
    f = RowFeatures(pitch)
    return np.stack([f(a, b) for a, b in zip(trace, retrace)])


def simulate(i):
    g = np.random.default_rng([i, 777])
    pitch = float(g.choice([1.0, 5.0]))
    c = int(g.integers(5))
    surface = generate_surface(str(g.choice(SURFACE_KINDS)), seed=10**6 + i, pixel_size_nm=pitch)
    if g.random() < 0.2:      # mix two samples
        surface = np.maximum(surface, generate_surface(
            str(g.choice(SURFACE_KINDS)), seed=2 * 10**6 + i, pixel_size_nm=pitch))
    if g.random() < 0.2:      # low sample
        surface = surface * np.float32(g.uniform(0.15, 1))
    schedule, meta = sample_tip_schedule(TYPES[c], seed=3 * 10**6 + i, pixel_size_nm=pitch)
    scan = simulate_scan(surface, schedule, pixel_size_nm=pitch,
                         confounders=sample_confounders(4 * 10**6 + i), seed=5 * 10**6 + i)
    return features_of(scan["height_trace"], scan["height_retrace"], pitch), c, meta["onset_line"], pitch


if __name__ == "__main__":
    total = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
    out = HERE / "sim"
    out.mkdir(exist_ok=True)
    start = time.time()
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 4)) as pool:
        for a in range(0, total, CHUNK):
            target = out / f"{a:05d}.npz"
            if target.exists():
                continue
            rows = list(pool.map(simulate, range(a, a + CHUNK), chunksize=2))
            partial = out / f"{a:05d}.partial.npz"
            np.savez(partial, F=np.stack([r[0] for r in rows]), c=[r[1] for r in rows],
                     y=[r[2] for r in rows], p=[r[3] for r in rows])
            os.replace(partial, target)
            print(f"{a + CHUNK} scans, {time.time() - start:.0f} s", flush=True)
