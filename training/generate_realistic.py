"""Simulate training scans that resemble experimental images: DNA-like loops,
particles, roughness, scan scars and flat shapes.

    python training/generate_realistic.py 1200

Same file format as generate.py, saved to training/sim_realistic/. Everything is
drawn from random numbers; no distributed scan is used.
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, gaussian_filter1d

from generate import CHUNK, HERE, TYPES, features_of
from simulator.tips import sample_tip_schedule
from simulator.twin import sample_confounders, simulate_scan

N = 1024


def draw(paint):
    im = Image.new("F", (N, N), 0.0)
    paint(ImageDraw.Draw(im))
    return np.asarray(im, dtype=np.float32).copy()


def strands(g):
    """Closed loops or open strands; widths and heights span DNA and beyond."""
    z = np.zeros((N, N), np.float32)
    size, width = np.exp(g.uniform(np.log(18), np.log(90))), g.uniform(2, 14)
    count = int(np.clip(g.uniform(0.3, 1.5) * 60000 / size**2, 4, 120))
    closed = g.random() < 0.7

    def paint(d):
        for _ in range(count):
            a = np.linspace(0, 2 * np.pi, 80)
            r = size * (1 + sum(g.normal(0, 0.28 / k) * np.cos(k * a + g.uniform(0, 6.3)) for k in (2, 3, 4)))
            if closed:
                x, y = r * np.cos(a), r * np.sin(a) * g.uniform(0.5, 1)
            else:
                t = np.cumsum(g.normal(0, 0.25, 80)) + g.uniform(0, 6.3)
                x, y = np.cumsum(np.cos(t)) * size / 15, np.cumsum(np.sin(t)) * size / 15
            cx, cy = g.uniform(0, N, 2)
            d.line(list(zip((x + cx).tolist(), (y + cy).tolist())), fill=1.0, width=max(1, int(width)), joint="curve")
    z = gaussian_filter(draw(paint), max(0.6, width * 0.3))
    return z / max(z.max(), 1e-6) * g.uniform(0.8, 4)


def dots(g):
    z = np.zeros((N, N), np.float32)
    n = int(g.integers(30, 900))
    z[g.integers(0, N, n), g.integers(0, N, n)] = g.exponential(1.0, n)
    s = g.uniform(1.2, 5)
    return gaussian_filter(z, s) * 2 * np.pi * s**2 * g.uniform(0.2, 1.5)


def shapes(g):
    """Flat-topped polygons and elongated ellipsoids."""
    z = np.zeros((N, N), np.float32)
    top = np.exp(g.uniform(np.log(1.5), np.log(20)))
    for _ in range(int(g.integers(4, 30))):
        size, h = g.uniform(10, 80), top * g.uniform(0.3, 1)
        cx, cy = g.uniform(0, N, 2)
        turn = 0.0 if g.random() < 0.3 else g.uniform(0, 6.3)
        a = np.arange(k := int(g.integers(3, 7))) * 2 * np.pi / k + np.pi / k + turn + np.pi / 2
        pts = [(cx + size * np.cos(q), cy + size * np.sin(q)) for q in a]
        z = np.maximum(z, draw(lambda d: d.polygon(pts, fill=float(h))))
    yy, xx = np.mgrid[:N, :N]
    for _ in range(int(g.integers(0, 4))):
        cx, cy = g.uniform(0, N, 2)
        t, a, b = g.uniform(0, 3.2), g.uniform(40, 180), g.uniform(20, 80)
        u, v = (xx - cx) * np.cos(t) + (yy - cy) * np.sin(t), (yy - cy) * np.cos(t) - (xx - cx) * np.sin(t)
        z = np.maximum(z, top * np.sqrt(np.maximum(1 - (u / a)**2 - (v / b)**2, 0)).astype(np.float32))
    return gaussian_filter(z, g.uniform(0, 1.5))


def scars(g):
    """Scan scars: raised streaks that last a few rows."""
    z = np.zeros((N, N), np.float32)
    for _ in range(int(g.integers(1, 12))):
        y, rows = int(g.integers(0, N)), int(np.exp(g.uniform(0, np.log(16))))
        x, length = int(g.integers(-100, N)), int(np.exp(g.uniform(np.log(15), np.log(600))))
        h = np.exp(g.uniform(np.log(0.5), np.log(15)))
        for k in range(y, min(y + rows, N)):
            a, b = max(0, x + int(g.integers(-6, 7))), min(N, x + length + int(g.integers(-6, 7)))
            if b > a:
                z[k, a:b] = np.maximum(z[k, a:b], h * g.uniform(0.6, 1))
    return gaussian_filter1d(z, g.uniform(0.5, 3), axis=1)


def realistic_surface(seed):
    g = np.random.default_rng([seed, 4242])
    kind = g.random()
    z = strands(g) if kind < 0.6 else shapes(g) if kind < 0.85 else np.maximum(strands(g), shapes(g))
    if g.random() < 0.7:
        z = np.maximum(z, dots(g))
    if g.random() < 0.8:                                   # background roughness
        rough = gaussian_filter(g.standard_normal((N, N)), g.uniform(0.7, 4))
        z = z + rough / rough.std() * np.exp(g.uniform(np.log(0.03), np.log(0.35)))
    if g.random() < 0.5:                                   # row offsets
        z = z + g.normal(0, g.uniform(0.02, 0.25), (N, 1))
    if g.random() < 0.5:
        z = np.maximum(z, scars(g))
    return (z - z.min()).astype(np.float32)


def simulate(i):
    g = np.random.default_rng([i, 888])
    pitch, c = float(g.choice([1.0, 5.0])), int(g.integers(5))
    schedule, meta = sample_tip_schedule(TYPES[c], seed=13 * 10**6 + i, pixel_size_nm=pitch)
    scan = simulate_scan(realistic_surface(i), schedule, pixel_size_nm=pitch,
                         confounders=sample_confounders(14 * 10**6 + i), seed=15 * 10**6 + i)
    return features_of(scan["height_trace"], scan["height_retrace"], pitch), c, meta["onset_line"], pitch


if __name__ == "__main__":
    total = int(sys.argv[1]) if len(sys.argv) > 1 else 1600
    out = HERE / "sim_realistic"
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
