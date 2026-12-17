"""Train the tip-radius networks on the simulated scans.

    python training/train_radius.py out.npz

Reads the features of generate.py and generate_realistic.py. The true radius is
not stored there; it is rebuilt from the same random seeds. The last file of
each folder is left out of training. No distributed scan is used.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
from my_detector import Memory
from reconstruct import N_MODELS, radius_inputs, standardize
from simulator.tips import CLASSES, sample_tip_schedule

HIDDEN, EPOCHS, BATCH, DROP, DECAY = (128, 48), 12, 1024, 0.1, 1e-2
PER_SCAN, AFTER = 32, 26                      # rows per scan, and how many of them after onset
# only blunting and fracture are scored on radius, so they weigh more
CLASS_WEIGHT = np.array([1, 2, 2, 0.3, 0.3], np.float32)


def files():
    groups = [sorted((HERE / s).glob("?????.npz")) for s in ("sim", "sim_realistic")]
    return [f for group in groups for f in group[:-1]]


def sample(path, g):
    d = np.load(path)
    F, c, onset, pitch = (d[k] for k in "Fcyp")
    n, lines = F.shape[:2]
    base = (13 if path.parent.name == "sim_realistic" else 3) * 10**6 + int(path.stem)
    radius = np.empty((n, lines), np.float32)
    for k in range(n):
        tips, meta = sample_tip_schedule(CLASSES[c[k]], seed=base + k, pixel_size_nm=float(pitch[k]))
        assert meta["onset_line"] == onset[k]
        radius[k] = [max(s.radius_nm, s.plateau_radius_nm) for s in tips]
    pick = g.integers(0, lines, (n, PER_SCAN))
    for k in np.flatnonzero(onset >= 0):
        pick[k, :AFTER] = g.integers(onset[k], lines, AFTER)
    x = radius_inputs(F, pitch, Memory, pick)
    return x.reshape(-1, x.shape[-1]), np.take_along_axis(radius, pick, 1).ravel(), c.repeat(PER_SCAN)


def fit(X, Y, C, seed):
    """Adam on the squared error."""
    g = np.random.default_rng(seed)
    size, P = (X.shape[1], *HIDDEN, 1), {}
    for i in (1, 2, 3):
        scale = np.sqrt(2 / size[i - 1]) * (0.1 if i == 3 else 1)
        P[f"W{i}"] = (g.standard_normal((size[i - 1], size[i])) * scale).astype(np.float32)
        P[f"b{i}"] = np.full(size[i], 0.8 if i == 3 else 0.0, np.float32)
    M, V = ({k: np.zeros_like(v) for k, v in P.items()} for _ in range(2))
    steps, t = len(X) // BATCH, 0
    for _ in range(EPOCHS):
        order = g.permutation(len(X))
        for b in range(steps):
            j = order[b * BATCH:(b + 1) * BATCH]
            x = X[j].astype(np.float32)
            x *= (g.random(x.shape, np.float32) > DROP) / np.float32(1 - DROP)
            a1 = x @ P["W1"] + P["b1"]; h1 = np.maximum(a1, 0)
            a2 = h1 @ P["W2"] + P["b2"]; h2 = np.maximum(a2, 0)
            error = (h2 @ P["W3"] + P["b3"])[:, 0] - Y[j] / 10
            d3 = (2 * error * CLASS_WEIGHT[C[j]] / BATCH)[:, None]
            d2 = (d3 @ P["W3"].T) * (a2 > 0)
            d1 = (d2 @ P["W2"].T) * (a1 > 0)
            t += 1
            rate = 5e-4 * (1 + np.cos(np.pi * t / (EPOCHS * steps)))
            for i, h, d in ((1, x, d1), (2, h1, d2), (3, h2, d3)):
                for k, grad in ((f"W{i}", h.T @ d), (f"b{i}", d.sum(0))):
                    M[k] = 0.9 * M[k] + 0.1 * grad
                    V[k] = 0.999 * V[k] + 0.001 * grad**2
                    move = M[k] / (1 - 0.9**t) / (np.sqrt(V[k] / (1 - 0.999**t)) + 1e-8)
                    P[k] = (P[k] - rate * (move + (DECAY * P[k] if k[0] == "W" else 0))).astype(np.float32)
    return P


if __name__ == "__main__":
    g = np.random.default_rng(0)
    use = files()
    parts = [sample(f, g) for f in use]
    X, Y, C = (np.concatenate(p) for p in zip(*parts))
    del parts
    head = X[:100000].astype(np.float32)
    W = {"mean": head.mean(0), "std": head.std(0) + 1e-3}
    for i in range(0, len(X), 50000):
        X[i:i + 50000] = standardize(X[i:i + 50000], W["mean"], W["std"])
    print(X.shape, flush=True)
    for k in range(1, N_MODELS + 1):
        W.update({f"{name}_{k}": v for name, v in fit(X, Y, C, k).items()})
        print(f"model {k}/{N_MODELS}", flush=True)
    np.savez(sys.argv[1], **W)
