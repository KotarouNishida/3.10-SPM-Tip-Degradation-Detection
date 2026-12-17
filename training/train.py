"""Train the detector network on the simulated scans.

    python training/train.py out.npz      # about one minute

Reads every file in training/sim/ and training/sim_realistic/. 8% of the scans
are held out to follow the loss. No distributed scan is used.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
from my_detector import Memory, extras

HIDDEN, EPOCHS, BATCH = (96, 48), 12, 2048


def load():
    data = [np.load(f) for s in ("sim", "sim_realistic") for f in sorted((HERE / s).glob("?????.npz"))]
    order = np.random.default_rng(1).permutation(sum(len(d["c"]) for d in data))
    return tuple(np.concatenate([d[k] for d in data])[order] for k in "Fcyp")


def inputs(F, pitch, pick):
    """Run all scans through Memory together and keep the picked rows."""
    memory, rows = Memory(), []
    for y in range(F.shape[1]):
        e = extras(y, 1.0, (len(F),)).copy()
        e[:, 1] = pitch > 2.5
        rows.append(np.concatenate([memory.update(F[:, y]), e], 1)[pick[:, y]])
    return np.concatenate(rows)


def network(x, P):
    h1 = np.maximum(x @ P["W1"] + P["b1"], 0)
    h2 = np.maximum(h1 @ P["W2"] + P["b2"], 0)
    a = h2 @ P["W3"] + P["b3"]
    a -= a.max(1, keepdims=True)
    q = np.exp(a)
    return h1, h2, q / q.sum(1, keepdims=True)


def main(out):
    F, c, onset, pitch = load()
    n = len(F)
    g = np.random.default_rng(0)
    age = np.where(onset[:, None] >= 0, np.arange(1024)[None] - onset[:, None], -1)
    # Rows close to the onset are sampled most often.
    chance = np.where((age >= 0) & (age < 12), 1.0, np.where((age >= -12) & (age < 60), 0.4, 0.13))
    pick = g.random((n, 1024)) < chance
    X = inputs(F, pitch, pick)
    label = np.where(age >= 0, c[:, None], 0).T[pick.T]
    scan = np.broadcast_to(np.arange(n)[:, None], (n, 1024)).T[pick.T]
    weight = np.where(label == 0, 1.6, np.where(age.T[pick.T] < 12, 1.5, 0.7)).astype("f4")
    held = scan >= int(n * 0.92)
    mean, std = X[~held].mean(0), X[~held].std(0) + 1e-3
    X = np.clip((X - mean) / std, -8, 8).astype("f4")
    train, check = np.flatnonzero(~held), np.flatnonzero(held)

    size, P = (X.shape[1], *HIDDEN, 5), {}
    for i in (1, 2, 3):
        P[f"W{i}"] = (g.standard_normal((size[i - 1], size[i])) * np.sqrt(2 / size[i - 1])).astype("f4")
        P[f"b{i}"] = np.zeros(size[i], "f4")
    M = {k: np.zeros_like(v) for k, v in P.items()}
    V = {k: np.zeros_like(v) for k, v in P.items()}
    steps = len(train) // BATCH
    total, t = EPOCHS * steps, 0
    row = np.arange(BATCH)
    for epoch in range(EPOCHS):
        order = g.permutation(train)
        for b in range(steps):
            j = order[b * BATCH:(b + 1) * BATCH]
            x = X[j] * (g.random((1, X.shape[1])) > 0.05)      # drop some inputs for the whole batch
            h1, h2, q = network(x, P)
            d = q.copy()
            d[row, label[j]] -= 1
            d *= weight[j][:, None] / BATCH
            G = {"W3": h2.T @ d, "b3": d.sum(0)}
            d = (d @ P["W3"].T) * (h2 > 0)
            G["W2"], G["b2"] = h1.T @ d, d.sum(0)
            d = (d @ P["W2"].T) * (h1 > 0)
            G["W1"], G["b1"] = x.T @ d, d.sum(0)
            t += 1
            rate = 2e-3 * 0.5 * (1 + np.cos(np.pi * t / total)) + 1e-6
            for k in P:                                        # Adam with weight decay
                M[k] = 0.9 * M[k] + 0.1 * G[k]
                V[k] = 0.999 * V[k] + 0.001 * G[k]**2
                move = rate * (M[k] / (1 - 0.9**t) / (np.sqrt(V[k] / (1 - 0.999**t)) + 1e-8)
                               + (rate * 1e-2 * P[k] if k[0] == "W" else 0))
                P[k] = P[k] - move.astype("f4")
        q = network(X[check], P)[2]
        loss = -np.mean(weight[check] * np.log(q[np.arange(len(check)), label[check]] + 1e-9))
        print(f"epoch {epoch + 1}: held-out loss {loss:.4f}", flush=True)
    np.savez(out, **P, mean=mean.astype("f4"), std=std.astype("f4"))


if __name__ == "__main__":
    main(sys.argv[1])
