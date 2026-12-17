"""Score saved runs: alarm delay, classes, tip radius and surface.

    python evaluate.py runs/ours_train runs/ours_val

The two folders come from code/evaluation/score.py run (see README). The alarm
threshold follows the official rule: at most 5% false alarms on the 40 clean
training and validation scans. The true radius is rebuilt from the tip
parameters in the public labels. The true surface is rebuilt from the public
surface seed and used only if its checksum matches the label.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "code"))
from evaluation import metrics
from simulator.surfaces import generate_surface
from simulator.tips import CLASSES, tip_schedule


def labels(split):
    return json.loads((ROOT / f"data/release/{split}/manifest_{split}.json").read_text(encoding="utf-8"))


def true_radius(e):
    tips = tip_schedule(CLASSES[e["degradation_class"]], e["onset_line"], **e["tip_params"])
    return np.array([max(s.radius_nm, s.plateau_radius_nm) for s in tips])


def true_surface(e):
    if e["sample_source"] != "analytic":
        return None
    s = generate_surface(e["sample_category"], seed=e["surface_seed"], pixel_size_nm=e["pixel_size_nm"])
    return s if hashlib.sha256(s.tobytes()).hexdigest() == e["surface_sha256"] else None


def record(folder, e):
    onset = e["onset_line"]
    with np.load(Path(folder) / f"{e['scan_id']}.npz") as a:
        r = dict(scan_id=e["scan_id"], degradation_class=e["degradation_class"], onset_line=onset, n_lines=1024,
                 p_deg=a["p_deg"], final_class_probs=a["class_probs"][-1])
        if e["degradation_class"] in (1, 2):
            r["radius_rmse"] = metrics.radius_rmse(a["tip_radius_per_line"], true_radius(e), onset)
        truth = true_surface(e) if onset >= 0 else None
        if truth is not None:
            r["surface_rmse"] = metrics.surface_rmse(a["surface"], truth, onset)
    return r


if __name__ == "__main__":
    runs = {split: [record(folder, e) for e in labels(split)] for split, folder in zip(("train", "val"), sys.argv[1:3])}
    tau = metrics.calibrate_threshold([float(r["p_deg"].max()) for rows in runs.values() for r in rows
                                       if r["degradation_class"] == 0], 0.05)
    out = {"tau": tau}
    for split, rows in runs.items():
        out[split] = metrics.score_scans(rows, tau, 0.05)
        out[split].pop("per_scan", None)
    print(json.dumps(out, indent=1))
