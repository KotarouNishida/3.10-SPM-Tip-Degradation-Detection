# Row-by-row detection of AFM tip degradation

Microscopy Hackathon 3, Challenge 3.10 (SPM Tip Degradation Detection)

An AFM image is distorted from the moment the tip wears, breaks or picks up debris. This detector reads a scan one row at a time and raises an alarm when the tip changes. After the scan it estimates the tip radius at every row and removes the tip broadening from the image.

![Four types of tip degradation. The red line marks the onset.](figures/types.png)

## Results on the 50 validation scans

| | Organizers' baseline | Ours |
|---|---|---|
| Median / mean alarm delay (rows) | 184 / 283 | **6.5 / 130** |
| Missed scans (of 40 degraded) | 23 | **6** |
| Macro-F1 (5 classes) | 0.25 | **0.63** |
| Tip-radius error, mean RMSE (20 scans) | 12.1 nm | **4.5 nm** |
| Surface error, mean RMSE (34 scans) | 3.6 nm | **3.1 nm** |

- A missed or early alarm counts as a delay of all remaining rows.
- The alarm threshold (0.97582) follows the official rule: at most 5% false alarms on the 40 clean training and validation scans. On the 10 clean validation scans alone, one gives a false alarm.
- Radius is scored for blunting and fracture. Surface is scored for the simulated samples whose true surface can be rebuilt from the public labels.

All scores are in [`results/scores.json`](results/scores.json). Our predictions for the 50 blind-test scans, whose labels are not public, are in [`results/blind_test_predictions.csv`](results/blind_test_predictions.csv).

![Share of degraded scans detected against rows after onset](figures/detection.png)

## How it works

**Alarm** (`code/my_detector.py`). Each row gives 21 numbers: the change from the previous row, the shape of the row, the trace-retrace difference, and the sharpness of peaks at five length scales. A tip change widens many features in the same row, and no imaged peak can be sharper than the tip. The numbers are compared with records of earlier rows, and a small neural network returns the probability of degradation and of the five classes. No later row is used. One row takes about 3 ms on a laptop CPU.

**Reconstruction** (`code/reconstruct.py`). After the scan, three small networks estimate the tip radius from both scan directions. A worn tip does not become sharp again, so the radius may never decrease. The levelled image is then eroded with a round tip of that radius.

**Training data** (`training/`). Both models were trained only on scans we simulated. Adding 1,200 DNA-like scans to 2,600 basic ones cut the median delay from 138.5 to 6.5 rows with the same network.

## Run it

The organizers' data, simulator and scoring code are not included here.

1. Extract `challenge_3_10_participants_gated_only.zip` and run its setup (`setup_env.cmd` on Windows, `sh setup_env.sh` on Linux or macOS).
2. Copy the contents of this repository into the extracted folder. This replaces the package's `README.md`; no other file is overwritten.
3. Run the commands below from that folder. They are written for Linux and macOS; on Windows, replace `sh setup_env.sh` with `.\setup_env.cmd`.

```bash
sh setup_env.sh python code/evaluation/score.py run --detector my_detector:MyDetector --scans data/gated/train --manifest data/gated/train/manifest.json --out runs/ours_train --workers 4
sh setup_env.sh python code/evaluation/score.py run --detector my_detector:MyDetector --scans data/gated/val --manifest data/gated/val/manifest.json --out runs/ours_val --workers 4
sh setup_env.sh python evaluate.py runs/ours_train runs/ours_val
```

## Repeat the training

The trained weights are included, so this step is optional. Generating all the data took several hours on a laptop.

```bash
# detector: 2,600 basic + 1,200 DNA-like scans
sh setup_env.sh python training/generate.py 2600
sh setup_env.sh python training/generate_realistic.py 1200
sh setup_env.sh python training/train.py code/my_detector_weights.npz

# tip radius: extend the data to 6,000 + 5,000 scans
sh setup_env.sh python training/generate.py 6000
sh setup_env.sh python training/generate_realistic.py 5000
sh setup_env.sh python training/train_radius.py code/my_detector_radius.npz
```

Run the detector training before extending the data, because `train.py` reads every file in the two folders.

## Limits

- Scans that resemble experimental images are still often missed or detected late.
- Blunting and double tips are found later than fracture and debris.
- Debris has a complex shape that a round tip cannot describe, so those surfaces improve little.
- The surface reconstruction has not been checked against a known real surface.

## Credits

**Code.** The simulator, the scoring code and the functions for levelling, erosion and the non-decreasing fit come from the organizers' Challenge 3.10 package. We also use NumPy, SciPy and Pillow. We used Claude Code to write and test this code.

**Data.** The training, validation and blind-test scans come from the organizers' Challenge 3.10 package. Some of them are built from experimental AFM images in [Heath-AFM-Lab/afMLevel-data](https://huggingface.co/datasets/Heath-AFM-Lab/afMLevel-data) (doi:10.57967/hf/11026, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), which the organizers cropped and resampled, and to which they added simulated tip damage. The original images are from the Pyne Lab, University of Sheffield:

- Pyne, A.L.B. et al. *Nat. Commun.* 12, 1053 (2021). https://doi.org/10.1038/s41467-021-21243-y (data: https://doi.org/10.6084/m9.figshare.13116890)
- Diggines, B. et al. *Phys. Chem. Chem. Phys.* 26, 25798-25807 (2024). https://doi.org/10.1039/D4CP01795A (data: https://doi.org/10.15131/shef.data.26869993)

**Models.** No pretrained models were used. All networks were trained from scratch on scans we simulated.
