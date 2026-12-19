# Closed-loop synthetic data pilot

Can a diffusion model trained only on a classifier's scarce data supply useful images for rare classes, and does choosing those images by classifier failure beat spreading them evenly?

This pilot tests that on GTSRB traffic signs with track-level splits, a real-data ceiling, a copying check, three classifier seeds and decision rules fixed before training. The design is in [docs/PROTOCOL.md](docs/PROTOCOL.md) and the results are in [docs/REPORT.md](docs/REPORT.md).

## Result

With one real training track per rare class, the pre-set rule for a full study was not met (STOP at Gate 3).

| Arm (rare-class accuracy, mean of 3 seeds) | Accuracy | Change from B |
|---|---:|---:|
| B: real data, augmentation, class-balanced sampling | 80.83% | |
| C: B + 2,000 synthetic images, spread evenly | 86.67% | +5.83 (seeds: +1.46, +8.54, +7.50) |
| D: B + 2,000 synthetic images, chosen by failure | 84.06% | +3.23 (seeds: -1.46, +3.33, +7.81) |
| E: B + 2,000 extra real images (ceiling) | 99.97% | +19.13 |

- The even spread (C) helped in every seed but by less than the required 2 points in one of them. Choosing by failure (D) did not beat the even spread, although the pilot is too small to settle that comparison.
- The first generator copied its training images too closely (48.9% of images, against at most 30%). The single pre-set fix brought this to 22.2%.
- The claim is limited to this setting. Classifier-feedback synthesis itself is not new; see section 1 of the protocol.

Every number in the report traces to a file in `results/`. `scripts/report_tables.py` prints the report's tables from those files.

## Repository

| Path | Contents |
|---|---|
| `src/clsd/` | Splits, image loading, classifier, generator, selection, metrics, gate rules and the staged pipeline |
| `scripts/` | Split creation, pipeline stages (`run.py`), the Gate 3 rule (`rule_gate3.py`) and report tables |
| `kaggle/` | Job launcher, bundle builder and the job plans that were run |
| `configs/pilot.json` | All settings and gate thresholds |
| `results/` | Result files from each job, with config, seed, commit, split hash and software versions |
| `docs/` | Protocol, report and GPU-hour log |

## Use

```bash
uv sync
uv run pytest
```

The tests run offline on small made-up images, with no GPU.

With the official `GTSRB_Final_Training_Images.zip` (276 MB, [source](https://github.com/houbensebastian/GermanTrafficSignBenchmarks)) unpacked under `data/`:

```bash
PYTHONPATH=src uv run python scripts/make_splits.py --images data/GTSRB/Final_Training/Images
```

This writes `outputs/split.json` and stops if byte-identical images appear in different pools. Training ran on Kaggle T4 GPUs through `kaggle/kernel.py`. `kaggle/build.py <plan>` assembles a job's files without uploading anything. `data/` and `outputs/` are ignored by Git, and no GTSRB images are stored in the repository.

## Leakage rules enforced in code

- A track (about 30 frames of one physical sign) belongs to exactly one pool.
- `training_frames` never returns feedback or decision images. Only arm E and the audit classifier receive hidden images.
- The decision pool judges the arms and is never used for tuning or checkpoint choice.
- Official test images are rejected.

Near-duplicate images that are not byte-identical are not detected across pools. The split relies on the dataset's statement that each physical sign occurs only once.
