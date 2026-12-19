# Pilot report: synthetic images for rare GTSRB classes

**Outcome: STOP at Gate 3.** Synthetic images spread evenly over the rare classes (arm C) raised rare-class accuracy by 5.83 points on average, but by only 1.46 points in one of the three seeds, so the pre-set rule for a full study was not met. Choosing images by classifier failure (arm D) did worse than spreading them evenly. All numbers below come from files in `results/`; the tables were printed by `scripts/report_tables.py`. The design is fixed in [PROTOCOL.md](PROTOCOL.md), whose change log records every decision taken during the run.

## 1. Question

A diffusion model is trained only on the scarce real data that the classifier has. Do its images improve rare-class accuracy? Does choosing them by classifier failure beat spreading the same number evenly over the rare classes? Classifier-feedback synthesis is not new: arXiv 2403.08407 already compared accuracy-based allocation with equal allocation (protocol, section 1). This pilot tests the idea in a controlled setting: a generator limited to the scarce data, track-level splits, a real-data ceiling, a copying check and repeated seeds.

## 2. Method

- **Data.** GTSRB official training images only, cropped to the sign and resized to 32 x 32. Tracks (about 30 frames of one physical sign) are never divided between pools: train, feedback, decision and hidden. Eight rare classes (1, 3, 8, 12, 17, 18, 33, 38) were drawn by seed. The official test set was never used. Archive hash and pool sizes: `results/*/dataset.json`.
- **Classifier.** ResNet-20 from scratch, 10,000 SGD steps, last checkpoint, seeds 0, 1 and 2, the same in every arm.
- **Arms.** A: train only. B: A plus augmentation and class-balanced sampling. C: B plus 2,000 synthetic images, 250 per rare class. D: B plus 2,000 synthetic images, shared by B's feedback-pool error (floor 100 per class) and taken from a middle band of classifier uncertainty. E: B plus 2,000 real images from the hidden pool (the ceiling).
- **Generator.** Class-conditional DDPM U-Net trained on the training pool only; DDIM sampling with guidance 1.5; 3,500 candidates per rare class.
- **Scoring.** Arms are judged on the decision pool only, which was never used for tuning or checkpoint choice. The main metric is mean accuracy over the eight rare classes, averaged over seeds. Intervals are 95% percentile bootstraps over whole tracks (10,000 resamples), which do not cover training randomness.
- **Compute.** 6.34 of the 15 T4 GPU hours allowed ([GPU_LOG.md](GPU_LOG.md)).

## 3. Results

**First setting, two training tracks per rare class** (`results/gate1/`). Rare-class accuracy in %, and overall accuracy.

| Arm | Seed 0 | Seed 1 | Seed 2 | Mean | 95% interval | Overall: seeds | Overall mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 67.71 | 87.71 | 85.42 | 80.28 | 74.06 to 85.94 | 91.21, 96.15, 95.56 | 94.31 |
| B | 96.88 | 98.54 | 94.58 | 96.67 | 93.99 to 98.82 | 98.72, 99.05, 97.87 | 98.55 |
| E | 99.90 | 100.00 | 100.00 | 99.97 | 99.90 to 100.00 | 99.62, 99.59, 99.51 | 99.57 |

**Second setting, one training track per rare class** (A, B, E: `results/gate1-repeat/`; C, D: `results/gate3/`).

| Arm | Seed 0 | Seed 1 | Seed 2 | Mean | 95% interval | Overall: seeds | Overall mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 48.33 | 43.12 | 56.98 | 49.48 | 45.14 to 54.10 | 86.85, 84.92, 88.85 | 86.87 |
| B | 81.98 | 80.42 | 80.10 | 80.83 | 76.08 to 86.28 | 94.87, 94.49, 94.72 | 94.69 |
| C | 83.44 | 88.96 | 87.60 | 86.67 | 82.85 to 90.90 | 95.36, 96.95, 96.36 | 96.22 |
| D | 80.52 | 83.75 | 87.92 | 84.06 | 79.62 to 89.31 | 94.87, 95.33, 96.49 | 95.56 |
| E | 99.90 | 100.00 | 100.00 | 99.97 | 99.90 to 100.00 | 99.54, 99.28, 99.51 | 99.44 |

| Difference in rare-class accuracy | Seed 0 | Seed 1 | Seed 2 | Mean | 95% interval |
|---|---:|---:|---:|---:|---:|
| E minus B (first setting) | +3.02 | +1.46 | +5.42 | +3.30 | +1.15 to +5.94 |
| E minus B (second setting) | +17.92 | +19.58 | +19.90 | +19.13 | +13.68 to +23.89 |
| C minus B (second setting) | +1.46 | +8.54 | +7.50 | +5.83 | +2.36 to +9.38 |
| D minus B (second setting) | -1.46 | +3.33 | +7.81 | +3.23 | +1.01 to +5.52 |
| D minus C (second setting, exploratory) | -2.92 | -5.21 | +0.31 | -2.60 | -4.90 to -0.28 |

**Per rare class**, mean of three seeds, in %.

| Class | A (1st) | B (1st) | E (1st) | A (2nd) | B (2nd) | C (2nd) | D (2nd) | E (2nd) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 79.2 | 96.9 | 100.0 | 33.1 | 89.7 | 94.7 | 91.4 | 100.0 |
| 3 | 93.6 | 98.1 | 100.0 | 56.4 | 90.6 | 96.9 | 97.8 | 100.0 |
| 8 | 58.3 | 89.2 | 100.0 | 1.9 | 25.3 | 32.5 | 24.7 | 99.7 |
| 12 | 87.5 | 98.9 | 100.0 | 93.3 | 99.7 | 99.2 | 98.9 | 100.0 |
| 17 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| 18 | 83.6 | 98.6 | 99.7 | 5.8 | 88.6 | 99.7 | 99.2 | 100.0 |
| 33 | 78.3 | 92.8 | 100.0 | 85.0 | 99.4 | 98.6 | 95.8 | 100.0 |
| 38 | 61.7 | 98.9 | 100.0 | 20.3 | 53.3 | 71.7 | 64.7 | 100.0 |

**Generator checks** (`results/gate2/`, `results/gate2-fix/`) and arm D's budget (`results/gate3/selection.json`). "Too close" means nearer a training image, in the audit classifier's features, than the 5th percentile of 960 held-out real rare images.

| Class | Recognised, first | Too close, first | Recognised, fixed | Too close, fixed | D budget |
|---|---:|---:|---:|---:|---:|
| 1 | 100.0% | 7.4% | 98.3% | 0.7% | 100 |
| 3 | 99.9% | 87.1% | 98.4% | 46.1% | 481 |
| 8 | 99.9% | 65.3% | 99.1% | 16.1% | 335 |
| 12 | 100.0% | 1.9% | 99.7% | 0.2% | 100 |
| 17 | 100.0% | 85.1% | 100.0% | 60.3% | 100 |
| 18 | 100.0% | 19.4% | 99.5% | 1.4% | 100 |
| 33 | 100.0% | 70.3% | 100.0% | 28.4% | 100 |
| 38 | 100.0% | 54.8% | 100.0% | 24.1% | 684 |
| All | | 48.9% | | 22.2% | 2,000 |

## 4. Gate outcomes

1. **Gate 1, room to improve (E minus B at least 5 points).** First setting: +3.30, fail; B was already at 96.67%, so no arm could gain 5. As the protocol prescribes, the repeat used one training track per rare class, with the feedback and decision tracks unchanged: +19.13, **GO** (`results/gate1-repeat/gate1.json`).
2. **Gate 2, usable images.** First generator: recognition passed in all 8 classes, copying failed (48.9% against at most 30%), and the visual check of the 50 closest pairs also failed. The one pre-set fix (half the steps, dropout 0.3) gave 22.2% copying with all 8 classes recognised, and the visual check passed: **PASS** (`results/gate2-fix/`).
3. **Gate 3, worth a full study.** Rule: C or D beats B by at least 2 points on average and in every seed, with overall accuracy falling by at most 0.5 points. C: +5.83 on average but +1.46 in seed 0. D: +3.23 on average, -1.46 in seed 0. Neither lowered overall accuracy. Recognition spread across classes was 1.7 points, below the 20 needed to PIVOT: **STOP** (`results/gate3/gate3_ruled.json`).

## 5. Limits

- One generator run, three classifier seeds and four decision tracks per rare class. The intervals do not include training or generator randomness, so seed-to-seed swings (C ranged from +1.46 to +8.54) are not reflected in them.
- The pilot only reached Gate 2 in the harder setting with one training track per rare class, chosen by the protocol after the first setting failed Gate 1. With so little data, copying was the main obstacle.
- The copying rule is pooled over classes. It passed at 22.2% although classes 3 and 17 were individually at 46.1% and 60.3%.
- The audit classifier recognises near-copies as easily as new images, so high recognition says little about variety. The visual check was made by one person.
- D's budget rests on feedback error from 4 tracks per class and the band rule; C and D shared 132 to 141 of their 2,000 images per seed.
- D against C is exploratory. Its interval (-4.90 to -0.28) favours C, but three seeds and 32 decision tracks cannot settle it.
- Synthetic images closed about a third of the gap between B and the real-data ceiling. Class 8 barely moved (B 25.3%, C 32.5%).

## 6. Deviations

All are recorded in the protocol's change log.

- **Gate 1 repeat** with `rare_train_tracks` set to 1, as section 5 prescribes. Two tests that hard-coded the old value were updated.
- **Gate 2 fix** for copying, as section 5 prescribes.
- **Gate 3 reading.** The job's code read "in all 3 seeds" as "ahead in every seed" and saved GO (`results/gate3/gate3.json`, kept unchanged). That reading was written before any results but never approved. It was ruled that the rule means at least 2 points in every seed, as worded. `scripts/rule_gate3.py` reapplied it to the saved results, and the code now implements it.
- **Compute estimates** were replaced by measured timings ([GPU_LOG.md](GPU_LOG.md)). No setting changed.
- **Jobs** ran on Kaggle T4s with torch 2.11. Later jobs reused earlier jobs' private outputs after checking the split was identical (`kaggle/kernel.py`).

## 7. Recommended next step

Do not run the full study as designed: the pre-set rule says STOP. The result is a qualified negative. Evenly spread synthetic images from a generator trained on one track per class gave a gain that was positive in every seed but unstable across seeds. Choosing images by failure did not help, and real images were far better. If the question is pursued, start a new pre-registered pilot rather than extending this one. Test C against B alone, with more seeds and more decision tracks per rare class, so that a gain of this size can be confirmed or ruled out. Report per-class copying alongside the pooled rule.
