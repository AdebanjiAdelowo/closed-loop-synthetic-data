# Pilot protocol

**Status: DRAFT, not frozen. No model has been trained.**
To freeze: agree sections 3 to 6, change this line to `FROZEN <date>`, commit, and only then train.
After freezing, changes go in the log at the end. Nothing above it is edited.

## 1. Question

A diffusion model is trained only on the scarce real data the classifier has. Do its images improve rare-class accuracy? Does choosing them by classifier failure beat spreading the same number evenly over the rare classes?

Longer term: can the generator's measured reliability predict where targeting helps and where it harms?

Classifier-feedback synthesis is **not new** (arXiv 2310.00158, 2403.08407, 2403.06517, 2508.08701, 2605.00832; GenDataAgent, ICLR 2025). Read the first two and 2605.00832 in full before freezing.

## 2. Data

GTSRB official training images, 43 classes. The split was rehearsed on 12 December 2026 using only the official archive's file index, with no images downloaded:

| Pool | Tracks | Images | Used for |
|---|---:|---:|---|
| train | 733 | 21,990 | Every arm and the generator |
| feedback | 117 | 3,510 | Steering generation in arm D |
| decision | 130 | 3,900 | Judging the arms |
| hidden | 327 | 9,809 | Arm E and the audit classifier |

- Total: 39,209 images in 1,307 tracks. One track has 29 frames, the rest have 30.
- A track is one physical sign. Tracks are never divided between pools.
- Rare classes, drawn by seed from the 22 classes with at least 20 tracks: **1, 3, 8, 12, 17, 18, 33, 38**. Each keeps 2 training tracks (60 images).
- Images are cropped to the annotated sign box and resized to 32 x 32. No flips.
- The official test set is not used in the pilot.

## 3. Arms

All arms use the same small ResNet from scratch, the same number of optimiser steps, and seeds 0, 1 and 2.

| Arm | Training data |
|---|---|
| A | train |
| B | A + standard augmentation + class-balanced sampling |
| C | B + 2,000 synthetic images, 250 per rare class |
| D | B + 2,000 synthetic images, chosen by failure |
| E | B + 2,000 real images from hidden, 250 per rare class |

**Rule for D.** Budget per rare class is proportional to arm B's error on feedback (mean over seeds), with at least 100 images per class. Within a class, sample uniformly from candidates between the 50th and 90th percentile of arm B's predictive entropy.

**Generator.** Class-conditional DDPM with classifier-free guidance, trained on train only.

## 4. Metrics

- **Main:** mean per-class accuracy over the 8 rare classes on decision.
- **Secondary:** overall accuracy, per-class and per-seed results, 95% bootstrap interval resampled by track.

## 5. Gates

1. **Room to improve.** GO if E beats B by at least 5 points. Otherwise set `rare_train_tracks` to 1 and repeat once. The held-out tracks stay the same (tested). If it fails again, stop and change dataset.
2. **Usable images**, judged by the audit classifier (train + all of hidden), which never selects images:
   - at least 80% recognised as the intended class in at least 6 of 8 rare classes;
   - at most 30% closer to a training image than the 5th percentile of held-out real images' distances, plus a visual check of the 50 closest pairs.
   - One fix attempt, at most 4 GPU hours. If it still fails, skip C and D and report why.
3. **Worth a full study.**
   - GO if C or D beats B by at least 2 points on average and in all 3 seeds, and overall accuracy falls by at most 0.5 points.
   - PIVOT if neither helps but generator quality varies clearly by class.
   - STOP otherwise, and write up the negative result.

D against C is reported but is not a gate: 32 rare-class decision tracks and 3 seeds cannot settle it.

## 6. Limits

At most 15 Kaggle T4 GPU hours. Time 200 generator steps before the full run.

## 7. Open decisions before freezing

- [x] Thresholds in section 5 agreed on 12 December 2026, before any training (they are judgement calls)
- [ ] Architecture, optimiser, step counts, augmentation list and guidance scale written down
- [ ] Dataset licence question answered, or a decision recorded
- [ ] Three papers read

## 8. Change log

Empty.
