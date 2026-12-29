# Pilot protocol

**Status: FROZEN 2026-12-12, approved by Adebanji Adelowo before any model was trained.**
Changes go in the log at the end. Nothing above it is edited.

## 1. Question

A diffusion model is trained only on the scarce real data the classifier has. Do its images improve rare-class accuracy? Does choosing them by classifier failure beat spreading the same number evenly over the rare classes?

Longer term: can the generator's measured reliability predict where targeting helps and where it harms?

Classifier-feedback synthesis is **not new** (arXiv 2310.00158, 2403.08407, 2403.06517, 2508.08701, 2605.00832; GenDataAgent, ICLR 2025). The first two and 2605.00832 were read in full on 12 December 2026; the others were not.

| Paper | Overlap with this pilot | What it leaves open |
|---|---|---|
| 2310.00158 | One round of classifier feedback (entropy works best) beats unguided synthesis on ImageNet-LT, Places-LT and NICO++ | Uses a large pre-trained text-to-image model, not one trained on the scarce data. Feedback acts through gradients during sampling. Every class is filled to the same size, so failure does not set the budget |
| 2403.08407 | **Closest.** Gives more synthetic images to classes with low accuracy and compares that with equal numbers per class: +1.61 MCC points on HAM10000, +0.59 on APTOS | Uses *training* accuracy and spreads over all classes. Reports no repeated seeds or intervals, no extra-real-data ceiling and no copying check. Does not say clearly what the diffusion model was trained on |
| 2605.00832 | Diagnoses failures by scene factor, then adds targeted images | Procedural generators only, no diffusion model. Random images with the same budget did better than targeted ones (dSprites 82.4% against 79.0%) |

None answers the question above, but "does targeting by class failure beat an even spread?" has already been asked in 2403.08407. What this pilot adds is the controlled setting: a generator limited to the scarce data, track-level splits, a real-data ceiling, a copying check and repeated seeds.

## 2. Data

GTSRB official training images, 43 classes. The split was rehearsed on 12 December 2026 using only the official archive's file index, with no images downloaded:

| Pool | Tracks | Images | Used for |
|---|---:|---:|---|
| train | 733 | 21,990 | Every arm and the generator |
| feedback | 117 | 3,510 | Steering generation in arm D; reference distances for the copying check (3.5) |
| decision | 130 | 3,900 | Judging the arms |
| hidden | 327 | 9,809 | Arm E and the audit classifier |

- Total: 39,209 images in 1,307 tracks. One track has 29 frames, the rest have 30.
- A track is one physical sign. Tracks are never divided between pools.
- Rare classes, drawn by seed from the 22 classes with at least 20 tracks: **1, 3, 8, 12, 17, 18, 33, 38**. Each keeps 2 training tracks (60 images).
- Images are cropped to the annotated sign box and resized to 32 x 32. No flips. Crop with the CSV `Roi` corners, then antialiased bilinear resize, stored as 8-bit RGB and scaled to [-1, 1].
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

C, D and E differ only in which 2,000 images are added.

### 3.1 Classifier (all arms and the audit classifier)

| Setting | Value |
|---|---|
| Network | CIFAR-style ResNet-20, widths 16/32/64, about 0.27 M parameters, random initialisation |
| Loss | Cross-entropy, no label smoothing or class weights |
| Optimiser | SGD, Nesterov momentum 0.9, weight decay 5e-4, batch 128, 32-bit floats |
| Steps | 10,000 in every arm; learning rate 0.1, linear warm-up over 500 steps, then cosine to 0 |
| Checkpoint | Weights at step 10,000. No early stopping and no selection on any pool |
| Seeds | 0, 1, 2 set initialisation, batch order and augmentation. The audit classifier uses one run, seed 100 |

**Augmentation** (B, C, D, E and audit; real and synthetic images alike; not A). Drawn independently for each image: rotation within 10 degrees, shift within 10% per axis, scale 0.9 to 1.1, brightness, contrast and saturation factors each 0.7 to 1.3, reflected borders. **No flips.**

**Batches.**
- A: images drawn uniformly from train.
- B and audit: class drawn uniformly from the 43, then an image uniformly within it.
- C, D, E: class drawn as in B. For a rare class, the image then comes from real train with probability 0.5 and from the added 2,000 with probability 0.5. Common classes use real train only.

Every class therefore has the same expected number of draws in B, C, D and E, so a gain cannot come from showing rare classes more often. The consequence is that D's budget changes how *varied* a class's added images are, not how often the class is seen.

No setting is tuned. A run with a non-finite loss is stopped and reported, not quietly repeated.

### 3.2 Generator

| Setting | Value |
|---|---|
| Model | Class-conditional DDPM, trained on train only, one run, seed 0 |
| Network | U-Net from `photoacoustic-reconstruction/src/diffusion.py` with 3 channels: base 64, multipliers 1/2/2, 2 blocks per level, attention at 8 x 8, dropout 0.1, class embedding added to the time embedding, about 5.8 M parameters |
| Noise | 1,000 steps, linear beta 1e-4 to 0.02, noise prediction, mean squared error |
| Training | Adam, learning rate 2e-4, 500 warm-up steps, batch 128, gradient clip 1.0, mixed precision, class label dropped 10% of the time, no augmentation |
| Class sampling | Probability proportional to the square root of class size: about 580 draws per rare image over the full run |
| Steps | 30,000, or fewer if the 200-step timing shows that 30,000 would exceed 5 GPU hours (then the largest multiple of 1,000 that fits). Set once, before training |
| Checkpoint | Moving average of the weights (decay 0.9995) at the last step. No selection |
| Sampler | DDIM, 50 evenly spaced steps, eta 0, predicted image clipped to [-1, 1]. In the DDIM paper this beats 100-step DDPM sampling on CIFAR-10 (FID 4.67 against 5.78) at half the cost |
| Guidance | `eps = eps_uncond + w (eps_cond - eps_uncond)` with w = 1.5 |

### 3.3 Candidates and arm C

- Generate **3,500 candidates per rare class** (28,000), once, with fixed seeds. The entropy band then holds 1,400. One class can be allocated at most 2,000 - 7 x 100 = 1,300, so the band can never run out.
- No candidate is filtered out. The audit classifier never removes or chooses one.
- **Arm C:** 250 per rare class, drawn uniformly without replacement from all 3,500, ignoring entropy.
- C and D are drawn afresh for each classifier seed, so the spread over seeds includes the luck of the draw. Both use the same candidates and may overlap; the overlap is reported.
- Arm E uses one fixed draw of 2,000 hidden images for all seeds, as already coded and tested.

### 3.4 Arm D

1. **Error.** For each rare class, take each arm B seed's error rate on that class's feedback images, then average the 3 rates.
2. **Budget.** Share 2,000 in proportion to error. Raise any class below 100 to 100 and share the rest among the other classes again, until none is below 100. Round by largest remainder. If every error is 0, give each class 250. One allocation serves all seeds.
3. **Entropy.** Average the softmax outputs of the 3 arm B seeds, then take the entropy of that average over the 43 classes. No augmentation.
4. **Selection.** Rank the 3,500 candidates of the class by entropy. Keep ranks 1,751 to 3,150 from the lowest (50th to 90th percentile). Draw the class's budget uniformly without replacement.

### 3.5 Copying check

- **Features:** the audit classifier's 64 globally pooled activations before its final layer, scaled to unit length, Euclidean distance, no augmentation.
- **Distance:** from an image to its nearest neighbour among all 21,990 train images.
- **Reference images:** the 960 rare-class feedback images. Hidden cannot be used, because the audit classifier is trained on it. Decision is not used, so it plays no part in a gate on the generator.
- **Threshold:** the 5th percentile of those 960 distances, pooled over the 8 classes.
- **Tested:** all 28,000 candidates, pooled. Per-class fractions are also reported.
- **Visual check:** the 50 candidates closest to a train image, shown beside it. A person records pass or fail with a reason. It can fail the gate but cannot rescue a numerical failure.
- Reported but not a gate: the 50 closest pairs by pixel distance, and the audit classifier's accuracy on rare feedback images.

## 4. Metrics

- **Main:** mean per-class accuracy over the 8 rare classes on decision.
- **Secondary:** overall accuracy, per-class and per-seed results, 95% bootstrap interval resampled by track.
- Overall accuracy is the share of all 3,900 decision images classified correctly.
- Arm results are means over the 3 seeds. Seeds are paired between arms (same initialisation).
- Bootstrap: 10,000 resamples of whole tracks within each class, the same resamples for every arm, averaged over seeds, percentile interval. It does not cover training or generator randomness. 13 common classes have one decision track and add no spread.

## 5. Gates

1. **Room to improve.** GO if E beats B by at least 5 points (main metric, mean over seeds). Otherwise set `rare_train_tracks` to 1 and repeat once. The held-out tracks stay the same (tested). If it fails again, stop and change dataset.
2. **Usable images**, judged by the audit classifier (train + all of hidden), which never selects images:
   - at least 80% recognised as the intended class in at least 6 of 8 rare classes;
   - at most 30% closer to a training image than the 5th percentile of held-out real images' distances, plus a visual check of the 50 closest pairs.
   - One fix attempt, at most 4 GPU hours. If it still fails, skip C and D and report why. The fix is set now:
     - recognition fails but copying passes: same model, new candidates with w = 3.0;
     - copying fails, with or without recognition: retrain from scratch with half the steps and dropout 0.3, then new candidates with w = 1.5.
3. **Worth a full study.**
   - GO if C or D beats B by at least 2 points on average and in all 3 seeds, and overall accuracy falls by at most 0.5 points.
   - PIVOT if neither helps but generator quality varies clearly by class. "Clearly" means at least 20 points between the best and worst rare class in audit recognition.
   - STOP otherwise, and write up the negative result.

D against C is reported but is not a gate: 32 rare-class decision tracks and 3 seeds cannot settle it.

## 6. Limits

At most 15 Kaggle T4 GPU hours. Time 200 generator steps before the full run. Each T4 counts while a job runs on it; Kaggle session hours are logged alongside.

Estimates, scaled by network size from the photoacoustic run (10,000 steps in about 90 minutes on a T4):

| Work | GPU hours (est.) |
|---|---:|
| 15 classifier runs and the audit classifier, 5 minutes each | 1.3 |
| Generator, 30,000 steps | 4.7 |
| 28,000 candidates | 1.2 |
| Timing, set-up and scoring | 0.8 |
| **Planned total** | **8.0** |
| If Gate 1 is repeated | +0.8 |
| If Gate 2 needs the fix | +4.0 |
| **Worst case** | **12.8** |

Known weaknesses, accepted before training:
- One generator run, so differences between generators are not measured.
- Two training tracks per rare class. A generator that learns them well may still sit close to them, so copying is the likeliest reason to fail Gate 2.
- The copying threshold rests on 32 tracks, and the audit classifier also recognises copies easily.
- "C or D" in Gate 3 gives two chances to pass.

## 7. Decisions at freezing

- [x] Thresholds in section 5 agreed on 12 December 2026, before any training (they are judgement calls)
- [x] Settings in sections 3 and 4 approved on 2026-12-12
- [x] Feedback pool as copying reference (3.5), the pre-set Gate 2 fix and the meaning of PIVOT (5) approved on 2026-12-12
- [ ] Dataset licence: unanswered at freezing. No GTSRB image is downloaded and nothing is trained until an answer or a decision is recorded in section 8
- [x] Three papers read in full on 12 December 2026

## 8. Change log

- **2026-12-13, licence.** No dataset licence is stated by the official source and no reply to an enquiry has been received. Adebanji Adelowo decided to go ahead without a reply: private, non-commercial research use, no redistribution, and no GTSRB images shown publicly. This closes the open item in section 7. No setting or rule changed.
- **2026-12-14, Gate 1 repeat.** Gate 1 gave E minus B = 3.30 points, below the 5 required (`results/gate1/gate1.json`). As section 5 prescribes, `rare_train_tracks` changes from 2 to 1 for the single repeat, approved by Adebanji Adelowo. One track per rare class moves from train to hidden: train 725 tracks, hidden 335. Rare classes, feedback tracks and decision tracks are unchanged. Sections 2 to 6 describe the first setting. No threshold or other setting changed.
- **2026-12-14, Gate 2 fix.** The first generator passed recognition (all 8 rare classes at 99.9% or more) and failed copying: 48.9% of candidates were too close to a training image, above the 30% allowed (`results/gate2/gate2.json`). Adebanji Adelowo's visual verdict on the closest pairs was also a fail: near-copies of training images. As section 5 prescribes, the single fix is to retrain from scratch with half the steps (15,000) and dropout 0.3, then make new candidates with w = 1.5. No threshold or other setting changed.
- **2026-12-19, Gate 2 after the fix.** The fixed generator passed both numerical checks: all 8 rare classes recognised at 98.3% or more, and 22.2% of candidates too close to a training image, within the 30% allowed (`results/gate2-fix/gate2_copying.json`). Classes 3 and 17 are individually above 30% (46.1% and 60.3%); the rule is on all candidates together and was applied as written. Adebanji Adelowo's visual verdict on the closest pairs was a pass. Gate 2 passes, and C and D run on the fixed generator's candidates. No threshold or other setting changed.
- **2026-12-19, Gate 3 ruling.** The Gate 3 job applied an implementation that read "in all 3 seeds" as ahead of B in every seed, and saved GO (`results/gate3/gate3.json`, kept unchanged). That reading was written into the code on 2026-12-13, before any results, but was never approved. Arm C's gains over B were +1.46, +8.54 and +7.50 points. Adebanji Adelowo ruled that section 5.3 means at least 2 points on average and in every seed, as its wording reads. Under that rule neither C nor D passes, recognition spread is 1.7 points (below 20), and the decision is STOP (`results/gate3/gate3_ruled.json`). The code now implements the ruled reading. No threshold changed.
- **2026-12-29, repository made public.** Adebanji Adelowo made the code, result files and report public. This replaces the word "private" in the 2026-12-13 licence entry. The rest of that entry still holds: non-commercial research use, no redistribution of GTSRB, and no GTSRB images shown publicly. The repository contains no GTSRB images. No setting, rule or result changed.
- **2026-12-29, correction to the licence entry.** The 2026-12-13 entry says that no reply to an enquiry had been received. No enquiry was ever sent: an email to the dataset's author was drafted but not sent. The decision to go ahead was therefore made without asking about licence terms. No setting, rule or result changed.
