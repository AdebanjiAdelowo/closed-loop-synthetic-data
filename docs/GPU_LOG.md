# GPU hours

Limit: 15 T4 GPU hours (protocol, section 6). Job time comes from `gpu_seconds` in the result files; session time is Kaggle's run time, including set-up.

| Date | Job | Result files | Job hours | Session hours | Running total (session) |
|---|---|---|---:|---:|---:|
| 2026-12-13 | Timing | `results/timing/` | 0.02 | 0.07 | 0.07 |
| 2026-12-14 | Gate 1: A, B, E with 3 seeds | `results/gate1/` | 0.98 | 1.00 | 1.07 |
| 2026-12-14 | Gate 1 repeat, one training track per rare class | `results/gate1-repeat/` | 1.01 | 1.05 | 2.12 |
| 2026-12-14 | Gate 2: audit classifier, generator, candidates, checks | `results/gate2/` | 2.21 | 2.24 | 4.36 |
| 2026-12-14 | Gate 2 fix: half the steps, dropout 0.3 | `results/gate2-fix/` | 1.25 | 1.27 | 5.63 |
| 2026-12-19 | Gate 3: selection, C and D with 3 seeds | `results/gate3/` | 0.67 | 0.71 | 6.34 |

## Estimate from measured timings

200 steps of each network were timed on a Tesla T4 (`results/timing/`). These replace the estimates in section 6; no setting changes. The generator keeps its planned 30,000 steps, because they fit the 5-hour cap.

| Work | Hours |
|---|---:|
| 16 classifier runs, 13.7 minutes each | 3.7 |
| Generator, 0.20 s per step | 1.7 |
| 28,000 candidates (scaled, not measured) | 0.4 |
| Set-up and scoring (guess) | 0.5 |
| **Planned total** | **6.3** |
| If Gate 1 is repeated | +2.1 |
| If Gate 2 needs the longer fix | +1.3 |
| **Worst case** | **9.6** |

## Update after Gate 1

A full classifier run took 6.5 minutes (mean of nine `gpu_seconds` values in `results/gate1/`), about half the 13.7 minutes estimated from the 200-step timing.

| Work still possible | Hours |
|---|---:|
| Gate 1 repeat, 9 runs with set-up | 1.0 |
| Generator and candidates | 2.1 |
| Audit classifier, C and D, 7 runs | 0.8 |
| Set-up and scoring (guess) | 0.5 |
| Gate 2 fix, if needed | 1.3 |
| **Worst-case total, including 1.07 used** | **6.8** |
