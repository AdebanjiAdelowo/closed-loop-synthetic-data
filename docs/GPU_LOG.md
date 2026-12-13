# GPU hours

Limit: 15 T4 GPU hours (protocol, section 6). Job time comes from `gpu_seconds` in the result files; session time is Kaggle's run time, including set-up.

| Date | Job | Result files | Job hours | Session hours | Running total (session) |
|---|---|---|---:|---:|---:|
| 2026-12-13 | Timing | `results/timing/` | 0.02 | 0.07 | 0.07 |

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
