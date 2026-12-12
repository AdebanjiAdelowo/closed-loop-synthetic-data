# Closed-loop synthetic data pilot

When is a generative model reliable enough to choose new training data from a classifier's failures?

**Status: day 1 set-up. The protocol is a draft and there are no results.**

| | |
|---|---|
| Done | Dataset indexing, track-level splits, leakage checks, draft protocol |
| Not started | Image loading, classifier, generator, all experiments |
| Protocol | [docs/PROTOCOL.md](docs/PROTOCOL.md) |

## Use

```bash
uv sync
uv run pytest
```

With the official `GTSRB_Final_Training_Images.zip` (276 MB, [source](https://github.com/houbensebastian/GermanTrafficSignBenchmarks)) unpacked under `data/`:

```bash
uv run python scripts/make_splits.py --images data/GTSRB/Final_Training/Images
```

This writes `outputs/split.json` and stops if byte-identical images appear in different pools. `data/` and `outputs/` are ignored by Git. Run training on Kaggle; PyTorch is not a local dependency.

## Leakage rules enforced in code

- A track (about 30 frames of one physical sign) belongs to exactly one pool.
- `training_frames` never returns feedback or decision images. Only arm E and the audit classifier receive hidden images.
- Official test images are rejected.

Near-duplicate images that are not byte-identical are not detected. The split relies on the dataset's statement that each physical sign occurs only once.
