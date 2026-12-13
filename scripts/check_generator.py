"""Does the generator learn its class labels? A check on made-up shapes, with no GTSRB data.

Trains a small version of the network on three classes of shape and reports how many samples have the
requested shape, judged by a rule that needs no training. Takes some minutes on a CPU.

    PYTHONPATH=src uv run python scripts/check_generator.py
"""

import argparse
import json
from pathlib import Path

import numpy as np

from clsd.generator import sample, train_generator
from clsd.pipeline import save_grid

KINDS = ("disc", "horizontal bar", "vertical bar")


def shapes(n, rng):
    """White shapes on dark backgrounds of random colour. Classes have similar brightness."""
    yy, xx = np.mgrid[:32, :32]
    x, y = np.zeros((n, 3, 32, 32), np.uint8), np.arange(n) % 3
    for i in range(n):
        cy, cx = rng.uniform(13, 19, 2)
        mask = [(yy - cy) ** 2 + (xx - cx) ** 2 < 8 ** 2,
                (abs(yy - cy) < 4) & (abs(xx - cx) < 12.5),
                (abs(yy - cy) < 12.5) & (abs(xx - cx) < 4)][y[i]]
        x[i] = np.where(mask, rng.integers(200, 256), rng.integers(0, 80, (3, 1, 1)))
    return x, y


def judge(x):
    """Shape from the spread of the pixels brighter than halfway between background and shape.

    The cut-off is relative to each image: a briefly trained network gets overall brightness wrong."""
    out = []
    for im in x:
        g = np.pad(im.mean(0), 1, mode="edge")
        g = sum(g[i:i + 32, j:j + 32] for i in range(3) for j in range(3)) / 9      # smooth away pixel noise
        ys, xs = np.nonzero(g > (np.median(g) + np.percentile(g, 98)) / 2)
        ratio = xs.std() / max(ys.std(), 1e-6)
        out.append(1 if ratio > 1.6 else 2 if ratio < 1 / 1.6 else 0)
    return np.array(out)


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--steps", type=int, default=1500)
ap.add_argument("--out", type=Path, default=Path("outputs/check_generator"))
args = ap.parse_args()

x, y = shapes(3000, np.random.default_rng(0))
assert (judge(x) == y).mean() > 0.99, "the judging rule must work on real shapes"
cfg = json.loads(Path("configs/pilot.json").read_text())["generator"]
cfg |= {"base": 16, "blocks_per_level": 1, "batch_size": 32, "learning_rate": 1e-3, "ema_decay": 0.99,
        "steps": args.steps, "warmup_steps": 100}
model, per_step = train_generator(x, y, 3, cfg, log=print)
args.out.mkdir(parents=True, exist_ok=True)
for w in (1.0, cfg["guidance_scale"]):
    pool = {c: sample(model, c, 60, cfg | {"guidance_scale": w}) for c in range(3)}
    print(f"guidance {w}:", {KINDS[c]: f"{(judge(pool[c]) == c).mean():.0%} correct" for c in pool}, flush=True)
    save_grid(args.out / f"guidance_{w}.png", np.concatenate([pool[c][:16] for c in pool]), 16)
