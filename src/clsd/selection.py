"""Which synthetic images arms C and D receive (protocol 3.3 and 3.4). Needs no deep-learning library."""

import math

import numpy as np

from clsd.splits import _key


def allocate(errors, total, floor) -> list[int]:
    """Share `total` in proportion to `errors` with at least `floor` each, rounding by largest remainder."""
    errors = [float(e) for e in errors]
    if min(errors) < 0 or floor * len(errors) > total:
        raise ValueError("errors must be non-negative and the floor must be affordable")
    if sum(errors) == 0:
        errors = [1.0] * len(errors)
    free, left = list(range(len(errors))), total
    while True:
        weight = sum(errors[i] for i in free)
        share = {i: left * errors[i] / weight for i in free}
        low = [i for i in free if share[i] < floor]
        if not low:
            break
        free = [i for i in free if i not in low]
        left -= floor * len(low)
    out = [floor] * len(errors)
    for i in free:
        out[i] = math.floor(share[i])
    by_remainder = sorted(free, key=lambda i: (-(share[i] - math.floor(share[i])), i))
    for i in by_remainder[: total - sum(out)]:
        out[i] += 1
    return out


def ensemble_entropy(probs) -> np.ndarray:
    """Entropy of the seed-averaged prediction. probs: (seeds, images, classes)."""
    p = np.mean(np.asarray(probs, np.float64), axis=0)
    return -np.sum(p * np.log(np.where(p > 0, p, 1.0)), axis=1)


def band(entropy, limits) -> np.ndarray:
    """Positions whose entropy rank lies between the two fractions, lowest entropy first."""
    n = len(entropy)
    return np.argsort(entropy, kind="stable")[round(limits[0] * n): round(limits[1] * n)]


def draw(positions, n, *key) -> list[int]:
    """n of `positions`, uniformly without replacement, ordered by hash so the draw is reproducible."""
    if n > len(positions):
        raise ValueError(f"{n} images wanted but only {len(positions)} available")
    return sorted(sorted((int(p) for p in positions), key=lambda p: _key(*key, p))[:n])


def check_supply(cfg, n_rare) -> None:
    """Raise unless the even split adds up and the entropy band can serve the largest possible budget."""
    s, total = cfg["selection"], cfg["arms"]["synthetic_budget"]
    if s["even_per_class"] * n_rare != total:
        raise ValueError("the even split does not use the whole budget")
    most = total - (n_rare - 1) * s["min_per_class"]
    n, (lo, hi) = s["candidates_per_class"], s["entropy_band"]
    if round(hi * n) - round(lo * n) < most:
        raise ValueError(f"the entropy band cannot supply {most} images")
