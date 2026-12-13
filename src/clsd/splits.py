"""Deterministic track-level splits and the rules on who may use which pool.

Pools
  train     real data for every arm and for the generator
  feedback  steers generation (failure-targeted arm) and gives the copying check its reference
            distances; nothing is trained on it
  decision  judges the arms and nothing else
  hidden    withheld rare-class tracks: real-data ceiling (arm E) and audit classifier only
"""

import hashlib
import json
import math
from collections import Counter, defaultdict

POOLS = ("train", "feedback", "decision", "hidden")
# Synthetic images in arms C and D come on top of these real pools.
TRAINING_POOLS = {
    "A": ("train",), "B": ("train",), "C": ("train",), "D": ("train",),
    "generator": ("train",),
    "E": ("train", "hidden"),
    "audit": ("train", "hidden"),
}


def _key(*parts) -> str:
    """Order by hash, so splits do not depend on a library's random-number generator."""
    return hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()


def make_split(frames, cfg) -> dict:
    """Return {"rare_classes": [...], "tracks": {pool: [[class, track], ...]}}."""
    by_class = defaultdict(set)
    for f in frames:
        by_class[f.class_id].add(f.track_id)
    if sorted(by_class) != list(range(cfg["n_classes"])):
        raise ValueError(f"expected classes 0..{cfg['n_classes'] - 1}, found {sorted(by_class)}")

    seed = cfg["seed"]
    n_fb, n_dec, n_tr = (cfg[f"rare_{p}_tracks"] for p in ("feedback", "decision", "train"))
    if min(n_fb, n_dec, n_tr) < 1 or cfg["min_tracks_for_rare"] <= n_fb + n_dec + n_tr:
        raise ValueError("rare classes need every pool, including hidden, to be non-empty")
    eligible = [c for c, t in by_class.items() if len(t) >= cfg["min_tracks_for_rare"]]
    if len(eligible) < cfg["n_rare_classes"]:
        raise ValueError(f"only {len(eligible)} classes are eligible to be rare")
    rare = sorted(sorted(eligible, key=lambda c: _key(seed, "rare", c))[: cfg["n_rare_classes"]])

    pools = {p: [] for p in POOLS}
    for c in sorted(by_class):
        order = sorted(by_class[c], key=lambda t: _key(seed, "track", c, t))
        if c in rare:
            # Training tracks come after the held-out ones, so reducing rare_train_tracks (the one
            # change Gate 1 allows) leaves the feedback and decision tracks unchanged.
            cuts = (n_fb, n_fb + n_dec, n_fb + n_dec + n_tr)
            parts = {"feedback": order[: cuts[0]], "decision": order[cuts[0]: cuts[1]],
                     "train": order[cuts[1]: cuts[2]], "hidden": order[cuts[2]:]}
        else:
            n_hold = max(2, round(cfg["common_holdout_fraction"] * len(order)))
            if len(order) <= n_hold:
                raise ValueError(f"class {c} has too few tracks ({len(order)})")
            half = math.ceil(n_hold / 2)  # an odd track goes to decision, which judges the arms
            parts = {"decision": order[:half], "feedback": order[half:n_hold], "train": order[n_hold:]}
        for pool, tracks in parts.items():
            pools[pool] += [[c, t] for t in sorted(tracks)]
    split = {"rare_classes": rare, "tracks": pools}
    check_split(frames, split)
    return split


def check_split(frames, split) -> None:
    """Raise unless every track is in exactly one pool and hidden holds rare classes only."""
    uses = Counter(tuple(t) for p in POOLS for t in split["tracks"][p])
    shared = [t for t, n in uses.items() if n > 1]
    if shared:
        raise ValueError(f"track leakage: {shared[0]} is used more than once")
    if set(uses) != {f.track for f in frames}:
        raise ValueError("the split does not cover exactly the indexed tracks")
    if any(c not in split["rare_classes"] for c, _ in split["tracks"]["hidden"]):
        raise ValueError("hidden pool contains a common class")


def frames_in(frames, split, pool) -> list:
    tracks = {tuple(t) for t in split["tracks"][pool]}
    return [f for f in frames if f.track in tracks]


def training_frames(frames, split, consumer, cfg) -> list:
    """Real images that `consumer` (an arm, "generator" or "audit") may train on."""
    if consumer not in TRAINING_POOLS:
        raise ValueError(f"unknown consumer {consumer!r}")
    out = frames_in(frames, split, "train")
    if "hidden" in TRAINING_POOLS[consumer]:
        hidden = frames_in(frames, split, "hidden")
        if consumer == "E":
            hidden = _even_sample(hidden, split["rare_classes"], cfg["arms"]["real_ceiling_budget"],
                                  cfg["split"]["seed"])
        out += hidden
    return sorted(out)


def _even_sample(frames, classes, budget, seed) -> list:
    """Up to `budget` frames, spread as evenly over classes as availability allows."""
    queues = {c: sorted((f for f in frames if f.class_id == c),
                        key=lambda f: _key(seed, "ceiling", *f.track, f.frame_id)) for c in classes}
    out, depth = [], 0
    while len(out) < budget and any(depth < len(q) for q in queues.values()):
        out += [q[depth] for q in queues.values() if depth < len(q)][: budget - len(out)]
        depth += 1
    return out


def find_content_leaks(root, frames, split) -> list[tuple[str, str]]:
    """Pairs of byte-identical images that sit in different pools."""
    pool_of = {tuple(t): p for p in POOLS for t in split["tracks"][p]}
    seen, leaks = {}, []
    for f in frames:
        digest = hashlib.sha256((root / f.path).read_bytes()).hexdigest()
        first = seen.setdefault(digest, f)
        if pool_of[first.track] != pool_of[f.track]:
            leaks.append((first.path, f.path))
    return leaks


def fingerprint(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()
