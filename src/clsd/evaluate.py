"""Metrics, track-level bootstrap, copying check and gate rules (protocol 3.5, 4 and 5)."""

import numpy as np

EPS = 1e-9


def by_track(data, rows, predicted) -> list[list[int]]:
    """[class, track, correct, images] per track: all that the metrics and intervals need."""
    out = {}
    for row, p in zip(rows, predicted):
        f = data.frames[row]
        t = out.setdefault(f.track, [f.class_id, f.track_id, 0, 0])
        t[2] += int(p == f.class_id)
        t[3] += 1
    return [out[k] for k in sorted(out)]


def scores(tracks, rare) -> dict:
    """Accuracies in percent."""
    t = np.asarray(tracks)
    per_class = {int(c): 100.0 * t[t[:, 0] == c, 2].sum() / t[t[:, 0] == c, 3].sum() for c in np.unique(t[:, 0])}
    return {"rare_accuracy": float(np.mean([per_class[c] for c in rare])),
            "overall_accuracy": float(100.0 * t[:, 2].sum() / t[:, 3].sum()),
            "per_class": {str(c): float(a) for c, a in per_class.items()}}


def bootstrap(runs, rare, resamples, interval, seed=0) -> dict:
    """Percentile intervals for each arm and each difference between arms.

    runs: {arm: [tracks of seed 0, tracks of seed 1, ...]}. Whole tracks are resampled within each class,
    with the same resamples for every arm and seed, and seeds are averaged."""
    stacked = {a: np.asarray(v, np.float64) for a, v in runs.items()}
    ref = next(iter(stacked.values()))[0]
    for v in stacked.values():
        if not (v[:, :, [0, 1, 3]] == ref[None][:, :, [0, 1, 3]]).all():
            raise ValueError("arms were scored on different images")
    correct = {a: v[:, :, 2].mean(0) for a, v in stacked.items()}     # counts are equal over seeds
    rng = np.random.default_rng(seed)
    rare_acc = {a: np.zeros(resamples) for a in runs}
    n_correct, n_total = {a: np.zeros(resamples) for a in runs}, np.zeros(resamples)
    for c in np.unique(ref[:, 0]):
        members = np.flatnonzero(ref[:, 0] == c)
        pick = members[rng.integers(0, len(members), (resamples, len(members)))]
        total = ref[pick, 3].sum(1)
        n_total += total
        for a in runs:
            k = correct[a][pick].sum(1)
            n_correct[a] += k
            if int(c) in rare:
                rare_acc[a] += 100.0 * k / total / len(rare)
    draws = {a: {"rare_accuracy": rare_acc[a], "overall_accuracy": 100.0 * n_correct[a] / n_total} for a in runs}
    q = [50 * (1 - interval), 50 * (1 + interval)]

    def summary(x):
        return [float(v) for v in np.percentile(x, q)]

    names = list(runs)
    return {"arms": {a: {m: summary(draws[a][m]) for m in draws[a]} for a in names},
            "differences": {f"{a}-{b}": {m: summary(draws[a][m] - draws[b][m]) for m in draws[a]}
                            for i, b in enumerate(names) for a in names[i + 1:]}}


def nearest(queries, reference, device="cpu", chunk=1024):
    """Euclidean distance from each query to its nearest reference, and that reference's position."""
    import torch
    r = torch.as_tensor(np.asarray(reference, np.float64)).to(device)
    r_sq, dist, pos = (r * r).sum(1), [], []
    for i in range(0, len(queries), chunk):
        q = torch.as_tensor(np.asarray(queries[i:i + chunk], np.float64)).to(device)
        sq = (q * q).sum(1, keepdim=True) + r_sq - 2 * q @ r.T
        d, p = sq.min(1)
        dist.append(d.clamp(min=0).sqrt().cpu())
        pos.append(p.cpu())
    return torch.cat(dist).numpy(), torch.cat(pos).numpy()


def unit_length(x):
    x = np.asarray(x, np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def gate1(b_runs, e_runs, rule) -> dict:
    gain = float(np.mean([e["rare_accuracy"] for e in e_runs]) - np.mean([b["rare_accuracy"] for b in b_runs]))
    return {"gain_points": gain, "decision": "GO" if gain >= rule["room_points"] - EPS else "NO_GO"}


def gate2(recognised, copied_fraction, rule) -> dict:
    """recognised: fraction of candidates given the intended class, per rare class. The visual check is separate."""
    good = sum(v >= rule["recognised_fraction"] - EPS for v in recognised.values())
    ok_class, ok_copy = good >= rule["recognised_classes"], copied_fraction <= rule["max_copied_fraction"] + EPS
    return {"classes_recognised": int(good), "recognition_passes": bool(ok_class), "copying_passes": bool(ok_copy),
            "decision": "PASS" if ok_class and ok_copy else "FAIL",
            "fix": None if ok_class and ok_copy else "recognition" if ok_copy else "copying"}


def gate3(runs, recognised, rule) -> dict:
    """runs: {"B": [scores per seed], "C": ..., "D": ...}, seeds in the same order."""
    out = {"arms": {}}
    for arm in ("C", "D"):
        gains = [x["rare_accuracy"] - b["rare_accuracy"] for x, b in zip(runs[arm], runs["B"], strict=True)]
        drop = float(np.mean([b["overall_accuracy"] - x["overall_accuracy"] for x, b in zip(runs[arm], runs["B"])]))
        out["arms"][arm] = {
            "gain_per_seed": gains, "mean_gain": float(np.mean(gains)), "overall_drop": drop,
            # Protocol 5.3 as ruled on 2026-12-19: at least gain_points on average and in every seed.
            "passes": bool(np.mean(gains) >= rule["gain_points"] - EPS and min(gains) >= rule["gain_points"] - EPS
                           and drop <= rule["max_overall_drop_points"] + EPS)}
    spread = 100.0 * (max(recognised.values()) - min(recognised.values()))
    out["recognition_spread_points"] = float(spread)
    out["decision"] = ("GO" if any(a["passes"] for a in out["arms"].values())
                       else "PIVOT" if spread >= rule["pivot_spread_points"] - EPS else "STOP")
    return out
