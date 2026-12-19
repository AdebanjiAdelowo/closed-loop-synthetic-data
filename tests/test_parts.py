import copy
import json

import numpy as np
import pytest
import torch
from conftest import REAL_CFG, tiny_config
from PIL import Image

from clsd import evaluate, selection
from clsd.classifier import Batches, ResNet20, augment, learning_rate, predict, to_signed, to_unit, train_classifier
from clsd.generator import (affordable_steps, alphas_cumprod, ddim_steps, image_weights, new_unet, sample,
                            train_generator)
from clsd.images import load_crop, load_data, load_folder, read_boxes
from clsd.record import write_new

torch.set_num_threads(2)

# ---------------------------------------------------------------- images


def test_crop_is_the_annotated_box(tmp_path):
    im = np.zeros((50, 60, 3), np.uint8)
    im[10:30, 20:45] = (200, 100, 50)
    Image.fromarray(im).save(tmp_path / "a.ppm")
    crop = load_crop(tmp_path / "a.ppm", (20, 10, 44, 29))
    assert crop.shape == (3, 32, 32) and crop.dtype == np.uint8
    assert (crop.transpose(1, 2, 0) == (200, 100, 50)).all()
    with pytest.raises(ValueError, match="does not fit"):
        load_crop(tmp_path / "a.ppm", (20, 10, 60, 29))


def test_wrong_annotation_class_is_rejected(tmp_path):
    folder = tmp_path / "00003"
    folder.mkdir()
    (folder / "GT-00003.csv").write_text("Filename;Width;Height;Roi.X1;Roi.Y1;Roi.X2;Roi.Y2;ClassId\na.ppm;9;9;1;1;5;5;4\n")
    with pytest.raises(ValueError, match="annotated as class 4"):
        read_boxes(folder)


def test_data_keeps_pools_apart(tiny, out):
    _, data, cfg = tiny
    again = load_data(out / "data.npz")
    assert (again.images == data.images).all() and again.split_hash == data.split_hash
    held = set(data.pool("decision")) | set(data.pool("feedback"))
    for who in ("A", "B", "C", "D", "E", "generator", "audit"):
        real, added = data.training(who, cfg)
        assert not held & (set(real) | set(added))
        assert set(real) == set(data.pool("train"))
        assert (len(added) > 0) == (who in ("E", "audit"))
    assert len(data.training("E", cfg)[1]) == cfg["arms"]["real_ceiling_budget"]


def test_images_must_match_the_split(tiny):
    root, data, _ = tiny
    with pytest.raises(ValueError, match="not the ones"):
        load_folder(root, data.split | {"frames_sha256": "x"})

# ---------------------------------------------------------------- classifier


def test_real_classifier_size():
    n = sum(p.numel() for p in ResNet20(43, REAL_CFG["classifier"]["widths"]).parameters())
    assert 0.26e6 < n < 0.29e6


def test_batches_are_balanced_and_mixed():
    real, added = np.array([0] * 90 + [1] * 10), np.array([1] * 5)
    b = Batches(real, added, 2, True, 0.5)
    idx = b.draw(40_000, torch.Generator().manual_seed(0)).numpy()
    labels = np.concatenate([real, added])[idx]
    assert abs((labels == 1).mean() - 0.5) < 0.01
    assert abs((idx[labels == 1] >= 100).mean() - 0.5) < 0.02
    assert set(idx) == set(range(105))


def test_same_seed_gives_the_same_class_sequence_whatever_is_added():
    real = np.array([0, 0, 1, 1, 1, 2])
    few, many = np.array([1]), np.array([1, 1, 1, 2, 2])
    seen = [np.concatenate([real, a])[Batches(real, a, 3, True).draw(500, torch.Generator().manual_seed(4))]
            for a in (np.array([], int), few, many)]
    assert (seen[0] == seen[1]).all() and (seen[0] == seen[2]).all()


def test_arm_a_batches_follow_class_sizes():
    idx = Batches(np.array([0] * 90 + [1] * 10), np.array([], int), 2, False).draw(20_000, torch.Generator().manual_seed(0))
    assert abs((idx >= 90).float().mean() - 0.1) < 0.01


def test_augmentation_never_flips_and_can_be_identity():
    cfg = copy.deepcopy(REAL_CFG["classifier"]["augmentation"])
    x = torch.rand(4, 3, 32, 32)
    still = cfg | {"rotation_degrees": 0, "shift_fraction": 0, "scale": [1, 1], "brightness": [1, 1],
                   "contrast": [1, 1], "saturation": [1, 1]}
    assert torch.allclose(augment(x, still, torch.Generator().manual_seed(0)), x, atol=1e-5)
    marked = torch.zeros(200, 3, 32, 32)
    marked[:, :, 4:14, 4:14] = 1                                    # bright top-left corner
    y = augment(marked, cfg, torch.Generator().manual_seed(0))
    assert (y[:, :, :16, :16].sum((1, 2, 3)) > y[:, :, :, 16:].sum((1, 2, 3))).all()
    assert (y[:, :, :16, :16].sum((1, 2, 3)) > y[:, :, 16:, :].sum((1, 2, 3))).all()
    assert float(y.min()) >= 0 and float(y.max()) <= 1
    with pytest.raises(ValueError, match="flips"):
        augment(x, cfg | {"flips": True}, torch.Generator())


def test_learning_rate_schedule():
    cfg = REAL_CFG["classifier"]
    assert learning_rate(0, cfg) == pytest.approx(0.1 / 500)
    assert learning_rate(500, cfg) == pytest.approx(0.1)
    assert learning_rate(9999, cfg) < 1e-6


def test_classifier_learns_and_is_reproducible():
    rng = np.random.default_rng(0)
    y = np.arange(60) % 3
    x = (rng.integers(0, 40, (60, 3, 32, 32)) + 180 * (np.arange(3)[None] == y[:, None])[:, :, None, None]).astype(np.uint8)
    cfg = tiny_config()["classifier"] | {"steps": 60, "batch_size": 24, "warmup_steps": 5}
    none = (x[:0], y[:0])
    a, b = (train_classifier(x, y, *none, 3, cfg, 0) for _ in range(2))
    probs, feats = predict(a, x)
    assert (probs.argmax(1) == y).mean() > 0.9 and feats.shape == (60, 8)
    assert (probs == predict(b, x)[0]).all()

# ---------------------------------------------------------------- generator


def test_real_generator_size():
    n = sum(p.numel() for p in new_unet(43, REAL_CFG["generator"]).parameters())
    assert 5.5e6 < n < 6.3e6


def test_class_sampling_follows_the_square_root():
    labels = np.array([0] * 100 + [1] * 4)
    w = image_weights(labels, 0.5)
    assert w[labels == 0].sum() / w[labels == 1].sum() == pytest.approx(5)


def test_ddim_schedule_ends_at_the_clean_image():
    steps = ddim_steps(REAL_CFG["generator"])
    assert len(steps) == 50 and steps[0][0] == 999 and steps[-1][0] == 0 and steps[-1][2] == 1.0
    assert all(a[2] == b[1] for a, b in zip(steps, steps[1:]))
    assert alphas_cumprod(REAL_CFG["generator"])[-1] < 1e-4


class Oracle(torch.nn.Module):
    """Predicts exactly the noise that separates x from a fixed image for each class."""
    n_classes = 2

    def __init__(self, cfg, targets):
        super().__init__()
        self.abar, self.targets = torch.as_tensor(alphas_cumprod(cfg)).float(), targets

    def forward(self, x, t, y):
        a = self.abar[t].view(-1, 1, 1, 1)
        return (x - a.sqrt() * self.targets[y]) / (1 - a).sqrt()


def test_sampler_recovers_the_target_and_guidance_extrapolates():
    cfg = REAL_CFG["generator"]
    targets = torch.stack([torch.full((3, 32, 32), v) for v in (0.4, -0.4, 0.0)])      # class 0, class 1, no class
    got = sample(Oracle(cfg, targets), 0, 3, cfg)
    assert np.abs(got.astype(int) - (0.6 + 1) * 127.5).max() <= 1                      # 0 + 1.5 * (0.4 - 0)
    got = sample(Oracle(cfg, targets), 1, 3, cfg | {"guidance_scale": 1.0})
    assert np.abs(got.astype(int) - (-0.4 + 1) * 127.5).max() <= 1


def test_generator_training_reduces_the_loss_and_teaches_every_label():
    """Whether samples match their label needs longer training: see scripts/check_generator.py."""
    x = np.random.default_rng(0).integers(0, 256, (12, 3, 32, 32), np.uint8)
    cfg = tiny_config()["generator"] | {"batch_size": 16, "learning_rate": 3e-3, "label_dropout": 0.3}
    torch.manual_seed(cfg["seed"])
    before = new_unet(3, cfg)
    losses = []
    model, _ = train_generator(x, np.arange(12) % 3, 3, cfg | {"steps": 60}, log=lambda m: losses.append(float(m.split()[3])))
    assert losses[-1] < 0.8                                          # predicting zero noise would give about 1
    moved = (model.cemb.weight - before.cemb.weight).abs().amax(1)
    assert len(moved) == 4 and (moved > 1e-4).all()                  # 3 classes and the "no class" label
    z, t = torch.zeros(4, 3, 32, 32), torch.full((4,), 10)
    out = model(z, t, torch.arange(4))
    assert all((out[i] != out[j]).any() for i in range(4) for j in range(i))


def test_weight_average_follows_the_decay():
    x, y = np.random.default_rng(0).integers(0, 256, (4, 3, 32, 32), np.uint8), np.array([0, 0, 1, 1])
    cfg = tiny_config()["generator"] | {"steps": 1}
    torch.manual_seed(cfg["seed"])
    start = new_unet(2, cfg).inp.weight.detach()
    last = train_generator(x, y, 2, cfg | {"ema_decay": 0.0})[0].inp.weight
    half = train_generator(x, y, 2, cfg | {"ema_decay": 0.5})[0].inp.weight
    assert torch.allclose(half, (start + last) / 2, atol=1e-7) and (last != start).any()


def test_samples_do_not_depend_on_batching():
    cfg = tiny_config()["generator"]
    model = new_unet(5, cfg | {"dropout": 0.0})
    a, b = sample(model, 1, 5, cfg, batch=5), sample(model, 1, 5, cfg, batch=2)
    assert np.abs(a.astype(int) - b.astype(int)).max() <= 1
    assert (sample(model, 2, 5, cfg) != a).any()


def test_steps_shrink_only_when_the_cap_is_exceeded():
    cfg = REAL_CFG["generator"]
    assert affordable_steps(0.5, cfg) == 30_000
    assert affordable_steps(0.9, cfg) == 20_000

# ---------------------------------------------------------------- selection


@pytest.mark.parametrize("errors", [[0.3] + [0] * 7, [0.4, 0.3, 0.35, 0, 0.01, 0.1, 0.05, 0.02], [0] * 8,
                                    [0.1] * 7 + [0.101]])
def test_allocation_uses_the_budget_and_respects_the_floor(errors):
    n = selection.allocate(errors, 2000, 100)
    assert sum(n) == 2000 and min(n) >= 100 and max(n) <= 1300
    above = [(e, k) for e, k in zip(errors, n) if k > 100]
    assert all((e1 > e2) <= (k1 >= k2) for e1, k1 in above for e2, k2 in above)


def test_allocation_examples():
    assert selection.allocate([0.3] + [0] * 7, 2000, 100) == [1300] + [100] * 7
    assert selection.allocate([0] * 8, 2000, 100) == [250] * 8
    assert selection.allocate([2, 1, 1], 10, 1) == [5, 3, 2]


def test_entropy_band_matches_the_protocol_ranks():
    entropy = np.random.default_rng(0).permutation(3500).astype(float)
    inside = selection.band(entropy, REAL_CFG["selection"]["entropy_band"])
    assert sorted(entropy[inside] + 1) == list(range(1751, 3151))


def test_ensemble_entropy_averages_before_taking_entropy():
    sure = np.array([[[1.0, 0.0]], [[0.0, 1.0]]])                    # two confident seeds that disagree
    assert selection.ensemble_entropy(sure)[0] == pytest.approx(np.log(2))


def test_draws_are_reproducible_and_differ_by_seed():
    a = selection.draw(range(100), 20, 1, "C", 0, 3)
    assert a == selection.draw(list(range(100))[::-1], 20, 1, "C", 0, 3) and len(set(a)) == 20
    assert a != selection.draw(range(100), 20, 1, "C", 1, 3)
    with pytest.raises(ValueError, match="only 5"):
        selection.draw(range(5), 6, 1)


def test_frozen_config_can_supply_any_allocation():
    selection.check_supply(REAL_CFG, 8)
    bad = copy.deepcopy(REAL_CFG)
    bad["selection"]["candidates_per_class"] = 1000                  # the gap in the original plan
    with pytest.raises(ValueError, match="cannot supply"):
        selection.check_supply(bad, 8)

# ---------------------------------------------------------------- evaluation and gates


def tracks(*correct):
    """Two classes with two tracks of 10 images each."""
    return [[i // 2, i % 2, k, 10] for i, k in enumerate(correct)]


def test_scores():
    s = evaluate.scores(tracks(10, 0, 10, 10), rare=[0])
    assert s["rare_accuracy"] == 50 and s["overall_accuracy"] == 75 and s["per_class"] == {"0": 50.0, "1": 100.0}


def test_bootstrap_resamples_whole_tracks_and_pairs_the_arms():
    runs = {"B": [tracks(10, 0, 10, 10)] * 3, "C": [tracks(10, 2, 10, 10)] * 3}
    r = evaluate.bootstrap(runs, [0], 4000, 0.95)
    assert r["arms"]["B"]["rare_accuracy"] == [0, 100]               # only whole tracks: 0, 50 or 100
    assert r["differences"]["C-B"]["rare_accuracy"] == pytest.approx([0, 20])
    assert r == evaluate.bootstrap(runs, [0], 4000, 0.95)
    with pytest.raises(ValueError, match="different images"):
        evaluate.bootstrap({"B": [tracks(1, 1, 1, 1)], "C": [[[0, 0, 1, 9]] * 4]}, [0], 10, 0.95)


def test_nearest_finds_exact_copies():
    ref = np.random.default_rng(0).normal(size=(50, 8))
    d, at = evaluate.nearest(ref[[7, 31]] + [[0], [0.1]], ref, chunk=1)
    assert list(at) == [7, 31] and d[0] < 1e-6 and d[1] == pytest.approx(0.1 * 8 ** 0.5)


def runs_at(rare, overall=(95, 95, 95)):
    return [{"rare_accuracy": r, "overall_accuracy": o} for r, o in zip(rare, overall)]


RULE = REAL_CFG["gates"]


def test_gate1():
    assert evaluate.gate1(runs_at([80, 80, 80]), runs_at([85, 85, 85]), RULE)["decision"] == "GO"
    assert evaluate.gate1(runs_at([80, 80, 80]), runs_at([84, 85, 85]), RULE)["decision"] == "NO_GO"


def test_gate2():
    good, bad = {str(i): 0.8 if i < 6 else 0.1 for i in range(8)}, {str(i): 0.8 if i < 5 else 0.1 for i in range(8)}
    assert evaluate.gate2(good, 0.30, RULE)["decision"] == "PASS"
    assert evaluate.gate2(bad, 0.30, RULE)["fix"] == "recognition"
    assert evaluate.gate2(good, 0.31, RULE)["fix"] == "copying"
    assert evaluate.gate2(bad, 0.31, RULE)["fix"] == "copying"


@pytest.mark.parametrize("c, overall, spread, want", [
    ([82, 82, 82], 95, 0.1, "GO"),
    ([90, 90, 80], 95, 0.1, "STOP"),                                 # not ahead in every seed
    ([85, 85, 81], 95, 0.1, "STOP"),                                 # ahead in every seed, but under 2 in one
    ([81.9, 81.9, 81.9], 95, 0.2, "PIVOT"),
    ([85, 85, 85], 94.4, 0.1, "STOP"),                               # overall accuracy falls too far
])
def test_gate3(c, overall, spread, want):
    runs = {"B": runs_at([80] * 3), "C": runs_at(c, [overall] * 3), "D": runs_at([80] * 3)}
    assert evaluate.gate3(runs, {"1": 1.0, "3": 1.0 - spread}, RULE)["decision"] == want


def test_config_gates_match_the_frozen_protocol():
    assert RULE == {"room_points": 5, "recognised_fraction": 0.8, "recognised_classes": 6, "max_copied_fraction": 0.3,
                    "gain_points": 2, "max_overall_drop_points": 0.5, "pivot_spread_points": 20}


def test_results_are_never_overwritten(tmp_path):
    write_new(tmp_path / "r.json", {"a": 1})
    with pytest.raises(FileExistsError):
        write_new(tmp_path / "r.json", {"a": 2})
    assert json.loads((tmp_path / "r.json").read_text()) == {"a": 1}
