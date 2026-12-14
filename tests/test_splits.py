import copy
import json
from pathlib import Path

import pytest

from clsd.data import parse_names, scan
from clsd.splits import (POOLS, check_split, find_content_leaks, frames_in, make_split,
                         training_frames)

CFG = json.loads((Path(__file__).parents[1] / "configs/pilot.json").read_text())


def names(n_tracks=lambda c: 7 if c % 3 == 0 else 25, n_frames=30):
    return [f"{c:05d}/{t:05d}_{i:05d}.ppm"
            for c in range(43) for t in range(n_tracks(c)) for i in range(n_frames)]


@pytest.fixture(scope="module")
def frames():
    return parse_names(names())


@pytest.fixture(scope="module")
def split(frames):
    return make_split(frames, CFG["split"])


def test_no_track_crosses_pools_and_none_is_lost(frames, split):
    used = [f.track for p in POOLS for f in frames_in(frames, split, p)]
    assert len(used) == len(frames)
    sets = [{f.track for f in frames_in(frames, split, p)} for p in POOLS]
    assert all(a.isdisjoint(b) for i, a in enumerate(sets) for b in sets[i + 1:])


def test_same_track_number_in_two_classes_is_two_tracks(frames):
    assert len({f.track for f in frames if f.track_id == 0}) == 43


def test_rare_class_counts(split):
    assert len(split["rare_classes"]) == 8
    for c in split["rare_classes"]:
        n = {p: sum(k == c for k, _ in split["tracks"][p]) for p in POOLS}
        assert n == {"train": 1, "feedback": 4, "decision": 4, "hidden": 16}


def test_every_class_is_trained_steered_and_judged(split):
    for pool in ("train", "feedback", "decision"):
        assert {c for c, _ in split["tracks"][pool]} == set(range(43))


def test_split_ignores_input_order_and_depends_on_seed(frames, split):
    assert make_split(frames[::-1], CFG["split"]) == split
    assert make_split(frames, CFG["split"] | {"seed": 1}) != split


def test_gate_1_change_keeps_held_out_tracks(frames):
    first, repeat = (make_split(frames, CFG["split"] | {"rare_train_tracks": n}) for n in (2, 1))
    assert repeat["rare_classes"] == first["rare_classes"]
    for pool in ("feedback", "decision"):
        assert repeat["tracks"][pool] == first["tracks"][pool]
    moved = [t for t in first["tracks"]["train"] if t not in repeat["tracks"]["train"]]
    assert [c for c, _ in moved] == first["rare_classes"]
    assert sorted(first["tracks"]["hidden"] + moved) == sorted(repeat["tracks"]["hidden"])


@pytest.mark.parametrize("who", ["A", "B", "C", "D", "E", "generator", "audit"])
def test_nothing_trains_on_held_out_tracks(frames, split, who):
    held_out = {tuple(t) for p in ("feedback", "decision") for t in split["tracks"][p]}
    hidden = {tuple(t) for t in split["tracks"]["hidden"]}
    used = {f.track for f in training_frames(frames, split, who, CFG)}
    assert used.isdisjoint(held_out)
    assert bool(used & hidden) == (who in ("E", "audit"))


def test_real_ceiling_is_on_budget_and_even(frames, split):
    base = {f for f in training_frames(frames, split, "A", CFG)}
    extra = [f for f in training_frames(frames, split, "E", CFG) if f not in base]
    assert len(extra) == len(set(extra)) == 2000
    assert {sum(f.class_id == c for f in extra) for c in split["rare_classes"]} == {250}


def test_unknown_consumer_is_rejected(frames, split):
    with pytest.raises(ValueError, match="unknown consumer"):
        training_frames(frames, split, "decision", CFG)


def test_checker_catches_a_planted_leak(frames, split):
    bad = copy.deepcopy(split)
    bad["tracks"]["train"].append(bad["tracks"]["decision"][0])
    with pytest.raises(ValueError, match="track leakage"):
        check_split(frames, bad)


def test_checker_catches_a_missing_track(frames, split):
    bad = copy.deepcopy(split)
    bad["tracks"]["train"].pop()
    with pytest.raises(ValueError, match="does not cover"):
        check_split(frames, bad)


@pytest.mark.parametrize("bad, message", [
    (["GTSRB/Final_Test/Images/00001.ppm"], "official test"),
    (["00001/weird.ppm"], "unexpected"),
    (["a/00001/00000_00000.ppm", "b/00001/00000_00000.ppm"], "duplicate"),
])
def test_bad_names_are_rejected(bad, message):
    with pytest.raises(ValueError, match=message):
        parse_names(bad)


def test_missing_class_is_rejected(frames):
    with pytest.raises(ValueError, match="expected classes"):
        make_split([f for f in frames if f.class_id != 5], CFG["split"])


def test_identical_images_across_pools_are_found(tmp_path):
    for name in names(n_frames=1):
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(name)
    frames = scan(tmp_path)
    split = make_split(frames, CFG["split"])
    assert find_content_leaks(tmp_path, frames, split) == []
    a, b = (frames_in(frames, split, p)[0].path for p in ("train", "decision"))
    (tmp_path / a).write_bytes((tmp_path / b).read_bytes())
    assert len(find_content_leaks(tmp_path, frames, split)) == 1
