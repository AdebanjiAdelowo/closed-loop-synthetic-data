"""Every stage and every arm, end to end, on made-up images. Accuracies here mean nothing."""

import json

import numpy as np
import pytest
import torch

from clsd.pipeline import Run
from clsd.record import read

torch.set_num_threads(2)


def set_gate(run, name, **values):
    """Force a gate's outcome: a tiny model cannot pass one honestly."""
    path = run.result(name)
    path.write_text(json.dumps(read(path) | values))


@pytest.fixture
def run(tiny, out):
    return Run(out, tiny[2], log=lambda *_: None)


def test_all_arms_end_to_end(run):
    cfg, rare = run.cfg, run.data.rare
    for arm in ("A", "B", "E"):
        for seed in (0, 1, 2):
            r = run.train_arm(arm, seed)
            assert r["n_added"] == (12 if arm == "E" else 0) and ("feedback" in r) == (arm == "B")
    with pytest.raises(FileNotFoundError):
        run.train_arm("C", 0)                                        # nothing selected yet
    run.gate1()
    run.time_generator(steps=2)
    assert "decision" not in run.time_classifier(steps=2)            # timing never scores a model
    set_gate(run, "generator_timing", steps=4)                       # a tiny run is below 1,000 steps
    set_gate(run, "gate1", decision="NO_GO")
    with pytest.raises(RuntimeError, match="needs GO"):
        run.train_generator()
    set_gate(run, "gate1", decision="GO")
    run.train_generator()
    run.sample_candidates()
    run.train_audit()
    g2 = run.gate2()
    assert g2["n_reference"] == len(rare) * 4 * 3 and len(g2["closest_pairs"]["feature"]) == 5
    assert all(p["train_image"] in {run.data.frames[i].path for i in run.data.pool("train")}
               for p in g2["closest_pairs"]["feature"])
    set_gate(run, "gate2", decision="PASS", fix=None)
    with pytest.raises(FileNotFoundError):
        run.select()                                                 # a person has not looked yet
    run.visual(True, "made-up images", "test")
    chosen = run.select()
    assert sum(chosen["budget"].values()) == 12 and min(chosen["budget"].values()) >= 3
    for arm in ("C", "D"):
        for seed in (0, 1, 2):
            assert run.train_arm(arm, seed)["n_added"] == 12
    _, labels = run.synthetic("C", 0)
    assert np.bincount(labels)[rare].tolist() == [6, 6]
    _, labels = run.synthetic("D", 1)
    assert {str(c): int((labels == c).sum()) for c in rare} == chosen["budget"]
    final = run.gate3()
    assert final["decision"] in ("GO", "PIVOT", "STOP") and "D-C" in final["bootstrap"]["differences"]

    for path in (run.out / "results").glob("*.json"):
        p = read(path)["provenance"]
        assert p["config"] == cfg and p["split_sha256"] == run.data.split_hash
        assert p["git_commit"] and p["versions"]["torch"] and "seed" in p
    with pytest.raises(FileExistsError):
        run.train_arm("A", 0)                                        # no reruns


def prepare_gate2(run, **gate2):
    """Skip to a finished Gate 2 without training every arm."""
    run.train_arm("B", 0)
    base = read(run.result("classifier_B_0"))
    for name, extra in (("gate1", {"decision": "GO"}), ("generator_timing", {"steps": 4}), ("gate2", gate2)):
        run.result(name).write_text(json.dumps(base | extra))


def test_only_the_prescribed_fix_is_allowed(run):
    prepare_gate2(run, decision="FAIL", fix="recognition")
    run.train_generator()
    run.visual(True, "fine", "test")
    with pytest.raises(RuntimeError, match="has not passed"):
        run.select()
    with pytest.raises(RuntimeError, match="does not call for"):
        run.train_generator("copying")
    assert run.sample_candidates("recognition")["generator"]["guidance_scale"] == 3.0


def test_a_visual_failure_fails_the_gate_and_calls_for_the_copying_fix(run):
    prepare_gate2(run, decision="PASS", fix=None)
    run.visual(False, "same photo", "test")
    with pytest.raises(RuntimeError, match="has not passed"):
        run.select()
    g = run.train_generator("copying")["generator"]
    assert g["steps"] == 2 and g["dropout"] == 0.3


def test_a_diverged_run_is_recorded_and_raised(run, monkeypatch):
    def diverge(*a, **k):
        raise FloatingPointError("classifier loss is not finite at step 3")
    monkeypatch.setattr("clsd.pipeline.train_classifier", diverge)
    with pytest.raises(FloatingPointError):
        run.train_arm("B", 1)
    assert "not finite" in read(run.result("classifier_B_1_FAILED"))["error"]
    monkeypatch.undo()
    with pytest.raises(FileExistsError, match="FAILED"):             # and it blocks a quiet retry
        run.train_arm("B", 1)


def test_split_and_config_must_agree(tiny, out):
    cfg = json.loads(json.dumps(tiny[2]))
    cfg["split"]["rare_train_tracks"] += 1
    with pytest.raises(ValueError, match="different config"):
        Run(out, cfg)
