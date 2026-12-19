"""The Kaggle launcher, run as two jobs in a row on made-up images: no network and no GPU."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import tiny_config

ROOT = Path(__file__).parents[1]


@pytest.fixture
def job(tiny, tmp_path):
    cfg = tiny_config()
    cfg["gates"].update(room_points=-100, recognised_classes=0,    # untrained networks: Gates 1 and 2 have to
                        max_copied_fraction=1.0)                   # pass here for the later stages to run
    zipped = tmp_path / "zip/GTSRB/Final_Training/Images"
    shutil.copytree(tiny[0], zipped)
    archive = shutil.make_archive(str(tmp_path / "gtsrb"), "zip", tmp_path / "zip")
    split = tiny[1].split

    def start(name, stages, earlier=None):
        inputs = tmp_path / name / "input"
        code = inputs / "code-dataset/code"
        shutil.copytree(ROOT / "src", code / "src", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copytree(ROOT / "scripts", code / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
        (code / "configs").mkdir()
        (code / "configs/pilot.json").write_text(json.dumps(cfg))
        plan = {"archive": Path(archive).as_uri(), "config": "configs/pilot.json", "device": "cpu", "commit": "test",
                "expected_rare_classes": split["rare_classes"],
                "expected_tracks": {p: len(t) for p, t in split["tracks"].items()},
                "stages": stages, "keep_images": False}
        if earlier:
            plan["earlier_jobs"] = ["first"]
            shutil.copytree(earlier, inputs / "clsd-first/outputs")
        (inputs / "code-dataset/plan.json").write_text(json.dumps(plan))
        dirs = {k: str(tmp_path / name / v) for k, v in
                (("CLSD_INPUT", "input"), ("CLSD_WORK", "work"), ("CLSD_TMP", "tmp"))}
        (tmp_path / name / "tmp").mkdir()
        done = subprocess.run([sys.executable, str(ROOT / "kaggle/kernel.py")], env=os.environ | dirs,
                              capture_output=True, text=True)
        return done, tmp_path / name / "work/outputs"
    return start


def test_gate_2_job_uses_the_earlier_gate_1_result(job):
    arms = [["arm", "--arm", a, "--seed", s] for a in "ABE" for s in "012"]
    done, first = job("first", [*arms, ["gate1"]])
    assert done.returncode == 0, done.stderr
    stages = json.loads((ROOT / "kaggle/plans/gate2.json").read_text())["stages"]

    done, out = job("second", stages, first)
    assert done.returncode == 0, done.stderr
    assert (out / "results/gate1.json").read_bytes() == (first / "results/gate1.json").read_bytes()
    assert (out / "models/classifier_B_0.pt").exists()       # needed later to choose arm D's images
    assert json.loads((out / "results/gate2.json").read_text())["decision"] in ("PASS", "FAIL")
    assert (out / "figures/closest_feature.png").exists() and (out / "candidates/candidates.npz").exists()
    assert not (out / "data.npz").exists()

    stages_fix = json.loads((ROOT / "kaggle/plans/gate2-fix.json").read_text())["stages"]
    done, fixed = job("fix", stages_fix, out)
    assert done.returncode == 0, done.stderr
    g = json.loads((fixed / "results/generator_copying.json").read_text())["generator"]
    assert (g["steps"], g["dropout"], g["guidance_scale"]) == (2, 0.3, 1.5)          # half of the 4 tiny steps
    assert json.loads((fixed / "results/visual.json").read_text())["passed"] is False
    assert (fixed / "results/gate2.json").read_bytes() == (out / "results/gate2.json").read_bytes()
    assert (fixed / "results/gate2_copying.json").exists() and (fixed / "figures/closest_feature_copying.png").exists()

    stages_3 = json.loads((ROOT / "kaggle/plans/gate3.json").read_text())["stages"]
    done, last = job("gate3", stages_3, fixed)
    assert done.returncode == 0, done.stderr
    assert json.loads((last / "results/visual_copying.json").read_text())["passed"] is True
    assert json.loads((last / "results/selection.json").read_text())["fix"] == "copying"
    assert {json.loads((last / f"results/classifier_{a}_{s}.json").read_text())["n_added"]
            for a in "CD" for s in "012"} == {12}
    assert json.loads((last / "results/gate3.json").read_text())["decision"] in ("GO", "PIVOT", "STOP")

    other = json.loads((first / "split.json").read_text())
    other["tracks"]["train"].pop()
    (first / "split.json").write_text(json.dumps(other))
    done, out = job("third", stages, first)
    assert done.returncode != 0 and "differs from this job's split" in done.stderr
    assert not (out / "results").exists()
