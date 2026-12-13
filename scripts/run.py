"""Run one stage of the pilot (stages and gates: src/clsd/pipeline.py).

    PYTHONPATH=src uv run python scripts/run.py prepare --images data/GTSRB/Final_Training/Images
    PYTHONPATH=src uv run python scripts/run.py arm --arm B --seed 0 --device cuda
"""

import argparse
import json
from pathlib import Path

from clsd.images import load_folder, save_data
from clsd.pipeline import ARMS, Run

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("stage", choices=["prepare", "arm", "audit", "gate1", "time-classifier", "time-generator", "generator", "candidates",
                                  "gate2", "visual", "select", "gate3", "hours"])
ap.add_argument("--out", type=Path, default=Path("outputs"))
ap.add_argument("--config", type=Path, default=Path("configs/pilot.json"))
ap.add_argument("--device", default="cpu")
ap.add_argument("--images", type=Path, help="prepare: the Final_Training/Images folder")
ap.add_argument("--arm", choices=ARMS)
ap.add_argument("--seed", type=int)
ap.add_argument("--fix", choices=["recognition", "copying"], help="the single Gate 2 fix attempt")
ap.add_argument("--verdict", choices=["pass", "fail"], help="visual: a person's verdict")
ap.add_argument("--reason", default="")
ap.add_argument("--reviewer", default="")
args = ap.parse_args()
cfg = json.loads(args.config.read_text())

if args.stage == "prepare":
    if args.images is None:
        ap.error("prepare needs --images")
    target = args.out / "data.npz"
    if target.exists():
        raise SystemExit(f"{target} exists")
    data = load_folder(args.images, json.loads((args.out / "split.json").read_text()))
    save_data(target, data)
    print(f"wrote {target}: {len(data.images)} images, split {data.split_hash}")
    raise SystemExit

run = Run(args.out, cfg, args.device)
if args.stage == "arm":
    if args.arm is None or args.seed is None:
        ap.error("arm needs --arm and --seed")
    run.train_arm(args.arm, args.seed)
elif args.stage == "visual":
    if args.verdict is None:
        ap.error("visual needs --verdict, --reason and --reviewer")
    run.visual(args.verdict == "pass", args.reason, args.reviewer, args.fix)
elif args.stage in ("generator", "candidates", "gate2", "select"):
    {"generator": run.train_generator, "candidates": run.sample_candidates, "gate2": run.gate2,
     "select": run.select}[args.stage](args.fix)
elif args.stage != "hours":
    {"audit": run.train_audit, "gate1": run.gate1, "time-classifier": run.time_classifier,
     "time-generator": run.time_generator, "gate3": run.gate3}[args.stage]()
if (run.out / "results").exists():
    print(f"GPU hours recorded so far: {run.gpu_hours():.2f}")
