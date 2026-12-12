"""Index GTSRB, write the track-level split and check it for leakage.

    uv run python scripts/make_splits.py --images data/GTSRB/Final_Training/Images
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from clsd.data import scan
from clsd.splits import POOLS, find_content_leaks, fingerprint, frames_in, make_split

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--images", type=Path, required=True)
ap.add_argument("--config", type=Path, default=Path("configs/pilot.json"))
ap.add_argument("--out", type=Path, default=Path("outputs/split.json"))
args = ap.parse_args()

cfg = json.loads(args.config.read_text())
frames = scan(args.images)
split = make_split(frames, cfg["split"])
leaks = find_content_leaks(args.images, frames, split)
if leaks:
    raise SystemExit(f"{len(leaks)} identical images cross pools, for example {leaks[0]}")

lengths = Counter(Counter(f.track for f in frames).values())
split["config"] = cfg["split"]
split["frames_sha256"] = fingerprint([f.path for f in frames])
args.out.parent.mkdir(parents=True, exist_ok=True)
args.out.write_text(json.dumps(split, indent=1) + "\n")

print(f"{len(frames)} images; tracks by length: {dict(lengths)}")
print("rare classes:", split["rare_classes"])
for pool in POOLS:
    print(f"{pool:9s}{len(split['tracks'][pool]):6d} tracks{len(frames_in(frames, split, pool)):8d} images")
print("wrote", args.out)
