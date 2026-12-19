"""Apply the Gate 3 rule, as ruled on 2026-12-19, to the saved results of the Gate 3 job. No data or GPU needed.

    PYTHONPATH=src uv run python scripts/rule_gate3.py

The job's own gate3.json used an earlier reading (ahead in every seed) and is kept unchanged. This writes
results/gate3/gate3_ruled.json, with the hash of every file it read.
"""

import hashlib
import json
from pathlib import Path

from clsd import evaluate
from clsd.record import commit, write_new

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
sources = {"B": "gate1-repeat", "C": "gate3", "D": "gate3"}
cfg = json.loads((RES / "gate3/classifier_C_0.json").read_text())["provenance"]["config"]
read, runs = {}, {}


def load(path):
    raw = path.read_bytes()
    read[str(path.relative_to(ROOT))] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw)


for arm, folder in sources.items():
    runs[arm] = []
    for seed in cfg["classifier"]["seeds"]:
        record = load(RES / folder / f"classifier_{arm}_{seed}.json")
        if record["provenance"]["config"]["gates"] != cfg["gates"]:
            raise SystemExit(f"{arm} {seed} was run with different gate settings")
        runs[arm].append(record["decision"])
recognised = load(RES / "gate2-fix/gate2_copying.json")["recognised"]
job = load(RES / "gate3/gate3.json")
ruled = evaluate.gate3(runs, recognised, cfg["gates"])
write_new(RES / "gate3/gate3_ruled.json", {
    "stage": "gate3_ruled", **ruled,
    "rule": "GO if C or D beats B by at least gain_points on average and in every seed, and overall accuracy "
            "falls by at most max_overall_drop_points (protocol 5.3, ruled on 2026-12-19)",
    "job_decision": job["decision"], "gates": cfg["gates"], "inputs_sha256": read, "git_commit": commit()})
print("job decision:", job["decision"], "| ruled decision:", ruled["decision"])
for arm, a in ruled["arms"].items():
    print(arm, [round(g, 2) for g in a["gain_per_seed"]], "mean %.2f" % a["mean_gain"], "passes", a["passes"])
