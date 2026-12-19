"""Print the results tables of docs/REPORT.md from the saved result files. No data or GPU needed.

    PYTHONPATH=src uv run python scripts/report_tables.py
"""

import json
from pathlib import Path

RES = Path(__file__).resolve().parents[1] / "results"
RARE = [1, 3, 8, 12, 17, 18, 33, 38]


def load(folder, name):
    return json.loads((RES / folder / f"{name}.json").read_text())


def run(folder, arm, seed):
    return load("gate3" if arm in "CD" else folder, f"classifier_{arm}_{seed}")["decision"]


def tables(folder, arms, boot, title):
    print(f"\n{title} (`results/{folder}/`)\n")
    print("| Arm | Seed 0 | Seed 1 | Seed 2 | Mean | 95% interval | Overall: seeds | Overall mean |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for a in arms:
        r = [run(folder, a, s) for s in range(3)]
        lo, hi = boot["arms"][a]["rare_accuracy"]
        o = [x["overall_accuracy"] for x in r]
        print(f"| {a} | " + " | ".join(f"{x['rare_accuracy']:.2f}" for x in r)
              + f" | {sum(x['rare_accuracy'] for x in r) / 3:.2f} | {lo:.2f} to {hi:.2f} | "
              + ", ".join(f"{v:.2f}" for v in o) + f" | {sum(o) / 3:.2f} |")
    print("\n| Rare class | " + " | ".join(arms) + " |\n|---|" + "---:|" * len(arms))
    for c in RARE:
        print(f"| {c} | " + " | ".join(f"{sum(run(folder, a, s)['per_class'][str(c)] for s in range(3)) / 3:.1f}"
                                        for a in arms) + " |")


g1, g1r, g3 = load("gate1", "gate1"), load("gate1-repeat", "gate1"), load("gate3", "gate3")
tables("gate1", "ABE", g1["bootstrap"], "First setting, two training tracks per rare class")
tables("gate1-repeat", "ABCDE", g3["bootstrap"], "Second setting, one training track per rare class")
print("\n| Difference | Seed 0 | Seed 1 | Seed 2 | Mean | 95% interval |\n|---|---:|---:|---:|---:|---:|")
for folder, boot, pair in [("gate1", g1["bootstrap"], "E-B"), ("gate1-repeat", g3["bootstrap"], "E-B"),
                           ("gate1-repeat", g3["bootstrap"], "C-B"), ("gate1-repeat", g3["bootstrap"], "D-B"),
                           ("gate1-repeat", g3["bootstrap"], "D-C")]:
    x, y = pair.split("-")
    d = [run(folder, x, s)["rare_accuracy"] - run(folder, y, s)["rare_accuracy"] for s in range(3)]
    lo, hi = boot["differences"][pair]["rare_accuracy"]
    tag = "first" if folder == "gate1" else "second"
    print(f"| {x} minus {y} ({tag} setting) | " + " | ".join(f"{v:+.2f}" for v in d)
          + f" | {sum(d) / 3:+.2f} | {lo:+.2f} to {hi:+.2f} |")
print("\n| Rare class | Recognised, first | Too close, first | Recognised, fixed | Too close, fixed | D budget |")
print("|---|---:|---:|---:|---:|---:|")
a, b, sel = load("gate2", "gate2"), load("gate2-fix", "gate2_copying"), load("gate3", "selection")
for c in map(str, RARE):
    print(f"| {c} | {100 * a['recognised'][c]:.1f}% | {100 * a['copied_per_class'][c]:.1f}% | "
          f"{100 * b['recognised'][c]:.1f}% | {100 * b['copied_per_class'][c]:.1f}% | {sel['budget'][c]} |")
print(f"| All | | {100 * a['copied_fraction']:.1f}% | | {100 * b['copied_fraction']:.1f}% | "
      f"{sum(sel['budget'].values())} |")
