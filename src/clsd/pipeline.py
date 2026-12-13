"""The pilot's stages. Each reads earlier outputs, writes one result file and respects the gates.

Layout of the output folder: data.npz, models/, candidates/, figures/ and results/*.json.
`fix` is None for the first generator, or "recognition" / "copying" for the single attempt allowed at Gate 2.
"""

import copy
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from clsd import evaluate, selection
from clsd.classifier import ResNet20, predict, train_classifier
from clsd.generator import affordable_steps, new_unet, sample, train_generator
from clsd.images import load_data
from clsd.record import provenance, read, write_new

ARMS = ("A", "B", "C", "D", "E")


class Run:
    def __init__(self, out, cfg, device="cpu", log=print):
        self.out, self.cfg, self.device, self.log = Path(out), cfg, device, log
        self.data = load_data(self.out / "data.npz")
        selection.check_supply(cfg, len(self.data.rare))
        if self.data.split["config"] != cfg["split"]:
            raise ValueError("the split was made with a different config")
        self.n_classes = cfg["split"]["n_classes"]

    # ------------------------------------------------------------------ files

    def path(self, kind, name):
        p = self.out / kind / name
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def result(self, name):
        return self.path("results", name + ".json")

    def save(self, name, body, seed, started):
        seconds = round(time.time() - started, 1)
        record = {"stage": name, **body, "seconds": seconds,
                  "gpu_seconds": seconds if torch.device(self.device).type == "cuda" else 0.0,
                  "provenance": provenance(self.cfg, self.data.split_hash, seed, self.device)}
        write_new(self.result(name), record)
        self.log(f"{name}: wrote results after {seconds:.0f}s")
        return record

    def load_result(self, name):
        record = read(self.result(name))
        if record["provenance"]["split_sha256"] != self.data.split_hash:
            raise ValueError(f"{name} was made with a different split")
        return record

    def guarded(self, name, seed, work):
        """Run a training job. A failure is recorded under its own name and raised, never retried."""
        for done in (name, f"{name}_FAILED"):
            if self.result(done).exists():
                raise FileExistsError(f"{done} already has a result")
        started = time.time()
        try:
            body = work()
        except FloatingPointError as e:
            self.save(f"{name}_FAILED", {"error": str(e)}, seed, started)
            raise
        return self.save(name, body, seed, started)

    # ------------------------------------------------------------------ classifiers

    def classifier(self, name):
        model = ResNet20(self.n_classes, self.cfg["classifier"]["widths"])
        model.load_state_dict(torch.load(self.path("models", name + ".pt"), map_location="cpu", weights_only=True))
        return model.to(self.device).eval()

    def synthetic(self, arm, seed):
        """(images, labels) chosen for arm C or D. Exists only after Gate 2 has passed."""
        chosen = self.load_result("selection")
        rows = chosen["arms"][arm][str(seed)]
        with np.load(self.path("candidates", f"candidates{_tag(chosen['fix'])}.npz")) as z:
            pool = {int(c): z[f"class_{c}"] for c in self.data.rare}
        images = np.concatenate([pool[c][rows[str(c)]] for c in self.data.rare])
        return images, np.concatenate([np.full(len(rows[str(c)]), c) for c in self.data.rare])

    def train_arm(self, arm, seed):
        """Train one arm with one seed and score it on decision. Arm B is also scored on feedback."""
        if arm not in ARMS or seed not in self.cfg["classifier"]["seeds"]:
            raise ValueError(f"unknown arm or seed: {arm} {seed}")
        d, name = self.data, f"classifier_{arm}_{seed}"

        def work():
            real, added = d.training(arm, self.cfg)
            x_add, y_add = d.images[added], d.labels[added]
            if arm in ("C", "D"):
                x_add, y_add = self.synthetic(arm, seed)
            model = train_classifier(d.images[real], d.labels[real], x_add, y_add, self.n_classes,
                                     self.cfg["classifier"], seed, self.device, balanced=arm != "A",
                                     augmented=arm != "A", log=self.log)
            torch.save(model.state_dict(), self.path("models", name + ".pt"))
            body = {"arm": arm, "n_real": len(real), "n_added": len(x_add)}
            for pool in ("decision", "feedback") if arm == "B" else ("decision",):
                rows = d.pool(pool)
                tracks = evaluate.by_track(d, rows, predict(model, d.images[rows], self.device)[0].argmax(1))
                body[pool] = {**evaluate.scores(tracks, d.rare), "tracks": tracks}
            return body
        return self.guarded(name, seed, work)

    def train_audit(self):
        """Audit classifier: train plus all of hidden. It judges images and never selects any."""
        d, c = self.data, self.cfg["classifier"]

        def work():
            rows = np.sort(np.concatenate(d.training("audit", self.cfg)))
            model = train_classifier(d.images[rows], d.labels[rows], d.images[:0], d.labels[:0], self.n_classes, c,
                                     c["audit_seed"], self.device, log=self.log)
            torch.save(model.state_dict(), self.path("models", "audit.pt"))
            held = d.pool("feedback", rare_only=True)
            right = predict(model, d.images[held], self.device)[0].argmax(1) == d.labels[held]
            return {"n_real": len(rows), "rare_feedback_accuracy": float(100 * right.mean())}
        return self.guarded("audit", c["audit_seed"], work)

    def runs(self, arm):
        return [self.load_result(f"classifier_{arm}_{s}")["decision"] for s in self.cfg["classifier"]["seeds"]]

    def compare(self, arms):
        b = self.cfg["bootstrap"]
        return evaluate.bootstrap({a: [r["tracks"] for r in self.runs(a)] for a in arms}, self.data.rare,
                                  b["resamples"], b["interval"])

    # ------------------------------------------------------------------ gates and generator

    def gate1(self):
        started = time.time()
        body = evaluate.gate1(self.runs("B"), self.runs("E"), self.cfg["gates"])
        return self.save("gate1", {**body, "bootstrap": self.compare(("A", "B", "E"))}, None, started)

    def require(self, name, decision):
        found = self.load_result(name)["decision"]
        if found != decision:
            raise RuntimeError(f"{name} is {found}; this stage needs {decision}")

    def time_generator(self, steps=200):
        g, started = self.cfg["generator"], time.time()
        rows, _ = self.data.training("generator", self.cfg)
        _, per_step = train_generator(self.data.images[rows], self.data.labels[rows], self.n_classes, g, self.device,
                                      steps=steps)
        return self.save("generator_timing", {"timed_steps": steps, "seconds_per_step": per_step,
                                              "steps": affordable_steps(per_step, g)}, g["seed"], started)

    def time_classifier(self, steps=200):
        """Seconds per step of an arm B run. The model is thrown away without being scored."""
        c, (rows, _) = self.cfg["classifier"], self.data.training("B", self.cfg)
        started = time.time()
        train_classifier(self.data.images[rows], self.data.labels[rows], self.data.images[:0], self.data.labels[:0],
                         self.n_classes, c | {"steps": steps}, 0, self.device)
        return self.save("classifier_timing", {"timed_steps": steps,
                                               "seconds_per_step": (time.time() - started) / steps}, 0, started)

    def generator_config(self, fix):
        g, rules = copy.deepcopy(self.cfg["generator"]), self.cfg["gate2_fix"]
        g["steps"] = self.load_result("generator_timing")["steps"]
        if fix == "recognition":
            g["guidance_scale"] = rules["recognition"]["guidance_scale"]
        elif fix == "copying":
            g["steps"] = int(g["steps"] * rules["copying"]["steps_factor"])
            g["dropout"] = rules["copying"]["dropout"]
        elif fix is not None:
            raise ValueError(f"unknown fix {fix!r}")
        if g["steps"] < 1:
            raise RuntimeError("no generator step fits the GPU-hour cap")
        return g

    def check_fix(self, fix):
        """Gate 1 must be GO, and a fix must be the one that the first Gate 2 result calls for."""
        self.require("gate1", "GO")
        if fix is not None:
            first = self.verdict(None)
            if first["decision"] == "PASS" or first["fix"] != fix:
                raise RuntimeError(f"Gate 2 does not call for the {fix} fix")

    def train_generator(self, fix=None):
        self.check_fix(fix)
        if fix == "recognition":
            raise RuntimeError("the recognition fix keeps the first generator; only sample again")
        g, name = self.generator_config(fix), f"generator{_tag(fix)}"

        def work():
            rows, added = self.data.training("generator", self.cfg)
            assert len(added) == 0
            model, per_step = train_generator(self.data.images[rows], self.data.labels[rows], self.n_classes, g,
                                              self.device, log=self.log)
            torch.save(model.state_dict(), self.path("models", name + ".pt"))
            return {"generator": g, "n_real": len(rows), "seconds_per_step": per_step}
        return self.guarded(name, g["seed"], work)

    def sample_candidates(self, fix=None):
        self.check_fix(fix)
        g, started, name = self.generator_config(fix), time.time(), f"candidates{_tag(fix)}"
        if self.result(name).exists():
            raise FileExistsError(f"{name} already has a result")
        model = new_unet(self.n_classes, g)
        weights = "generator" + ("_copying" if fix == "copying" else "")
        model.load_state_dict(torch.load(self.path("models", weights + ".pt"), map_location="cpu", weights_only=True))
        model = model.to(self.device)
        n = self.cfg["selection"]["candidates_per_class"]
        pool = {f"class_{c}": sample(model, c, n, g, self.device) for c in self.data.rare}
        np.savez(self.path("candidates", name + ".npz"), **pool)
        for c in self.data.rare:
            save_grid(self.path("figures", f"{name}_class_{c:02d}.png"), pool[f"class_{c}"][:64], 8)
        return self.save(name, {"generator": g, "per_class": n}, g["seed"], started)

    def candidates(self, fix):
        with np.load(self.path("candidates", f"candidates{_tag(fix)}.npz")) as z:
            return {int(c): z[f"class_{c}"] for c in self.data.rare}

    def gate2(self, fix=None):
        """Numerical part of Gate 2. The visual check is recorded by `visual`."""
        d, rule, started = self.data, self.cfg["copying"], time.time()
        audit, pool = self.classifier("audit"), self.candidates(fix)
        images = np.concatenate([pool[c] for c in d.rare])
        labels = np.concatenate([np.full(len(pool[c]), c) for c in d.rare])
        train = d.training("generator", self.cfg)[0]
        held = d.pool(rule["reference_pool"], rare_only=True)
        probs, feats = predict(audit, images, self.device)
        train_feats = evaluate.unit_length(predict(audit, d.images[train], self.device)[1])
        dist, at = evaluate.nearest(evaluate.unit_length(feats), train_feats, self.device)
        reference, _ = evaluate.nearest(evaluate.unit_length(predict(audit, d.images[held], self.device)[1]),
                                        train_feats, self.device)
        threshold = float(np.percentile(reference, rule["reference_percentile"]))
        recognised = {str(c): float((probs.argmax(1) == c)[labels == c].mean()) for c in d.rare}
        copied = dist < threshold
        flat = [x.reshape(len(x), -1) / 255.0 for x in (images, d.images[train])]
        pixel, pixel_at = evaluate.nearest(*flat, self.device, chunk=512)
        pairs = {}
        for kind, dd, pos in (("feature", dist, at), ("pixel", pixel, pixel_at)):
            order = np.argsort(dd, kind="stable")[: rule["closest_pairs"]]
            pairs[kind] = [{"class": int(labels[i]), "candidate": int(i - np.flatnonzero(labels == labels[i])[0]),
                            "train_image": d.frames[train[pos[i]]].path, "distance": float(dd[i])} for i in order]
            both = np.stack([images[order], d.images[train[pos[order]]]], 1).reshape(-1, 3, 32, 32)
            save_grid(self.path("figures", f"closest_{kind}{_tag(fix)}.png"), both, 10)
        body = evaluate.gate2(recognised, float(copied.mean()), self.cfg["gates"])
        return self.save(f"gate2{_tag(fix)}", {
            **body, "recognised": recognised, "copied_fraction": float(copied.mean()), "threshold": threshold,
            "copied_per_class": {str(c): float(copied[labels == c].mean()) for c in d.rare},
            "n_reference": len(held), "closest_pairs": pairs}, None, started)

    def visual(self, passed, reason, reviewer, fix=None):
        """Record a person's verdict on the closest pairs. It can fail the gate but not rescue it."""
        if not reason.strip() or not reviewer.strip():
            raise ValueError("the visual check needs a reason and a reviewer")
        self.load_result(f"gate2{_tag(fix)}")
        return self.save(f"visual{_tag(fix)}", {"passed": bool(passed), "reason": reason, "reviewer": reviewer},
                         None, time.time())

    def verdict(self, fix):
        """Gate 2 including the visual check. A visual failure is a copying failure."""
        numbers = self.load_result(f"gate2{_tag(fix)}")
        looks = self.load_result(f"visual{_tag(fix)}")["passed"]
        if not looks:
            return {"decision": "FAIL", "fix": "copying"}
        return {"decision": numbers["decision"], "fix": numbers["fix"]}

    def select(self, fix=None):
        """Choose the images for arms C and D. Refuses to run unless Gate 2 passed."""
        if fix is not None:
            self.check_fix(fix)
        if self.verdict(fix)["decision"] != "PASS":
            raise RuntimeError("Gate 2 has not passed")
        d, s, started = self.data, self.cfg["selection"], time.time()
        seeds, pool = self.cfg["classifier"]["seeds"], self.candidates(fix)
        per_seed = [self.load_result(f"classifier_B_{k}")["feedback"]["per_class"] for k in seeds]
        errors = {c: float(np.mean([1 - p[str(c)] / 100 for p in per_seed])) for c in d.rare}
        budget = dict(zip(d.rare, selection.allocate([errors[c] for c in d.rare], self.cfg["arms"]["synthetic_budget"],
                                                     s["min_per_class"])))
        models = [self.classifier(f"classifier_B_{k}") for k in seeds]
        chosen = {"C": {str(k): {} for k in seeds}, "D": {str(k): {} for k in seeds}}
        key = self.cfg["split"]["seed"]
        for c in d.rare:
            entropy = selection.ensemble_entropy([predict(m, pool[c], self.device)[0] for m in models])
            inside = selection.band(entropy, s["entropy_band"])
            for k in seeds:
                chosen["C"][str(k)][str(c)] = selection.draw(range(len(pool[c])), s["even_per_class"], key, "C", k, c)
                chosen["D"][str(k)][str(c)] = selection.draw(inside, budget[c], key, "D", k, c)
        overlap = {str(k): sum(len(set(chosen["C"][str(k)][str(c)]) & set(chosen["D"][str(k)][str(c)])) for c in d.rare)
                   for k in seeds}
        return self.save("selection", {"fix": fix, "feedback_error": {str(c): e for c, e in errors.items()},
                                       "budget": {str(c): n for c, n in budget.items()}, "overlap": overlap,
                                       "arms": chosen}, None, started)

    def gate3(self):
        started = time.time()
        recognised = self.load_result(f"gate2{_tag(self.load_result('selection')['fix'])}")["recognised"]
        body = evaluate.gate3({a: self.runs(a) for a in ("B", "C", "D")}, recognised, self.cfg["gates"])
        return self.save("gate3", {**body, "bootstrap": self.compare(ARMS)}, None, started)

    def gpu_hours(self) -> float:
        return sum(read(p)["gpu_seconds"] for p in sorted((self.out / "results").glob("*.json"))) / 3600


def _tag(fix):
    return f"_{fix}" if fix else ""


def save_grid(path, images, columns) -> None:
    """PNG contact sheet of uint8 (N, 3, H, W) images, enlarged four times."""
    n, _, h, w = images.shape
    rows = -(-n // columns)
    sheet = np.full((rows * h, columns * w, 3), 255, np.uint8)
    for i, im in enumerate(images):
        r, c = divmod(i, columns)
        sheet[r * h:(r + 1) * h, c * w:(c + 1) * w] = im.transpose(1, 2, 0)
    Image.fromarray(sheet).resize((columns * w * 4, rows * h * 4), Image.Resampling.NEAREST).save(path)
