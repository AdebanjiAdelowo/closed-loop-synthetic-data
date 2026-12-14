"""Kaggle job: fetch GTSRB from its official host, check the split, then run the stages in plan.json.

Needs the private code dataset made by kaggle/build.py. Results go to /kaggle/working/outputs."""
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile

INPUT, WORK, TMP = (os.environ.get(k, v) for k, v in
                    (("CLSD_INPUT", "/kaggle/input"), ("CLSD_WORK", "/kaggle/working"), ("CLSD_TMP", "/tmp")))
OUT, CODE, RAW = os.path.join(WORK, "outputs"), os.path.join(TMP, "code"), os.path.join(TMP, "gtsrb")


def run(*args):
    print("$", *args, flush=True)
    subprocess.run([sys.executable, *args], cwd=CODE, check=True)


def bring_earlier_outputs():
    """Copy the results, models and candidates of attached earlier jobs. They must share this job's split."""
    split = json.load(open(f"{OUT}/split.json"))
    for other in sorted(glob.glob(f"{INPUT}/**/outputs/split.json", recursive=True)):
        if json.load(open(other)) != split:
            raise SystemExit(f"{other} differs from this job's split")
        for kind in ("results", "models", "candidates"):
            for path in sorted(glob.glob(f"{os.path.dirname(other)}/{kind}/*")):
                target = f"{OUT}/{kind}/{os.path.basename(path)}"
                if os.path.exists(target):
                    raise SystemExit(f"two earlier jobs both have {kind}/{os.path.basename(path)}")
                os.makedirs(os.path.dirname(target), exist_ok=True)
                shutil.copyfile(path, target)
                print("from an earlier job:", f"{kind}/{os.path.basename(path)}", flush=True)


def main():
    found = glob.glob(f"{INPUT}/**/plan.json", recursive=True)
    if len(found) != 1:
        raise SystemExit(f"expected one plan.json, found {found}")
    source = os.path.dirname(found[0])
    plan = json.load(open(found[0]))
    if os.path.isfile(f"{source}/code.tar.gz"):
        os.makedirs(CODE, exist_ok=True)
        subprocess.run(["tar", "-xzf", f"{source}/code.tar.gz", "-C", CODE], check=True)
    else:                                                   # Kaggle may unpack the archive itself
        root = glob.glob(f"{source}/**/src/clsd/pipeline.py", recursive=True)[0]
        shutil.copytree(os.path.dirname(os.path.dirname(os.path.dirname(root))), CODE, dirs_exist_ok=True)
    os.environ.update(PYTHONPATH="src", CLSD_COMMIT=plan["commit"], CUBLAS_WORKSPACE_CONFIG=":4096:8",
                      PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")

    if plan["device"] == "cuda":
        import torch
        name = torch.cuda.get_device_name() if torch.cuda.is_available() else "no GPU"
        if "T4" not in name:
            raise SystemExit(f"this job is budgeted for a T4, found {name}")

    os.makedirs(OUT, exist_ok=True)
    archive = os.path.join(TMP, "gtsrb.zip")
    urllib.request.urlretrieve(plan["archive"], archive)
    digest = hashlib.sha256()
    with open(archive, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    with zipfile.ZipFile(archive) as z:
        wanted = [n for n in z.namelist() if "/Final_Training/Images/" in n and n.endswith((".ppm", ".csv"))]
        z.extractall(RAW, wanted)
    images = glob.glob(f"{RAW}/**/Final_Training/Images", recursive=True)[0]

    run("scripts/make_splits.py", "--images", images, "--config", plan["config"], "--out", f"{OUT}/split.json")
    split = json.load(open(f"{OUT}/split.json"))
    sizes = {p: len(t) for p, t in split["tracks"].items()}
    with open(f"{OUT}/dataset.json", "w") as f:
        json.dump({"archive": plan["archive"], "bytes": os.path.getsize(archive), "sha256": digest.hexdigest(),
                   "rare_classes": split["rare_classes"], "tracks": sizes}, f, indent=1)
    if sizes != plan["expected_tracks"] or split["rare_classes"] != plan["expected_rare_classes"]:
        raise SystemExit(f"the split differs from the protocol: {split['rare_classes']} {sizes}")

    if plan.get("earlier_jobs"):
        bring_earlier_outputs()
    common = ["--out", OUT, "--config", plan["config"], "--device", plan["device"]]
    run("scripts/run.py", "prepare", "--images", images, *common)
    for stage in plan["stages"]:
        run("scripts/run.py", *stage, *common)
    if not plan["keep_images"]:
        os.remove(f"{OUT}/data.npz")                        # no GTSRB pixels in the job's saved output


if __name__ == "__main__":
    main()
