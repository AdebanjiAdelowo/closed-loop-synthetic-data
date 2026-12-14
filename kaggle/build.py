"""Assemble the upload folders for a Kaggle job from the current commit. Uploads nothing.

    uv run python kaggle/build.py kaggle/plans/timing.json
"""

import hashlib
import io
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

OWNER, ROOT = "adebanjiadelowo", Path(__file__).resolve().parents[1]
PARTS = ("src", "scripts/make_splits.py", "scripts/run.py", "configs")


def git(*args, text=True):
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=text).stdout


if git("status", "--porcelain"):
    raise SystemExit("commit first: a job must run exactly one commit")
plan_path = Path(sys.argv[1]).resolve()
plan = json.loads(plan_path.read_text()) | {"commit": git("rev-parse", "HEAD").strip()}
name = plan_path.stem
out = ROOT / "outputs/kaggle" / name
if out.exists():
    shutil.rmtree(out)
code, kernel = out / "dataset", out / "kernel"
code.mkdir(parents=True)
kernel.mkdir()
archive = git("archive", "--format=tar.gz", "HEAD", *PARTS, text=False)
(code / "code.tar.gz").write_bytes(archive)
(code / "plan.json").write_text(json.dumps(plan, indent=1))
slug = f"{OWNER}/clsd-code-{name}"
(code / "dataset-metadata.json").write_text(json.dumps(
    {"id": slug, "title": f"clsd-code-{name}", "licenses": [{"name": "other"}]}, indent=1))
shutil.copy(ROOT / "kaggle/kernel.py", kernel / "kernel.py")
(kernel / "kernel-metadata.json").write_text(json.dumps({
    "id": f"{OWNER}/clsd-{name}", "title": f"clsd-{name}", "code_file": "kernel.py", "language": "python",
    "kernel_type": "script", "is_private": True, "enable_gpu": plan["device"] == "cuda", "enable_internet": True,
    "dataset_sources": [slug], "competition_sources": [], "kernel_sources": [f"{OWNER}/clsd-{job}" for job in plan.get("earlier_jobs", [])]}, indent=1))

print("commit", plan["commit"])
for p in sorted(out.rglob("*")):
    if p.is_file():
        print(f"{p.stat().st_size:8d} bytes  {hashlib.sha256(p.read_bytes()).hexdigest()[:12]}  {p.relative_to(ROOT)}")
print("inside code.tar.gz:")
with tarfile.open(fileobj=io.BytesIO(archive)) as t:
    for m in t.getmembers():
        if m.isfile():
            print(f"{m.size:8d} bytes  {m.name}")
