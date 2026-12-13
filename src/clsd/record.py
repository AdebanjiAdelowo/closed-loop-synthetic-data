"""Result files that can be traced to a config, seed, commit, split and set of software versions."""

import json
import os
import platform
import subprocess
from pathlib import Path

from clsd.splits import fingerprint


def commit() -> str:
    """CLSD_COMMIT (set where the code is a snapshot without Git), else the checkout's commit."""
    if os.environ.get("CLSD_COMMIT"):
        return os.environ["CLSD_COMMIT"]
    here = Path(__file__).resolve().parent

    def git(*args):
        return subprocess.run(["git", *args], cwd=here, capture_output=True, text=True, check=True).stdout.strip()
    try:
        return git("rev-parse", "HEAD") + ("-dirty" if git("status", "--porcelain") else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def provenance(cfg, split_hash, seed, device) -> dict:
    import numpy
    import PIL
    import torch
    cuda = torch.device(device).type == "cuda"
    return {"config": cfg, "config_sha256": fingerprint(cfg), "split_sha256": split_hash, "seed": seed,
            "git_commit": commit(),
            "versions": {"python": platform.python_version(), "numpy": numpy.__version__, "pillow": PIL.__version__,
                         "torch": torch.__version__, "cuda": torch.version.cuda if cuda else None},
            "device": torch.cuda.get_device_name() if cuda else str(device)}


def write_new(path, obj) -> None:
    """Write JSON once. Results are never overwritten, so no run can be quietly replaced."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} exists; results are not overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1, allow_nan=False) + "\n")
    tmp.replace(path)


def read(path) -> dict:
    return json.loads(Path(path).read_text())
