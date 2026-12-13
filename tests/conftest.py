"""A made-up dataset in GTSRB's folder format and a tiny config, so every stage runs on a CPU in seconds."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from clsd.data import scan
from clsd.images import load_folder, save_data
from clsd.splits import fingerprint, make_split

REAL_CFG = json.loads((Path(__file__).parents[1] / "configs/pilot.json").read_text())


def tiny_config():
    cfg = copy.deepcopy(REAL_CFG)
    cfg["split"].update(n_classes=5, n_rare_classes=2, min_tracks_for_rare=12)
    cfg["arms"].update(synthetic_budget=12, real_ceiling_budget=12)
    cfg["classifier"].update(widths=[4, 8, 8], steps=6, batch_size=10, warmup_steps=2)
    cfg["generator"].update(base=8, mults=[1, 2], blocks_per_level=1, n_train_steps=20, beta_end=0.3, steps=4,
                            batch_size=6, warmup_steps=2, sampler_steps=4, ema_decay=0.5)
    cfg["selection"].update(candidates_per_class=25, even_per_class=6, min_per_class=3)
    cfg["copying"]["closest_pairs"] = 5
    cfg["bootstrap"]["resamples"] = 50
    return cfg


def write_dataset(root, n_classes=5, n_tracks=12, n_frames=3):
    rng = np.random.default_rng(0)
    for c in range(n_classes):
        folder = root / f"{c:05d}"
        folder.mkdir(parents=True)
        lines = ["Filename;Width;Height;Roi.X1;Roi.Y1;Roi.X2;Roi.Y2;ClassId"]
        for t in range(n_tracks):
            for f in range(n_frames):
                name, (w, h) = f"{t:05d}_{f:05d}.ppm", (40 + t, 44 + f)
                im = rng.integers(0, 60, (h, w, 3), np.uint8)
                im[5:h - 5, 5:w - 5] += np.array([40 * c, 30 * (4 - c), 100], np.uint8)
                Image.fromarray(im).save(folder / name)
                lines.append(f"{name};{w};{h};5;5;{w - 6};{h - 6};{c}")
        (folder / f"GT-{c:05d}.csv").write_text("\n".join(lines) + "\n")


@pytest.fixture(scope="session")
def tiny(tmp_path_factory):
    """(folder of images, prepared Data, config)"""
    root, cfg = tmp_path_factory.mktemp("gtsrb") / "Images", tiny_config()
    write_dataset(root)
    frames = scan(root)
    split = make_split(frames, cfg["split"])
    split |= {"config": cfg["split"], "frames_sha256": fingerprint([f.path for f in frames])}
    return root, load_folder(root, split), cfg


@pytest.fixture
def out(tiny, tmp_path):
    save_data(tmp_path / "data.npz", tiny[1])
    return tmp_path
