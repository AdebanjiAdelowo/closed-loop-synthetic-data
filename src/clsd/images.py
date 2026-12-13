"""Load GTSRB images as 32 x 32 RGB crops of the annotated sign box, and keep them with their split."""

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from clsd.data import scan
from clsd.splits import check_split, fingerprint, frames_in, training_frames

SIZE = 32


def read_boxes(class_dir) -> dict[str, tuple[int, int, int, int]]:
    """File name -> (x1, y1, x2, y2), the corner pixels of the sign, from GT-<class>.csv."""
    class_dir = Path(class_dir)
    boxes = {}
    with open(class_dir / f"GT-{class_dir.name}.csv", newline="") as f:
        for row in csv.DictReader(f, delimiter=";"):
            if int(row["ClassId"]) != int(class_dir.name):
                raise ValueError(f"{class_dir.name}/{row['Filename']} is annotated as class {row['ClassId']}")
            boxes[row["Filename"]] = tuple(int(row[f"Roi.{k}"]) for k in ("X1", "Y1", "X2", "Y2"))
    return boxes


def load_crop(path, box) -> np.ndarray:
    """(3, 32, 32) uint8. Both corner pixels of the box belong to the crop."""
    x1, y1, x2, y2 = box
    with Image.open(path) as im:
        if not (0 <= x1 < x2 < im.width and 0 <= y1 < y2 < im.height):
            raise ValueError(f"sign box {box} does not fit {path} ({im.width} x {im.height})")
        # Pillow widens the bilinear filter when it shrinks an image, which is the antialiasing we want.
        crop = im.convert("RGB").crop((x1, y1, x2 + 1, y2 + 1)).resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    return np.asarray(crop, np.uint8).transpose(2, 0, 1)


@dataclass
class Data:
    """All indexed images in frame order, with the split that says who may use them."""
    images: np.ndarray
    frames: list
    split: dict

    def __post_init__(self):
        if len(self.images) != len(self.frames):
            raise ValueError("images and frames differ in number")
        check_split(self.frames, self.split)
        self.labels = np.array([f.class_id for f in self.frames])
        self._row = {f.path: i for i, f in enumerate(self.frames)}

    @property
    def rare(self) -> list[int]:
        return self.split["rare_classes"]

    @property
    def split_hash(self) -> str:
        return fingerprint({k: self.split[k] for k in ("rare_classes", "tracks")})

    def rows(self, frames) -> np.ndarray:
        return np.array([self._row[f.path] for f in frames], dtype=np.int64)

    def pool(self, name, rare_only=False) -> np.ndarray:
        """Rows of a pool, for scoring. Training must go through `training`."""
        return self.rows(f for f in frames_in(self.frames, self.split, name)
                         if not rare_only or f.class_id in self.rare)

    def training(self, consumer, cfg) -> tuple[np.ndarray, np.ndarray]:
        """(rows of train, rows added on top) that `consumer` may learn from."""
        allowed = training_frames(self.frames, self.split, consumer, cfg)
        base = {f.path for f in frames_in(self.frames, self.split, "train")}
        return self.rows(f for f in allowed if f.path in base), self.rows(f for f in allowed if f.path not in base)


def load_folder(root, split) -> Data:
    root = Path(root)
    frames = scan(root)
    if fingerprint([f.path for f in frames]) != split["frames_sha256"]:
        raise ValueError("the images are not the ones this split was made from")
    boxes = {d: read_boxes(root / d) for d in sorted({f.path.split("/")[0] for f in frames})}
    images = np.stack([load_crop(root / f.path, boxes[f.path.split("/")[0]][f.path.split("/")[1]]) for f in frames])
    return Data(images, frames, split)


def save_data(path, data) -> None:
    np.savez(path, images=data.images, paths=np.array([f.path for f in data.frames]), split=json.dumps(data.split))


def load_data(path) -> Data:
    from clsd.data import parse_names
    with np.load(path) as z:
        split, frames, images = json.loads(str(z["split"])), parse_names(z["paths"].tolist()), z["images"]
    return Data(images, frames, split)
