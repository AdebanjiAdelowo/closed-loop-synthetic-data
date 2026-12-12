"""Index the official GTSRB training images by class and track.

A track is a run of frames (normally 30) of one physical sign, so it is the smallest unit that may be
assigned to a split. File names are <class>/<track>_<frame>.ppm.
"""

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

_NAME = re.compile(r"(?:^|/)(\d{5})/(\d{5})_(\d{5})\.ppm$")


@dataclass(frozen=True, order=True)
class Frame:
    class_id: int
    track_id: int
    frame_id: int
    path: str

    @property
    def track(self) -> tuple[int, int]:
        """Track numbers restart in every class, so the class is part of the identity."""
        return (self.class_id, self.track_id)


def parse_names(names) -> list[Frame]:
    """Frames for all .ppm names. Raises on official test images, odd names and duplicates."""
    frames = []
    for name in names:
        name = str(name).replace("\\", "/")
        if not name.endswith(".ppm"):
            continue
        if "Final_Test" in name:
            raise ValueError(f"official test image in the training index: {name}")
        m = _NAME.search(name)
        if m is None:
            raise ValueError(f"unexpected image name: {name}")
        frames.append(Frame(*map(int, m.groups()), name))
    keys = Counter((f.class_id, f.track_id, f.frame_id) for f in frames)
    repeated = [k for k, n in keys.items() if n > 1]
    if repeated:
        raise ValueError(f"duplicate frames, for example {repeated[0]}")
    return sorted(frames)


def scan(root) -> list[Frame]:
    """Index <root>/<class>/<track>_<frame>.ppm, with paths relative to root."""
    root = Path(root)
    if "Final_Test" in str(root.resolve()):
        raise ValueError("the official test set must not be indexed during the pilot")
    frames = parse_names(p.relative_to(root).as_posix() for p in root.rglob("*.ppm"))
    if not frames:
        raise FileNotFoundError(f"no .ppm images under {root}")
    return frames
