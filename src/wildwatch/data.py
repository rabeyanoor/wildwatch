"""CCT-20 annotations as one table: which image, where, which burst, which species."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

SPLITS = ("train", "cis_val", "cis_test", "trans_val", "trans_test")
EMPTY = "empty"


def load(root: Path) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """Images table, multi-hot labels (N, S+1) and class names, 'empty' first."""
    frames, labels = [], []
    for s in SPLITS:
        d = json.loads((root / f"{s}_annotations.json").read_text())
        frames.append(pd.DataFrame(d["images"]).assign(split=s))
        labels.append(pd.DataFrame(d["annotations"])[["image_id", "category_id"]])
        cats = {c["id"]: c["name"] for c in d["categories"]}
    im = pd.concat(frames, ignore_index=True)
    an = pd.concat(labels, ignore_index=True).drop_duplicates()
    names = [EMPTY] + sorted(set(cats.values()) - {EMPTY})
    y = np.zeros((len(im), len(names)), dtype=np.float32)
    row = pd.Series(im.index, index=im.id)
    y[row[an.image_id].to_numpy(), [names.index(cats[c]) for c in an.category_id]] = 1
    if (y.sum(1) == 0).any():
        raise ValueError("image without a label")
    cols = ["id", "file_name", "split", "location", "seq_id", "frame_num", "date_captured"]
    return im[cols], y, names


def location_sets(im: pd.DataFrame) -> tuple[list[int], list[int]]:
    """Seen locations (with training images) and unseen ones. Never overlapping."""
    seen = sorted(im.location[im.split == "train"].unique())
    unseen = sorted(im.location[im.split.str.startswith("trans")].unique())
    if set(seen) & set(unseen):
        raise ValueError("a location is both seen and unseen")
    return seen, unseen
