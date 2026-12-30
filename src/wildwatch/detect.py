"""Find animals with MegaDetector and save one square crop per animal.

Training images use the expert boxes. Every other image uses only what the
detector finds, as it must in the field.
"""
from __future__ import annotations

import io
import json
import queue
import tarfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .data import load

WEIGHTS = Path("models/md_sorrel.pt")
ANN = Path("data/annotations/eccv_18_annotation_files")
CROP, FLOOR, KEEP = 224, 0.1, 3


def device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


class Detector:
    """Boxes as [kind, confidence, x0, y0, x1, y1], coordinates in 0-1."""

    def __init__(self, weights: Path = WEIGHTS, size: int = 640):
        from ultralytics import YOLO

        self.net, self.size = YOLO(str(weights)), size

    def __call__(self, images: list[Image.Image]) -> list[list]:
        d = device()
        res = self.net.predict(images, imgsz=self.size, conf=FLOOR, device=d, half=d != "cpu", verbose=False)
        return [
            [[int(k), round(c, 4), *(round(v, 5) for v in b)]
             for k, c, b in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxyn.tolist())]
            for r in res
        ]


def crop(im: Image.Image, box, pad: float = 0.15) -> Image.Image:
    """Square crop around a 0-1 box, padded, filled with black past the edges."""
    w, h = im.size
    x0, y0, x1, y1 = box[0] * w, box[1] * h, box[2] * w, box[3] * h
    half = max(x1 - x0, y1 - y0, 32) * (0.5 + pad)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    area = tuple(round(v) for v in (cx - half, cy - half, cx + half, cy + half))
    return im.crop(area).resize((CROP, CROP), Image.BICUBIC)


def expert_boxes() -> dict[str, list]:
    d = json.loads((ANN / "train_annotations.json").read_text())
    ims = {i["id"]: i for i in d["images"]}
    names = {c["id"]: c["name"] for c in d["categories"]}
    out: dict[str, list] = {}
    for a in d["annotations"]:
        if "bbox" in a:
            i, (x, y, w, h) = ims[a["image_id"]], a["bbox"]
            W, H = i["width"], i["height"]
            out.setdefault(i["file_name"], []).append([names[a["category_id"]], 1.0, x / W, y / H, (x + w) / W, (y + h) / H])
    return out


def run(archive=Path("data/cct20_images.tar.gz"), out=Path("data/crops"), batch=32) -> None:
    im, _, _ = load(ANN)
    train, split = expert_boxes(), dict(zip(im.file_name, im.split))
    out.mkdir(exist_ok=True)
    det, found, t0, seen = Detector(), {}, time.time(), 0
    q: queue.Queue = queue.Queue(maxsize=4)

    def decode(item):
        return item[0], Image.open(io.BytesIO(item[1])).convert("RGB")

    def raw():
        with tarfile.open(archive, "r|gz") as tar:
            for m in tar:
                n = Path(m.name).name
                if n in split and not (split[n] == "train" and n not in train):
                    yield n, tar.extractfile(m).read()

    def produce():
        with ThreadPoolExecutor(3) as pool:
            for b in batched(raw(), batch):
                q.put(list(pool.map(decode, b)))
        q.put(None)

    def save(n, img, boxes):
        for i, b in enumerate(boxes):
            crop(img, b[2:]).save(out / f"{n[:-4]}_{i}.jpg", quality=88)

    threading.Thread(target=produce, daemon=True).start()
    with ThreadPoolExecutor(3) as pool:
        while (items := q.get()) is not None:
            todo = [(n, x) for n, x in items if split[n] != "train"]
            if todo:
                for (n, _), b in zip(todo, det([x for _, x in todo])):
                    found[n] = sorted(b, key=lambda r: -r[1])
            for n, _ in items:
                if n in train:
                    found[n] = train[n]
            list(pool.map(lambda it: save(it[0], it[1], [b for b in found[it[0]] if b[0] not in (1, 2) or it[0] in train][:KEEP]), items))
            seen += len(items)
            if seen % (batch * 50) == 0:
                print(f"{seen} images, {seen / (time.time() - t0):.1f}/s", flush=True)
    Path("data/boxes.json").write_text(json.dumps(found))
    print(f"done {len(found)} images in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    run()
