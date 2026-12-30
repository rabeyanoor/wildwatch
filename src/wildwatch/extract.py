"""Frozen DINOv2 features for every image in the archive, without unpacking it.

Every camera burns a strip with date, time and temperature into the frame. It is
cropped away before the network sees it, so species cannot be guessed from it.
"""
from __future__ import annotations

import argparse
import io
import tarfile
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image

MODEL = "vit_small_patch14_dinov2.lvd142m"
SIZE = (336, 448)  # height, width: camera frames are 4:3
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def crop_strip(im: Image.Image) -> Image.Image:
    """Eighteen cameras print the strip on top (1024x747 frames), two at the
    bottom (1024x768, exactly 4:3)."""
    w, h = im.size
    if w / h > 1.35:
        return im.crop((0, round(0.027 * h), w, h))
    return im.crop((0, 0, w, round(0.93 * h)))


def preprocess(raw: bytes) -> torch.Tensor:
    im = crop_strip(Image.open(io.BytesIO(raw)).convert("RGB"))
    im = im.resize((SIZE[1], SIZE[0]), Image.BICUBIC)
    x = torch.from_numpy(np.array(im)).permute(2, 0, 1).float() / 255
    return (x - MEAN) / STD


def dtype(device: str) -> torch.dtype:
    """Half precision on a GPU: 2.8x faster on an M5, features equal to cosine 0.99998."""
    return torch.float32 if device == "cpu" else torch.float16


def build(device: str) -> torch.nn.Module:
    return timm.create_model(MODEL, pretrained=True, num_classes=0, img_size=SIZE).eval().to(device, dtype(device))


@torch.inference_mode()
def embed(net, batch: torch.Tensor) -> np.ndarray:
    """CLS token and mean patch token, concatenated."""
    t = net.forward_features(batch)
    p = net.num_prefix_tokens
    return torch.cat([t[:, 0], t[:, p:].mean(1)], 1).float().cpu().numpy().astype(np.float16)


def members(archive: Path, shard: int, shards: int):
    with tarfile.open(archive, "r|gz") as tar:
        for m in tar:
            name = Path(m.name).name
            if not m.isfile() or name.startswith("._") or not name.endswith(".jpg"):
                continue
            if zlib.crc32(name.encode()) % shards == shard:
                yield name, tar.extractfile(m).read()


def _safe(item, thumbs: Path | None = None, keep=frozenset()):
    name, raw = item
    try:
        if name in keep:
            im = crop_strip(Image.open(io.BytesIO(raw)).convert("RGB"))
            im.thumbnail((360, 360))
            im.save(thumbs / name, quality=72)
        return name, preprocess(raw)
    except OSError as e:
        print("unreadable", name, e, flush=True)
        return name, None


def run(archive: Path, out: Path, shard=0, shards=1, batch=64, device=None, thumbs=None, keep=None) -> None:
    device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    wanted = frozenset(Path(keep).read_text().split()) if keep else frozenset()
    if thumbs:
        Path(thumbs).mkdir(parents=True, exist_ok=True)
    net = build(device)
    names, feats, bad = [], [], []
    t0 = time.time()
    with ThreadPoolExecutor(4) as pool:
        for i, chunk in enumerate(batched(members(archive, shard, shards), batch), 1):
            done = list(pool.map(lambda it: _safe(it, thumbs, wanted), chunk))
            bad += [n for n, x in done if x is None]
            good = [(n, x) for n, x in done if x is not None]
            if good:
                names += [n for n, _ in good]
                feats.append(embed(net, torch.stack([x for _, x in good]).to(device, dtype(device))))
            if i % 50 == 0:
                print(f"{len(names)} images, {len(names) / (time.time() - t0):.1f}/s", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, names=np.array(names), feats=np.concatenate(feats), bad=np.array(bad, dtype=str))
    print(f"wrote {len(names)} images ({len(bad)} unreadable) to {out}")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("archive", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("--shard", type=int, default=0)
    a.add_argument("--shards", type=int, default=1)
    a.add_argument("--thumbs", type=Path, help="folder for small copies of the images listed in --keep")
    a.add_argument("--keep", type=Path)
    run(**vars(a.parse_args()))
