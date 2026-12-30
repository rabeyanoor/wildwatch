"""Fine-tune DINOv2 on animal crops, and turn boxes into one answer per image."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from .detect import ANN, CROP, device
from .data import load

MODEL = "vit_small_patch14_dinov2.lvd142m"
NORM = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
PLAIN = T.Compose([T.ToTensor(), NORM])
AUG = T.Compose([
    T.RandomResizedCrop(CROP, (0.5, 1.0), (0.8, 1.25)),
    T.RandomHorizontalFlip(),
    T.ColorJitter(0.4, 0.4, 0.3, 0.05),
    T.RandomGrayscale(0.3),
    T.RandomApply([T.GaussianBlur(5, (0.1, 2.0))], 0.2),
    T.ToTensor(),
    NORM,
    T.RandomErasing(0.2, (0.02, 0.15)),
])
WEIGHTS = Path("models/species.pt")


def network(classes: int, pretrained=True) -> torch.nn.Module:
    return timm.create_model(MODEL, pretrained=pretrained, num_classes=classes, img_size=CROP, drop_path_rate=0.1)


def forward(net, x, frozen: int):
    """Same as net(x), without gradients through the first `frozen` blocks."""
    with torch.no_grad():
        h = net.norm_pre(net._pos_embed(net.patch_embed(x)))
        for b in net.blocks[:frozen]:
            h = b(h)
    for b in net.blocks[frozen:]:
        h = b(h)
    return net.forward_head(net.norm(h))


class Crops(Dataset):
    def __init__(self, files, labels, tf, root=Path("data/crops")):
        self.f, self.y, self.tf, self.root = list(files), list(labels), tf, root

    def __len__(self):
        return len(self.f)

    def __getitem__(self, i):
        return self.tf(Image.open(self.root / self.f[i]).convert("RGB")), self.y[i]


def crop_table(names: list[str]) -> pd.DataFrame:
    """One row per saved crop: image, detector confidence, label if unambiguous."""
    im, y, _ = load(ANN)
    boxes, rows = json.loads(Path("data/boxes.json").read_text()), []
    for i, n in enumerate(im.file_name):
        train = im.split[i] == "train"
        kept = [b for b in boxes.get(n, []) if train or b[0] == 0][:3]
        for j, b in enumerate(kept):
            lab = names.index(b[0]) if train else (int(y[i].argmax()) if y[i].sum() == 1 else -1)
            rows.append((f"{n[:-4]}_{j}.jpg", i, b[1], lab))
    return pd.DataFrame(rows, columns=["crop", "row", "conf", "label"])


@torch.inference_mode()
def predict(net, files, batch=128) -> np.ndarray:
    d, out = device(), []
    for x, _ in DataLoader(Crops(files, [0] * len(files), PLAIN), batch, num_workers=2):
        with torch.autocast(d, torch.bfloat16):
            z = net(x.to(d))
        out.append(z.float().softmax(1).cpu().numpy())
    return np.concatenate(out)


def combine(p: np.ndarray, vehicle: float, car: int) -> np.ndarray:
    """Crop probabilities (B, S+1; column 0 = empty) to one image-level row.

    Species: chance that at least one box shows it. Empty: chance that every box
    is a false alarm. An image with no box is empty."""
    out = 1 - np.prod(1 - p, axis=0) if len(p) else np.zeros(p.shape[1])
    out[0] = np.prod(p[:, 0]) if len(p) else 1.0
    if vehicle > 0:
        out[car] = max(out[car], vehicle)
        out[0] *= 1 - vehicle
    return out


def image_probabilities(t: pd.DataFrame, p: np.ndarray, rows, boxes, files, names) -> np.ndarray:
    by = t.groupby("row").indices
    car, none = names.index("car"), np.zeros((0, len(names)))
    return np.stack([
        combine(p[by[r]] if r in by else none, max([b[1] for b in boxes.get(files[r], []) if b[0] == 2], default=0.0), car)
        for r in rows
    ])


def train(epochs=5, batch=64, seed=0, frozen=8) -> None:
    from .cli import split_masks

    torch.manual_seed(seed)
    im, y, names = load(ANN)
    t = crop_table(names)
    fit, val = split_masks(im)
    a = t[fit[t.row] & (t.label >= 0)]
    v = t[val[t.row]]
    w = a.label.map(a.label.value_counts() ** -0.5).to_numpy()
    print(f"{len(a)} training crops, {len(v)} validation crops")
    print(a.label.map(dict(enumerate(names))).value_counts().to_dict(), flush=True)
    sampler = torch.utils.data.WeightedRandomSampler(w, len(a))
    dl = DataLoader(Crops(a.crop, a.label, AUG), batch, sampler=sampler, num_workers=2, persistent_workers=True, drop_last=True)
    d = device()
    net = network(len(names)).to(d)
    head = [q for n, q in net.named_parameters() if n.startswith("head")]
    body = [q for n, q in net.named_parameters() if n.startswith(tuple(f"blocks.{i}." for i in range(frozen, len(net.blocks)))) or n.startswith(("norm.", "fc_norm."))]
    opt = torch.optim.AdamW([dict(params=body, lr=8e-5), dict(params=head, lr=1e-3)], weight_decay=0.05)
    steps = epochs * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [8e-5, 1e-3], total_steps=steps, pct_start=0.1)
    boxes = json.loads(Path("data/boxes.json").read_text())
    rows = np.flatnonzero(val)
    best, t0 = -1.0, time.time()
    for e in range(epochs):
        net.train()
        net.blocks[:frozen].eval()
        tot = 0.0
        for k, (x, lab) in enumerate(dl):
            with torch.autocast(d, torch.bfloat16):
                loss = torch.nn.functional.cross_entropy(forward(net, x.to(d), frozen).float(), lab.to(d), label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item()
            if e == 0 and k == 50:
                print(f"{50 * batch / (time.time() - t0):.0f} crops/s, about {steps * (time.time() - t0) / 50 / 60:.0f} min", flush=True)
        net.eval()
        q = image_probabilities(v, predict(net, v.crop), rows, boxes, im.file_name, names)
        acc = float(y[rows, q.argmax(1)].mean())
        print(f"epoch {e + 1} loss {tot / len(dl):.3f} seen-camera validation accuracy {acc:.4f}  {(time.time() - t0) / 60:.1f} min", flush=True)
        if acc > best:
            best = acc
            torch.save(dict(state={k: z.half().cpu() for k, z in net.state_dict().items()}, names=names, val=acc, epoch=e + 1), WEIGHTS)


def restore(path: Path = WEIGHTS):
    c = torch.load(path, map_location="cpu", weights_only=True)
    net = network(len(c["names"]), pretrained=False)
    net.load_state_dict(c["state"])
    return net.float().eval().to(device()), c["names"]


def score_all() -> None:
    """Image-level probabilities for every non-training image."""
    im, y, _ = load(ANN)
    net, names = restore()
    t = crop_table(names)
    keep = (im.split != "train").to_numpy()
    t = t[keep[t.row]].reset_index(drop=True)
    boxes, rows = json.loads(Path("data/boxes.json").read_text()), np.flatnonzero(keep)
    p = image_probabilities(t, predict(net, t.crop), rows, boxes, im.file_name, names)
    np.savez("data/predictions_v2.npz", p=p.astype(np.float32), id=im.id[rows].to_numpy(str))
    ok = pd.Series(y[rows, p.argmax(1)])
    print(ok.groupby(im.split[rows].to_numpy()).mean().round(4).to_dict())


if __name__ == "__main__":
    import os

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    train()
    score_all()
