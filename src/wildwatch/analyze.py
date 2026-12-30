"""Photo in, answer out. The browser app does the same thing in app/worker.js."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from .detect import Detector, crop, device
from .species import PLAIN, combine, restore

KINDS = {0: "animal", 1: "person", 2: "vehicle"}
SURE = Path("models/threshold.json")


class Analyzer:
    def __init__(self):
        self.det = Detector()
        self.net, self.names = restore()
        self.sure = json.loads(SURE.read_text())["threshold"] if SURE.exists() else 0.9

    @torch.inference_mode()
    def __call__(self, images: list[Image.Image]) -> list[dict]:
        images = [ImageOps.exif_transpose(i).convert("RGB") for i in images]
        found = [sorted(b, key=lambda r: -r[1])[:12] for b in self.det(images)]
        crops = [PLAIN(crop(im, b[2:])) for im, bs in zip(images, found) for b in bs if b[0] == 0]
        p = self.net(torch.stack(crops).to(device())).softmax(1).cpu().numpy() if crops else np.zeros((0, len(self.names)))
        out, k = [], 0
        for bs in found:
            n = sum(b[0] == 0 for b in bs)
            q, k = p[k:k + n], k + n
            car = max([b[1] for b in bs if b[0] == 2], default=0.0)
            person = max([b[1] for b in bs if b[0] == 1], default=0.0)
            whole = combine(q[:3], car, self.names.index("car"))
            boxes, j = [], 0
            for b in bs:
                r = dict(kind=KINDS[b[0]], conf=round(b[1], 3), box=[round(v, 4) for v in b[2:]])
                if b[0] == 0:
                    top = q[j].argsort()[::-1][:3]
                    j += 1
                    r["top"] = [[self.names[t], round(float(q[j - 1][t]), 3)] for t in top]
                    if r["top"][0][0] == "empty":
                        continue
                elif b[1] < 0.2:
                    continue
                boxes.append(r)
            top = int(whole.argmax())
            score = float(whole[top] / max(whole.sum(), 1e-9))
            label, sure = self.names[top], top != 0 and score >= self.sure
            if person >= 0.2 and label == "empty":
                label, sure, score = "person", person >= 0.5, person
            out.append(dict(label=label, score=round(score, 3), sure=bool(sure), boxes=boxes))
        return out
