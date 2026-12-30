"""Example photos for the app: a random draw per species from unseen cameras.
Empty, dog and car photos are skipped because people and number plates appear in them."""
import io, json, tarfile
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
from wildwatch.cli import ANN
from wildwatch.data import load
from wildwatch.extract import crop_strip
im, y, names = load(ANN); rng = np.random.default_rng(11); pick = {}
boxes = json.loads(Path("data/boxes.json").read_text())
u = im.split.str.startswith("trans").to_numpy() & (y.sum(1) == 1)
for s, n in dict(bobcat=3, coyote=3, raccoon=3, opossum=3, cat=2, rabbit=3, squirrel=2, bird=2, skunk=2, rodent=1).items():
    k = np.flatnonzero(u & (y[:, names.index(s)] > 0))
    k = [i for i in rng.permutation(k) if not any(b[0] == 1 for b in boxes.get(im.file_name[i], []))]
    used = set()
    for i in k:  # one photo per camera and species
        if im.location[i] not in used and len(used) < n:
            used.add(im.location[i]); pick[im.file_name[i]] = s
out = Path("app/samples"); out.mkdir(exist_ok=True); order = rng.permutation(sorted(pick)).tolist(); done = {}
with tarfile.open("data/cct20_images.tar.gz", "r|gz") as t:
    for m in t:
        n = m.name.split("/")[-1]
        if n in pick:
            done[n] = crop_strip(Image.open(io.BytesIO(t.extractfile(m).read())).convert("RGB"))
from wildwatch.analyze import Analyzer
a, res = Analyzer(), []
for k, n in enumerate(order, 1):
    f = f"{k:02d}.jpg"; done[n].save(out / f, quality=80)
    r = a([Image.open(out / f)])[0]; res.append(dict(file=f, truth=pick[n], **r)); print(f, pick[n], "->", r["label"], r["score"], r["sure"])
(out / "results.json").write_text(json.dumps(res)); print(sum(r["truth"] == r["label"] for r in res), "of", len(res))
