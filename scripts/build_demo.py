"""Demo data: per-burst sums for every unseen site, and one contact sheet each."""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
from wildwatch.cli import ANN
from wildwatch.data import load, location_sets

W, H, COLS = 200, 140, 10
out = Path(sys.argv[1] if len(sys.argv) > 1 else "app/study")
im, y, names = load(ANN)
z = np.load("data/predictions.npz")
im = im.set_index("id"); im["r"] = np.arange(len(im)); im = im.loc[z["id"]]
y, p = y[im.r.to_numpy()], z["p"]
_, unseen = location_sets(im)
pick = json.loads(Path("data/demo_sequences.json").read_text())
sites = []
# People walk through many frames labelled empty or dog, and cars carry number
# plates. Those pictures are blanked; the bursts stay in every number.
hidden = {names.index(n) for n in ("empty", "dog", "car")}
by_eye = {(40, 25), (40, 41)}  # person or a person's shadow, seen on review
for loc in unseen:
    k = (im.location == loc).to_numpy()
    sub, ys, ps = im[k].reset_index(), y[k], p[k]
    groups = {s: g.sort_values("frame_num").index.to_numpy() for s, g in sub.groupby("seq_id")}
    first = [s for s in pick[str(loc)] if s in groups]
    rest = np.random.default_rng(int(loc)).permutation(sorted(set(groups) - set(first))).tolist()
    seqs, sheet = [], Image.new("RGB", (W * COLS, H * -(-len(first) // COLS)), (40, 44, 42))
    for i, s in enumerate(first + rest):
        g = groups[s]
        lab, pr = ys[g].sum(0), ps[g].sum(0)
        seqs.append([len(g), {j: int(v) for j, v in enumerate(lab) if j and v},
                     {j: round(float(v), 3) for j, v in enumerate(pr) if j and v >= 5e-4}])
        f = Path("data/thumbs") / sub.file_name[g[0]]
        if i < len(first) and f.exists() and (loc, i) not in by_eye and not hidden & set(np.flatnonzero(lab)):
            t = Image.open(f).resize((W, H))
            sheet.paste(t, (W * (i % COLS), H * (i // COLS)))
    (out / "sites").mkdir(parents=True, exist_ok=True)
    sheet.save(out / f"sites/{loc}.jpg", quality=70)
    sites.append(dict(loc=int(loc), shown=len(first), truth=[round(float(v), 6) for v in ys.mean(0)], seqs=seqs))
(out / "data.js").write_text("const WW=" + json.dumps(dict(names=names, sites=sites), separators=(",", ":")) + ";\n")
print({p.name: p.stat().st_size // 1024 for p in out.rglob("*") if p.is_file()})
