"""Pick 60 random bursts per unseen site for the demo; vehicles are left out
of the pictures (number plates) but stay in every number."""
import json
from pathlib import Path
import numpy as np
from wildwatch.data import load, location_sets
im, y, names = load(Path("data/annotations/eccv_18_annotation_files"))
rng, pick, files = np.random.default_rng(7), {}, []
for loc in location_sets(im)[1]:
    k = im.location == loc
    seqs = rng.permutation(np.sort(im.seq_id[k].unique()))[:60]
    pick[int(loc)] = seqs.tolist()
    car = set(im.seq_id[k & (y[:, names.index("car")] > 0)])
    first = im[k].sort_values("frame_num").groupby("seq_id").file_name.first()
    files += [first[s] for s in seqs if s not in car]
Path("data/demo_sequences.json").write_text(json.dumps(pick)); Path("data/demo_files.txt").write_text("\n".join(files)); print(len(files))
