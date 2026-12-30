"""Extraction on made-up noise images: shards partition, speed is known."""
import io, sys, tarfile, time
from pathlib import Path
import numpy as np
from PIL import Image
from wildwatch.extract import run
d = Path(sys.argv[1]); rng = np.random.default_rng(0)
with tarfile.open(d / "t.tar.gz", "w:gz") as t:
    for i in range(96):
        f = io.BytesIO(); Image.fromarray(rng.integers(0, 255, (747, 1024, 3), np.uint8)).save(f, "JPEG")
        m = tarfile.TarInfo(f"x/{i}.jpg"); m.size = f.tell(); f.seek(0); t.addfile(m, f)
got = []
for s in range(2):
    t0 = time.time(); run(d / "t.tar.gz", d / f"{s}.npz", s, 2); z = np.load(d / f"{s}.npz")
    got += z["names"].tolist(); print(z["feats"].shape, np.isfinite(z["feats"]).all(), f"{time.time()-t0:.1f}s")
assert sorted(got) == sorted(f"{i}.jpg" for i in range(96)); print("shards partition the archive")
