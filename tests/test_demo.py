import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from wildwatch.estimators import Site, estimate

JS = Path(__file__).parents[1] / "app/study/estimate.js"


@pytest.mark.skipif(not shutil.which("node"), reason="node not installed")
def test_browser_estimator_matches_python():
    rng = np.random.default_rng(0)
    n = rng.integers(1, 5, 400)
    y = np.minimum(rng.poisson(0.5, (400, 2)), n[:, None]).astype(float)
    f = np.clip(y * 0.7 + rng.random((400, 2)) * 0.4, 0, n[:, None])
    zero = np.zeros_like(y)
    site = Site(n.astype(float), y, f, zero, zero, zero)
    seqs = [[int(a), dict(enumerate(b)), dict(enumerate(c))] for a, b, c in zip(n, y.tolist(), f.tolist())]
    code = f"const {{estimate}}=require({json.dumps(str(JS))});const s={json.dumps(seqs)};"
    code += "console.log(JSON.stringify([20,60,200].map(m=>[0,1].map(j=>estimate(s,j,m)))))"
    got = json.loads(subprocess.run(["node", "-e", code], capture_output=True, text=True, check=True).stdout)
    for row, m in zip(got, (20, 60, 200)):
        want = np.array(estimate(site, np.arange(m), var="guarded"))
        have = np.array([[r[k] for r in row] for k in ("point", "lo", "hi")])
        np.testing.assert_allclose(have, want, atol=2e-5)
