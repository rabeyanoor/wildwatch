"""The browser's arithmetic must match the Python it was ported from."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from wildwatch.detect import crop
from wildwatch.species import combine

LOGIC = Path(__file__).parents[1] / "app/logic.js"
pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="node not installed")


def js(expr: str):
    code = f"const {{WWL}}=require({json.dumps(str(LOGIC))});console.log(JSON.stringify({expr}))"
    return json.loads(subprocess.run(["node", "-e", code], capture_output=True, text=True, check=True).stdout)


@pytest.mark.parametrize("boxes,vehicle", [(0, 0.0), (0, 0.7), (1, 0.0), (3, 0.4)])
def test_combine_matches(boxes, vehicle):
    p = np.random.default_rng(boxes).dirichlet(np.ones(6), boxes).reshape(boxes, 6)
    np.testing.assert_allclose(js(f"WWL.combine({p.tolist()},{vehicle},4,6)"), combine(p, vehicle, 4), atol=1e-9)


def test_square_matches_the_python_crop():
    a = np.zeros((300, 400, 3), np.uint8)
    box = [0.3, 0.2, 0.5, 0.6]
    cx, cy, half = js(f"WWL.square({box},400,300)")
    a[:, round(cx - half):round(cx + half)] = 255  # white exactly where JS would cut
    assert np.array(crop(Image.fromarray(a), box))[112].min() > 250


def test_decode_drops_duplicates_and_weak_boxes():
    rows = [[100, 100, 40, 40, 0.9, 0, 0], [101, 100, 40, 40, 0.8, 0, 0], [300, 200, 50, 50, 0, 0.6, 0], [10, 10, 5, 5, 0.05, 0, 0]]
    flat = np.array(rows).T.ravel().tolist()
    out = js(f"WWL.decode({flat},4)")
    assert [(b["kind"], b["conf"]) for b in out] == [(0, 0.9), (1, 0.6)]
    assert out[0]["box"] == [80, 80, 120, 120]


def test_person_in_an_empty_frame_is_reported_as_a_person():
    r = js('WWL.answer([{kind:1,conf:.8,box:[0,0,1,1]}],[],["empty","cat","car"],.9)')
    assert (r["label"], r["sure"], r["boxes"][0]["kind"]) == ("person", True, "person")
