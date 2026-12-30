// The arithmetic around the networks, shared by the worker and the tests.
// Mirrors detect.py and species.py.
(function (root) {
  const FLOOR = 0.1, KINDS = ["animal", "person", "vehicle"];
  const iou = (a, b) => {
    const w = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])), h = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1])), i = w * h;
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9);
  };
  // YOLO output, row-major [4 + 3, n]: centre x, centre y, width, height, three scores.
  function decode(d, n) {
    const all = [];
    for (let i = 0; i < n; i++) {
      let k = 0;
      for (let c = 1; c < 3; c++) if (d[(4 + c) * n + i] > d[(4 + k) * n + i]) k = c;
      const conf = d[(4 + k) * n + i];
      if (conf < FLOOR) continue;
      const x = d[i], y = d[n + i], w = d[2 * n + i], h = d[3 * n + i];
      all.push({ kind: k, conf, box: [x - w / 2, y - h / 2, x + w / 2, y + h / 2] });
    }
    all.sort((a, b) => b.conf - a.conf);
    const keep = [];
    for (const b of all) if (!keep.some(k => k.kind === b.kind && iou(k.box, b.box) > 0.7)) keep.push(b);
    return keep.slice(0, 12);
  }
  const one = v => Math.min(1, Math.max(0, v));
  const unpad = (b, px, py, w, h) => [one((b[0] - px) / w), one((b[1] - py) / h), one((b[2] - px) / w), one((b[3] - py) / h)];
  function square(b, w, h) {
    const half = Math.max((b[2] - b[0]) * w, (b[3] - b[1]) * h, 32) * 0.65;
    return [(b[0] + b[2]) / 2 * w, (b[1] + b[3]) / 2 * h, half];
  }
  function combine(p, vehicle, car, n) {
    const out = Array.from({ length: n }, (_, j) => p.length ? 1 - p.reduce((a, r) => a * (1 - r[j]), 1) : 0);
    out[0] = p.reduce((a, r) => a * r[0], 1);
    if (vehicle > 0) { out[car] = Math.max(out[car], vehicle); out[0] *= 1 - vehicle; }
    return out;
  }
  function answer(boxes, probs, names, sure) {
    const most = k => Math.max(0, ...boxes.filter(b => b.kind === k).map(b => b.conf));
    const whole = combine(probs.slice(0, 3), most(2), names.indexOf("car"), names.length), person = most(1);
    const top = whole.indexOf(Math.max(...whole)), score = whole[top] / whole.reduce((a, b) => a + b, 0);
    let label = names[top], ok = top !== 0 && score >= sure, s = score, j = 0;
    if (person >= 0.2 && label === "empty") { label = "person"; ok = person >= 0.5; s = person; }
    const out = [];
    for (const b of boxes) {
      const r = { kind: KINDS[b.kind], conf: b.conf, box: b.box };
      if (b.kind === 0) {
        const p = probs[j++];
        r.top = p.map((v, i) => [names[i], v]).sort((x, y) => y[1] - x[1]).slice(0, 3);
        if (r.top[0][0] === "empty") continue;
      } else if (b.conf < 0.2) continue;
      out.push(r);
    }
    return { label, score: s, sure: ok, boxes: out };
  }
  root.WWL = { decode, unpad, square, combine, answer };
})(typeof module !== "undefined" ? module.exports : self);
