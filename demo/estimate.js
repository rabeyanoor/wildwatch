// Browser port of estimate(..., lam="tuned", var="guarded") in estimators.py.
// seqs: [size, {species: labelSum}, {species: predictionSum}], the first m are labelled.
function tQuantile(df) { // 97.5 % point, Cornish-Fisher expansion about the normal
  const z = 1.959963984540054, z3 = z ** 3, z5 = z ** 5, z7 = z ** 7;
  return z + (z3 + z) / (4 * df) + (5 * z5 + 16 * z3 + 3 * z) / (96 * df ** 2) + (3 * z7 + 19 * z5 + 17 * z3 - 15 * z) / (384 * df ** 3);
}
function estimate(seqs, sp, m) {
  let N = 0, F = 0, n = 0, y = 0, f = 0;
  seqs.forEach((s, i) => {
    N += s[0]; F += s[2][sp] || 0;
    if (i < m) { n += s[0]; y += s[1][sp] || 0; f += s[2][sp] || 0; }
  });
  const raw = F / N;
  if (m < 2) return { raw, point: raw, lo: 0, hi: 1 };
  let num = 0, den = 0;
  for (let i = 0; i < m; i++) {
    const s = seqs[i], a = (s[1][sp] || 0) - (y / n) * s[0], b = (s[2][sp] || 0) - (f / n) * s[0];
    num += a * b; den += b * b;
  }
  const lam = den > 0 ? Math.min(1, Math.max(0, num / den)) : 0, r = (y - lam * f) / n, nbar = n / m;
  let ss = 2 * nbar ** 2;
  for (let i = 0; i < m; i++) {
    const s = seqs[i];
    ss += ((s[1][sp] || 0) - lam * (s[2][sp] || 0) - r * s[0]) ** 2;
  }
  const h = tQuantile(m - 1) * Math.sqrt(ss / (m + 1) / ((m + 2) * nbar ** 2) * (1 - m / seqs.length));
  const point = lam * raw + r;
  return { raw, point, lo: Math.max(0, point - h), hi: Math.min(1, point + h) };
}
if (typeof module !== "undefined") module.exports = { estimate };
