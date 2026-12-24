/* The method in pictures: weights, score of one individual, agreement between datasets.
   Drawn from the same fit as the cover (18 × 28 dataset and the scores of the 80 individuals). */
(function () {
  const source = document.getElementById("field-data");
  if (!source) return;
  const data = JSON.parse(source.textContent), [, [rows, cols]] = data.v, S = data.s, k = data.k;
  const GROUND = "#DCE5E9", INK = "#0E2238", BLUE = "#1A5296", RED = "#D64A2B", GRAY = "#8296A4", WHITE = "#FFFFFF", C = 16, R = rows.length, N = cols.length;
  const f = z => z.toFixed(1);
  const svg = (w, h, body) => `<svg viewBox="0 0 ${w} ${h}" aria-hidden="true">${body}</svg>`;
  const pattern = (value, x0, y0) => {
    let out = `<rect x="${x0}" y="${y0}" width="${N * C}" height="${R * C}" fill="${GROUND}"/>`;
    for (let i = 0; i < R; i++) for (let j = 0; j < N; j++) {
      const z = value(i, j);
      out += `<circle cx="${x0 + (j + 0.5) * C}" cy="${y0 + (i + 0.5) * C}" r="${f(C * (0.05 + 0.42 * Math.sqrt(Math.abs(z))))}" fill="${z >= 0 ? BLUE : RED}"/>`;
    }
    return out;
  };
  const weight = (i, j) => rows[i] * cols[j];
  const bar = (x, y, w, h, z) => `<rect x="${f(x)}" y="${f(y)}" width="${f(w)}" height="${f(h)}" fill="${z >= 0 ? BLUE : RED}"/>`;
  const put = (id, html) => { const e = document.getElementById(id); if (e) e.innerHTML = html; };

  // 1. one vector per mode, and the pattern they make
  const E = 62, G = 12, half = E / 2 - 1;
  let edges = `<path d="M${E + G} ${E / 2}h${N * C}M${E / 2} ${E + G}v${R * C}" stroke="${INK}"/>`;
  cols.forEach((z, j) => { edges += bar(E + G + j * C + 3, z >= 0 ? E / 2 - z * half : E / 2, C - 6, Math.abs(z) * half, z); });
  rows.forEach((z, i) => { edges += bar(z >= 0 ? E / 2 : E / 2 + z * half, E + G + i * C + 3, Math.abs(z) * half, C - 6, z); });
  put("fig-weights", svg(E + G + N * C + 1, E + G + R * C + 1, edges + pattern(weight, E + G, E + G)));

  // 2. the data of one individual times the weights
  put("fig-data", svg(N * C, R * C, pattern((i, j) => data.x[i][j], 0, 0)));
  put("fig-same", svg(N * C, R * C, pattern(weight, 0, 0)));
  put("fig-score", data.z.toFixed(1));

  // 3. the scores of all individuals, for each pair of datasets
  const mean = a => a.reduce((s, z) => s + z, 0) / a.length;
  const cor = (a, b) => { const p = mean(a), q = mean(b); let u = 0, v = 0, w = 0; a.forEach((z, t) => { u += (z - p) * (b[t] - q); v += (z - p) ** 2; w += (b[t] - q) ** 2; }); return u / Math.sqrt(v * w); };
  [[0, 1], [0, 2], [1, 2]].forEach(([d, e], m) => {
    const a = S.map(s => s[d]), b = S.map(s => s[e]), at = t => [100 + 90 * a[t], 100 - 90 * b[t]];
    let out = `<path d="M0 100h200M100 0v200" stroke="#CCD6DB"/>`;
    S.forEach((s, t) => { const [x, y] = at(t); if (t !== k) out += `<circle cx="${f(x)}" cy="${f(y)}" r="3.4" fill="${GRAY}" stroke="${WHITE}" stroke-width=".8"/>`; });
    const [x, y] = at(k);
    put("fig-pair-" + m, svg(200, 200, out + `<circle cx="${f(x)}" cy="${f(y)}" r="7" fill="${BLUE}" stroke="${WHITE}" stroke-width="1.5"/>`));
    put("cor-" + m, "r = " + cor(a, b).toFixed(2));
  });
  document.querySelectorAll("[data-individual]").forEach(e => { e.textContent = "individual " + (k + 1); });
})();
