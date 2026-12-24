/* The dot pattern of the introduction: the product of two profiles that can be redrawn. */
(function () {
  const canvas = document.getElementById("field");
  if (!canvas) return;
  const examples = JSON.parse(document.getElementById("field-data").textContent);
  const INK = "#141414", WHITE = "#FFFFFF", STRIP = 3, GAP = 0.8;
  let current = 0, u, w, cell, ctx = canvas.getContext("2d"), drag = null, last = null;

  function load(k) { u = examples[k].u.slice(); w = examples[k].w.slice(); draw(); }

  function layout() {
    const width = canvas.clientWidth, dpr = window.devicePixelRatio || 1;
    cell = width / (w.length + STRIP + GAP);
    const height = cell * (u.length + STRIP + GAP);
    canvas.style.height = height + "px";
    canvas.width = Math.round(width * dpr); canvas.height = Math.round(height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return [width, height];
  }

  function draw() {
    const [width, height] = layout(), o = (STRIP + GAP) * cell, half = STRIP * cell / 2, bar = cell * 0.62;
    ctx.clearRect(0, 0, width, height);
    // profiles on the edges: bars from a central line, ink = positive, white = negative
    ctx.fillStyle = INK;
    ctx.fillRect(o, half - 0.5, w.length * cell, 1);
    ctx.fillRect(half - 0.5, o, 1, u.length * cell);
    w.forEach((z, j) => { ctx.fillStyle = z >= 0 ? INK : WHITE; ctx.fillRect(o + (j + 0.5) * cell - bar / 2, z >= 0 ? half - z * half : half, bar, Math.abs(z) * half); });
    u.forEach((z, i) => { ctx.fillStyle = z >= 0 ? INK : WHITE; ctx.fillRect(z >= 0 ? half : half + z * half, o + (i + 0.5) * cell - bar / 2, Math.abs(z) * half, bar); });
    // the pattern: every dot is the product of one value of each profile
    for (let i = 0; i < u.length; i++) for (let j = 0; j < w.length; j++) {
      const z = u[i] * w[j];
      ctx.fillStyle = z >= 0 ? INK : WHITE;
      ctx.beginPath();
      ctx.arc(o + (j + 0.5) * cell, o + (i + 0.5) * cell, cell * (0.06 + 0.42 * Math.pow(Math.abs(z), 0.75)), 0, 2 * Math.PI);
      ctx.fill();
    }
  }

  const at = e => { const b = canvas.getBoundingClientRect(); return [e.clientX - b.left, e.clientY - b.top]; };
  function strip(x, y) { const o = (STRIP + GAP / 2) * cell; return y < o && x > o ? "w" : x < o && y > o ? "u" : null; }
  // fast movements skip pixels: fill in the points between two events
  function push(x, y) {
    const from = last || [x, y], steps = Math.max(1, Math.ceil(Math.hypot(x - from[0], y - from[1]) / (cell / 2)));
    for (let k = 1; k <= steps; k++) set(from[0] + (x - from[0]) * k / steps, from[1] + (y - from[1]) * k / steps);
    last = [x, y];
    draw();
  }
  function set(x, y) {
    const o = (STRIP + GAP) * cell, half = STRIP * cell / 2, v = drag === "w" ? w : u;
    const pos = ((drag === "w" ? x : y) - o) / cell - 0.5;
    const value = Math.max(-1, Math.min(1, drag === "w" ? (half - y) / half : (x - half) / half));
    for (let k = 0; k < v.length; k++) v[k] += Math.exp(-0.5 * Math.pow((k - pos) / 1.3, 2)) * (value - v[k]);
  }
  canvas.addEventListener("pointerdown", e => { const [x, y] = at(e); drag = strip(x, y); last = null; if (drag) { canvas.setPointerCapture(e.pointerId); push(x, y); e.preventDefault(); } });
  canvas.addEventListener("pointermove", e => { const [x, y] = at(e); if (drag) push(x, y); else canvas.style.cursor = strip(x, y) ? "crosshair" : "default"; });
  ["pointerup", "pointercancel"].forEach(t => canvas.addEventListener(t, () => { drag = null; }));
  canvas.addEventListener("touchstart", e => { const b = canvas.getBoundingClientRect(), t = e.touches[0]; if (strip(t.clientX - b.left, t.clientY - b.top)) e.preventDefault(); }, { passive: false });
  document.getElementById("next").addEventListener("click", () => { current = (current + 1) % examples.length; load(current); });
  window.addEventListener("resize", draw);
  load(0);
})();
