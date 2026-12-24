/* The cover: the fitted weights of three datasets, multiplied by the score of one individual.
   Moving across the picture changes the individual, and the three patterns change together. */
(function () {
  const canvas = document.getElementById("field");
  if (!canvas) return;
  const data = JSON.parse(document.getElementById("field-data").textContent);
  const S = data.s, n = S.length, [[a], [b1, b2], [c1, c2, c3]] = data.v;
  const R = a.length, B = b2.length, C = c2.length, K = c3.length;
  const INK = "#0E2238", BLUE = "#1A5296", RED = "#D64A2B", PALE = "#93A7B4";   // blue is positive, red is negative
  const ctx = canvas.getContext("2d"), still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const rank = [...S.keys()].sort((i, j) => Math.min(...S[j]) - Math.min(...S[i]));      // strongest first
  const opposite = [...S.keys()].sort((i, j) => Math.max(...S[i]) - Math.max(...S[j]));  // most negative first
  let person = rank[0], now = S[person].slice(), moving = false, touched = false;

  function draw() {
    const W = canvas.parentElement.clientWidth, narrow = matchMedia("(max-width: 860px)").matches, phone = narrow && W < 700, dpr = window.devicePixelRatio || 1;
    const label = 20, info = 24, strip = narrow ? 66 : Math.max(44, Math.min(84, canvas.parentElement.clientHeight * 0.2));
    const wide = 1 + 2 + B, last = K * C + K - 1;
    let p, q, p2, H;
    if (phone) {               // datasets 1 and 2 above dataset 3
      p = q = W / wide; p2 = W / last;
      H = 2 * label + R * p + 12 + R * p2 + info + strip;
      canvas.style.height = H + "px";
    } else if (narrow) {       // tablets: side by side, as high as needed
      p = q = p2 = W / (wide + 2 + last); H = label + R * p + info + strip;
      canvas.style.height = H + "px";
    } else {                   // side by side, in the height that is left
      canvas.style.height = "";
      H = canvas.parentElement.clientHeight;
      p = Math.min(W / (wide + 2 + last), (H - label - info - strip) / R);
      q = Math.min(W / (wide + 2 + last), p * 1.9); p2 = p;
    }
    canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.font = '700 13px Heros, "Helvetica Neue", Helvetica, Arial, sans-serif'; ctx.textBaseline = "alphabetic";
    const dot = (x, y, r, z) => { ctx.fillStyle = z >= 0 ? BLUE : RED; ctx.beginPath(); ctx.arc(x, y, r * (0.05 + 0.44 * Math.sqrt(Math.abs(z))), 0, 7); ctx.fill(); };
    const name = (s, x, y) => { ctx.fillStyle = INK; ctx.fillText(s, x, y); };

    // the three patterns: weight × score
    const y1 = label, x3 = phone ? 0 : (wide + 2) * q, q3 = phone ? p2 : q, y3 = phone ? 2 * label + R * p + 12 : label;
    name(String(R), 0, 12); name(`${R} × ${B}`, 3 * q, 12); name(`${R} × ${C} × ${K}`, x3, y3 - 8);
    for (let i = 0; i < R; i++) {
      dot(q / 2, y1 + (i + 0.5) * p, p, a[i] * now[0]);
      for (let j = 0; j < B; j++) dot((j + 3.5) * q, y1 + (i + 0.5) * p, p, b1[i] * b2[j] * now[1]);
      for (let k = 0; k < K; k++) for (let j = 0; j < C; j++) dot(x3 + (k * (C + 1) + j + 0.5) * q3, y3 + (i + 0.5) * p2, p2, c1[i] * c2[j] * c3[k] * now[2]);
    }

    // the scores: three bars for each individual, one for each dataset
    const mid = H - strip / 2, step = W / n;
    ctx.fillStyle = INK; ctx.fillRect(0, mid - 0.5, W, 1);
    for (let k = 0; k < n; k++) for (let d = 0; d < 3; d++) {
      const z = (k === person ? now : S[k])[d], h = Math.abs(z) * strip * 0.5;
      ctx.fillStyle = k !== person ? PALE : z >= 0 ? BLUE : RED;
      ctx.fillRect((k + 0.1 + d * 0.27) * step, z >= 0 ? mid - h : mid, Math.max(1, step * 0.24), h);
    }
    const text = `individual ${person + 1}`, w = ctx.measureText(text).width, x = Math.min(W - w, Math.max(0, (person + 0.5) * step - w / 2)), y = H - strip - 8;
    name(text, x, y);
    if (!touched) {
      const hint = phone ? "Swipe across for another one" : `Scores of ${n} simulated individuals. Move across to see another one.`, hw = ctx.measureText(hint).width;
      if (x > hw + 20) name(hint, 0, y); else if (x + w + 20 < W - hw) name(hint, W - hw, y);
    }
  }

  function step() {            // glide to the scores of the chosen individual
    let far = 0;
    now = now.map((z, d) => { const gap = S[person][d] - z; far = Math.max(far, Math.abs(gap)); return z + gap * 0.22; });
    if (far < 0.004) { now = S[person].slice(); moving = false; draw(); return; }
    draw(); requestAnimationFrame(step);
  }
  function show(k) {
    person = Math.max(0, Math.min(n - 1, k));
    canvas.setAttribute("aria-valuenow", person + 1);
    canvas.setAttribute("aria-valuetext", `individual ${person + 1}, scores ${S[person].map(z => z.toFixed(1)).join(", ")}`);
    if (still) { now = S[person].slice(); draw(); } else if (!moving) { moving = true; requestAnimationFrame(step); }
  }
  function pick(e) { touched = true; const b = canvas.getBoundingClientRect(); const k = Math.floor((e.clientX - b.left) / b.width * n); if (k !== person) show(k); }
  canvas.addEventListener("pointermove", pick);
  canvas.addEventListener("pointerdown", pick);
  canvas.addEventListener("keydown", e => {
    const move = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1 }[e.key];
    if (move) { touched = true; show(person + move); e.preventDefault(); }
  });
  canvas.setAttribute("aria-valuemax", n);
  addEventListener("resize", draw);
  if (document.fonts) document.fonts.load("700 13px Heros").then(draw, draw);
  show(person); draw();
  // a short demonstration, unless the visitor is already moving or prefers no motion
  if (!still) [opposite[0], rank[2], opposite[2], rank[0]].forEach((k, i) => setTimeout(() => { if (!touched) show(k); }, 900 + 1100 * i));
})();
