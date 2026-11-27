// Section alternate (WP2, blueprint 3 section 4): k-means by Lloyd's algorithm, one move at a time. The two steps of
// alternating factorization are named here: inference (centres fixed: each point takes its nearest centre, a one-hot
// code) and learning (codes fixed: each centre moves to the mean of its points). The equation box (kmeans mode) marks
// the tier of the move just made; the factorization picture X ≈ A Y under the scatter shows the same state, with the
// block that move changed outlined (Y after inference, A after learning). MATH.md 0.2.3 for the conventions.
// The run is deterministic, so it is computed once at load: the progress bar spans the whole run, start to convergence.
import * as ui from "./ui.js";
import { eqbox } from "./eqbox.js";
import { factorPic, hidpi, sized } from "./charts.js";
import { P, catColor, withAlpha, colorOf } from "./palette.js";

// ---------------------------------------------------------------- data (built in, seeded) and the start
const SEED = 9, PER = 30, SD = 0.55, K = 3;
const MEANS = [[-2.8, 0.5], [0.2, -0.6], [2.9, 0.55]];
const START = [[-4.3, 1.6], [-3.9, -1.6], [-3.0, 0.3]];   // poorly placed: all on the left; converges in 7 rounds
const SELECT0 = 18;                                         // opens selected: this point changes group twice
const MOVE_MS = 800, GLIDE_MS = 400;
const DOM = { x: [-4.7, 4.4], y: [-2.0, 2.2] };              // the plotted window, equal units on both axes

function mulberry32(s) {
  return () => { s |= 0; s = s + 0x6D2B79F5 | 0; let t = Math.imul(s ^ s >>> 15, 1 | s); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
}
function makeData() {
  const r = mulberry32(SEED), g = () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());
  const xs = [], ys = [];
  for (const [mx, my] of MEANS) for (let i = 0; i < PER; i++) { xs.push(mx + SD * g()); ys.push(my + SD * g()); }
  return { xs: Float64Array.from(xs), ys: Float64Array.from(ys), T: xs.length };
}

// ---------------------------------------------------------------- Lloyd's algorithm, exactly
// inference: each point to its nearest centre, ties to the lower index (strict <). Returns the new codes and how many changed.
function infer(D, C, prev) {
  const a = new Int8Array(D.T); let changed = 0;
  for (let t = 0; t < D.T; t++) {
    let best = 0, bd = Infinity;
    for (let j = 0; j < K; j++) { const dx = D.xs[t] - C[j][0], dy = D.ys[t] - C[j][1], d = dx * dx + dy * dy; if (d < bd) { bd = d; best = j; } }
    a[t] = best; if (best !== prev[t]) changed++;
  }
  return { a, changed };
}
// learning: each centre to the mean of its points; an empty group keeps its centre.
function learn(D, a, C) {
  return C.map((c, j) => {
    let sx = 0, sy = 0, n = 0;
    for (let t = 0; t < D.T; t++) if (a[t] === j) { sx += D.xs[t]; sy += D.ys[t]; n++; }
    return n ? [sx / n, sy / n] : [c[0], c[1]];
  });
}
// one move from a frame: the move after the start or a learning move is inference; after inference, learning.
// The run stops at the first inference move in which no point changes group.
function nextFrame(D, f) {
  const t = f.t + 1;
  if (f.phase !== "inference") {
    const { a, changed } = infer(D, f.C, f.a);
    const done = f.t > 0 && changed === 0;
    return { t, phase: "inference", a, C: f.C, Cprev: f.C, changed, done, doneLabel: done ? "converged" : undefined };
  }
  return { t, phase: "learning", a: f.a, C: learn(D, f.a, f.C), Cprev: f.C, changed: 0 };
}
const startFrame = D => ({ t: 0, phase: "start", a: new Int8Array(D.T).fill(-1), C: START.map(c => c.slice()), Cprev: START.map(c => c.slice()), changed: 0 });
// the whole run, from the start to the converged inference move (Lloyd's algorithm stops after finitely many rounds)
function wholeRun(D) {
  const run = [startFrame(D)];
  while (!run[run.length - 1].done && run.length < 200) run.push(nextFrame(D, run[run.length - 1]));
  return run;
}
const roundOf = t => (t === 0 ? "start" : t % 2 ? `round ${(t + 1) / 2} · inference` : `round ${t / 2} · learning`);

// ---------------------------------------------------------------- the section
export async function init(root, ctx) {
  const slot = ctx.slot("kmeans"), fig = slot.closest("figure");
  const D = makeData(), RUN = wholeRun(D), N = RUN.length - 1;
  const L = ui.simLayout({ parent: slot, side: 260, sideFirst: true });
  const boxHost = ui.h("div"), trHost = ui.h("div", { class: "alt-tr" });
  L.side.append(boxHost, trHost);
  const box = eqbox(boxHost, { state: "kmeans", mode: "kmeans", mark: [] });

  const plotHost = ui.h("div", { class: "alt-plot" }), cv = ui.h("canvas", { "aria-label": "scatter of the 90 points and the three centres" });
  plotHost.append(cv);
  const fpBox = ui.h("div"), fpHost = ui.h("div", { class: "alt-fp" }, fpBox);   // the picture is measured on fpBox, inside the padding
  L.view.append(plotHost, fpHost);   // the picture under the scatter, beside the rail: the figure is as tall as the rail

  // state shown, the live run's latest frame, and the selection shared by the scatter and the picture
  let cur = RUN[0], live = cur, sel = { sample: SELECT0 }, glide = null, lastMove = 0;

  // ---- the factorization picture: X (2 × T) ≈ A (2 × 3, the centres) × Y (3 × T, one-hot)
  const Xv = [Array.from(D.xs), Array.from(D.ys)];
  const m = Math.max(...Xv.flat().map(Math.abs)), RANGE = [-m, m];
  const Av = C => [C.map(c => c[0]), C.map(c => c[1])];
  const Yv = a => Array.from({ length: K }, (_, j) => Array.from(a, v => (v === j ? 1 : 0)));
  const fp = factorPic(fpBox, {
    M: { values: Xv, label: "X: the points", sub: `2 × ${D.T}`, role: "x", map: "div", range: RANGE },
    L: { values: Av(cur.C), label: "A: the centres", sub: "2 × 3, not to scale", role: "W", map: "div", range: RANGE },
    R: { values: Yv(cur.a), label: "Y: which centre each point belongs to", sub: `3 × ${D.T}`, role: "y", map: "seq", range: [0, 1] },
    op: "≈", layer: false, maxPx: 300,
    onSelect: s => { sel = s; drawPlot(); paintA(); },
  });
  const blk = k => fpHost.querySelector(`.fp-blk[data-k="${k}"]`);

  // ---- A, the centres, drawn wider than to scale: at the picture's one scale its 2 × 3 block is a few pixels wide.
  // The picture's own canvas for A stays (hidden); this one takes its place, on the same colour scale as X.
  // The picture lays its blocks out only once it is visible, so the canvas is put in place on the first paint after that.
  const AW = 54, AH = 24, aCv = ui.h("canvas", { class: "alt-a", "aria-label": "the centres A, one column per centre" });
  function paintA() {
    if (!aCv.isConnected) {
      const old = blk("L")?.querySelector("canvas.fp-cv");
      if (!old) return;
      old.classList.add("alt-a-off"); old.after(aCv);
    }
    const g = hidpi(aCv, AW, AH), cw = AW / K, ch = AH / 2, C = cur.C;
    for (let i = 0; i < 2; i++) for (let j = 0; j < K; j++) { g.fillStyle = colorOf("div", C[j][i], RANGE[0], RANGE[1]); g.fillRect(j * cw, i * ch, cw, ch); }
    g.strokeStyle = P.line; g.lineWidth = 1; g.strokeRect(.5, .5, AW - 1, AH - 1);
    const a = sel?.factor;
    if (a != null && a < K) {
      const out = (lw, c) => { g.lineWidth = lw; g.strokeStyle = c; g.strokeRect(a * cw + .75, .75, cw - 1.5, AH - 1.5); };
      out(3, P.surface); out(1.5, P.fg);
    }
  }
  const aPick = (ev, tip) => {
    const r = aCv.getBoundingClientRect(), j = Math.floor((ev.clientX - r.left) / (r.width / K));
    if (j < 0 || j >= K) { ui.hideTip(); return; }
    if (sel?.factor !== j) { sel = { factor: j }; fp.select(sel); drawPlot(); paintA(); }
    if (tip) { const c = cur.C[j]; ui.showTip(ev.clientX, ev.clientY, ui.tipRows(`centre ${j + 1}`, [{ name: "position", value: `(${ui.fmt(c[0], 2)}, ${ui.fmt(c[1], 2)})` }])); }
  };
  aCv.addEventListener("pointermove", ev => aPick(ev, true));
  aCv.addEventListener("pointerleave", () => ui.hideTip());
  aCv.addEventListener("click", ev => aPick(ev, false));
  sized(fpHost, () => paintA());   // after the picture's own layout (its observer was registered first), and on a theme change

  // ---- the scatter (own canvas: crosses, joining lines and the glide are not in the shared scatter)
  let geom = null;
  function drawPlot() {
    if (!geom) return;
    const { ctx: g, w, hh, X, Y } = geom, f = cur, small = w < 520;
    g.clearRect(0, 0, w, hh);
    const C = glide ? glide.C : f.C, rPt = small ? 3.1 : 3.6;
    // inference: faint lines from each point to its centre
    if (f.phase === "inference") {
      g.lineWidth = 1;
      for (let t = 0; t < D.T; t++) { const j = f.a[t]; if (j < 0) continue; g.strokeStyle = withAlpha(catColor(j), 0.32); g.beginPath(); g.moveTo(X(D.xs[t]), Y(D.ys[t])); g.lineTo(X(C[j][0]), Y(C[j][1])); g.stroke(); }
    }
    // learning: a dashed trail from each centre's old place
    if (f.phase === "learning") {
      g.setLineDash([4, 4]); g.lineWidth = 1.5;
      for (let j = 0; j < K; j++) { const p = f.Cprev[j]; if (p[0] === C[j][0] && p[1] === C[j][1]) continue; g.strokeStyle = withAlpha(catColor(j), 0.75); g.beginPath(); g.moveTo(X(p[0]), Y(p[1])); g.lineTo(X(C[j][0]), Y(C[j][1])); g.stroke(); }
      g.setLineDash([]);
    }
    // points, in their centre's colour (grey before the first inference)
    for (let t = 0; t < D.T; t++) {
      const j = f.a[t];
      g.beginPath(); g.arc(X(D.xs[t]), Y(D.ys[t]), rPt, 0, 2 * Math.PI);
      g.fillStyle = j < 0 ? P.mute2 : catColor(j); g.fill(); g.lineWidth = 1; g.strokeStyle = P.surface; g.stroke();
    }
    // the centres: crosses in the group colour on a surface halo
    const arm = small ? 6 : 7.5;
    for (let j = 0; j < K; j++) {
      const cx = X(C[j][0]), cy = Y(C[j][1]);
      const path = () => { g.beginPath(); g.moveTo(cx - arm, cy - arm); g.lineTo(cx + arm, cy + arm); g.moveTo(cx - arm, cy + arm); g.lineTo(cx + arm, cy - arm); };
      g.lineCap = "round"; path(); g.lineWidth = 6; g.strokeStyle = P.surface; g.stroke(); path(); g.lineWidth = 3; g.strokeStyle = catColor(j); g.stroke();
      g.lineCap = "butt";
    }
    // the selection: a point (sample) or a centre (factor)
    const ring = (x, y, r) => { g.beginPath(); g.arc(x, y, r, 0, 2 * Math.PI); g.lineWidth = 1.5; g.strokeStyle = P.fg; g.stroke(); };
    if (sel?.sample != null) ring(X(D.xs[sel.sample]), Y(D.ys[sel.sample]), rPt + 3.5);
    if (sel?.factor != null && sel.factor < K) ring(X(C[sel.factor][0]), Y(C[sel.factor][1]), arm + 5);
  }
  sized(plotHost, W => {
    const hh = Math.round(Math.max(184, Math.min(224, W * 0.42)));   // 12 px less than before: A is drawn taller (24 px)
    const pad = 12, dx = DOM.x[1] - DOM.x[0], dy = DOM.y[1] - DOM.y[0], s = Math.min((W - 2 * pad) / dx, (hh - 2 * pad) / dy);
    const ox = (W - s * dx) / 2, oy = (hh - s * dy) / 2;
    geom = { ctx: hidpi(cv, W, hh), w: W, hh, X: v => ox + (v - DOM.x[0]) * s, Y: v => hh - oy - (v - DOM.y[0]) * s };
    drawPlot();
  });
  // pointing at or tapping a point selects it (its column in X and Y); a centre selects its factor
  const nearest = ev => {
    if (!geom) return null;
    const r = cv.getBoundingClientRect(), px = ev.clientX - r.left, py = ev.clientY - r.top, C = cur.C;
    let best = null, bd = 144;
    for (let j = 0; j < K; j++) { const d = (geom.X(C[j][0]) - px) ** 2 + (geom.Y(C[j][1]) - py) ** 2; if (d < bd) { bd = d; best = { factor: j }; } }
    if (best) return best;
    for (let t = 0; t < D.T; t++) { const d = (geom.X(D.xs[t]) - px) ** 2 + (geom.Y(D.ys[t]) - py) ** 2; if (d < bd) { bd = d; best = { sample: t }; } }
    return best;
  };
  const pick = (ev, tip) => {
    const s = nearest(ev); if (!s) { ui.hideTip(); return; }
    if (s.sample !== sel?.sample || s.factor !== sel?.factor) { sel = s; fp.select(s); drawPlot(); paintA(); }
    if (!tip) return;
    if (s.sample != null) { const j = cur.a[s.sample]; ui.showTip(ev.clientX, ev.clientY, ui.tipRows(`point ${s.sample + 1}`, [{ name: "centre", value: j < 0 ? "none yet" : j + 1 }])); }
    else { const c = cur.C[s.factor]; ui.showTip(ev.clientX, ev.clientY, ui.tipRows(`centre ${s.factor + 1}`, [{ name: "position", value: `(${ui.fmt(c[0], 2)}, ${ui.fmt(c[1], 2)})` }, { name: "points", value: cur.a.reduce((n, v) => n + (v === s.factor), 0) }])); }
  };
  cv.addEventListener("pointermove", ev => pick(ev, true));
  cv.addEventListener("pointerleave", () => ui.hideTip());
  cv.addEventListener("click", ev => pick(ev, false));

  // ---- one state everywhere: scatter, picture (and the outlined block), the box's marked tier
  function show(f, animate = false) {
    cur = f;
    if (glide) { cancelAnimationFrame(glide.raf); glide = null; }
    fp.update({ L: { values: Av(f.C) }, R: { values: Yv(f.a) } });
    paintA();
    prog.value = f.t; prog.setAttribute("aria-valuetext", roundOf(f.t));
    blk("R")?.classList.toggle("alt-upd", f.phase === "inference");
    blk("L")?.classList.toggle("alt-upd", f.phase === "learning");
    box.set({ mark: f.phase === "inference" ? ["inference"] : f.phase === "learning" ? ["learning"] : [] });
    if (animate && f.phase === "learning" && ctx.visible !== false && !ui.reducedMotion()) {
      const t0 = performance.now(), from = f.Cprev, to = f.C;
      const step = now => {
        const u = Math.min(1, (now - t0) / GLIDE_MS), e = u < .5 ? 2 * u * u : 1 - 2 * (1 - u) * (1 - u);
        glide.C = from.map((p, j) => [p[0] + (to[j][0] - p[0]) * e, p[1] + (to[j][1] - p[1]) * e]);
        if (u >= 1) { glide = null; drawPlot(); return; }
        drawPlot(); glide.raf = requestAnimationFrame(step);
      };
      glide = { C: from, raf: requestAnimationFrame(step) };
    }
    drawPlot();
  }

  const prog = ui.h("input", { type: "range", class: "u-scrub alt-prog", min: 0, max: N, step: 1, value: 0,
    "aria-label": `Progress through the run: ${N} moves, from the start to convergence` });

  // ---- transport: one move per click (manual), one move per 0.8 s when playing; autoplay off; done at convergence
  const tr = ui.transport({
    parent: trHost, watch: fig, speeds: [1], autoplay: false, timeFmt: roundOf,
    onTick: (sp, { manual } = {}) => {
      const now = performance.now();
      if (live.done) { queueMicrotask(() => { tr.pause(); tr.setStatus(live.doneLabel); }); return null; }
      if (!manual && now - lastMove < MOVE_MS / (sp || 1)) return null;
      lastMove = now;
      live = RUN[live.t + 1];
      show(live, true);
      return live;
    },
    onSeek: f => { if (f !== cur) show(f); },   // the transport's redraw at rest after a step: the frame is already drawn (and may be gliding)
    onRestore: f => { live = f; lastMove = 0; show(f); },
    onReset: () => { live = RUN[0]; lastMove = 0; return live; },
  });
  // progress over the whole run (the transport's own scrubber spans only the moves recorded so far, so it would read
  // full from the first move on): dragging it jumps to that move; play and step continue from there
  const wrap = tr.el.querySelector(".u-scrub-wrap");
  wrap.querySelector(".u-scrub").hidden = true;
  wrap.prepend(prog);
  prog.addEventListener("input", () => {
    tr.pause();
    const f = RUN[+prog.value];
    live = f; lastMove = 0;
    tr.clearHistory({ all: true }); tr.record(f); tr.setStatus(f.done ? f.doneLabel : "");
    show(f);
  });
  tr.record(live);
  show(live);
  fp.select(sel);
}
