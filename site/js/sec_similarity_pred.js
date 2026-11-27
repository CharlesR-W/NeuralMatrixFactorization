// Section "similarity", figure 2: predictive similarity (MATH.md 4.7), following Zenari et al. (2026) Eqs. 5-8 with
// the predictive features fixed offline. The toy is regenerated here from the lab's PRNG stream (checked against the
// stored datasets); the score matrix G is computed from it; the circuits are the certified rotation presets, run live.
import * as ui from "./ui.js";
import * as E from "./engine/index.js";
import { heatmap, linkHeatmaps } from "./charts.js";
import { ringPlot } from "./ring.js";
import { P, catColor, colorOf } from "./palette.js";
import { dotChart, range, DEG } from "./sec_nonlin_util.js";

const COND = [
  { value: "pred", label: "predictive $GG^\\top$", state: "rotation.predictive.nonneg.decay", ds: "rotation_pred", mat: "pred" },
  { value: "shuf", label: "control: pairing shuffled", state: "rotation.shuffled.nonneg.decay", ds: "rotation_shuf", mat: "shuf" },
  { value: "geom", label: "control: raw increments", state: "rotation.increments.nonneg.decay", ds: "rotation_geom", mat: "geom" },
];
const MATS = [
  { value: "G", label: "score $G$", title: "past t against future s; an intermediate, not a target" },
  { value: "pred", label: "target $c\\,GG^\\top$", title: "the predictive circuit's target, the Gram matrix of its input features" },
  { value: "shuf", label: "shuffled $c\\,GG^\\top$", title: "the same with the future increments permuted in time" },
  { value: "geom", label: "raw $\\hat P^\\top\\hat P$", title: "geometric similarity of the past increments, rescaled to unit mean squared norm" },
];
// Phase lock and in-sample decode error of the shuffled control over 8 shuffles x 2 data seeds (lab/results/
// predictive_controls.json, groups P5-shuf-n6-d0 / -d1; MATH.md 4.7.2: 0.27-0.59, median 0.44-0.48; 39-73 degrees).
const SHUF16 = {
  lock: [0.569, 0.585, 0.273, 0.492, 0.432, 0.305, 0.432, 0.44, 0.512, 0.336, 0.462, 0.58, 0.406, 0.447, 0.528, 0.499],
  dec: [47.8, 39.4, 72.7, 45.3, 59.4, 68.1, 58.6, 62.1, 54.0, 63.0, 51.9, 47.6, 59.2, 51.9, 51.8, 50.6],
};
const TOY = { T: 400, omega: 2 * Math.PI / 25, phaseNoise: 0.05, nuisance: 0.5, nNuis: 6, tau: 1, zeta: 2 };
// While learning: the ring plot (canvas) every other frame, the readouts and stat tiles at most every 100 ms, the two
// reference strips every 300 ms (ui.every aligns these with the transport readout); everything on seek and pause.
const domDue = ui.every(100), heavyDue = ui.every(300);

export async function predictiveFigure(ctx, m) {
  const slot = ctx.slot("predictive");
  const ds = Object.fromEntries(await Promise.all(COND.map(async c => [c.value, await m.dataset(c.ds)])));
  const T = TOY.T, phase = ds.pred.phase;
  // the ring shows each unit's mean response in 10° bins of the phase (400 noisy time steps), as the hero and the zoo do
  const NB = 36, TAU = 2 * Math.PI, binOf = Array.from(phase, v => Math.min(NB - 1, Math.floor((((v % TAU) + TAU) % TAU) / TAU * NB)));
  const binCount = binOf.reduce((c, b) => (c[b]++, c), new Float64Array(NB)), binAngles = Array.from({ length: NB }, (_, b) => (b + 0.5) / NB * TAU);
  const binned = Array.from({ length: 6 }, () => new Float64Array(NB));
  const binY = Y => { binned.forEach(r => r.fill(0)); for (let t = 0; t < T; t++) for (let a = 0; a < 6; a++) binned[a][binOf[t]] += Y[a * T + t]; binned.forEach(r => { for (let b = 0; b < NB; b++) r[b] = binCount[b] ? r[b] / binCount[b] : 0; }); return binned; };
  const toy = regenerate();
  const check = verify(toy, ds);
  const order = range(T).sort((a, b) => phase[a] - phase[b]);

  // the matrices (T x T, row-major), each with a fixed symmetric colour range
  const gram = X => { const out = new Float32Array(T * T); const d = X.r; for (let s = 0; s < T; s++) for (let t = s; t < T; t++) { let v = 0; for (let i = 0; i < d; i++) v += X.a[i * T + s] * X.a[i * T + t]; out[s * T + t] = out[t * T + s] = v; } return out; };
  const mats = { pred: gram(ds.pred.X), shuf: gram(ds.shuf.X), geom: gram(ds.geom.X), G: check.ok ? check.G : null };
  const rangeOf = a => { const v = Array.from(a, Math.abs).sort((p, q) => p - q); return v[Math.floor(0.995 * (v.length - 1))]; };
  const mrange = Object.fromEntries(Object.entries(mats).map(([k, a]) => [k, a ? rangeOf(a) : 1]));

  let cond = COND.some(c => c.value === ctx.param("input", "pred")) ? ctx.param("input", "pred") : "pred";
  let view = MATS.some(x => x.value === ctx.param("matrix", "")) ? ctx.param("matrix", "") : cond;
  let byPhase = !ctx.param("time", false);
  let seed = [0, 1, 2, 3, 4].includes(ctx.param("seed", 0)) ? ctx.param("seed", 0) : 0;
  const entryOf = c => m.state(COND.find(x => x.value === c).state);
  let sim = new E.Sim(m, entryOf(cond), ds[cond], { seed });
  const amp = {};
  for (const c of COND) { const f = await m.fixture(c.state); amp[c.value] = 1.08 * Math.max(...binY(Float64Array.from(f.batch.final.Y.flat())).flatMap(r => Array.from(r))); }

  // ---------------------------------------------------------------- layout
  slot.replaceChildren();
  const caveat = ui.callout({ kind: "caveat", title: "A demonstration with fixed features",
    html: "<p>The predictive features $\\tilde x_t = Bp_t$ are computed once, offline, from statistics of the whole dataset ($C_{pp}^{-1}$, $C_{ff}^{-1/2}$): that is where the nonlocal part lives. The circuit then learns with its ordinary local rules on these fixed inputs. This is not a reproduction of the learning rule of Zenari et al. (arXiv 2611.07809).</p>" });
  caveat.el.classList.add("similarity-caveat");
  const rowA = ui.h("div", { class: "similarity-rowA" });
  const toyBox = ui.h("div", { class: "similarity-toy" }), matBox = ui.h("div", { class: "similarity-mat" });
  const toyCv = ui.h("canvas", { class: "similarity-toycv", "aria-label": "the toy system: a point turning on a circle, and the past and future increments with their eight components" });
  const toyCtl = ui.h("div", { class: "similarity-toyctl" });
  const playT = ui.toggle({ parent: toyCtl, label: "animate", value: !ui.reducedMotion(), onChange: v => { toyOn = v; } });
  const tRead = ui.h("span", { class: "mute similarity-tread" }); toyCtl.append(tRead);
  toyBox.append(ui.h("div", { class: "chart-title", html: "<span>The toy</span><span class=\"mute\">a noisy rotation plus six noise dimensions</span>" }), toyCv, toyCtl);
  const matSeg = ui.segmented({ label: "matrix", options: MATS.map(x => ({ value: x.value, label: x.label, title: x.title })), value: view, onChange: v => { view = v; write(); drawMatrix(); } });
  const ordSeg = ui.segmented({ label: "order samples by", options: [{ value: "phase", label: "rotation phase" }, { value: "time", label: "time" }], value: byPhase ? "phase" : "time",
    onChange: v => { byPhase = v === "phase"; write(); drawMatrix(); } });
  const matTitle = ui.h("div", { class: "chart-title" }), hmBox = ui.h("div"), matNote = ui.h("p", { class: "similarity-matnote mute" });
  matBox.append(ui.h("div", { class: "similarity-matctl" }, matSeg.el, ordSeg.el), matTitle, hmBox, matNote);
  rowA.append(toyBox, matBox);

  const rowB = ui.h("div", { class: "similarity-rowB" });
  const ctl = ui.h("div", { class: "similarity-circctl" });
  const condSeg = ui.segmented({ parent: ctl, label: "input similarity", options: COND.map(c => ({ value: c.value, label: c.label })), value: cond,
    onChange: v => { cond = v; view = v; matSeg.set(view); write(); switchCond(); drawMatrix(); } });
  const seedSeg = ui.segmented({ parent: ctl, label: "seed", options: [0, 1, 2, 3, 4].map(s => ({ value: s, label: String(s) })), value: seed,
    onChange: v => { seed = v; write(); switchCond(); } });
  const tp = ui.transport({ parent: ctl, watch: slot.closest("figure"), autoplay: true, speeds: [2, 8, 32], speed: 8, timeFmt: t => `step ${ui.fmtInt(t)}`,
    onTick: sp => { sim.step(sp, { timeBudgetMs: 9 }); const dom = domDue(), heavy = dom && heavyDue(); return frame(heavy, !dom); },
    onSeek: f => drawLearned(f), onReset: () => { sim.reset({ seed }); return frame(true); } });
  const ringBox = ui.h("div");
  const stats = ui.stats({ cols: 2, items: [
    { key: "lock", label: "phase lock (mean)", fmt: v => ui.fmtFixed(v, 2), help: "each unit's mean resultant length over the rotation phase, averaged over the six units; 1 = all of a unit's activity at one phase" },
    { key: "dec", label: "decode error (in-sample)", fmt: v => (Number.isFinite(v) ? `${ui.fmtFixed(v, 1)}°` : "–"), help: "population-vector estimate of the phase, with unit centres fitted on the same samples; samples with no activity are left out" },
    { key: "frac", label: "samples decoded", fmt: v => ui.fmtPct(v, 0), help: "fraction of the 400 samples with any activity (the decode error uses only these)" },
    { key: "n", label: "steps", fmt: v => ui.fmtInt(v) },
  ] });
  const status = ui.h("p", { class: "similarity-status" });
  const lockBox = ui.h("div"), decBox = ui.h("div");
  rowB.append(ctl,
    ui.h("div", { class: "similarity-circbody" },
      ui.h("div", {}, ui.h("div", { class: "chart-title", html: "<span>Learned fields against the rotation's phase</span> <span class='mute'>mean response in 10° bins</span>" }), ringBox),
      ui.h("div", { class: "similarity-circside" }, stats.el, status)),
    ui.h("div", { class: "chart-title similarity-refhead", html: "<span>Measured on the validation runs</span><span class=\"mute\">filled: the certified state, five circuit seeds · hollow: eight shuffles × two data seeds · ring: your run, live</span>" }),
    ui.h("div", { class: "chart-row similarity-refrow" }, lockBox, decBox));
  slot.append(caveat.el, rowA, rowB);
  if (!check.ok) matNote.textContent = `The regenerated toy did not match the stored dataset (max difference ${ui.fmt(check.err)}), so G is not drawn.`;
  ctx.renderMath(slot);

  // ---------------------------------------------------------------- the matrix view
  const disp = new Float32Array(T * T);
  const hm = heatmap(hmBox, { values: disp, rows: T, cols: T, map: "div", range: [-1, 1], size: 340, xlabel: "", ylabel: "", zlabel: "",
    tooltip: (i, j) => { const [s, t] = byPhase ? [order[i], order[j]] : [i, j]; return ui.tipRows(null, [{ name: view === "G" ? "past s, future t" : "moments s, t", value: `${s}, ${t}` }, { name: "phases", value: `${Math.round(phase[s] * DEG)}°, ${Math.round(phase[t] * DEG)}°` }, { name: "value", value: ui.fmt(disp[i * T + j]) }]); },
    onHover: (i, j) => { hov = i == null ? null : [byPhase ? order[i] : i, byPhase ? order[j] : j]; drawToy(); } });
  let hov = null;
  function drawMatrix() {
    const A = mats[view];
    if (!A) { hm.update({ values: new Float32Array(T * T).fill(NaN) }); return; }
    for (let i = 0; i < T; i++) { const s = byPhase ? order[i] : i; for (let j = 0; j < T; j++) { const t = byPhase ? order[j] : j; disp[i * T + j] = A[s * T + t]; } }
    const r = mrange[view];
    const ax = byPhase ? "samples ordered by rotation phase" : "samples in time order";
    hm.update({ values: disp, range: [-r, r], xlabel: view === "G" ? `future (${ax})` : ax, ylabel: view === "G" ? "past" : "", zlabel: { G: "$G_{st}$", pred: "$c\\,(GG^\\top)_{st}$", shuf: "$c\\,(GG^\\top)_{st}$ (shuffled)", geom: "$(\\hat P^\\top\\hat P)_{st}$" }[view] });
    const x = MATS.find(z => z.value === view);
    matTitle.innerHTML = `<span>${{ G: "The score matrix $G$: how well past $s$ predicts future $t$", pred: "The predictive target $c\\,GG^\\top$: two pasts are similar when they predict alike", shuf: "The shuffled control's target $c\\,GG^\\top$", geom: "Raw geometric similarity $\\hat P^\\top\\hat P$ of the past increments, rescaled to $\\langle\\lVert\\hat p\\rVert^2\\rangle=1$" }[view]}</span>`;
    matNote.textContent = check.ok ? ({ G: "Not symmetric, and not what the circuit fits: it is the intermediate whose GGᵀ is the target.", pred: "The Gram matrix of the fixed features B pₜ, equal to GGᵀ up to the scale c (checked on this page).", shuf: "The future increments are permuted in time before G is formed; the past increments are unchanged.", geom: "Dominated by the six noise dimensions, which carry 97.9% of the increments' variance." }[view] + ` Colour range ±${ui.fmt(mrange[view], 2)}.`) : matNote.textContent;
    ctx.renderMath(matTitle);
    void x;
  }

  // ---------------------------------------------------------------- the toy animation
  // the toy steps every 0.14 s; it is drawn in the frames ui.every aligns with the other throttled DOM updates
  let toyOn = playT.get(), tToy = 0, acc = 0, toyPending = false, toyW = 0;
  const toyDue = ui.every(100);
  ui.animate(toyCv, dt => {
    const due = toyDue();
    if (!toyOn) return;
    acc += dt; if (acc > 0.14) { acc = 0; tToy = (tToy + 1) % T; toyPending = true; }
    if (toyPending && due) { toyPending = false; drawToy(); }
  });
  new ResizeObserver(() => { toyW = Math.floor(toyBox.clientWidth); drawToy(); }).observe(toyBox);
  window.addEventListener("palettechange", () => { if (slot.isConnected) { drawToy(); } });
  function drawToy() {
    const W = toyW || Math.floor(toyBox.clientWidth); if (!W) return;
    const narrow = W < 480, t = hov ? hov[0] : tToy, H = narrow ? 520 : Math.round(Math.min(330, W * 0.78));
    const c = hidpiCanvas(toyCv, W, H);
    const R = narrow ? Math.min(100, W * 0.3) : Math.min(H * 0.36, W * 0.22), cx = narrow ? W / 2 : R + 22, cy = narrow ? R + 12 : H / 2;
    // circle and trail
    c.strokeStyle = P.axis; c.lineWidth = 1; c.beginPath(); c.arc(cx, cy, R, 0, 2 * Math.PI); c.stroke();
    const pt = s => [cx + R * Math.cos(toy.phi[s]), cy - R * Math.sin(toy.phi[s])];
    c.fillStyle = P.mute2;
    for (let k = 1; k <= 10; k++) { const s = t - k; if (s < 0) break; const [x, y] = pt(s); c.globalAlpha = 1 - k / 11; c.beginPath(); c.arc(x, y, 2.4, 0, 2 * Math.PI); c.fill(); }
    c.globalAlpha = 1;
    arrow(c, pt(t), pt(t + TOY.tau), P.cat[0], 2.4);
    arrow(c, pt(t + TOY.zeta), pt(t + TOY.zeta + TOY.tau), P.cat[2], 2.4);
    c.fillStyle = P.fg; const [x0, y0] = pt(t); c.beginPath(); c.arc(x0, y0, 4.5, 0, 2 * Math.PI); c.fill();
    c.font = "11px Inter, system-ui, sans-serif"; c.fillStyle = P.mute; c.textAlign = "center"; c.textBaseline = "top";
    c.fillText("dimensions 1-2", cx, cy + R + 8);
    // bars: the 8 components of p_t and f_t
    const top0 = narrow ? 2 * R + 46 : 0, bx = narrow ? 4 : cx + R + 34, bw = W - bx - 8, rowH = narrow ? (H - top0 - 30) / 2 : (H - 40) / 2;
    const bars = (vec, y0r, col, label) => {
      c.fillStyle = P.ink2; c.font = "600 11px Inter, system-ui, sans-serif"; c.textAlign = "left"; c.textBaseline = "top";
      c.fillText(label, bx, y0r);
      const n = vec.length, gap = 4, w = Math.max(4, (bw - gap * (n - 1)) / n), mid = y0r + 18 + (rowH - 30) / 2, sc = (rowH - 34) / 2 / 1.6;
      c.strokeStyle = P.axis; c.beginPath(); c.moveTo(bx, mid + .5); c.lineTo(bx + bw, mid + .5); c.stroke();
      vec.forEach((v, i) => { const h = Math.max(-1.6, Math.min(1.6, v)) * sc, x = bx + i * (w + gap); c.fillStyle = i < 2 ? col : P.mute2; c.fillRect(x, h > 0 ? mid - h : mid, w, Math.abs(h) || 1); });
      c.fillStyle = P.mute; c.font = "10.5px Inter, system-ui, sans-serif"; c.textAlign = "center";
      c.fillText("rotation", bx + (w * 2 + gap) / 2, mid + (rowH - 30) / 2 + 2);
      c.fillText("noise", bx + 2 * (w + gap) + (bw - 2 * (w + gap)) / 2, mid + (rowH - 30) / 2 + 2);
    };
    bars(toy.P[t], top0 + 6, P.cat[0], `past increment pₜ = z(t+1) − z(t)`);
    bars(toy.F[t], top0 + 6 + rowH + 14, P.cat[2], `future increment fₜ = z(t+3) − z(t+2)`);
    const rd = (hov ? `row moment s = ${t} of the hovered cell` : `moment t = ${t}`) + `; phase ${Math.round(phase[t] * DEG)}° (middle of the past increment)`;
    if (tRead.textContent !== rd) tRead.textContent = rd;
  }
  function arrow(c, [x1, y1], [x2, y2], col, w) {
    const a = Math.atan2(y2 - y1, x2 - x1), L = Math.hypot(x2 - x1, y2 - y1), h = Math.min(9, L * 0.6);
    c.strokeStyle = col; c.fillStyle = col; c.lineWidth = w; c.beginPath(); c.moveTo(x1, y1); c.lineTo(x2 - h * 0.6 * Math.cos(a), y2 - h * 0.6 * Math.sin(a)); c.stroke();
    c.beginPath(); c.moveTo(x2, y2); c.lineTo(x2 - h * Math.cos(a - 0.45), y2 - h * Math.sin(a - 0.45)); c.lineTo(x2 - h * Math.cos(a + 0.45), y2 - h * Math.sin(a + 0.45)); c.closePath(); c.fill();
  }

  // ---------------------------------------------------------------- the circuit
  const rp = ringPlot(ringBox, { angles: binAngles, fields: [], size: 300, range: amp[cond], colors: range(6).map(catColor), showData: false,
    tooltip: (a, i) => ui.tipRows(`neuron ${a + 1}`, [{ name: "phase", value: `${Math.round(binAngles[i] * DEG - 5)}–${Math.round(binAngles[i] * DEG + 5)}°` }, { name: `mean response (${binCount[i]} steps)`, value: ui.fmt(binned[a][i]), color: catColor(a), shape: "line" }]) });
  let curY = null, live = null;
  function frame(heavy, canvasOnly = false) {
    const s = sim.snapshot({ gram: false });
    const f = { t: s.n, Y: s.Y.a.slice(), reason: s.reason, fc: s.firstCrossing, cond };
    if (sim.done) { f.done = true; f.doneLabel = s.reason === "criterion" ? "converged (learning residual < 10⁻⁴)" : `stopped: ${s.reason}`; }
    drawLearned(f, heavy || f.done, canvasOnly && !f.done);
    return f;
  }
  let drawn = 0;
  function drawLearned(f, heavy = true, canvasOnly = false) {
    curY = f.Y;
    if (canvasOnly && drawn++ % 2) return;   // between throttled frames the 400-point ring redraws every other frame (~30 Hz)
    const Y = new E.Mat(6, T, f.Y);
    rp.update({ fields: binY(f.Y), range: amp[f.cond] });
    if (canvasOnly) return;
    const lock = E.readouts.phaseLock(Y, phase), lm = lock.reduce((p, v) => p + v, 0) / lock.length;
    const dec = E.readouts.phaseDecodeError(Y, phase);
    stats.update({ lock: lm, dec: dec.frac > 0 ? dec.err : NaN, frac: dec.frac, n: f.t });
    status.textContent = f.reason === "criterion" ? `Converged at step ${f.fc}.` : f.reason === "running" ? "Learning." : `Stopped: ${f.reason}.`;
    live = { lock: lm, dec: dec.frac > 0 ? dec.err : null, cond: f.cond, done: f.reason === "criterion" };
    if (heavy) drawRefs();
  }
  function switchCond() {
    condSeg.set(cond); seedSeg.set(seed);
    sim = new E.Sim(m, entryOf(cond), ds[cond], { seed });
    tp.reset(); if (!tp.playing) tp.play();
  }

  // ---------------------------------------------------------------- reference values
  const groups = [{ label: "predictive GGᵀ" }, { label: "shuffled (shuffle 0)" }, { label: "shuffled (16 pairings)" }, { label: "raw increments" }];
  const gIdx = { pred: 0, shuf: 1, geom: 3 };
  const man = c => m.state(COND.find(x => x.value === c).state).expected;
  const fixedPts = {};   // the measured points never change: build them (and their tooltips) once
  function refPoints(key, scale) {
    const pts = (fixedPts[key] ||= fixedPoints(key, scale)).slice();
    if (live && (key === "phase_lock_mean" || live.dec != null)) pts.push({ g: gIdx[live.cond], x: key === "phase_lock_mean" ? live.lock : live.dec, r: 5.5, filled: false, ring: true, color: "--c-y",
      tip: ui.tipRows("your run (live)", [{ name: scale, value: ui.fmt(key === "phase_lock_mean" ? live.lock : live.dec, 3) }], live.done ? "converged" : "still learning") });
    return pts;
  }
  function fixedPoints(key, scale) {
    const pts = [];
    for (const c of ["pred", "shuf", "geom"]) for (const v of man(c)[key].all) pts.push({ g: gIdx[c], x: v, jitter: true, r: 3.6, color: "--fg", tip: ui.tipRows(groups[gIdx[c]].label, [{ name: scale, value: ui.fmt(v, 3) }], "certified state, validation seed (data seed 0)") });
    for (const v of key === "phase_lock_mean" ? SHUF16.lock : SHUF16.dec) pts.push({ g: 2, x: v, jitter: true, r: 3.6, filled: false, color: "--fg", tip: ui.tipRows("shuffled pairing", [{ name: scale, value: ui.fmt(v, 3) }], "one of 8 shuffles × 2 data seeds (parameter scan)") });
    return pts;
  }
  const lockC = dotChart(lockBox, { groups, points: [], xrange: [0, 1], xlabel: "phase lock (mean resultant)", height: 170 });
  const decC = dotChart(decBox, { groups, points: [], xrange: [0, 95], xlabel: "decode error, in-sample (degrees)", height: 170, refs: [{ x: 90, label: "90°: uniform", anchor: "end" }] });
  function drawRefs() {
    lockC.update({ points: refPoints("phase_lock_mean", "phase lock"), bars: [{ g: 2, lo: Math.min(...SHUF16.lock), hi: Math.max(...SHUF16.lock) }] });
    decC.update({ points: refPoints("decode_err_deg", "decode error (°)"), bars: [{ g: 2, lo: Math.min(...SHUF16.dec), hi: Math.max(...SHUF16.dec) }] });
  }

  function write() { ctx.setParams({ input: cond === "pred" ? null : cond, matrix: view === cond ? null : view, time: byPhase ? null : true, seed: seed || null }); }
  ctx.onParams(q => {
    const c = q.get("input") ?? "pred", s = +(q.get("seed") ?? 0);
    const nc = COND.some(x => x.value === c) ? c : "pred", ns = [0, 1, 2, 3, 4].includes(s) ? s : 0;
    const v = q.get("matrix"); view = MATS.some(x => x.value === v) ? v : nc; byPhase = !(q.get("time") === "1" || q.get("time") === "true");
    matSeg.set(view); ordSeg.set(byPhase ? "phase" : "time"); drawMatrix();
    if (nc !== cond || ns !== seed) { cond = nc; seed = ns; switchCond(); }
  });
  drawMatrix(); drawToy(); drawRefs();
  tp.reset();
}

// ---------------------------------------------------------------- toy data (nmf/data.py rotation_toy, data seed 0)
function regenerate() {
  const { T, omega, phaseNoise, nuisance, nNuis, tau, zeta } = TOY;
  const r = new E.Rng(0, 4);   // STREAM_DATA
  const nS = T + zeta + tau + 1, phi = new Float64Array(nS), nz = [];
  phi[0] = 2 * Math.PI * r.random();
  for (let s = 0; s < nS; s++) { if (s > 0) phi[s] = phi[s - 1] + omega + phaseNoise * r.normal(1)[0]; nz.push(Array.from(r.normal(nNuis), v => v * nuisance)); }
  const Z = s => [Math.cos(phi[s]), Math.sin(phi[s]), ...nz[s]];
  const Pm = [], Fm = [];
  for (let t = 0; t < T; t++) { const a = Z(t), b = Z(t + tau), c = Z(t + zeta), e = Z(t + zeta + tau); Pm.push(b.map((v, i) => v - a[i])); Fm.push(e.map((v, i) => v - c[i])); }
  return { phi, P: Pm, F: Fm };
}

// Checks the regenerated increments against the stored raw-increment dataset, then builds G (Eq. 5) for the true and
// the shuffled pairing and checks that G Gᵀ is proportional to each stored dataset's Gram matrix X'X.
function verify(toy, ds) {
  const T = TOY.T, n = 8, L = E.linalg;
  const toMat = rows => { const M = new L.Mat(n, T); for (let t = 0; t < T; t++) for (let i = 0; i < n; i++) M.a[i * T + t] = rows[t][i]; return M; };
  const Pm = toMat(toy.P), Fm = toMat(toy.F);
  let ms = 0; for (const v of Pm.a) ms += v * v; ms = Math.sqrt(ms / T);
  let err = 0; for (let p = 0; p < n * T; p++) err = Math.max(err, Math.abs(Pm.a[p] / ms - ds.geom.X.a[p]));
  if (!(err < 1e-8)) return { ok: false, err };
  const scoreG = (Pp, Ff) => {
    const Cpp = L.scale(L.matmulABt(Pp, Pp), 1 / T), Cff = L.scale(L.matmulABt(Ff, Ff), 1 / T), Cpf = L.scale(L.matmulABt(Pp, Ff), 1 / T);
    const left = L.matmulAtB(Pp, L.solve(Cpp, Cpf));            // T x n: P' Cpp^-1 Cpf
    const right = L.solve(Cff, Ff);                              // n x T: Cff^-1 F
    return L.matmul(left, right);                                // T x T
  };
  const G = scoreG(Pm, Fm);
  const perm = new E.Rng(0, 5).permutation(T);                  // STREAM_SHUFFLE, shuffle seed 0
  const Fs = new L.Mat(n, T); for (let i = 0; i < n; i++) for (let t = 0; t < T; t++) Fs.a[i * T + t] = Fm.a[i * T + perm[t]];
  const Gs = scoreG(Pm, Fs);
  const prop = (Gm, X) => {   // max |G G' / c - X'X| / max |X'X| with the best scale c
    const GG = L.matmulABt(Gm, Gm), XX = L.matmulAtB(X, X);
    let num = 0, den = 0; for (let p = 0; p < GG.a.length; p++) { num += GG.a[p] * XX.a[p]; den += GG.a[p] * GG.a[p]; }
    const c = num / den; let e = 0, mx = 0;
    for (let p = 0; p < GG.a.length; p++) { e = Math.max(e, Math.abs(c * GG.a[p] - XX.a[p])); mx = Math.max(mx, Math.abs(XX.a[p])); }
    return e / mx;
  };
  const e1 = prop(G, ds.pred.X), e2 = prop(Gs, ds.shuf.X);
  if (!(e1 < 1e-6 && e2 < 1e-6)) return { ok: false, err: Math.max(e1, e2) };
  return { ok: true, err: Math.max(err, e1, e2), G: Float32Array.from(G.a) };
}

// a cleared canvas of w x h css px; resized (which also resets the context state) only when the size changes
function hidpiCanvas(canvas, w, h) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2.5), W = Math.round(w * dpr), H = Math.round(h * dpr);
  const c = canvas.getContext("2d");
  if (canvas.width !== W || canvas.height !== H) {
    canvas.width = W; canvas.height = H;
    canvas.style.width = w + "px"; canvas.style.height = h + "px";
  } else { c.reset ? c.reset() : (c.setTransform(1, 0, 0, 1, 0, 0), c.clearRect(0, 0, W, H), c.globalAlpha = 1, c.setLineDash([])); }
  c.setTransform(dpr, 0, 0, dpr, 0, 0); return c;
}
void colorOf;
