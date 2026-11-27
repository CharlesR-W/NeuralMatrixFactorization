// Section "similarity", its one figure: predictive similarity (MATH.md 4.7), following Zenari et al. (2026) Eqs. 5-8
// with the predictive features fixed offline. Three certified rotation presets (predictive, pairing shuffled, raw
// increments) run live; the matrix shown is the current condition's own target, computed from its dataset; the dot
// chart holds the phase lock measured on the validation runs. URL key: input.
import * as ui from "./ui.js";
import * as E from "./engine/index.js";
import { heatmap } from "./charts.js";
import { ringPlot } from "./ring.js";
import { catColor } from "./palette.js";
import { dotChart, range, DEG } from "./sec_nonlin_util.js";

const COND = [
  { value: "pred", label: "predictive $GG^\\top$", state: "rotation.predictive.nonneg.decay", ds: "rotation_pred",
    title: "target $c\\,GG^\\top$, predictive", z: "$c\\,(GG^\\top)_{st}$" },
  { value: "shuf", label: "control: pairing shuffled", state: "rotation.shuffled.nonneg.decay", ds: "rotation_shuf",
    title: "target $c\\,GG^\\top$, pairing shuffled", z: "$c\\,(GG^\\top)_{st}$" },
  { value: "geom", label: "control: raw increments", state: "rotation.increments.nonneg.decay", ds: "rotation_geom",
    title: "target $\\hat P^\\top\\hat P$, raw increments", z: "$(\\hat P^\\top\\hat P)_{st}$" },
];
// Phase lock of the shuffled control over 8 shuffles x 2 data seeds (lab/results/predictive_controls.json, groups
// P5-shuf-n6-d0 / -d1; MATH.md 4.7.2: 0.27-0.59, median 0.44-0.48).
const SHUF16 = [0.569, 0.585, 0.273, 0.492, 0.432, 0.305, 0.432, 0.44, 0.512, 0.336, 0.462, 0.58, 0.406, 0.447, 0.528, 0.499];
const K = 6, NB = 36, TAU = 2 * Math.PI;
// While learning: the ring plot (canvas) every other frame, the stat tiles at most every 100 ms, the reference strip
// every 300 ms (ui.every aligns these with the transport readout); everything on seek, pause and done.
const domDue = ui.every(100), heavyDue = ui.every(300);

export async function predictiveFigure(ctx, m) {
  const slot = ctx.slot("predictive");
  const ds = Object.fromEntries(await Promise.all(COND.map(async c => [c.value, await m.dataset(c.ds)])));
  const T = ds.pred.T, phase = ds.pred.phase;
  const entryOf = c => m.state(COND.find(x => x.value === c).state);
  // the ring shows each unit's mean response in 10° bins of the phase (400 noisy time steps), as the hero and the zoo do
  const binOf = Array.from(phase, v => Math.min(NB - 1, Math.floor((((v % TAU) + TAU) % TAU) / TAU * NB)));
  const binCount = binOf.reduce((c, b) => (c[b]++, c), new Float64Array(NB)), binAngles = Array.from({ length: NB }, (_, b) => (b + 0.5) / NB * TAU);
  const binned = Array.from({ length: K }, () => new Float64Array(NB));
  const binY = Y => { binned.forEach(r => r.fill(0)); for (let t = 0; t < T; t++) for (let a = 0; a < K; a++) binned[a][binOf[t]] += Y[a * T + t]; binned.forEach(r => { for (let b = 0; b < NB; b++) r[b] = binCount[b] ? r[b] / binCount[b] : 0; }); return binned; };

  // each condition's target, the matrix its circuit fits (E.circuit.targetGram), with moments ordered by phase
  const order = range(T).sort((a, b) => phase[a] - phase[b]);
  const rangeOf = a => { const v = Array.from(a, Math.abs).sort((p, q) => p - q); return v[Math.floor(0.995 * (v.length - 1))]; };
  const mats = {};
  for (const c of COND) {
    const Kt = E.circuit.targetGram(ds[c.value].X, E.circuit.makeSpec(entryOf(c.value).spec)), A = new Float32Array(T * T);
    for (let i = 0; i < T; i++) for (let j = 0; j < T; j++) A[i * T + j] = Kt.a[order[i] * T + order[j]];
    mats[c.value] = { A, r: rangeOf(A) };
  }
  const amp = {};
  for (const c of COND) { const f = await m.fixture(c.state); amp[c.value] = 1.08 * Math.max(...binY(Float64Array.from(f.batch.final.Y.flat())).flatMap(r => Array.from(r))); }

  let cond = COND.some(c => c.value === ctx.param("input", "pred")) ? ctx.param("input", "pred") : "pred";
  let sim = new E.Sim(m, entryOf(cond), ds[cond], { seed: 0 });

  // ---------------------------------------------------------------- layout
  slot.replaceChildren();
  const ctl = ui.h("div", { class: "similarity-ctl" });
  const condSeg = ui.segmented({ parent: ctl, label: "similarity", options: COND.map(c => ({ value: c.value, label: c.label })), value: cond,
    onChange: v => { cond = v; ctx.setParams({ input: v === "pred" ? null : v }); switchCond(); } });
  const tp = ui.transport({ parent: ctl, watch: slot.closest("figure"), autoplay: true, speeds: [2, 8, 32], speed: 8, timeFmt: t => `step ${ui.fmtInt(t)}`,
    onTick: sp => { sim.step(sp, { timeBudgetMs: 9 }); const dom = domDue(); return frame(dom && heavyDue(), !dom); },
    onSeek: f => drawLearned(f), onReset: () => { sim.reset({ seed: 0 }); return frame(true); } });
  const matTitle = ui.h("div", { class: "chart-title" }), hmBox = ui.h("div"), ringBox = ui.h("div");
  const stats = ui.stats({ cols: 2, items: [
    { key: "lock", label: "phase lock (mean)", fmt: v => ui.fmtFixed(v, 2), help: "each unit's mean resultant length over the rotation phase, averaged over the six units; 1 = all of a unit's activity at one phase" },
    { key: "dec", label: "decode error (in-sample)", fmt: v => (Number.isFinite(v) ? `${ui.fmtFixed(v, 1)}°` : "–"), help: "population-vector estimate of the phase, with unit centres fitted on the same samples; samples with no activity are left out; 90° for independent uniform angles" },
  ] });
  const lockBox = ui.h("div");
  slot.append(ctl,
    ui.h("div", { class: "similarity-body" },
      ui.h("div", { class: "similarity-mat" }, matTitle, hmBox),
      ui.h("div", { class: "similarity-ring" }, ui.h("div", { class: "chart-title", html: "<span>learned fields against the phase</span>" }), ringBox),
      ui.h("div", { class: "similarity-side" }, stats.el,
        ui.h("div", { class: "chart-title similarity-refhead", html: "<span>Phase lock on the validation runs</span>" }),
        ui.h("p", { class: "similarity-refkey mute", text: "filled: the preset, five seeds · hollow: 8 shuffles × 2 data seeds · ring: your run" }),
        lockBox)));
  ctx.renderMath(slot);

  // ---------------------------------------------------------------- the matrix
  const disp = new Float32Array(T * T);
  const hm = heatmap(hmBox, { values: disp, rows: T, cols: T, map: "div", range: [-1, 1], size: 210, role: "K", xlabel: "moments, ordered by phase", ylabel: "", zlabel: "",
    tooltip: (i, j) => ui.tipRows(null, [{ name: "moments s, t", value: `${order[i]}, ${order[j]}` }, { name: "phases", value: `${Math.round(phase[order[i]] * DEG)}°, ${Math.round(phase[order[j]] * DEG)}°` }, { name: "similarity", value: ui.fmt(disp[i * T + j]) }]) });
  function drawMatrix() {
    const c = COND.find(x => x.value === cond), { A, r } = mats[cond];
    disp.set(A);
    hm.update({ values: disp, range: [-r, r], zlabel: c.z });
    matTitle.innerHTML = `<span class="role" data-role="K">K</span><span>${c.title}</span>`;
    ctx.renderMath(matTitle);
  }

  // ---------------------------------------------------------------- the circuit
  const rp = ringPlot(ringBox, { angles: binAngles, fields: [], size: 220, range: amp[cond], colors: range(K).map(catColor), showData: false,
    tooltip: (a, i) => ui.tipRows(`neuron ${a + 1}`, [{ name: "phase", value: `${Math.round(binAngles[i] * DEG - 5)}–${Math.round(binAngles[i] * DEG + 5)}°` }, { name: `mean response (${binCount[i]} steps)`, value: ui.fmt(binned[a][i]), color: catColor(a), shape: "line" }]) });
  let live = null, drawn = 0;
  function frame(heavy, canvasOnly = false) {
    const s = sim.snapshot({ gram: false });
    const f = { t: s.n, Y: s.Y.a.slice(), reason: s.reason, cond };
    if (sim.done) { f.done = true; f.doneLabel = s.reason === "criterion" ? `converged at step ${ui.fmtInt(s.firstCrossing)}` : `stopped: ${s.reason}`; }
    drawLearned(f, heavy || f.done, canvasOnly && !f.done);
    return f;
  }
  function drawLearned(f, heavy = true, canvasOnly = false) {
    if (canvasOnly && drawn++ % 2) return;   // between throttled frames the ring redraws every other frame (~30 Hz)
    rp.update({ fields: binY(f.Y), range: amp[f.cond] });
    if (canvasOnly) return;
    const Y = new E.Mat(K, T, f.Y);
    const lock = E.readouts.phaseLock(Y, phase), lm = lock.reduce((p, v) => p + v, 0) / lock.length;
    const dec = E.readouts.phaseDecodeError(Y, phase);
    stats.update({ lock: lm, dec: dec.frac > 0 ? dec.err : NaN });
    live = { lock: lm, cond: f.cond, done: f.reason === "criterion" };
    if (heavy) drawRefs();
  }
  function switchCond() {
    condSeg.set(cond); drawMatrix();
    sim = new E.Sim(m, entryOf(cond), ds[cond], { seed: 0 });
    tp.reset(); if (!tp.playing && !ui.reducedMotion()) tp.play();
  }

  // ---------------------------------------------------------------- reference values (phase lock)
  const groups = [{ label: "predictive GGᵀ", short: "predictive" }, { label: "shuffled (shuffle 0)", short: "shuffle 0" }, { label: "shuffled (8 shuffles × 2 data seeds)", short: "8 × 2 shuffles" }, { label: "raw increments", short: "raw" }];
  const gIdx = { pred: 0, shuf: 1, geom: 3 };
  const fixed = [];
  for (const c of COND) for (const v of entryOf(c.value).expected.phase_lock_mean.all) fixed.push({ g: gIdx[c.value], x: v, jitter: true, r: 3.6, color: "--fg", tip: ui.tipRows(groups[gIdx[c.value]].label, [{ name: "phase lock", value: ui.fmt(v, 3) }], "the preset, validation seed (data seed 0)") });
  for (const v of SHUF16) fixed.push({ g: 2, x: v, jitter: true, r: 3.6, filled: false, color: "--fg", tip: ui.tipRows("shuffled pairing", [{ name: "phase lock", value: ui.fmt(v, 3) }], "one of 8 shuffles × 2 data seeds (parameter scan)") });
  const lockC = dotChart(lockBox, { groups, points: [], xrange: [0, 1], xlabel: "phase lock (mean resultant length)", height: 140 });
  function drawRefs() {
    const pts = fixed.slice();
    if (live) pts.push({ g: gIdx[live.cond], x: live.lock, r: 5.5, filled: false, ring: true, color: "--c-y", tip: ui.tipRows("your run (live)", [{ name: "phase lock", value: ui.fmt(live.lock, 3) }], live.done ? "converged" : "still learning") });
    lockC.update({ points: pts, bars: [{ g: 2, lo: Math.min(...SHUF16), hi: Math.max(...SHUF16) }] });
  }

  ctx.onParams(q => { const c = q.get("input") ?? "pred"; const nc = COND.some(x => x.value === c) ? c : "pred"; if (nc !== cond) { cond = nc; switchCond(); } });
  drawMatrix(); drawRefs();
  tp.reset();
}
