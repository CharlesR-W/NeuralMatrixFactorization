// Section "similarity" (The matrix picks what is similar). Contract: DESIGN.md section 2.
// Figure 1 (this file): the shifted similarity K_alpha = K - alpha 1 1' for any alpha, its profile against stimulus
// separation, and the nonnegative circuit learning live at the two certified values alpha = 0 and 0.2 (switching with
// the engine's certified warm transitions). Figure 2: sec_similarity_pred.js (predictive similarity and its controls).
import * as ui from "./ui.js";
import * as E from "./engine/index.js";
import { heatmap, lineChart, linkHeatmaps } from "./charts.js";
import { ringPlot } from "./ring.js";
import { catColor } from "./palette.js";
import { range, DEG } from "./sec_nonlin_util.js";
import { predictiveFigure } from "./sec_similarity_pred.js";

const STATE = { 0: "ring.geometric.nonneg.decay", 0.2: "ring.shifted.nonneg.decay" };
const SCAN = { 0.1: 135, 0.3: 108 };      // MATH.md 4.3, lab/results/ring_k7_scan.json N-*: median support, no certified state
// While learning: the ring plot (canvas) every frame, the stat tiles and status line at most every 100 ms, the Gram
// map and the profile chart every 200 ms (ui.every aligns these with the transport readout); all on seek and pause.
const domDue = ui.every(100), heavyDue = ui.every(200);

export async function init(root, ctx) {
  const m = await E.loadManifest();
  await Promise.all([shiftFigure(ctx, m), predictiveFigure(ctx, m)]);
}

async function shiftFigure(ctx, m) {
  const slot = ctx.slot("shift");
  const ring = await m.dataset("ring");
  const T = ring.T, theta = Array.from(ring.theta);
  const K = E.circuit.targetGram(ring.X, E.circuit.makeSpec({ alpha: 0 }));
  const fx = await m.fixture(STATE[0.2]);
  const amp = 1.08 * Math.max(...fx.batch.final.Y.flat());
  const snap = a => Math.round(a * 100) / 100;
  let alpha = snap(Math.max(0, Math.min(0.3, ctx.param("alpha", 0.2))));
  let simAlpha = alpha === 0 ? 0 : 0.2;        // the circuit's own (certified) alpha
  let sim = new E.Sim(m, m.state(STATE[simAlpha]), ring, { seed: 0 });
  let switchNote = "";
  let shownA = simAlpha, shownNote = "";   // the alpha and note of the frame on screen (it can be a scrubbed, older frame)

  // ---------------------------------------------------------------- layout
  slot.replaceChildren();
  const head = ui.h("div", { class: "similarity-head" });
  const aSl = ui.slider({ parent: head, label: "similarity shift $\\alpha$", min: 0, max: 0.3, step: 0.01, value: alpha, fmt: v => ui.fmtFixed(v, 2),
    marks: [{ value: 0, label: "0" }, { value: 0.1, label: "0.1" }, { value: 0.2, label: "0.2" }, { value: 0.3, label: "0.3" }],
    help: "The circuit is certified at α = 0 and α = 0.2 only.",
    onInput: v => { alpha = snap(v); drawTarget(); maybeSwitch(); ctx.setParams({ alpha: alpha === 0.2 ? null : alpha }); } });
  const tp = ui.transport({ parent: head, watch: slot.closest("figure"), autoplay: true, speeds: [1, 4, 16], speed: 4, timeFmt: t => `step ${ui.fmtInt(t)}`,
    onTick: sp => { sim.step(sp, { timeBudgetMs: 8 }); const dom = domDue(), heavy = dom && heavyDue(); return frame(heavy, !dom); },
    onSeek: f => drawLearned(f, true), onReset: () => { sim.reset({ seed: 0 }); switchNote = ""; return frame(true); } });

  const top = ui.h("div", { class: "chart-row similarity-row" });
  const kBox = ui.h("div"), profBox = ui.h("div");
  const kTitle = ui.h("div", { class: "chart-title" });
  top.append(ui.h("div", { class: "similarity-kcol" }, kTitle, kBox),
    ui.h("div", { class: "similarity-profcol" }, ui.h("div", { class: "chart-title", html: "<span>Similarity against separation</span><span class=\"mute\">averaged over pairs at each angle</span>" }), profBox));
  const learned = ui.h("div", { class: "similarity-learned" });
  const lHead = ui.h("div", { class: "similarity-lhead" });
  const lStatus = ui.h("p", { class: "similarity-status" });
  const ringBox = ui.h("div"), gBox = ui.h("div");
  const stats = ui.stats({ cols: 2, items: [
    { key: "a", label: "the circuit's α", fmt: v => ui.fmtFixed(v, 1) },
    { key: "width", label: "support (median)", fmt: v => (Number.isFinite(v) ? `${Math.round(v)}°` : "–"), help: "stimuli with f_a above 10⁻⁶ of the unit's peak, times 3°" },
    { key: "gram", label: "relative Gram error", fmt: v => ui.fmtPct(v, 0), help: "‖K_α − YᵀY‖ / ‖K_α‖ at the circuit's α" },
    { key: "live", label: "live units", fmt: v => `${v} of 7` },
  ] });
  const lBody = ui.h("div", { class: "similarity-lbody" },
    ui.h("div", {}, ui.h("div", { class: "chart-title", text: "Learned fields on the ring" }), ringBox),
    ui.h("div", {}, ui.h("div", { class: "chart-title" }, ui.roleTag("G"), ui.h("span", { text: "the learned Gram matrix" })), gBox),
    ui.h("div", { class: "similarity-lside" }, stats.el, lStatus));
  learned.append(lHead, lBody);
  slot.append(head, top, learned);
  ctx.renderMath(slot);

  // ---------------------------------------------------------------- charts
  const Ka = new Float32Array(T * T), G = new Float32Array(T * T);
  const ang = i => `${Math.round(theta[i] * DEG)}°`;
  const hk = heatmap(kBox, { values: Ka, rows: T, cols: T, map: "div", range: [-1, 1], size: 300, role: "K", zlabel: "$K_\\alpha$", xlabel: "stimulus t", ylabel: "stimulus s",
    tooltip: (i, j) => ui.tipRows(null, [{ name: "stimuli s, t", value: `${ang(i)}, ${ang(j)}` }, { name: "Kα", value: ui.fmt(Ka[i * T + j]), color: "--c-x", shape: "square" }, { name: "YᵀY (learned)", value: ui.fmt(G[i * T + j]), color: "--c-y", shape: "square" }]) });
  const hg = heatmap(gBox, { values: G, rows: T, cols: T, map: "div", range: [-1, 1], size: 260, role: "G", zlabel: "$Y^\\top Y$", xlabel: "stimulus t", ylabel: "stimulus s",
    tooltip: (i, j) => ui.tipRows(null, [{ name: "stimuli s, t", value: `${ang(i)}, ${ang(j)}` }, { name: "YᵀY", value: ui.fmt(G[i * T + j]), color: "--c-y", shape: "square" }, { name: "Kα (slider)", value: ui.fmt(Ka[i * T + j]), color: "--c-x", shape: "square" }]) });
  linkHeatmaps([hk, hg]);
  const H = T / 2;   // separations 0..180 degrees
  const sepDeg = range(H + 1).map(s => s * 360 / T);
  const prof = lineChart(profBox, { series: [], x: sepDeg, xrange: [0, 180], yrange: [-0.35, 1.05], xlabel: "angle between the two stimuli (degrees)", ylabel: "similarity", height: 280, legend: true,
    refs: [{ y: 0 }] });
  const rp = ringPlot(ringBox, { angles: theta, fields: [], size: 260, range: amp, colors: range(7).map(catColor), angleTicks: false });
  const diagMean = A => range(H + 1).map(s => { let v = 0; for (let t = 0; t < T; t++) v += A[t * T + (t + s) % T]; return v / T; });
  const Kprof0 = diagMean(K.a);

  // ---------------------------------------------------------------- state changes
  function drawTarget() {
    for (let p = 0; p < T * T; p++) Ka[p] = K.a[p] - alpha;
    hk.update({ values: Ka });
    kTitle.innerHTML = `<span class="role" data-role="K">K</span><span>the target $K_\\alpha = K-\\alpha\\mathbf 1\\mathbf 1^\\top$, $\\alpha = ${alpha.toFixed(2)}$</span>`;
    ctx.renderMath(kTitle);
    drawProfile();
    const pinned = alpha !== shownA;
    learned.classList.toggle("pinned", pinned);
    const scanTxt = SCAN[alpha] ? ` A parameter scan at α = ${alpha} measured a median support of ${SCAN[alpha]}° (no certified state to show).` : "";
    lHead.innerHTML = pinned
      ? `<b>Learned at α = ${shownA.toFixed(1)}</b>${alpha === 0 || alpha === 0.2 ? "" : ", the last certified value"}. ${alpha === 0 || alpha === 0.2 ? `This frame is from before the switch to α = ${alpha.toFixed(1)}.` : `No certified circuit at α = ${alpha.toFixed(2)}.${scanTxt}`}`
      : `<b>Learned at α = ${shownA.toFixed(1)}</b>, live in your browser.`;
  }
  let lastG = null;
  function drawProfile() {
    const series = [{ name: `target Kα (α = ${alpha.toFixed(2)})`, y: Kprof0.map(v => v - alpha), color: "--c-x", width: 2.2 }];
    if (lastG) series.push({ name: `learned YᵀY (α = ${shownA.toFixed(1)})`, y: diagMean(lastG), color: "--c-y", width: 2.2, dash: alpha !== shownA });
    prof.update({ series });
  }
  function maybeSwitch() {
    if (alpha !== 0 && alpha !== 0.2) return;
    if (alpha === simAlpha) return;
    const to = STATE[alpha];
    const r = sim.switchTo(to);
    simAlpha = alpha;
    switchNote = r.kind === "warm" ? "Kept W, M and θ from the converged circuit (a certified warm transition)." : "Restarted from this setting's own random initial condition, since the circuit had not converged.";
    tp.clearHistory(); tp.record(frame(true)); drawTarget();
    if (!tp.playing) tp.play();
  }
  function frame(heavy, canvasOnly = false) {
    const s = sim.snapshot();
    const f = { t: s.n, Y: s.Y.a.slice(), gram: s.gramErr, reason: s.reason, fc: s.firstCrossing, a: simAlpha, note: switchNote };
    if (sim.done) { f.done = true; f.doneLabel = s.reason === "criterion" ? "converged (learning residual < 10⁻⁴)" : `stopped: ${s.reason}`; }
    drawLearned(f, heavy || f.done, canvasOnly && !f.done);
    return f;
  }
  function drawLearned(f, heavy, canvasOnly = false) {
    const Y = new E.Mat(7, T, f.Y), rows = range(7).map(a => f.Y.subarray(a * T, (a + 1) * T));
    rp.update({ fields: rows });
    if (canvasOnly) return;
    const fs = E.readouts.fieldStats(Y, ring.theta);
    const changedA = f.a !== shownA; shownA = f.a; shownNote = f.note || "";
    stats.update({ a: f.a, width: fs.widthMedian, gram: f.gram, live: fs.nLive });
    lStatus.textContent = (f.reason === "criterion" ? `Converged at step ${f.fc}. ` : f.reason === "running" ? "Learning. " : `Stopped: ${f.reason}. `) + shownNote;
    if (changedA) drawTarget();
    if (heavy) {
      const Gm = E.circuit.responseGram(Y);
      for (let p = 0; p < T * T; p++) G[p] = Gm.a[p];
      lastG = Gm.a; hg.update({ values: G }); drawProfile();
    }
  }

  ctx.onParams(q => { const a = snap(Math.max(0, Math.min(0.3, +(q.get("alpha") ?? 0.2)))); if (a !== alpha) { alpha = a; aSl.set(a); drawTarget(); maybeSwitch(); } });
  drawTarget();
  tp.reset();
}
