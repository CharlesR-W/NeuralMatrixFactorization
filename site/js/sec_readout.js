// Section "readout" (Reading the answers off the weights). Contract: DESIGN.md section 2. Maths: docs/MATH.md section 7.
// Two figures: (1) linear neurons on the ring: the output covariance, the kept input variances and the exponent p
// read from W and M, against the hidden data; (2) the rectified ring tilings: W-row centres and M co-activation
// (sec_readout_tiling.js). Data: the lab's seed-0 fixtures (reference checkpoints) and the ring dataset; every
// readout is computed here.
import * as ui from "./ui.js";
import * as E from "./engine/index.js";
import { heatmap, linkHeatmaps, lineChart } from "./charts.js";
import { P, withAlpha } from "./palette.js";
import { panel, mat, maxAbs, maxAbsDiff, secondMoment, symEigs, range, f32, manifest, fmtLog, fmtIntTick } from "./sec_readout_util.js";
import { buildTiling } from "./sec_readout_tiling.js";

const R = E.readouts, C = E.circuit;

export async function init(root, ctx) {
  const m = await manifest();
  const jobs = [
    ["signed", () => buildSigned(ctx.slot("signed"), ctx, m)],
    ["tiling", () => buildTiling(ctx.slot("tiling"), ctx, m)],
  ];
  // each figure fails on its own, with a visible line, so one broken figure does not blank the section
  await Promise.all(jobs.map(async ([name, f]) => {
    try { await f(); } catch (err) {
      console.error(`readout/${name}:`, err);
      ctx.slot(name).replaceChildren(ui.h("p", { class: "sec-error", text: `This figure failed to build: ${err.message || err}` }));
    }
  }));
}

// ====================================================================== figure 1: linear neurons on the ring
const SIGNED = { decay: "ring.geometric.signed.decay", p1_5: "ring.geometric.signed.p1_5", p3: "ring.geometric.signed.p3", whiten: "ring.geometric.signed.whiten" };
const RULES = [
  { value: "whiten", label: "whitening", note: "Lateral target $\\Delta M\\propto yy^\\top-\\gamma I$ ($p=1$)." },
  { value: "p1_5", label: "$p=1.5$", note: "$\\Delta M\\propto yy^\\top-\\gamma M^{1/2}$ (a matrix power: not a local rule)." },
  { value: "decay", label: "decay", note: "Lateral decay $\\Delta M\\propto yy^\\top-\\gamma M$ ($p=2$)." },
  { value: "p3", label: "$p=3$", note: "$\\Delta M\\propto yy^\\top-\\gamma M^{2}$ (a matrix power: not a local rule)." },
];

async function buildSigned(slot, ctx, m) {
  const st = { rule: "decay", i: null, rev: false };
  const read = q => {
    st.rule = SIGNED[q.get("sgr")] ? q.get("sgr") : "decay";
    const i = q.get("sgi"); st.i = i == null || !/^\d+$/.test(i) ? null : +i;
    st.rev = q.get("sgrev") === "1" || q.get("sgrev") === "true";
  };
  read(ctx.params);

  // ---- data, cached per state
  const ring = await m.dataset("ring"), Cx = secondMoment(ring.X), sigma = symEigs(Cx);
  const stCache = {};
  async function stateData(id) {
    if (!stCache[id]) {
      const e = m.state(id), fx = await m.fixture(id), spec = C.makeSpec(e.spec);
      const mk = (label, c) => ({ label, W: mat(c.W), M: mat(c.M), theta: Float64Array.from(c.theta) });
      const steps = Object.keys(fx.batch.checkpoints).map(Number).sort((a, b) => a - b);
      const stops = steps.map(n => mk(`step ${n}`, fx.batch.checkpoints[n]));
      stops.push(mk(`end of training (step ${fx.batch.final.step})`, fx.batch.final));
      const fin = stops[stops.length - 1];
      // colour ranges from the weights' own readouts at the end of the run (no data used)
      const ranges = { W: maxAbs(fin.W.a), M: maxAbs(fin.M.a), cyy: maxAbs(R.outputCov(fin.W, fin.M, spec.beta).a) };
      stCache[id] = { e, spec, k: e.k, d: ring.d, stops, ranges };
    }
    return stCache[id];
  }

  // ---- layout
  slot.replaceChildren();
  const head = ui.h("div", { class: "ro-controls" });
  const ruleDial = ui.dial({ parent: head, label: "lateral rule", options: RULES, value: st.rule, onChange: v => { st.rule = v; st.i = null; write(); draw(); } });
  const stepWrap = ui.h("div", { class: "ro-step" });
  head.append(stepWrap);
  let stepSl = null;
  const revT = ui.toggle({ parent: head, label: "reveal the data", value: st.rev, onChange: v => { st.rev = v; write(); draw(); } });

  const grid = ui.h("div", { class: "ro-sg-grid" });
  const pW = panel("ro-given", '<span class="role" data-role="W">W</span> feedforward weights');
  const pM = panel("ro-given", '<span class="role" data-role="M">M</span> lateral weights');
  const pCr = panel("ro-read", "$\\beta\\,WW^\\top M^{-1}$", "read off: output covariance");
  const pCt = panel("ro-truth", "$\\langle yy^\\top\\rangle$ from the data", "true output covariance");
  const veil = ui.h("div", { class: "ro-veil" }, ui.h("p", { html: "The data are hidden. The readouts use only <b>W</b>, <b>M</b> and <b>β</b>." }));
  const revealBtn = ui.h("button", { type: "button", class: "ro-btn", text: "Reveal the data" });
  revealBtn.addEventListener("click", () => { st.rev = true; revT.set(true); write(); draw(); });
  veil.append(revealBtn);
  const truthHead = ui.h("div", { class: "ro-col-h" }, "The data (hidden)");
  const colT = ui.h("div", { class: "ro-col ro-col-truth" }, truthHead, veil, ui.h("div", { class: "ro-truth-body" }, pCt.el));
  grid.append(
    ui.h("div", { class: "ro-col ro-col-given" }, ui.h("div", { class: "ro-col-h" }, "Given"), ui.h("div", { class: "ro-given-body" }, pW.el, pM.el)),
    ui.h("div", { class: "ro-col" }, ui.h("div", { class: "ro-col-h" }, "Read from the weights"), pCr.el),
    colT);

  const below = ui.h("div", { class: "ro-sg-below" });
  const pS = panel("ro-spec", "Variances read from the weights, and from the data once revealed", "log scale; the k = 7 kept modes, largest first");
  const stats = ui.stats({ cols: 1, items: [
    { key: "eCyy", label: "output covariance error", fmt: v => (typeof v === "string" ? v : ui.fmt(v, 2)), help: "largest entry difference between the read and the true ⟨yyᵀ⟩, over the largest entry of the true one" },
    { key: "p", label: "$p$ read from the weights (family assumed, $\\beta=\\gamma=1$)", fmt: v => (typeof v === "string" ? v : v.toFixed(3)), help: "mean over M's eigenmodes of log(βωᵢ/γ)/log μᵢ, for the modes with |log μᵢ| > 10⁻³", role: "M" },
  ] });
  below.append(pS.el, ui.h("div", { class: "ro-sg-stats" }, stats.el));
  slot.append(head, grid, below);
  ctx.renderMath(slot);

  const hm = (box, o) => heatmap(box, { size: 170, colorbar: true, map: "div", ...o });
  const hW = hm(pW.body, { values: [[0]], role: "W", xlabel: "input i", ylabel: "neuron a", zlabel: "$W_{ai}$", square: false, size: 220 });
  const hM = hm(pM.body, { values: [[0]], role: "M", xlabel: "neuron b", ylabel: "neuron a", zlabel: "$M_{ab}$", size: 150 });
  const hCr = hm(pCr.body, { values: [[0]], xlabel: "neuron b", ylabel: "neuron a", zlabel: "$(C_{yy})_{ab}$" });
  const hCt = hm(pCt.body, { values: [[0]], xlabel: "neuron b", ylabel: "neuron a", zlabel: "$(C_{yy})_{ab}$" });
  linkHeatmaps([hCr, hCt]);
  const spec = lineChart(pS.body, { series: [{ name: "", x: [1], y: [1] }], ylog: true, height: 180, xlabel: "mode i (largest first)", ylabel: "variance", xname: "mode", legend: true });

  const write = () => ctx.setParams({ sgr: st.rule === "decay" ? null : st.rule, sgi: st.i, sgrev: st.rev || null });

  let token = 0;
  async function draw() {
    const my = ++token;
    const id = SIGNED[st.rule], S = await stateData(id);
    if (my !== token) return;
    ruleDial.set(st.rule); revT.set(st.rev);
    const stops = S.stops, last = stops.length - 1;
    const i = st.i == null || st.i > last ? last : st.i;
    if (!stepSl || stepSl._key !== id) {
      stepWrap.replaceChildren();
      stepSl = ui.slider({ parent: stepWrap, label: "training checkpoint", min: 0, max: last, step: 1, value: i,
        fmt: v => stops[Math.round(v)]?.label ?? "",
        onInput: v => { st.i = Math.round(v) === last ? null : Math.round(v); write(); draw(); } });
      stepSl._key = id;
    } else stepSl.set(i);
    const s = stops[i], { W, M } = s, { k, d } = S, beta = S.spec.beta;
    // ---- readouts from the weights alone
    const Cr = R.outputCov(W, M, beta);
    const muB = Array.from(E.linalg.eigh(M).w).sort((a, b) => b - a).map(v => v * beta);
    const outV = symEigs(Cr);
    const est = R.estimateP(W, M, { beta, gamma: S.spec.gamma });
    hW.update({ values: f32(W), rows: k, cols: d, range: [-S.ranges.W, S.ranges.W], cellH: Math.max(8, Math.min(22, 200 / k)) });
    hM.update({ values: f32(M), rows: k, cols: k, range: [-S.ranges.M, S.ranges.M] });
    hCr.update({ values: f32(Cr), rows: k, cols: k, range: [-S.ranges.cyy, S.ranges.cyy] });
    stats.set("p", est.identifiable ? est.p : "not identifiable", est.identifiable ? "" : "all eigenvalues of $M$ are 1");
    // ---- the data (computed always, shown only when revealed)
    const Ct = secondMoment(C.infer({ W, M, theta: s.theta }, ring.X, S.spec).Y);
    hCt.update({ values: f32(Ct), rows: k, cols: k, range: [-S.ranges.cyy, S.ranges.cyy] });
    colT.classList.toggle("ro-hidden", !st.rev);
    truthHead.textContent = st.rev ? "The data, revealed" : "The data (hidden)";
    stats.set("eCyy", st.rev ? maxAbsDiff(Cr.a, Ct.a) / maxAbs(Ct.a) : "hidden");
    // ---- spectra: each readout from the weights, with the measured value from the data as a halo behind it
    const xs = range(k).map(j => j + 1), pos = v => (v > 0 ? v : NaN);
    const series = [];
    if (st.rev) series.push(
      { name: "input variances σᵢ, from the data", x: xs, y: sigma.slice(0, k), points: true, color: withAlpha(P.role.M, 0.4), r: 10 },
      { name: "output variances, from the data", x: xs, y: symEigs(Ct).slice(0, k).map(pos), points: true, color: withAlpha(P.role.y, 0.4), r: 8 });
    series.push(
      { name: "β · eig(M), from the weights", x: xs, y: muB, points: true, color: "--c-M", r: 5 },
      { name: "output variances, from the weights", x: xs, y: outV.map(pos), points: true, color: "--c-y", r: 3.5 });
    spec.update({ series, xrange: [0.5, k + 0.5], yrange: [1e-5, 3], yfmt: fmtLog, xfmt: fmtIntTick,
      tooltip: x => { const j = Math.round(x); if (j < 1 || j > k) return null;
        const rows = series.map(se => (Number.isFinite(se.y[j - 1]) ? { name: se.name, value: ui.fmt(se.y[j - 1], 3), color: se.color, shape: "dot" } : null)).filter(Boolean);
        return rows.length ? ui.tipRows(`mode ${j}`, rows) : null; } });
  }
  ctx.onParams(q => { read(q); draw(); });
  window.addEventListener("palettechange", () => { if (slot.isConnected) draw(); });
  await draw();
}
