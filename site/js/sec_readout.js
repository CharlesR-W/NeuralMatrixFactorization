// Section "readout" (Reading the weights). Contract: DESIGN.md section 2. Maths: docs/MATH.md section 7.
// Four figures: (1) signed circuit, the covariances read from W and M against the hidden data; (2) the ring tilings,
// W-row centres and M co-activation (sec_readout_tiling.js); (3) estimating p given the p-family; (4) a constructed
// case where two rules leave identical weights (sec_readout_twins.js).
// Data: the lab's seed-0 fixtures (precomputed reference checkpoints) and datasets; every readout computed here.
import * as ui from "./ui.js";
import * as E from "./engine/index.js";
import { heatmap, linkHeatmaps, lineChart } from "./charts.js";
import { colorOf } from "./palette.js";
import { panel, chips, mat, maxAbs, maxAbsDiff, secondMoment, principalBlock, rowSpaceBlock, symEigs, range, f32, manifest, fmtLog, fmtIntTick } from "./sec_readout_util.js";
import { buildTiling } from "./sec_readout_tiling.js";
import { buildTwins } from "./sec_readout_twins.js";

const R = E.readouts, C = E.circuit;

export async function init(root, ctx) {
  const m = await manifest();
  const jobs = [
    ["signed", () => buildSigned(ctx.slot("signed"), ctx, m)],
    ["tiling", () => buildTiling(ctx.slot("tiling"), ctx, m)],
    ["estimate", () => buildEstimate(ctx.slot("estimate"), ctx, m)],
    ["twins", () => buildTwins(ctx.slot("twins"), ctx)],
  ];
  // each figure fails on its own, with a visible line, so one broken figure does not blank the section
  await Promise.all(jobs.map(async ([name, f]) => {
    try { await f(); } catch (err) {
      console.error(`readout/${name}:`, err);
      ctx.slot(name).replaceChildren(ui.h("p", { class: "sec-error", text: `This figure failed to build: ${err.message || err}` }));
    }
  }));
}

// ====================================================================== figure 1: the signed circuit
const SIGNED = {
  ring: { decay: "ring.geometric.signed.decay", p1_5: "ring.geometric.signed.p1_5", p3: "ring.geometric.signed.p3", whiten: "ring.geometric.signed.whiten" },
  gauss: { decay: "gauss.signed.p2_0", p1_5: "gauss.signed.p1_5", p3: "gauss.signed.p3_0", whiten: "gauss.signed.p1_0" },
};
const RULES = [
  { value: "whiten", label: "whitening", note: "Lateral target $\\Delta M\\propto yy^\\top-\\gamma I$ ($p=1$)." },
  { value: "p1_5", label: "$p=1.5$", note: "$\\Delta M\\propto yy^\\top-\\gamma M^{1/2}$ (a matrix power: not a local rule)." },
  { value: "decay", label: "decay", note: "Lateral decay $\\Delta M\\propto yy^\\top-\\gamma M$ ($p=2$)." },
  { value: "p3", label: "$p=3$", note: "$\\Delta M\\propto yy^\\top-\\gamma M^{2}$ (a matrix power: not a local rule)." },
];
const DS = [{ value: "ring", label: "ring code ($d=16$, $k=7$)" }, { value: "gauss", label: "Gaussian ($d=8$, $k=4$)" }];

async function buildSigned(slot, ctx, m) {
  const st = { ds: "ring", rule: "decay", run: "batch", i: null, rev: false };
  const read = q => {
    st.ds = SIGNED[q.get("sgd")] ? q.get("sgd") : "ring";
    st.rule = SIGNED.ring[q.get("sgr")] ? q.get("sgr") : "decay";
    st.run = q.get("sgrun") === "online" ? "online" : "batch";
    const i = q.get("sgi"); st.i = i == null || !/^\d+$/.test(i) ? null : +i;
    st.rev = q.get("sgrev") === "1" || q.get("sgrev") === "true";
  };
  read(ctx.params);

  // ---- data, cached per state
  const dsCache = {}, stCache = {};
  async function dataset(name) {
    if (!dsCache[name]) {
      const D = await m.dataset(name), Cx = secondMoment(D.X);
      dsCache[name] = { D, Cx, cMax: maxAbs(Cx.a) };
    }
    return dsCache[name];
  }
  async function stateData(id) {
    if (!stCache[id]) {
      const e = m.state(id), fx = await m.fixture(id), dd = await dataset(e.dataset);
      const spec = C.makeSpec(e.spec), k = e.k;
      const mk = (label, c) => ({ label, W: mat(c.W), M: mat(c.M), theta: Float64Array.from(c.theta) });
      const ck = o => Object.keys(o).map(Number).sort((a, b) => a - b);
      const stops = { batch: ck(fx.batch.checkpoints).map(n => mk(`step ${n}`, fx.batch.checkpoints[n])) };
      stops.batch.push(mk(`end of the reference run (step ${fx.batch.final.step})`, fx.batch.final));
      if (e.online && fx.online) {
        stops.online = ck(fx.online.checkpoints).map(n => mk(`epoch ${n}`, fx.online.checkpoints[n]));
        stops.online.push(mk(`end of the online run (epoch ${fx.online.epochs})`, fx.online.final));
      }
      const pb = principalBlock(dd.Cx, k);
      const fin = stops.batch[stops.batch.length - 1];
      // colour ranges from the weights' own readouts at the end of the run (no data used)
      const ranges = { W: maxAbs(fin.W.a), M: maxAbs(fin.M.a), cyy: maxAbs(R.outputCov(fin.W, fin.M, spec.beta).a), c: maxAbs(R.retainedCov(fin.W, fin.M, spec.beta).a) };
      stCache[id] = { e, spec, k, d: dd.D.d, stops, pb, ranges, dd };
    }
    return stCache[id];
  }

  // ---- layout
  slot.replaceChildren();
  const head = ui.h("div", { class: "ro-controls" });
  const dsSeg = ui.segmented({ parent: head, label: "data", options: DS, value: st.ds, onChange: v => { st.ds = v; st.i = null; write(); draw(); } });
  const ruleDial = ui.dial({ parent: head, label: "lateral rule", options: RULES, value: st.rule, onChange: v => { st.rule = v; st.i = null; write(); draw(); } });
  const runDial = ui.dial({ parent: head, label: "weights from", options: [{ value: "batch", label: "batch run", note: "Batch learning, exact inference." }, { value: "online", label: "online run", note: "One sample per update at a constant rate: the weights fluctuate around the fixed point." }], value: st.run, onChange: v => { st.run = v; st.i = null; write(); draw(); } });
  const stepWrap = ui.h("div", { class: "ro-step" });
  let stepSl = null;
  const revT = ui.toggle({ parent: head, label: "reveal the data", value: st.rev, onChange: v => { st.rev = v; write(); draw(); } });
  head.insertBefore(stepWrap, revT.el);

  const grid = ui.h("div", { class: "ro-sg-grid" });
  const pW = panel("ro-given", '<span class="role" data-role="W">W</span> feedforward weights');
  const pM = panel("ro-given", '<span class="role" data-role="M">M</span> lateral weights');
  const pCr = panel("ro-read", "$\\beta\\,WW^\\top M^{-1}$", "read off: output covariance");
  const pRr = panel("ro-read", "$\\beta\\,W^\\top(WW^\\top)^{-1}MW$", "read off: retained input covariance");
  const pCt = panel("ro-truth", "$\\langle yy^\\top\\rangle$ from the data", "true output covariance");
  const pRt = panel("ro-truth", "$P_kCP_k$ from the data", "true top-$k$ part of $C=\\langle xx^\\top\\rangle$");
  const colG = ui.h("div", { class: "ro-col" }, ui.h("div", { class: "ro-col-h" }, "Given"), pW.el, pM.el);
  const colR = ui.h("div", { class: "ro-col" }, ui.h("div", { class: "ro-col-h" }, "Read from the weights"), pCr.el, pRr.el);
  const veil = ui.h("div", { class: "ro-veil" }, ui.h("p", { html: "The data are hidden. The readout values to the left use only <b>W</b>, <b>M</b> and <b>β</b>." }));
  const revealBtn = ui.h("button", { type: "button", class: "ro-btn", text: "Reveal the data" });
  revealBtn.addEventListener("click", () => { st.rev = true; revT.set(true); write(); draw(); });
  veil.append(revealBtn);
  const truthBody = ui.h("div", { class: "ro-truth-body" }, pCt.el, pRt.el);
  const truthHead = ui.h("div", { class: "ro-col-h" }, "The data (hidden)");
  const colT = ui.h("div", { class: "ro-col ro-col-truth" }, truthHead, veil, truthBody);
  grid.append(colG, colR, colT);

  const below = ui.h("div", { class: "ro-sg-below" });
  const pS = panel("ro-spec", "Spectra: what M and the output covariance say, against the data", "log scale; eigenvalues below $10^{-6}$ of the largest are not drawn");
  const stats = ui.stats({ cols: 2, items: [
    { key: "comm", label: "commutator of WWᵀ and M (relative)", fmt: v => ui.fmt(v, 2), help: "‖[WWᵀ, M]‖ / (‖WWᵀ‖ ‖M‖), from the weights only: nonzero means not a fixed point of the W rule", role: "M" },
    { key: "eCyy", label: "error of the output covariance", fmt: v => (typeof v === "string" ? v : ui.fmt(v, 2)), help: "max entry difference / max entry of the true ⟨yyᵀ⟩" },
    { key: "eId", label: "retained block vs P<sub>W</sub>CP<sub>W</sub> (identity)", fmt: v => (typeof v === "string" ? v : ui.fmt(v, 2)), help: "max entry difference / max |C|" },
    { key: "eRec", label: "retained block vs P<sub>k</sub>CP<sub>k</sub> (recovery)", fmt: v => (typeof v === "string" ? v : ui.fmt(v, 2)), help: "max entry difference / max |C|: needs the fixed point to be the principal one" },
  ] });
  const statBox = ui.h("div", { class: "ro-sg-stats" }, ui.h("div", { class: "chart-title", text: "How exact are the readouts?" }), stats.el,
    ui.h("p", { class: "ro-note", html: "A zero commutator does not prove a fixed point: at step 0, $M=I$ commutes with everything and the readouts are still wrong." }));
  below.append(pS.el, statBox);
  slot.append(head, grid, below);
  ctx.renderMath(slot);

  const hm = (box, o) => heatmap(box, { size: 240, colorbar: true, map: "div", ...o });
  const hW = hm(pW.body, { values: [[0]], role: "W", xlabel: "input i", ylabel: "neuron a", zlabel: "$W_{ai}$", square: false });
  const hM = hm(pM.body, { values: [[0]], role: "M", xlabel: "neuron b", ylabel: "neuron a", zlabel: "$M_{ab}$", size: 180 });
  const hCr = hm(pCr.body, { values: [[0]], xlabel: "neuron b", ylabel: "neuron a", zlabel: "$(C_{yy})_{ab}$", size: 180 });
  const hRr = hm(pRr.body, { values: [[0]], xlabel: "input j", ylabel: "input i", zlabel: "estimate of $(P_WCP_W)_{ij}$", size: 220 });
  const hCt = hm(pCt.body, { values: [[0]], xlabel: "neuron b", ylabel: "neuron a", zlabel: "$(C_{yy})_{ab}$", size: 180 });
  const hRt = hm(pRt.body, { values: [[0]], xlabel: "input j", ylabel: "input i", zlabel: "$(P_kCP_k)_{ij}$", size: 220 });
  linkHeatmaps([hCr, hCt]); linkHeatmaps([hRr, hRt]);
  const spec = lineChart(pS.body, { series: [{ name: "", x: [1], y: [1] }], ylog: true, height: 250, xlabel: "mode i (largest first)", ylabel: "variance", xname: "mode", legend: true });

  const write = () => ctx.setParams({ sgd: st.ds === "ring" ? null : st.ds, sgr: st.rule === "decay" ? null : st.rule, sgrun: st.run === "batch" ? null : st.run, sgi: st.i, sgrev: st.rev || null });

  let token = 0;
  async function draw() {
    const my = ++token;
    const id = SIGNED[st.ds][st.rule], S = await stateData(id);
    if (my !== token) return;
    dsSeg.set(st.ds); ruleDial.set(st.rule); revT.set(st.rev);
    runDial.setDisabled("online", S.stops.online ? false : "online learning is not certified for this preset (MATH.md 3.3)");
    if (st.run === "online" && !S.stops.online) st.run = "batch";
    runDial.set(st.run);
    const stops = S.stops[st.run], last = stops.length - 1;
    const i = st.i == null || st.i > last ? last : st.i;
    if (!stepSl || stepSl._key !== id + st.run) {
      stepWrap.replaceChildren();
      stepSl = ui.slider({ parent: stepWrap, label: st.run === "batch" ? "training checkpoint" : "online checkpoint", min: 0, max: last, step: 1, value: i,
        fmt: v => stops[Math.round(v)]?.label ?? "",
        onInput: v => { st.i = Math.round(v) === last ? null : Math.round(v); write(); draw(); } });
      stepSl._key = id + st.run;
    } else stepSl.set(i);
    const s = stops[i], { W, M } = s, { k, d } = S, beta = S.spec.beta;
    // ---- readouts from the weights
    const Cr = R.outputCov(W, M, beta), Rr = R.retainedCov(W, M, beta), comm = R.commutator(W, M);
    const muB = Array.from(E.linalg.eigh(M).w).sort((a, b) => b - a).map(v => v * beta);
    const outV = symEigs(Cr);
    hW.update({ values: f32(W), rows: k, cols: d, range: [-S.ranges.W, S.ranges.W], cellH: Math.max(8, Math.min(22, 220 / k)) });
    hM.update({ values: f32(M), rows: k, cols: k, range: [-S.ranges.M, S.ranges.M] });
    hCr.update({ values: f32(Cr), rows: k, cols: k, range: [-S.ranges.cyy, S.ranges.cyy] });
    hRr.update({ values: f32(Rr), rows: d, cols: d, range: [-S.ranges.c, S.ranges.c] });
    stats.set("comm", comm);
    // ---- the truth
    const Y = C.infer({ W, M, theta: s.theta }, S.dd.D.X, S.spec).Y;
    const Ct = secondMoment(Y), PwCPw = rowSpaceBlock(W, S.dd.Cx);
    hCt.update({ values: f32(Ct), rows: k, cols: k, range: [-S.ranges.cyy, S.ranges.cyy] });
    hRt.update({ values: f32(S.pb.block), rows: d, cols: d, range: [-S.ranges.c, S.ranges.c] });
    colT.classList.toggle("ro-hidden", !st.rev);
    truthHead.textContent = st.rev ? "The data, revealed" : "The data (hidden)";
    if (st.rev) {
      stats.set("eCyy", maxAbsDiff(Cr.a, Ct.a) / maxAbs(Ct.a));
      stats.set("eId", maxAbsDiff(Rr.a, PwCPw.a) / S.dd.cMax);
      stats.set("eRec", maxAbsDiff(Rr.a, S.pb.block.a) / S.dd.cMax);
    } else ["eCyy", "eId", "eRec"].forEach(key => stats.set(key, "hidden"));
    // ---- spectra
    const p = S.spec.p, sig = S.pb.eigs, smax = sig[0];
    const series = [
      { name: "β · eig(M), from the weights", x: range(k).map(j => j + 1), y: muB, points: true, color: "--c-M", r: 5.5 },
      { name: "output variances, from the weights (symmetrised readout)", x: range(k).map(j => j + 1), y: outV.map(v => (v > 0 ? v : NaN)), points: true, color: "--c-y", r: 4 },
    ];
    if (st.rev) {
      series.unshift({ name: "input variances σᵢ, from the data", x: range(d).map(j => j + 1), y: sig.map(v => (v > 1e-6 * smax ? v : NaN)), points: true, color: "--mute-2", r: 7.5 });
      series.push({ name: "γ(σᵢ/β)^(p−1), predicted output", x: range(k).map(j => j + 1), y: sig.slice(0, k).map(v => S.spec.gamma * Math.pow(v / beta, p - 1)), color: "--c-y", dash: true, width: 1.3 });
    }
    const yr = st.ds === "ring" ? [1e-5, 3] : [0.02, 30];
    spec.update({ series, xrange: [0.5, d + 0.5], yrange: yr, refs: [{ x: k + 0.5, label: `k = ${k} retained` }], yfmt: fmtLog, xfmt: fmtIntTick,
      tooltip: x => { const i = Math.round(x); if (i < 1 || i > d) return null;
        const rows = series.filter(se => !se.dash).map(se => { const j = se.x.indexOf(i); return j < 0 || !Number.isFinite(se.y[j]) ? null : { name: se.name, value: ui.fmt(se.y[j], 3), color: se.color, shape: "dot" }; }).filter(Boolean);
        return rows.length ? ui.tipRows(`mode ${i}`, rows) : null; } });
  }
  ctx.onParams(q => { read(q); draw(); });
  await draw();
}

// ====================================================================== figure 3: estimating p
const EST = {
  ring: [["ring.geometric.signed.whiten", 1], ["ring.geometric.signed.p1_5", 1.5], ["ring.geometric.signed.decay", 2], ["ring.geometric.signed.p3", 3]],
  gauss: ["1_0", "1_25", "1_5", "1_75", "2_0", "2_25", "2_5", "2_75", "3_0"].map(s => [`gauss.signed.p${s}`, +s.replace("_", ".")]),
};
const THR = [
  { id: "ring.shifted.nonneg.decay", what: "alpha" },
  { id: "ring.shifted.nonneg_l1.decay", what: "alpha" },
  { id: "ring.geometric.nonneg_l1.decay", what: "lam" },
  { id: "ring.shifted.nonneg_l1.decay", what: "lam" },
];

async function buildEstimate(slot, ctx, m) {
  const st = { ds: "ring", gains: "known" };
  const read = q => { st.ds = q.get("estd") === "gauss" ? "gauss" : "ring"; st.gains = q.get("estg") === "free" ? "free" : "known"; };
  read(ctx.params);
  const cache = {};
  async function load(ds) {
    if (!cache[ds]) cache[ds] = await Promise.all(EST[ds].map(async ([id, p]) => {
      const fx = await m.fixture(id), W = mat(fx.batch.final.W), M = mat(fx.batch.final.M), spec = m.state(id).spec;
      return { id, p, sp: R.spectralPairs(W, M), known: R.estimateP(W, M, { beta: spec.beta, gamma: spec.gamma }), free: R.estimateP(W, M, { beta: spec.beta }) };
    }));
    return cache[ds];
  }
  slot.replaceChildren();
  const head = ui.h("div", { class: "ro-controls" });
  const dsSeg = ui.segmented({ parent: head, label: "data", options: [{ value: "ring", label: "ring code, 4 rules" }, { value: "gauss", label: "Gaussian, 9 rules" }], value: st.ds, onChange: v => { st.ds = v; write(); draw(); } });
  const gSeg = ui.segmented({ parent: head, label: "the gains", options: [{ value: "known", label: "known ($\\beta=\\gamma=1$)" }, { value: "free", label: "ratio $\\gamma/\\beta$ fitted too" }], value: st.gains, onChange: v => { st.gains = v; write(); draw(); } });
  head.append(ui.h("div", { class: "ro-assume" }, ui.h("span", { class: "ro-assume-k", text: "assumed family" }),
    ui.h("span", { html: "$\\Delta W\\propto\\langle yx^\\top\\rangle-\\beta W$, $\\;\\Delta M\\propto\\langle yy^\\top\\rangle-\\gamma M^{p-1}$, signed, $\\alpha=0$" })));
  const row = ui.h("div", { class: "ro-est-row" });
  const pL = panel("ro-est-plot", "Each mode of M is one point; the rule's exponent is the slope", "");
  const pK = panel("ro-est-key", "Estimates from the weights", "");
  row.append(pL.el, pK.el);
  const thr = panel("ro-thr", "The same idea for the threshold dials (rectified ring codes)", "");
  slot.append(head, row, thr.el);
  ctx.renderMath(slot);
  const chart = lineChart(pL.body, { series: [{ name: "", x: [1], y: [1] }], xlog: true, ylog: true, height: 300, xlabel: "μᵢ, eigenvalue of M", ylabel: "ωᵢ, WWᵀ in M's eigenbasis", legend: false, xname: "μ", xfmt: fmtLog, yfmt: fmtLog });
  const keyBox = ui.h("div", { class: "ro-est-key-body" }); pK.body.append(keyBox);
  const cond = ui.h("p", { class: "ro-note" }); pK.body.append(cond);

  // threshold estimates: one table, computed once
  const tb = ui.h("tbody");
  thr.body.append(ui.h("div", { class: "table-scroll" }, ui.h("table", { class: "data ro-thr-t" },
    ui.h("thead", {}, ui.h("tr", {}, ui.h("th", { text: "estimate" }), ui.h("th", { text: "trained state" }), ui.h("th", { text: "inputs" }), ui.h("th", { class: "num", text: "true value" }), ui.h("th", { class: "num", text: "per-unit estimates (7 units)" }), ui.h("th", { text: "identifiable if" }))), tb)));
  const ring = await m.dataset("ring");
  for (const t of THR) {
    const e = m.state(t.id), fx = await m.fixture(t.id), spec = C.makeSpec(e.spec);
    const W = mat(fx.batch.final.W), M = mat(fx.batch.final.M), th = Float64Array.from(fx.batch.final.theta);
    const est = t.what === "alpha" ? R.estimateAlpha(W, th, ring.v) : R.estimateLam(W, M, th, spec, R.meanRateFromCode(W, ring.v, spec));
    const lo = Math.min(...est), hi = Math.max(...est), sig = t.what === "alpha" ? 6 : 4;
    tb.append(ui.h("tr", {},
      ui.h("td", { html: t.what === "alpha" ? "shift $\\hat\\alpha=\\theta_a/(Wv)_a$" : "threshold $\\hat\\lambda=D_{aa}/\\bar y_a-\\theta_a$" }),
      ui.h("td", {}, ui.h("code", { text: t.id })),
      ui.h("td", {}, chips(t.what === "alpha" ? ["W", "+θ", "+v"] : ["W", "M", "+θ", "+v", "+β, γ, p"])),
      ui.h("td", { class: "num", text: ui.fmt(t.what === "alpha" ? spec.alpha : spec.lam, 3) }),
      ui.h("td", { class: "num", text: lo.toPrecision(sig) === hi.toPrecision(sig) ? `all ${lo.toPrecision(sig)}` : `${lo.toPrecision(sig)} to ${hi.toPrecision(sig)}` }),
      ui.h("td", { html: t.what === "alpha" ? "some $(Wv)_a\\ne0$" : "a unit with $\\bar y_a>0$" })));
  }
  ctx.renderMath(thr.el);

  const write = () => ctx.setParams({ estd: st.ds === "ring" ? null : st.ds, estg: st.gains === "known" ? null : st.gains });
  const pCol = p => colorOf("seq", p, -0.6, 3.4);   // t from 0.4 (p = 1) to 0.9 (p = 3): clear of both backgrounds
  let token = 0;
  async function draw() {
    const my = ++token;
    dsSeg.set(st.ds); gSeg.set(st.gains);
    const L = await load(st.ds);
    if (my !== token) return;
    const all = L.flatMap(r => r.sp.mu), lo = Math.min(...all) / 1.6, hi = Math.max(...all) * 1.6;
    const xs = range(41).map(j => lo * Math.pow(hi / lo, j / 40));
    const series = [];
    for (const r of L) {
      const est = r[st.gains];
      const g = st.gains === "known" ? 0 : est.logGain;
      series.push({ name: `trained with p = ${r.p}: fit`, x: xs, y: xs.map(x => Math.exp(g + est.p * Math.log(x))), color: pCol(r.p), width: 1.4, dash: true });
      series.push({ name: `trained with p = ${r.p}`, x: r.sp.mu, y: r.sp.omega, points: true, color: pCol(r.p), r: 4.5 });
    }
    const pts = L.flatMap(r => r.sp.mu.map((mu, i) => ({ r, i, mu, om: r.sp.omega[i] })));
    chart.update({ series, xrange: [lo, hi], tooltip: x => {
      const near = pts.filter(q => Math.abs(Math.log(q.mu / x)) < 0.08).sort((a, b) => Math.abs(Math.log(a.mu / x)) - Math.abs(Math.log(b.mu / x))).slice(0, 4);
      return near.length ? ui.tipRows(null, near.map(q => ({ name: `p = ${q.r.p}, mode ${q.i + 1}`, value: `μ = ${ui.fmt(q.mu, 3)}, ω = ${ui.fmt(q.om, 3)}`, color: pCol(q.r.p), shape: "dot" }))) : null; } });
    keyBox.replaceChildren(ui.h("div", { class: "ro-key-h" }, ui.h("span", { text: "rule the circuit was trained with" }), ui.h("span", { html: "$\\hat p$" }), st.gains === "free" ? ui.h("span", { html: "$\\widehat{\\gamma/\\beta}$" }) : ui.h("span")),
      ...L.map(r => { const est = r[st.gains]; return ui.h("div", { class: "ro-key-r" },
        ui.h("span", {}, ui.h("i", { class: "ro-sw", style: { "--sw": pCol(r.p) } }), ui.h("span", { text: r.p === 1 ? "p = 1 (whitening)" : `p = ${r.p}` })),
        ui.h("span", { class: "num", text: est.identifiable ? est.p.toFixed(4) : "not identified" }),
        ui.h("span", { class: "num", text: st.gains === "free" ? Math.exp(est.logGain).toFixed(4) : "" })); }));
    ctx.renderMath(keyBox);
    cond.innerHTML = st.gains === "known"
      ? "Gains known: each mode gives $\\hat p=\\log(\\beta\\omega_i/\\gamma)/\\log\\mu_i$, identifiable iff some $\\mu_i\\ne1$. Inputs: " : "Gain ratio free: the fitted line's slope and intercept, identifiable iff $M$ has at least two distinct eigenvalues. Inputs: ";
    cond.append(chips(st.gains === "known" ? ["W", "M", "+β, γ", "+family"] : ["W", "M", "+family"]));
    ctx.renderMath(cond);
  }
  ctx.onParams(q => { read(q); draw(); });
  window.addEventListener("palettechange", () => { if (slot.isConnected) draw(); });
  await draw();
}
