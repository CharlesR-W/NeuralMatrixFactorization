// Section "homeo" (Homeostasis picks the normalization). Contract: DESIGN.md section 2; maths: docs/MATH.md 2.1-2.4, 4.1-4.2.
// Four figures, every run a certified manifest state (site/data/presets.json):
//   cloud      projection (dM ~ yy' - M) against whitening (dM ~ yy' - I) on the Gaussian set, with the certified warm
//              switch between them (gauss.signed.p2_0 <-> gauss.signed.p1_0)
//   pfamily    the p slider over the nine certified gauss.signed.p* states, learned variances against s = (sigma)^(p-1)
//   stability  the (p, rho) plane with the continuous-time threshold rho*(p) of MATH.md 4.2.3; only allow-listed points
//              play (live states through createSim, the one replay through createReplay)
//   lookup     the parameter <-> objective-term table of MATH.md 2.4 (sec_homeo_lookup.js)
// URL keys: rule (cloud), p (pfamily), pt (stability), term (lookup).
import * as ui from "./ui.js";
import * as E from "./engine/index.js";
import { lineChart, barChart, sized, hidpi, svgEl } from "./charts.js";
import { P, withAlpha } from "./palette.js";
import { buildLookup } from "./sec_homeo_lookup.js";

const { Mat, linalg: L, readouts: R } = E;
// While learning, the canvases (output cloud) redraw every frame; DOM and SVG views (stat tiles, the main chart of a
// figure) at most every 100 ms and secondary SVG charts every 200 ms, in frames that ui.every aligns with the
// transport readout; everything on done, seek and pause (the transport redraws a paused run through onSeek).
const domDue = ui.every(100), heavyDue = ui.every(200);

export async function init(root, ctx) {
  const m = await E.loadManifest();
  const gauss = await m.dataset("gauss");
  const pc = inputAxes(gauss.X);
  await Promise.all([
    cloudFigure(ctx, m, gauss, pc),
    pFamilyFigure(ctx, m, gauss),
    stabilityFigure(ctx, m),
  ]);
  buildLookup(ctx);
}

// ======================================================================================= figure 1: projection vs whitening
const RULES = {
  decay: { id: "gauss.signed.p2_0", tex: "\\Delta \\cM{M}=\\eta_M\\big(\\langle \\cy{y}\\cy{y}^\\top\\rangle-\\htmlClass{homeo-chg}{\\gamma M}\\big)", label: "decay: $yy^\\top-M$", name: "lateral decay", p: 2 },
  target: { id: "gauss.signed.p1_0", tex: "\\Delta \\cM{M}=\\eta_M\\big(\\langle \\cy{y}\\cy{y}^\\top\\rangle-\\htmlClass{homeo-chg}{\\gamma I}\\big)", label: "target: $yy^\\top-I$", name: "covariance target", p: 1 },
};

async function cloudFigure(ctx, m, gauss, pc) {
  const slot = ctx.slot("cloud");
  const k = m.state(RULES.decay.id).k;
  const sig = Array.from(m.state(RULES.decay.id).theory.input_eigs).slice(0, k);
  const st = { rule: ctx.param("rule", "decay") in RULES ? ctx.param("rule", "decay") : "decay", note: "", cold: true, switching: false };   // cold: the run started from its own random init
  const sim = await E.createSim(m, RULES[st.rule].id, { seed: 0 });

  slot.replaceChildren();
  const L1 = ui.h("div", { class: "homeo-cloud-top" });
  const ruleSeg = ui.segmented({ label: "lateral rule", options: Object.entries(RULES).map(([v, r]) => ({ value: v, label: r.label })), value: st.rule,
    onChange: v => switchRule(v) });
  const eq = ui.h("div", { class: "homeo-eq-big" });
  const noteEl = ui.h("p", { class: "homeo-note", "aria-live": "polite" });
  const stats = ui.stats({ cols: 2, items: [
    { key: "n", label: "steps", fmt: ui.fmtInt },
    { key: "lr", label: "learning residual", fmt: v => ui.fmt(v, 2), help: "the larger normalised mismatch of the W and M rules; converged below 10⁻⁴" },
    { key: "viol", label: "$\\lVert C_{yy}-I\\rVert_F$", fmt: v => ui.fmt(v, 2), help: "distance of the output second moment from the identity" },
    { key: "ang", label: "subspace angle", fmt: v => (v < 0.05 ? "< 0.05°" : ui.fmt(v, 2) + "°"), help: "largest principal angle between the filters' row space and the four leading input eigenvectors" },
  ] });
  const tpBox = ui.h("div");
  L1.append(ui.h("div", { class: "homeo-cloud-ctl" }, ruleSeg.el, eq, noteEl), ui.h("div", { class: "homeo-cloud-side" }, tpBox, stats.el));
  const row = ui.h("div", { class: "chart-row homeo-cloud-row" });
  const inBox = ui.h("div"), outBox = ui.h("div"), varBox = ui.h("div"), mBox = ui.h("div");
  row.append(
    ui.h("div", { class: "homeo-cloud-cell" }, ui.h("div", { class: "chart-title" }, ui.roleTag("x"), ui.h("span", { text: "input, on its two leading axes" })), inBox),
    ui.h("div", { class: "homeo-cloud-cell" }, ui.h("div", { class: "chart-title" }, ui.roleTag("y"), ui.h("span", { text: "output, on the matching axes" })), outBox),
    ui.h("div", { class: "homeo-bars-cell" }, ui.h("div", { class: "chart-title" }, ui.h("span", { text: "second-moment eigenvalues, by rank" })), varBox),
    ui.h("div", { class: "homeo-bars-cell" }, ui.h("div", { class: "chart-title" }, ui.roleTag("M"), ui.h("span", { text: "eigenvalues of the lateral weights" })), mBox));
  const lg = ui.legend({ items: [{ label: "second moment now (2 × RMS)", color: "--fg", shape: "line" }, { label: "predicted at convergence", color: "--fg", shape: "dash" }] });
  lg.el.classList.add("homeo-legend");
  slot.append(L1, row, lg.el);

  // the input cloud never changes: x on the top two eigenvectors of C
  const xin = projectInput(gauss.X, pc);
  const inPlot = cloudPlot(inBox, { range: 5.2, role: "x" });
  inPlot.update({ pts: xin, ells: [{ S: [pc.w[0], 0, pc.w[1]], dash: true }, { S: moment2(xin), dash: false }] });
  const outPlot = cloudPlot(outBox, { range: 5.2, role: "y" });
  const labels = sig.map((_, i) => `rank ${i + 1}`);
  const varChart = barChart(varBox, { labels, height: 190, yrange: [0, 3.3], ylabel: "eigenvalue", series: [{ name: "input σᵢ", values: sig, color: "--c-x" }, { name: "output sᵢ", values: sig.map(() => 0), color: "--c-y" }],
    overlay: { name: "predicted sᵢ", values: sig } });
  const mChart = barChart(mBox, { labels, height: 190, yrange: [0, 4.6], ylabel: "eigenvalue", series: [{ name: "eig M (descending)", values: sig.map(() => 0), color: "--c-M" }],
    overlay: { name: "predicted σᵢ/β", values: sig } });

  const predOf = rule => sig.map(s => (RULES[rule].p === 1 ? 1 : s));   // beta = gamma = 1 (MATH.md 4.2.1)
  const drawEq = () => { eq.innerHTML = `$$${RULES[st.rule].tex}$$`; ui.renderMath(eq); };
  const frameOf = s => {
    const f = { t: s.n, rule: st.rule, W: s.W.a.slice(), M: s.M.a.slice(), Y: s.Y.a.slice(), lr: s.learnRes,
      done: s.reason !== "running", doneLabel: doneLabel(s) };
    draw(f, true); return f;
  };
  const doneLabel = s => s.reason === "criterion" ? (st.rule === "decay" ? "converged: now switch the rule" : "converged") : s.reason === "running" ? "" : `stopped: ${s.reason}`;
  function draw(f, live) {
    const W = new Mat(k, gauss.d, f.W), M = new Mat(k, k, f.M), Y = new Mat(k, gauss.T, f.Y);
    const F = R.filters(W, M);
    const z = outputCoords(F, Y, pc);
    const pred = predOf(f.rule);
    outPlot.update({ pts: z, ells: [{ S: [pred[0], 0, pred[1]], dash: true }, { S: moment2(z), dash: false }] });
    const spec = R.outputSpectrum(Y), meig = Array.from(L.eigvalsh(M)).reverse();
    const viol = whitenDist(spec);
    const dom = !live || f.done || domDue();
    if (dom) stats.update({ n: f.t, lr: f.lr, viol, ang: subspaceAngle(F, pc) });
    if (!live || f.done || (dom && heavyDue())) {
      varChart.update({ series: [{ name: "input σᵢ", values: sig, color: "--c-x" }, { name: "output sᵢ", values: spec, color: "--c-y" }], overlay: { name: `predicted sᵢ (${RULES[f.rule].name})`, values: pred } });
      mChart.update({ series: [{ name: "eig M (descending)", values: meig, color: "--c-M" }] });
    }
  }
  const tp = ui.transport({ parent: tpBox, watch: slot.closest("figure"), autoplay: true, speeds: [1, 4, 16], speed: 4, timeFmt: t => `step ${ui.fmtInt(t)}`,
    onTick: sp => frameOf(sim.step(sp, { timeBudgetMs: 8 })),
    onSeek: f => draw(f, false),
    onReset: () => { if (st.switching) return frameOf(sim.snapshot()); st.note = ""; st.cold = true; showNote(); return frameOf(sim.reset()); } });

  function showNote() { noteEl.innerHTML = st.note; ui.renderMath(noteEl); }
  function switchRule(v, { fromUrl = false } = {}) {
    if (!(v in RULES) || v === st.rule) return;
    // The validated warm start is from a run that converged from its own random init; a chained switch resets.
    const was = sim.converged, cold = st.cold;
    let res = sim.switchTo(RULES[v].id);
    if (res.kind === "warm" && !cold) { sim.reset(); res = { kind: "reset" }; }
    st.cold = res.kind !== "warm";
    st.rule = v; ruleSeg.set(v); drawEq();
    if (!fromUrl) ctx.setParams({ rule: v === "decay" ? null : v });
    st.note = res.kind === "warm"
      ? `Kept $W$ and $M$ from the converged run under the ${RULES[v === "decay" ? "target" : "decay"].name}: a validated warm start. Only the subtractive term of the rule changed.`
      : `Restarted from a random start: ${!was ? "the weights are kept only from a converged run" : "a second switch in a row is not a validated warm start"}.`;
    showNote();
    st.switching = true; tp.reset(); st.switching = false; tp.setStatus("");
    if (!ui.reducedMotion()) tp.play();
  }
  ctx.onParams(q => { const v = q.get("rule") ?? "decay"; if (v in RULES && v !== st.rule) switchRule(v, { fromUrl: true }); });
  drawEq(); showNote();
  tp.reset();
}

// The input's principal axes: eigenvalues (descending) and eigenvectors of C = <xx'> (uncentred, MATH.md 1).
function inputAxes(X) {
  const C = L.matmulABt(X, X); for (let i = 0; i < C.a.length; i++) C.a[i] /= X.c;
  const { w, V } = L.eigh(C), d = X.r;
  const idx = Array.from({ length: d }, (_, i) => d - 1 - i);
  return { w: idx.map(i => w[i]), v: idx.map(i => Float64Array.from({ length: d }, (_, r) => V.a[r * d + i])) };
}
function projectInput(X, pc) {
  const T = X.c, d = X.r, a = new Float64Array(T), b = new Float64Array(T);
  for (let t = 0; t < T; t++) for (let i = 0; i < d; i++) { const x = X.a[i * T + t]; a[t] += pc.v[0][i] * x; b[t] += pc.v[1][i] * x; }
  return [a, b];
}
// Output coordinates along the orthonormalised images F v1, F v2 of the input's two leading axes. At the principal
// fixed point F = Q diag(f) V_k', so these are exactly the rescaled input coordinates; no re-diagonalisation per frame.
function outputCoords(F, Y, pc) {
  const k = F.r, d = F.c, T = Y.c;
  const img = j => { const a = new Float64Array(k); for (let r = 0; r < k; r++) for (let i = 0; i < d; i++) a[r] += F.a[r * d + i] * pc.v[j][i]; return a; };
  const e1 = unit(img(0)), a2 = img(1), c = dot(a2, e1); for (let r = 0; r < k; r++) a2[r] -= c * e1[r];
  const e2 = unit(a2), u = new Float64Array(T), v = new Float64Array(T);
  for (let t = 0; t < T; t++) for (let r = 0; r < k; r++) { const y = Y.a[r * T + t]; u[t] += e1[r] * y; v[t] += e2[r] * y; }
  return [u, v];
}
// largest principal angle (degrees) between the row space of F and the span of the k leading input eigenvectors
function subspaceAngle(F, pc) {
  const k = F.r, d = F.c, Q = [];
  for (let r = 0; r < k; r++) { const q = Float64Array.from(F.a.subarray(r * d, (r + 1) * d)); for (const p of Q) { const c = dot(q, p); for (let i = 0; i < d; i++) q[i] -= c * p[i]; } const n = Math.hypot(...q); if (n < 1e-12) return 90; Q.push(q.map(x => x / n)); }
  const B = new Mat(k, k); for (let r = 0; r < k; r++) for (let j = 0; j < k; j++) B.a[r * k + j] = dot(Q[r], pc.v[j]);
  const s2 = L.eigvalsh(L.matmulABt(B, B));
  return Math.acos(Math.min(1, Math.sqrt(Math.max(0, s2[0])))) * 180 / Math.PI;
}
const whitenDist = spec => Math.sqrt(spec.reduce((s, v) => s + (v - 1) ** 2, 0));   // ||C_yy - I||_F from its eigenvalues
function moment2([u, v]) { let a = 0, b = 0, c = 0; const T = u.length; for (let t = 0; t < T; t++) { a += u[t] * u[t]; b += u[t] * v[t]; c += v[t] * v[t]; } return [a / T, b / T, c / T]; }
const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
const unit = a => { const n = Math.hypot(...a) || 1; return a.map(x => x / n); };

// A square scatter of a 2-D cloud on fixed axes [-range, range], with origin-centred second-moment ellipses
// (2 x RMS along each principal direction of the 2 x 2 moment S = [a, b, c]).
function cloudPlot(el, o) {
  el.classList.add("chart");
  const cv = ui.h("canvas", { class: "homeo-cloudcv", role: "img", "aria-label": o.role === "x" ? "input cloud" : "output cloud" }); el.replaceChildren(cv);
  let st = { pts: null, ells: [] };
  function draw(W) {
    const S = Math.min(W, 300), ctx = hidpi(cv, S, S), m = 8, R = o.range, sc = (S - 2 * m) / (2 * R), cx = S / 2, cy = S / 2;
    ctx.strokeStyle = P.line2; ctx.lineWidth = 1;
    for (let g = -4; g <= 4; g += 2) { const p = cx + g * sc; ctx.beginPath(); ctx.moveTo(p, m); ctx.lineTo(p, S - m); ctx.moveTo(m, cy - g * sc); ctx.lineTo(S - m, cy - g * sc); ctx.stroke(); }
    ctx.strokeStyle = P.axis; ctx.beginPath(); ctx.moveTo(m, cy); ctx.lineTo(S - m, cy); ctx.moveTo(cx, m); ctx.lineTo(cx, S - m); ctx.stroke();
    ctx.fillStyle = P.mute; ctx.font = "10.5px Inter, system-ui, sans-serif"; ctx.textAlign = "left";
    for (const g of [-4, -2, 2, 4]) ctx.fillText(String(g).replace("-", "−"), cx + g * sc - 4, cy + 12);
    ctx.fillText("axis 1", S - m - 36, cy - 6); ctx.save(); ctx.translate(cx + 12, m + 2); ctx.fillText("axis 2", 0, 8); ctx.restore();
    if (st.pts) {
      const [u, v] = st.pts, col = o.role === "x" ? P.role.x : P.role.y;
      ctx.fillStyle = withAlpha(col, 0.5);
      for (let t = 0; t < u.length; t++) { const x = cx + u[t] * sc, y = cy - v[t] * sc; if (x < 0 || y < 0 || x > S || y > S) continue; ctx.beginPath(); ctx.arc(x, y, 1.7, 0, 2 * Math.PI); ctx.fill(); }
    }
    for (const e of st.ells) {
      const [a, b, c] = e.S, tr = (a + c) / 2, df = Math.sqrt(((a - c) / 2) ** 2 + b * b), l1 = Math.max(0, tr + df), l2 = Math.max(0, tr - df);
      const th = 0.5 * Math.atan2(2 * b, a - c);
      ctx.save(); ctx.translate(cx, cy); ctx.rotate(-th); ctx.beginPath();
      ctx.ellipse(0, 0, Math.max(0.5, 2 * Math.sqrt(l1) * sc), Math.max(0.5, 2 * Math.sqrt(l2) * sc), 0, 0, 2 * Math.PI);
      ctx.setLineDash(e.dash ? [5, 4] : []); ctx.strokeStyle = P.fg; ctx.lineWidth = e.dash ? 1.3 : 1.8; ctx.stroke(); ctx.restore();
    }
    ctx.setLineDash([]);
  }
  const sz = sized(el, draw);
  return { update(p) { st = { ...st, ...p }; sz.redraw(); } };
}

// ======================================================================================= figure 2: the p-family
async function pFamilyFigure(ctx, m, gauss) {
  const slot = ctx.slot("pfamily");
  const ps = m.json.dials.p_slider.values, ids = m.json.dials.p_slider.states;
  const idOf = p => ids[ps.indexOf(p)];
  const e0 = m.state(ids[0]), k = e0.k, sig = Array.from(e0.theory.input_eigs).slice(0, k);
  const snapP = v => ps.reduce((b, p) => (Math.abs(p - v) < Math.abs(b - v) ? p : b), ps[0]);
  const st = { p: snapP(ctx.param("p", 2)), visited: new Map(), dev: { x: [], y: [] } };
  const sims = new Map();
  const simOf = async p => { if (!sims.has(p)) sims.set(p, await E.createSim(m, idOf(p), { seed: 0 })); return sims.get(p); };
  let sim = await simOf(st.p);

  slot.replaceChildren();
  const lay = ui.simLayout({ parent: slot, side: 300 });
  const chartBox = ui.h("div");
  lay.view.append(ui.h("div", { class: "chart-title" }, ui.h("span", { html: "output variance $s_i$ against input variance $\\sigma_i$ (log–log)" })), chartBox);
  const lg = ui.legend({ items: [{ label: "learned now (matched by rank)", color: "--c-y", shape: "dot" }, { label: "end points of visited $p$", color: "--mute", shape: "dot" },
    { label: "predicted, this $p$", color: "--fg", shape: "line" }, { label: "predicted, other $p$", color: "--mute-2", shape: "dash" }] });
  lg.el.classList.add("homeo-legend"); lay.view.append(lg.el);
  const slider = ui.slider({ label: "exponent $p$", min: 1, max: 3, step: 0.25, value: st.p, fmt: v => ui.fmtFixed(v, 2),
    marks: ps.map(p => ({ value: p, label: p === 1 ? "1" : p === 2 ? "2" : p === 3 ? "3" : "" })),
    onInput: v => choose(snapP(v)) });
  const ruleEl = ui.h("div", { class: "homeo-eq-side" }), badge = ui.h("p", { class: "homeo-badge" });
  const tpBox = ui.h("div");
  const stats = ui.stats({ cols: 2, items: [
    { key: "n", label: "steps", fmt: ui.fmtInt },
    { key: "dev", label: "largest deviation", fmt: v => (v < 1e-4 ? "< 0.01%" : ui.fmtPct(v, v < 0.01 ? 2 : 1)), help: "largest relative difference between a learned and a predicted variance, matched in decreasing order" },
    { key: "rho", label: "$\\rho=\\eta_M/\\eta_W$", fmt: v => ui.fmt(v, 3) },
    { key: "rs", label: "threshold $\\rho^*(p)$", fmt: v => ui.fmt(v, 3), help: "MATH.md 4.2.3, from the four retained variances" },
  ] });
  const devBox = ui.h("div");
  lay.side.append(slider.el, ruleEl, badge, tpBox, stats.el, ui.h("div", {}, ui.h("div", { class: "side-h", text: "deviation from the law during learning" }), devBox));
  ctx.renderMath(lay.side); ctx.renderMath(lay.view);

  const xr = [0.6, 4];
  const chart = lineChart(chartBox, { series: [], xlog: true, ylog: true, xrange: xr, yrange: [0.05, 12], xlabel: "input eigenvalue σᵢ (retained modes)", ylabel: "output eigenvalue sᵢ", height: 400, legend: false,
    refs: sig.map((s, i) => ({ x: s, label: `σ${ui.sub(i + 1)}` })), tooltip: x => tipAt(x) });
  const devChart = lineChart(devBox, { series: [], ylog: true, yrange: [1e-6, 10], xlabel: "step", height: 140, legend: false, yfmt: v => ui.fmtPct(v, v < 0.01 ? 2 : 0) });
  let spec = sig.map(() => NaN);
  const predOf = p => sig.map(s => Math.pow(s, p - 1));
  function tipAt(x) {
    let i = 0; sig.forEach((s, j) => { if (Math.abs(Math.log(s / x)) < Math.abs(Math.log(sig[i] / x))) i = j; });
    const pr = predOf(st.p)[i];
    return ui.tipRows(`mode ${i + 1}: σ = ${ui.fmt(sig[i])}`, [{ name: `predicted at p = ${st.p}`, value: ui.fmt(pr, 4), color: "--fg", shape: "line" },
      { name: "learned now (rank " + (i + 1) + ")", value: ui.fmt(spec[i], 4), color: "--c-y" }, { name: "relative deviation", value: ui.fmtPct(Math.abs(spec[i] - pr) / pr, 2) }]);
  }
  function drawChart() {
    const series = ps.filter(p => p !== st.p).map(p => ({ name: `p = ${p}`, x: xr, y: xr.map(s => Math.pow(s, p - 1)), color: "--mute-2", width: 1, dash: true }));
    series.push({ name: `predicted, p = ${st.p}`, x: xr, y: xr.map(s => Math.pow(s, st.p - 1)), color: "--fg", width: 2.2 });
    const vx = [], vy = [];
    st.visited.forEach((sp, p) => { if (p !== st.p) sp.forEach((v, i) => { vx.push(sig[i]); vy.push(v); }); });
    if (vx.length) series.push({ name: "visited end points", x: vx, y: vy, points: true, r: 2.6, color: "--mute" });
    series.push({ name: "learned now", x: sig, y: spec, points: true, r: 5, color: "--c-y" });
    chart.update({ series });
  }
  function drawSide() {
    const p = st.p, g = p === 1 ? "\\gamma I" : p === 2 ? "\\gamma M" : `\\gamma M^{${fmtNum(p - 1)}}`;
    ruleEl.innerHTML = `$$\\Delta\\cM{M}\\propto\\langle yy^\\top\\rangle-\\htmlClass{homeo-chg}{${g}}$$`;
    ui.renderMath(ruleEl);
    const local = p === 1 || p === 2;
    badge.className = "homeo-badge " + (local ? "local" : "nonlocal");
    badge.innerHTML = local ? `<b>Local rule.</b> ${p === 1 ? "A covariance target: whitening." : "A decay: variance-preserving projection."}`
      : `<b>Not a local rule.</b> $M^{${fmtNum(p - 1)}}$ is a matrix power. <a href="#homeo-deriv-locality">Why</a>`;
    ui.renderMath(badge);
    stats.update({ rho: sim.rates.eta_M / sim.rates.eta_W, rs: rhoStar(sig, p).value });
  }
  function frameOf(s) {
    spec = R.outputSpectrum(s.Y);
    const pr = predOf(st.p), dev = Math.max(...spec.map((v, i) => Math.abs(v - pr[i]) / pr[i]));
    if (s.reason === "criterion" && !st.visited.has(st.p)) st.visited.set(st.p, spec.slice());
    if (!st.dev.x.length || s.n > st.dev.x[st.dev.x.length - 1]) { st.dev.x.push(s.n); st.dev.y.push(dev); }
    const done = s.reason !== "running", all = done || s.n === 0 || !playingNow;
    const dom = all || domDue();
    if (dom) { stats.update({ n: s.n, dev }); drawChart(); }
    if (all || (dom && heavyDue())) drawDev();
    return { t: s.n, spec: spec.slice(), dev, done, doneLabel: s.reason === "criterion" ? `converged at step ${s.n}` : done ? `stopped: ${s.reason}` : "" };
  }
  const drawDev = () => devChart.update({ series: [{ name: "deviation", x: st.dev.x.slice(), y: st.dev.y.slice(), color: "--c-y" }], xrange: [0, Math.max(50, st.dev.x[st.dev.x.length - 1] || 0)] });
  let playingNow = false;   // frameOf called from onTick: throttle the DOM views
  const tp = ui.transport({ parent: tpBox, watch: slot.closest("figure"), speeds: [1, 4, 16], speed: 4, timeFmt: t => `step ${ui.fmtInt(t)}`,
    onTick: sp => { playingNow = true; try { return frameOf(sim.step(sp, { timeBudgetMs: 8 })); } finally { playingNow = false; } },
    onSeek: f => { spec = f.spec; stats.update({ n: f.t, dev: f.dev }); drawChart(); drawDev(); },
    onReset: () => { st.dev = { x: [], y: [] }; return frameOf(sim.reset()); } });
  let gen = 0;
  async function choose(p, { fromUrl = false } = {}) {
    if (p === st.p) return;
    const g = ++gen; st.p = p; slider.set(p);
    if (!fromUrl) ctx.setParams({ p: p === 2 ? null : p });
    const s = await simOf(p); if (g !== gen) return;
    sim = s; drawSide(); tp.reset();
    if (!ui.reducedMotion()) tp.play();
  }
  ctx.onParams(q => { const p = snapP(+(q.get("p") ?? 2)); if (p !== st.p) choose(p, { fromUrl: true }); });
  drawSide(); tp.reset();
}
const fmtNum = v => String(+v.toFixed(2));

// rho*(p) of MATH.md 4.2.3 for retained variances sig (beta = gamma = 1 unless given), with the binding pair
export function rhoStar(sig, p, beta = 1, gamma = 1) {
  let best = { value: 0, i: -1, j: -1 };
  for (let i = 0; i < sig.length; i++) for (let j = i + 1; j < sig.length; j++) {
    const a = sig[i], b = sig[j]; if (Math.abs(a - b) <= 1e-12 * a) continue;
    const r = Math.pow(beta, p - 1) * (a - b) ** 2 / (gamma * (Math.pow(a, p) + Math.pow(b, p)));
    if (r > best.value) best = { value: r, i, j };
  }
  return best;
}

// ======================================================================================= figure 3: stability
async function stabilityFigure(ctx, m) {
  const slot = ctx.slot("stability");
  const gIds = m.json.dials.p_slider.states, gPs = m.json.dials.p_slider.values;
  const live = (key, id) => { const e = m.state(id); return { key, id, kind: e.status === "live" ? "live" : "replay", p: e.spec.p, rho: e.rates.eta_M / e.rates.eta_W, etaW: e.rates.eta_W, entry: e }; };
  const DATA = {
    gauss: { label: "Gaussian set (k = 4)", dflt: "g1", pts: [...gIds.map((id, i) => live("g" + gPs[i], id)), live("g1r1", "gauss.signed.whiten_rho1")] },
    ring: { label: "ring code (k = 7)", dflt: "r2", pts: [live("r1", "ring.geometric.signed.whiten"), live("r1.5", "ring.geometric.signed.p1_5"), live("r2", "ring.geometric.signed.decay"), live("r3", "ring.geometric.signed.p3"),
      { key: "r3r1", kind: "measured", p: 3, rho: 1 }, { key: "r3r2", kind: "measured", p: 3, rho: 2 }] },
  };
  const MEASURED_SHORT = "in a validation scan, 40 of 40 ring runs at $p=3$ with $\\rho=1$ or $2$ failed (residual 0.3–0.7 after 30000 steps). No replay of them is shipped, so they cannot be played.";
  const MEASURED = "Measured, not playable: in a validation scan 40 of 40 ring runs at p = 3 with ρ = 1 or 2 failed (residual 0.3–0.7 after 30000 steps). No replay of them is shipped.";
  for (const [dk, D] of Object.entries(DATA)) {
    const e = D.pts.find(q => q.entry).entry;
    D.sig = Array.from(e.theory.input_eigs).slice(0, e.k);
    D.pts.forEach(q => { q.data = dk; q.rs = rhoStar(D.sig, q.p); });
    // the manifest's own threshold for every playable point must agree with the formula used for the curve
    D.pts.forEach(q => { if (q.entry && Math.abs(q.entry.theory.rho_star - q.rs.value) > 1e-6 * (1 + q.rs.value)) console.warn("homeo: rho* mismatch", q.id); });
  }
  const byKey = new Map(Object.values(DATA).flatMap(D => D.pts.map(q => [q.key, q])));
  const playable = q => q && (q.kind === "live" || q.kind === "replay");
  const fromUrl = k => (playable(byKey.get(k)) ? byKey.get(k) : byKey.get(DATA.gauss.dflt));
  const st = { pt: fromUrl(ctx.param("pt", "g1")) };
  const ds = { gauss: await m.dataset("gauss"), ring: await m.dataset("ring") };

  slot.replaceChildren();
  const lay = ui.simLayout({ parent: slot, side: 320 });
  const dataSeg = ui.segmented({ label: "dataset", options: Object.entries(DATA).map(([v, D]) => ({ value: v, label: D.label })), value: st.pt.data, onChange: v => select(byKey.get(DATA[v].dflt)) });
  const pDial = ui.dial({ label: "exponent", symbol: "$p$", options: [], onChange: v => onP(+v) });
  const rDial = ui.dial({ label: "rate ratio", symbol: "$\\rho$", options: [], onChange: v => onRho(+v) });
  const planeBox = ui.h("div", { class: "homeo-plane" }), planeNote = ui.h("p", { class: "homeo-note", "aria-live": "polite" });
  lay.view.append(ui.h("div", { class: "chart-title" }, ui.h("span", { html: "the $(p,\\rho)$ plane: continuous-time stability boundary $\\rho^*(p)$ of the principal fixed point" })), planeBox, planeNote);
  const tpBox = ui.h("div");
  const stats = ui.stats({ cols: 2, items: [
    { key: "rho", label: "$\\rho=\\eta_M/\\eta_W$", fmt: v => ui.fmt(v, 3) }, { key: "rs", label: "threshold $\\rho^*$", fmt: v => ui.fmt(v, 3) },
    { key: "eta", label: "$\\eta_W$", fmt: v => ui.fmt(v, 3) }, { key: "lr", label: "learning residual", fmt: v => ui.fmt(v, 2), help: "the larger normalised mismatch of the W and M rules; converged below 10⁻⁴" },
  ] });
  const verdict = ui.h("p", { class: "homeo-verdict" });
  lay.side.append(dataSeg.el, pDial.el, rDial.el, tpBox, stats.el, verdict);
  const resBox = ui.h("div"), ratioBox = ui.h("div");
  lay.below.append(ui.h("div", {}, ui.h("div", { class: "chart-title", text: "learning residual" }), resBox),
    ui.h("div", {}, ui.h("div", { class: "chart-title" }, ui.h("span", { html: "learned ÷ predicted output variance, by rank" })), ratioBox));
  ctx.renderMath(lay.view); ctx.renderMath(lay.side);

  const plane = planeView(planeBox, { onPick: q => (playable(q) ? select(q) : showMeasured(q)) });
  const resChart = lineChart(resBox, { series: [], ylog: true, yrange: [1e-5, 3], xlabel: "step", height: 200, legend: false, refs: [{ y: 1e-4, label: "criterion 10⁻⁴" }], yfmt: v => ui.fmt(v, 1) });
  const ratioChart = barChart(ratioBox, { labels: [], values: [], height: 200, yrange: [0, 2.2], ylabel: "ratio", yfmt: v => ui.fmt(v, 2) });

  let run = null, tp = null, hist = { x: [], y: [] }, gen = 0, rmax = 2.2;
  const pred = q => DATA[q.data].sig.map(s => (q.p === 1 ? 1 : Math.pow(s, q.p - 1)));
  function drawRun(f) {
    const q = st.pt, spec = R.outputSpectrum(f.Y), pr = pred(q), ratio = spec.map((v, i) => v / pr[i]);
    rmax = Math.max(rmax, Math.ceil(Math.max(...ratio) * 1.1 * 2) / 2);   // the axis grows to show every bar, within one run
    stats.update({ lr: f.learnRes });
    ratioChart.update({ yrange: [0, rmax], labels: pr.map((_, i) => String(i + 1)), values: ratio, colors: pr.map(() => "--c-y"),
      tooltip: i => ui.tipRows(`rank ${i + 1}`, [{ name: "learned", value: ui.fmt(spec[i], 4), color: "--c-y", shape: "square" }, { name: "predicted", value: ui.fmt(pr[i], 4) }, { name: "ratio", value: ui.fmt(spec[i] / pr[i], 3) }]) });
    resChart.update({ series: [{ name: "learning residual", x: hist.x.slice(), y: hist.y.slice(), color: q.kind === "replay" ? "--accent" : "--fg", dots: q.kind === "replay" }],
      xlog: q.kind === "replay", xlabel: q.kind === "replay" ? "step (log scale)" : "step",
      xrange: q.kind === "replay" ? [1, 3000] : [0, Math.max(100, hist.x[hist.x.length - 1] || 0)] });
  }
  const push = (n, lr) => { if (!hist.x.length || n > hist.x[hist.x.length - 1]) { hist.x.push(n); hist.y.push(lr); } };
  function makeTransport(q) {
    tp?.destroy(); tpBox.replaceChildren();
    if (q.kind === "replay") {
      let i = 0, acc = 0;
      tp = ui.transport({ parent: tpBox, watch: slot.closest("figure"), replay: true, speeds: [1, 4], timeFmt: t => `step ${ui.fmtInt(t)}`,
        onTick: sp => { acc += sp / 5; let moved = false; while (acc >= 1 && i < run.length - 1) { acc -= 1; i++; moved = true; } if (!moved && i < run.length - 1) return null;
          const f = run.frame(i); push(f.n, f.learnRes); drawRun(f);
          return { t: f.n, i, done: f.last, doneLabel: `not converged: stopped at the ${ui.fmtInt(run.finalStep)}-step cap` }; },
        onSeek: fr => { const f = run.frame(fr.i); drawRun(f); },
        onReset: () => { i = 0; acc = 0; rmax = 2.2; hist = { x: [], y: [] }; const f = run.frame(0); push(f.n, f.learnRes); drawRun(f); return { t: f.n, i: 0 }; } });
    } else {
      tp = ui.transport({ parent: tpBox, watch: slot.closest("figure"), speeds: [1, 4, 16, 64], speed: 16, timeFmt: t => `step ${ui.fmtInt(t)}`,
        onTick: sp => { const s = run.step(sp, { timeBudgetMs: 8 }); push(s.n, s.learnRes); const done = s.reason !== "running";
          const dom = domDue();
          if (done || (dom && heavyDue())) drawRun(s); else if (dom) stats.update({ lr: s.learnRes });
          return { t: s.n, Y: s.Y.a.slice(), lr: s.learnRes, done, doneLabel: s.reason === "criterion" ? `converged at step ${ui.fmtInt(s.n)}` : done ? `stopped: ${s.reason}` : "" }; },
        onSeek: fr => { stats.update({ lr: fr.lr }); drawRun({ Y: new Mat(run.entry.k, run.X.c, fr.Y), learnRes: fr.lr }); },
        onReset: () => { rmax = 2.2; hist = { x: [], y: [] }; const s = run.reset(); push(s.n, s.learnRes); drawRun(s); return { t: s.n, Y: s.Y.a.slice(), lr: s.learnRes }; } });
    }
  }
  function syncControls() {
    const q = st.pt, D = DATA[q.data];
    dataSeg.set(q.data);
    const pvals = [...new Set(D.pts.filter(playable).map(x => x.p))].sort((a, b) => a - b);
    pDial.setOptions(pvals.map(p => ({ value: String(p), label: fmtNum(p) })), String(q.p));
    const rvals = [...new Set(D.pts.map(x => x.rho))].sort((a, b) => a - b);
    rDial.setOptions(rvals.map(r => {
      const at = D.pts.find(x => x.p === q.p && x.rho === r);
      return { value: String(r), label: fmtNum(r), disabled: !playable(at),
        reason: at?.kind === "measured" ? MEASURED : `no certified run at p = ${fmtNum(q.p)}, ρ = ${fmtNum(r)}` };
    }), String(q.rho));
    stats.update({ rho: q.rho, rs: q.rs.value, eta: q.etaW });
    const above = q.rho > q.rs.value, pair = q.rs.i >= 0 ? ` (set by the modes ${q.rs.i + 1} and ${q.rs.j + 1})` : "";
    verdict.className = "homeo-verdict " + (above ? "above" : "below");
    verdict.innerHTML = above
      ? `<b>Above the threshold</b>: $\\rho=${fmtNum(q.rho)}>\\rho^*=${ui.fmt(q.rs.value, 3)}$${pair}. The principal fixed point is linearly stable (modulo rotations), and this certified run reaches the criterion.`
      : `<b>Below the threshold</b>: $\\rho=${fmtNum(q.rho)}<\\rho^*=${ui.fmt(q.rs.value, 3)}$${pair}. The principal fixed point is linearly unstable; in this replay the learning residual had not fallen below $10^{-4}$ by step 3000.`;
    ui.renderMath(verdict);
    planeNote.innerHTML = q.data === "ring" ? `Ring: $\\eta_W=0.005$ at $p=1$ (the discrete step bound there is 0.026), 0.05 at $p=1.5$ and $2$, and 0.02 at $p=3$. The crosses are measured failures: ${MEASURED_SHORT}`
      : `Gaussian set: $\\eta_W=0.05$ at every point. A local condition: being above the curve does not by itself guarantee convergence from a random start, and the discrete step size has its own bound.`;
    ui.renderMath(planeNote);
    plane.update({ data: q.data, sig: D.sig, pts: D.pts, sel: q.key });
  }
  function showMeasured() { planeNote.innerHTML = MEASURED; ui.renderMath(planeNote); }
  async function select(q, { url = true } = {}) {
    if (!playable(q)) return;
    const g = ++gen; st.pt = q;
    if (url) ctx.setParams({ pt: q.key === DATA.gauss.dflt ? null : q.key });
    syncControls();
    const r = q.kind === "replay" ? await E.createReplay(m, q.id) : await E.createSim(m, q.id, { seed: 0 });
    if (g !== gen) return;
    run = r; makeTransport(q); tp.reset();
  }
  function onP(p) {
    const D = DATA[st.pt.data];
    const same = D.pts.find(x => x.p === p && x.rho === st.pt.rho && playable(x));
    select(same || D.pts.find(x => x.p === p && x.kind === "live"));
  }
  function onRho(r) { const q = DATA[st.pt.data].pts.find(x => x.p === st.pt.p && x.rho === r); if (playable(q)) select(q); }
  ctx.onParams(q => { const n = fromUrl(q.get("pt") ?? DATA.gauss.dflt); if (n !== st.pt) select(n, { url: false }); });
  window.addEventListener("palettechange", () => { if (slot.isConnected) syncControls(); });
  await select(st.pt, { url: false });
}

// The (p, rho) plane: x = p in [1, 3], y = rho on a log axis; the region below rho*(p) shaded; certified points as dots
// (filled: live, ring: replay), measured failures as crosses.
function planeView(el, o) {
  el.classList.add("chart");
  const host = ui.h("div"); el.replaceChildren(host);
  let st = { pts: [], sig: [], sel: null, data: "gauss" };
  const fmtR = v => (v < 1 ? String(+v.toFixed(2)) : String(+v.toFixed(1)));
  function draw(W) {
    host.replaceChildren();
    const H = Math.round(Math.min(330, Math.max(240, W * 0.62))), mg = { l: 46, r: 14, t: 10, b: 38 };
    const svg = svgEl("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "stability threshold in the p, rho plane" }, host);
    const X = p => mg.l + (p - 0.9) / 2.2 * (W - mg.l - mg.r), lo = Math.log10(0.1), hi = Math.log10(12);
    const Y = r => mg.t + (hi - Math.log10(Math.max(0.1, Math.min(12, r)))) / (hi - lo) * (H - mg.t - mg.b);
    const ps = Array.from({ length: 101 }, (_, i) => 1 + 2 * i / 100), rs = ps.map(p => rhoStar(st.sig, p).value);
    let d = `M${X(1)},${Y(0.1)}`; ps.forEach((p, i) => { d += `L${X(p).toFixed(1)},${Y(rs[i]).toFixed(1)}`; }); d += `L${X(3)},${Y(0.1)}Z`;
    svgEl("path", { d, fill: P.wash, stroke: "none" }, svg);
    const g = svgEl("g", { class: "grid" }, svg);
    for (const r of [0.1, 0.2, 0.5, 1, 2, 5, 10]) { svgEl("line", { x1: mg.l, x2: W - mg.r, y1: Y(r), y2: Y(r) }, g); txt(svg, mg.l - 6, Y(r) + 3.5, fmtR(r), { "text-anchor": "end" }); }
    for (const p of [1, 1.5, 2, 2.5, 3]) { svgEl("line", { x1: X(p), x2: X(p), y1: H - mg.b, y2: H - mg.b + 4, stroke: P.axis }, svg); txt(svg, X(p), H - mg.b + 15, fmtR(p), { "text-anchor": "middle" }); }
    svgEl("line", { x1: mg.l, x2: W - mg.r, y1: H - mg.b + .5, y2: H - mg.b + .5, stroke: P.axis }, svg);
    let cd = ""; ps.forEach((p, i) => { cd += (i ? "L" : "M") + X(p).toFixed(1) + "," + Y(rs[i]).toFixed(1); });
    svgEl("path", { d: cd, fill: "none", stroke: P.fg, "stroke-width": 2 }, svg);
    // labels: "unstable" low in the shaded region, rho*(p) just above the curve, both where the curve is far from the dots
    const pu = st.data === "ring" ? 2.55 : 1.45, ru = rhoStar(st.sig, pu).value;
    txt(svg, X(pu), (Y(ru) + Y(0.1)) / 2 + 12, "below ρ*: unstable", { "text-anchor": "middle", class: "homeo-plane-lab" });
    const pl = st.data === "ring" ? 1.75 : 2.6, rl = rhoStar(st.sig, pl).value;
    txt(svg, X(pl), Y(rl) - 9, "ρ*(p)", { "text-anchor": "middle", class: "homeo-plane-lab strong" });
    txt(svg, (mg.l + W - mg.r) / 2, H - 4, "exponent p", { "text-anchor": "middle", class: "ttl" });
    txt(svg, 0, 0, "rate ratio ρ", { "text-anchor": "middle", class: "ttl", transform: `translate(12,${(mg.t + H - mg.b) / 2}) rotate(-90)` });
    for (const q of st.pts) {
      const cx = X(q.p), cy = Y(q.rho), sel = q.key === st.sel;
      const gg = svgEl("g", { class: "homeo-pt" + (q.kind === "measured" ? " measured" : ""), tabindex: 0, role: "button",
        "aria-label": `p ${q.p}, rho ${fmtR(q.rho)}: ${q.kind === "measured" ? "measured failure, not playable" : q.kind === "replay" ? "replay of a failed run" : "live run"}` }, svg);
      svgEl("circle", { cx, cy, r: 11, fill: "transparent" }, gg);
      if (sel) svgEl("circle", { cx, cy, r: 9, fill: "none", stroke: P.focus, "stroke-width": 2.2 }, gg);
      if (q.kind === "measured") { const s = 4.5; svgEl("path", { d: `M${cx - s},${cy - s}L${cx + s},${cy + s}M${cx - s},${cy + s}L${cx + s},${cy - s}`, stroke: P.accent, "stroke-width": 2, "stroke-linecap": "round" }, gg); }
      else if (q.kind === "replay") svgEl("circle", { cx, cy, r: 5, fill: P.surface, stroke: P.accent, "stroke-width": 2 }, gg);
      else svgEl("circle", { cx, cy, r: 5, fill: P.fg, stroke: P.surface, "stroke-width": 1.5 }, gg);
      const pick = () => o.onPick(q);
      gg.addEventListener("click", pick);
      gg.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(); } });
      gg.addEventListener("pointermove", ev => ui.showTip(ev.clientX, ev.clientY, ui.tipRows(`p = ${q.p}, ρ = ${fmtR(q.rho)}`, [
        { name: "threshold ρ*", value: ui.fmt(q.rs.value, 3) }, { name: "η_W", value: q.etaW ? ui.fmt(q.etaW, 3) : "–" },
        { name: "run", value: q.kind === "live" ? "live, converges" : q.kind === "replay" ? "replay, fails" : "measured failure" }], q.kind === "measured" ? "not playable: no replay shipped" : "click to run it")));
      gg.addEventListener("pointerleave", ui.hideTip);
    }
    const lg = ui.legend({ items: [{ label: "live run (converges)", color: "--fg", shape: "dot" }, { label: "replay (fails)", color: "--accent", shape: "ring" },
      { label: "measured failure, not playable", color: "--accent", shape: "cross" }, { label: "below ρ*", color: "--wash", shape: "square" }] });
    lg.el.classList.add("homeo-legend");
    host.append(lg.el);
  }
  const txt = (parent, x, y, s, attrs = {}) => { const t = svgEl("text", { x, y, ...attrs }, parent); t.textContent = s; return t; };
  const sz = sized(el, draw);
  return { update(p) { st = { ...st, ...p }; sz.redraw(); } };
}
