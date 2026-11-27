// Section "homeo" (dial 1: homeostasis picks the normalization). Contract: DESIGN.md section 2; maths: docs/MATH.md
// 2.1-2.3, 4.2. One figure, the p-family: the p slider over the nine certified gauss.signed.p* states; left, the
// output cloud on the images of the input's two leading axes with its second moment now and predicted; right, the
// learned output variances against s = sigma^(p-1). Every frame stores the cloud and the spectrum, so a scrubbed,
// paused or reset frame shows a matching cloud and chart. URL key: p.
import * as ui from "./ui.js";
import * as E from "./engine/index.js";
import { lineChart, sized, hidpi } from "./charts.js";
import { P, withAlpha } from "./palette.js";

const { linalg: L, readouts: R } = E;
// While learning: the cloud (canvas) every frame; the stat tiles and the chart at most every 100 ms, in frames that
// ui.every aligns with the transport readout; everything on done, seek, pause and reset.
const domDue = ui.every(100);
const RANGE = 6.5;   // cloud axes [-6.5, 6.5] for every p: the largest predicted 2 x RMS ellipse (p = 3) has semi-axis 2 * 3 = 6

export async function init(root, ctx) {
  const m = await E.loadManifest();
  const gauss = await m.dataset("gauss");
  await pFamilyFigure(ctx, m, gauss, inputAxes(gauss.X));
}

async function pFamilyFigure(ctx, m, gauss, pc) {
  const slot = ctx.slot("pfamily");
  const ps = m.json.dials.p_slider.values, ids = m.json.dials.p_slider.states;
  const idOf = p => ids[ps.indexOf(p)];
  const e0 = m.state(ids[0]), k = e0.k, sig = Array.from(e0.theory.input_eigs).slice(0, k);
  const snapP = v => ps.reduce((b, p) => (Math.abs(p - v) < Math.abs(b - v) ? p : b), ps[0]);
  const st = { p: snapP(ctx.param("p", 2)), visited: new Map() };
  const sims = new Map();
  const simOf = async p => { if (!sims.has(p)) sims.set(p, await E.createSim(m, idOf(p), { seed: 0 })); return sims.get(p); };
  let sim = await simOf(st.p);

  // ---------------------------------------------------------------- layout
  slot.replaceChildren();
  const lay = ui.simLayout({ parent: slot, side: 300 });
  const cloudBox = ui.h("div", { class: "homeo-cloud" }), chartBox = ui.h("div");
  lay.view.append(ui.h("div", { class: "homeo-view" },
    ui.h("div", { class: "homeo-cloud-cell" }, ui.h("div", { class: "chart-title" }, ui.roleTag("y"), ui.h("span", { text: "output cloud" })), cloudBox),
    ui.h("div", { class: "homeo-chart-cell" }, ui.h("div", { class: "chart-title" }, ui.h("span", { html: "output variance $s_i$ against input variance $\\sigma_i$ (log–log)" })), chartBox)));
  const lg = ui.legend({ items: [
    { label: "learned now", color: "--c-y", shape: "dot" }, { label: "second moment now (2 × RMS)", color: "--fg", shape: "line" },
    { label: "predicted, this $p$", color: "--fg", shape: "dash" }, { label: "predicted, other $p$", color: "--mute-2", shape: "line" },
    { label: "end points of earlier $p$", color: "--mute", shape: "dot" }] });
  lg.el.classList.add("homeo-legend"); lay.view.append(lg.el);
  const slider = ui.slider({ label: "exponent $p$", min: 1, max: 3, step: 0.25, value: st.p, fmt: v => ui.fmtFixed(v, 2),
    marks: ps.map(p => ({ value: p, label: p === 1 ? "1" : p === 2 ? "2" : p === 3 ? "3" : "" })),
    onInput: v => choose(snapP(v)) });
  const ruleEl = ui.h("div", { class: "homeo-eq-side" }), badge = ui.h("p", { class: "homeo-badge" });
  const tpBox = ui.h("div");
  const stats = ui.stats({ cols: 2, items: [
    { key: "n", label: "steps", fmt: ui.fmtInt },
    { key: "dev", label: "largest deviation", fmt: v => (v < 1e-4 ? "< 0.01%" : ui.fmtPct(v, v < 0.01 ? 2 : 1)), help: "largest relative difference between a learned and a predicted variance, matched in decreasing order" },
  ] });
  lay.side.append(slider.el, ruleEl, badge, tpBox, stats.el);
  ctx.renderMath(lay.side); ctx.renderMath(lay.view);

  // ---------------------------------------------------------------- views
  const cloud = cloudPlot(cloudBox, { range: RANGE, size: 250 });
  const xr = [0.6, 4];
  const chart = lineChart(chartBox, { series: [], xlog: true, ylog: true, xrange: xr, yrange: [0.05, 12], xlabel: "input variance σᵢ (kept modes)", ylabel: "output variance sᵢ", height: 300, legend: false,
    refs: sig.map((s, i) => ({ x: s, label: `σ${ui.sub(i + 1)}` })), tooltip: x => tipAt(x) });
  const predOf = p => sig.map(s => Math.pow(s, p - 1));   // beta = gamma = 1 (MATH.md 4.2.1)
  let spec = sig.map(() => NaN);
  function tipAt(x) {
    let i = 0; sig.forEach((s, j) => { if (Math.abs(Math.log(s / x)) < Math.abs(Math.log(sig[i] / x))) i = j; });
    const pr = predOf(st.p)[i];
    return ui.tipRows(`mode ${i + 1}: σ = ${ui.fmt(sig[i])}`, [{ name: `predicted at p = ${st.p}`, value: ui.fmt(pr, 4), color: "--fg", shape: "dash" },
      { name: `learned (rank ${i + 1})`, value: ui.fmt(spec[i], 4), color: "--c-y" }, { name: "relative deviation", value: ui.fmtPct(Math.abs(spec[i] - pr) / pr, 2) }]);
  }
  function drawChart() {
    const series = ps.filter(p => p !== st.p).map(p => ({ name: `p = ${p}`, x: xr, y: xr.map(s => Math.pow(s, p - 1)), color: "--mute-2", width: 1 }));
    series.push({ name: `predicted, p = ${st.p}`, x: xr, y: xr.map(s => Math.pow(s, st.p - 1)), color: "--fg", width: 2, dash: true });
    const vx = [], vy = [];
    st.visited.forEach((sp, p) => { if (p !== st.p) sp.forEach((v, i) => { vx.push(sig[i]); vy.push(v); }); });
    if (vx.length) series.push({ name: "end points of earlier p", x: vx, y: vy, points: true, r: 2.6, color: "--mute" });
    series.push({ name: "learned now", x: sig, y: spec, points: true, r: 5, color: "--c-y" });
    chart.update({ series });
  }
  const drawCloud = f => { const pr = predOf(st.p); cloud.update({ pts: f.z, ells: [{ S: [pr[0], 0, pr[1]], dash: true }, { S: f.S, dash: false }] }); };
  // the whole figure from one frame (seek, pause, reset, done)
  function drawFrame(f) { spec = f.spec; drawCloud(f); stats.update({ n: f.t, dev: f.dev }); drawChart(); }

  function drawSide() {
    const p = st.p, g = p === 1 ? "\\gamma I" : p === 2 ? "\\gamma M" : `\\gamma M^{${fmtNum(p - 1)}}`;
    ruleEl.innerHTML = `$$\\Delta\\cM{M}\\propto\\langle yy^\\top\\rangle-\\htmlClass{homeo-chg}{${g}}$$`;
    ui.renderMath(ruleEl);
    const local = p === 1 || p === 2;
    badge.className = "homeo-badge " + (local ? "local" : "nonlocal");
    badge.innerHTML = local ? (p === 1 ? "Local: whitening." : "Local: decay.")
      : `Not local: $M^{${fmtNum(p - 1)}}$ is a matrix power. <a href="#homeo-deriv-locality">Why</a>`;
    ui.renderMath(badge);
  }
  // one frame of the run: the output cloud (coordinates and second moment) and the spectrum, copied
  function frameOf(s, live = false) {
    const F = R.filters(s.W, s.M), zz = outputCoords(F, s.Y, pc);
    const z = [Float32Array.from(zz[0]), Float32Array.from(zz[1])];
    const sp = R.outputSpectrum(s.Y), pr = predOf(st.p), dev = Math.max(...sp.map((v, i) => Math.abs(v - pr[i]) / pr[i]));
    if (s.reason === "criterion" && !st.visited.has(st.p)) st.visited.set(st.p, sp.slice());
    const done = s.reason !== "running";
    const f = { t: s.n, z, S: moment2(z), spec: sp.slice(), dev, done, doneLabel: s.reason === "criterion" ? `converged at step ${ui.fmtInt(s.n)}` : done ? `stopped: ${s.reason}` : "" };
    if (!live || done) drawFrame(f);
    else { drawCloud(f); if (domDue()) drawFrame(f); }
    return f;
  }
  const tp = ui.transport({ parent: tpBox, watch: slot.closest("figure"), autoplay: true, speeds: [1, 4, 16], speed: 4, timeFmt: t => `step ${ui.fmtInt(t)}`,
    onTick: sp => frameOf(sim.step(sp, { timeBudgetMs: 8 }), true),
    onSeek: f => drawFrame(f),
    onReset: () => frameOf(sim.reset()) });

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

// The input's principal axes: eigenvalues (descending) and eigenvectors of C = <xx'> (uncentred, MATH.md 1).
function inputAxes(X) {
  const C = L.matmulABt(X, X); for (let i = 0; i < C.a.length; i++) C.a[i] /= X.c;
  const { w, V } = L.eigh(C), d = X.r;
  const idx = Array.from({ length: d }, (_, i) => d - 1 - i);
  return { w: idx.map(i => w[i]), v: idx.map(i => Float64Array.from({ length: d }, (_, r) => V.a[r * d + i])) };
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
function moment2([u, v]) { let a = 0, b = 0, c = 0; const T = u.length; for (let t = 0; t < T; t++) { a += u[t] * u[t]; b += u[t] * v[t]; c += v[t] * v[t]; } return [a / T, b / T, c / T]; }
const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
const unit = a => { const n = Math.hypot(...a) || 1; return a.map(x => x / n); };

// A square scatter of the 2-D output cloud on fixed axes [-range, range], with origin-centred second-moment ellipses
// (2 x RMS along each principal direction of the 2 x 2 moment S = [a, b, c]). Canvas; redraws on resize and theme.
function cloudPlot(el, o) {
  el.classList.add("chart");
  const cv = ui.h("canvas", { class: "homeo-cloudcv", role: "img", "aria-label": "output cloud with its second-moment ellipses" }); el.replaceChildren(cv);
  let st = { pts: null, ells: [] };
  function draw(W) {
    // the plot is a square of side q at (x0, y0); tick labels sit below it, the axis names outside it, left and below
    const S = Math.min(W, o.size), H = S + 14, ctx = hidpi(cv, S, H), x0 = 18, y0 = 2, q = S - x0 - 2, Rg = o.range, sc = q / (2 * Rg), cx = x0 + q / 2, cy = y0 + q / 2;
    ctx.strokeStyle = P.line2; ctx.lineWidth = 1; ctx.strokeRect(x0 + 0.5, y0 + 0.5, q - 1, q - 1);
    for (let g = -6; g <= 6; g += 2) { if (!g) continue; const p = cx + g * sc; ctx.beginPath(); ctx.moveTo(p, y0); ctx.lineTo(p, y0 + q); ctx.moveTo(x0, cy - g * sc); ctx.lineTo(x0 + q, cy - g * sc); ctx.stroke(); }
    ctx.strokeStyle = P.axis; ctx.beginPath(); ctx.moveTo(x0, cy); ctx.lineTo(x0 + q, cy); ctx.moveTo(cx, y0); ctx.lineTo(cx, y0 + q); ctx.stroke();
    ctx.fillStyle = P.mute; ctx.font = "10.5px Inter, system-ui, sans-serif"; ctx.textAlign = "center"; ctx.textBaseline = "alphabetic";
    for (const g of [-4, -2, 0, 2, 4]) ctx.fillText(String(g).replace("-", "−"), cx + g * sc, y0 + q + 12);
    ctx.fillText("image of input axis 1", cx, H - 3);
    ctx.save(); ctx.translate(12, cy); ctx.rotate(-Math.PI / 2); ctx.fillText("image of input axis 2", 0, 0); ctx.restore();
    ctx.save(); ctx.beginPath(); ctx.rect(x0, y0, q, q); ctx.clip();
    if (st.pts) {
      const [u, v] = st.pts;
      ctx.fillStyle = withAlpha(P.role.y, 0.45);
      for (let t = 0; t < u.length; t++) { ctx.beginPath(); ctx.arc(cx + u[t] * sc, cy - v[t] * sc, 1.6, 0, 2 * Math.PI); ctx.fill(); }
    }
    for (const e of st.ells) {
      const [a, b, c] = e.S, tr = (a + c) / 2, df = Math.sqrt(((a - c) / 2) ** 2 + b * b), l1 = Math.max(0, tr + df), l2 = Math.max(0, tr - df);
      const th = 0.5 * Math.atan2(2 * b, a - c);
      ctx.save(); ctx.translate(cx, cy); ctx.rotate(-th); ctx.beginPath();
      ctx.ellipse(0, 0, Math.max(0.5, 2 * Math.sqrt(l1) * sc), Math.max(0.5, 2 * Math.sqrt(l2) * sc), 0, 0, 2 * Math.PI);
      ctx.setLineDash(e.dash ? [5, 4] : []); ctx.strokeStyle = P.fg; ctx.lineWidth = e.dash ? 1.4 : 1.8; ctx.stroke(); ctx.restore();
    }
    ctx.restore(); ctx.setLineDash([]);
  }
  const sz = sized(el, draw);
  return { update(p) { st = { ...st, ...p }; sz.redraw(); } };
}
