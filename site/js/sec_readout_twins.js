// Section "readout", figure 4: a constructed case where two rules of the p-family leave identical weights
// (MATH.md 7.4). Closed-form fixed points of the signed family (4.2.2, appendix A), not a trained circuit:
// eig(M) = sigma/beta for every p, W W' = (gamma/beta) M^p.
import * as ui from "./ui.js";
import * as E from "./engine/index.js";
import { heatmap, lineChart } from "./charts.js";
import { panel, chips, range, maxAbs, maxAbsDiff, f32, fmtLog } from "./sec_readout_util.js";

const R = E.readouts, BETA = 1, PA = 2, GA = 1, D = 5;
const RULES = [1, 1.5, 2, 3];
const ruleName = p => (p === 1 ? "whitening, $p=1$" : `$p=${p}$`);

// fixed orthonormal input directions (cosine basis, d = 5) and a fixed output rotation Q
const V = range(D).map(j => range(D).map(i => Math.sqrt((j === 0 ? 1 : 2) / D) * Math.cos(Math.PI * (i + 0.5) * j / D)));
function rot3() {
  const r = (a, i, j) => { const M = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]; const c = Math.cos(a), s = Math.sin(a); M[i][i] = c; M[j][j] = c; M[i][j] = -s; M[j][i] = s; return M; };
  const mm = (A, B) => A.map((row, i) => B[0].map((_, j) => row.reduce((s, _, l) => s + A[i][l] * B[l][j], 0)));
  return mm(mm(r(0.7, 0, 1), r(0.5, 1, 2)), r(1.1, 0, 2));
}
const Q3 = rot3();

// Fixed point of rule (p, gamma) for retained variances sigma: {W (k x D), M (k x k)} as Mats.
function fixedPoint(sigma, p, gamma) {
  const k = sigma.length, Q = k === 3 ? Q3 : [[1]];
  const mu = sigma.map(s => s / BETA), f = sigma.map((s, i) => Math.sqrt(gamma * Math.pow(mu[i], p - 1) / s));
  const W = new E.Mat(k, D), M = new E.Mat(k, k);
  for (let a = 0; a < k; a++) for (let i = 0; i < D; i++) { let s = 0; for (let c = 0; c < k; c++) s += Q[a][c] * mu[c] * f[c] * V[c + 1][i]; W.a[a * D + i] = s; }
  for (let a = 0; a < k; a++) for (let b = 0; b < k; b++) { let s = 0; for (let c = 0; c < k; c++) s += Q[a][c] * mu[c] * Q[b][c]; M.a[a * k + b] = s; }
  return { W, M, mu, omega: mu.map(u => gamma / BETA * Math.pow(u, p)) };
}
// gain that best matches given (mu, omega) for exponent p (least squares in log omega); exact on a flat spectrum
const refitGain = (mu, omega, p) => BETA * Math.exp(omega.reduce((s, w, i) => s + Math.log(w) - p * Math.log(mu[i]), 0) / mu.length);

export async function buildTwins(slot, ctx) {
  const st = { k: 3, s: 0, m: 2, pb: 3, gains: "refit" };
  const read = q => {
    st.k = q.get("nk") === "1" ? 1 : 3;
    const s = +(q.get("ns") ?? 0); st.s = Number.isFinite(s) ? Math.round(Math.max(0, Math.min(1, s)) * 100) / 100 : 0;   // snapped to the slider grid
    const mm = +(q.get("nm") ?? 2); st.m = Number.isFinite(mm) ? Math.round(Math.max(0.5, Math.min(3, mm)) * 20) / 20 : 2;
    const pb = +(q.get("np") ?? 3); st.pb = [1, 1.5, 3].includes(pb) ? pb : 3;
    st.gains = q.get("ng") === "fixed" ? "fixed" : "refit";
  };
  read(ctx.params);
  slot.replaceChildren();
  const head = ui.h("div", { class: "ro-controls" });
  const kSeg = ui.segmented({ parent: head, label: "case", options: [{ value: 3, label: "three neurons" }, { value: 1, label: "one neuron on an eigenvector" }], value: st.k, onChange: v => { st.k = v; write(); draw(); } });
  const sSl = ui.slider({ parent: head, label: "spread of the retained input variances $s$", min: 0, max: 1, step: 0.01, value: st.s, fmt: v => (v === 0 ? "0 (flat)" : v.toFixed(2)),
    help: "variances $2e^{s},\\,2,\\,2e^{-s}$", onInput: v => { st.s = v; write(); draw(); } });
  const mSl = ui.slider({ parent: head, label: "the input variance it retains, $\\sigma=m$", min: 0.5, max: 3, step: 0.05, value: st.m, fmt: v => v.toFixed(2),
    marks: [{ value: 1, label: "1" }, { value: 2, label: "2" }], help: "$\\beta=1$, so $m=\\sigma$", onInput: v => { st.m = v; write(); draw(); } });
  const pbSeg = ui.segmented({ parent: head, label: "rule B", options: [{ value: 1, label: "whitening" }, { value: 1.5, label: "$p=1.5$" }, { value: 3, label: "$p=3$" }], value: st.pb, onChange: v => { st.pb = v; write(); draw(); } });
  const gSeg = ui.segmented({ parent: head, label: "gain $\\gamma$ of rule B", options: [{ value: "refit", label: "refit to the weights" }, { value: "fixed", label: "fixed, $\\gamma=1$" }], value: st.gains, onChange: v => { st.gains = v; write(); draw(); } });

  const row = ui.h("div", { class: "ro-tw-grid" });
  const pA = panel("ro-rule ro-rule-a", "Rule A", "");
  const pB = panel("ro-rule ro-rule-b", "Rule B", "");
  const pM = panel("ro-given", '<span class="role" data-role="M">M</span>, the same for both rules', "eig$(M)=\\sigma_i/\\beta$ for every $p$");
  const pL = panel("ro-tw-plot", "The weights in the log-log plane", "dots: $(\\mu_i,\\omega_i)$; lines: $\\log\\omega=\\log(\\gamma/\\beta)+p\\log\\mu$, one per rule");
  const verdict = ui.h("div", { class: "ro-verdict", "aria-live": "polite" });
  row.append(pA.el, pB.el, pM.el, pL.el);
  slot.append(head, verdict, row);
  ctx.renderMath(slot);
  const ruleA = ui.h("div", { class: "ro-rule-eq" }), ruleB = ui.h("div", { class: "ro-rule-eq" });
  pA.body.append(ruleA); pB.body.append(ruleB);
  const boxA = ui.h("div"), boxB = ui.h("div"); pA.body.append(boxA); pB.body.append(boxB);
  const hmo = { map: "div", size: 200, square: false, xlabel: "input i", ylabel: "neuron a", zlabel: "$W_{ai}$", role: "W" };
  const hA = heatmap(boxA, { ...hmo, values: [[0]] }), hB = heatmap(boxB, { ...hmo, values: [[0]] });
  const hM = heatmap(pM.body, { values: [[0]], map: "div", size: 150, xlabel: "neuron b", ylabel: "neuron a", zlabel: "$M_{ab}$", role: "M" });
  const est = ui.h("p", { class: "ro-note" }); pM.body.append(est);
  const chart = lineChart(pL.body, { series: [{ name: "", x: [1], y: [1] }], xlog: true, ylog: true, height: 280, xrange: [0.25, 8], yrange: [0.01, 600], xlabel: "μᵢ, eigenvalue of M", ylabel: "ωᵢ, WWᵀ in M's eigenbasis", xname: "μ", legend: true, xfmt: fmtLog, yfmt: fmtLog });

  const write = () => ctx.setParams({ nk: st.k === 3 ? null : 1, ns: st.s === 0 ? null : st.s, nm: st.m === 2 ? null : st.m, np: st.pb === 3 ? null : st.pb, ng: st.gains === "refit" ? null : st.gains });
  function draw() {
    kSeg.set(st.k); sSl.set(st.s); mSl.set(st.m); pbSeg.set(st.pb); gSeg.set(st.gains);
    sSl.setDisabled(st.k !== 3); mSl.setDisabled(st.k !== 1);
    const sigma = st.k === 3 ? [2 * Math.exp(st.s), 2, 2 * Math.exp(-st.s)] : [st.m];
    const A = fixedPoint(sigma, PA, GA);
    const gB = st.gains === "refit" ? refitGain(A.mu, A.omega, st.pb) : 1;
    const B = fixedPoint(sigma, st.pb, gB);
    const k = sigma.length, wr = Math.max(maxAbs(A.W.a), maxAbs(B.W.a));
    hA.update({ values: f32(A.W), rows: k, cols: D, range: [-wr, wr], cellH: 26 });
    hB.update({ values: f32(B.W), rows: k, cols: D, range: [-wr, wr], cellH: 26 });
    const mr = maxAbs(A.M.a);
    hM.update({ values: f32(A.M), rows: k, cols: k, range: [-mr, mr], size: k === 1 ? 64 : 150 });
    ruleA.innerHTML = `$\\Delta M\\propto yy^\\top-\\gamma M$ &nbsp; $p=2$, $\\gamma=1$`;
    ruleB.innerHTML = (st.pb === 1 ? `$\\Delta M\\propto yy^\\top-\\gamma I$ &nbsp; whitening` : `$\\Delta M\\propto yy^\\top-\\gamma M^{${st.pb - 1}}$ &nbsp; $p=${st.pb}$`) + `, $\\gamma=${gB.toPrecision(4).replace(/\.?0+$/, "")}$` + (st.gains === "refit" ? " (refit)" : "");
    ui.renderMath(ruleA); ui.renderMath(ruleB);
    const rel = maxAbsDiff(A.W.a, B.W.a) / maxAbs(A.W.a), same = rel < 1e-9;
    verdict.className = "ro-verdict " + (same ? "ro-same" : "ro-diff");
    verdict.innerHTML = same
      ? `<b>Identical weights.</b> Rule A and rule B are both stationary at these $W$ and $M$, so the weights cannot tell the two rules apart.`
      : `<b>The weights differ</b> (largest entry difference ${ui.fmtPct(rel, rel < 0.01 ? 2 : 0)} of $\\max|W_A|$). Given the family, these weights identify the rule.`;
    ui.renderMath(verdict);
    // estimate p from rule A's weights, as the reader of the weights would
    const eK = R.estimateP(A.W, A.M, { beta: BETA, gamma: GA }), eF = R.estimateP(A.W, A.M, { beta: BETA });
    est.innerHTML = `Estimating $p$ from these weights: with the gains taken as known ($\\beta=\\gamma=1$), $\\hat p=${eK.identifiable ? eK.p.toFixed(3) : "\\text{not identified}"}$; gain ratio free, $\\hat p=${eF.identifiable ? eF.p.toFixed(3) : "\\text{not identified}"}$.`;
    ui.renderMath(est);
    est.append(" ", chips(["W", "M", "+β, γ (known-gain case)", "+family"]));
    // the log-log plane
    const xs = range(41).map(j => 0.25 * Math.pow(32, j / 40));
    const series = [];
    for (const p of RULES) {
      const g = st.gains === "refit" ? refitGain(A.mu, A.omega, p) : (p === PA ? GA : 1);
      const isA = p === PA, isB = p === st.pb;
      series.push({ name: isA ? "rule A (p = 2)" : isB ? `rule B (${p === 1 ? "whitening" : "p = " + p})` : `p = ${p}`, x: xs, y: xs.map(x => g / BETA * Math.pow(x, p)),
        color: isA ? "--c-cat-0" : isB ? "--c-cat-1" : "--mute-2", width: isA || isB ? 2 : 1, dash: !(isA || isB) });
    }
    series.push({ name: "rule A's weights", x: A.mu, y: A.omega, points: true, color: "--c-cat-0", r: 7 });
    series.push({ name: "rule B's weights", x: B.mu, y: B.omega, points: true, color: "--c-cat-1", r: 4 });
    chart.update({ series });
  }
  ctx.onParams(q => { read(q); draw(); });
  draw();
}
