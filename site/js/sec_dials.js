// Section "dials" (What chooses which factorization the circuit computes?). Contract: DESIGN.md; build spec:
// BLUEPRINT3.md section 4 `dials`. Three static cards, one per dial, each a before-and-after of converged states read
// from the fixtures' saved final responses (no live run, no transport). Each card: the context rail (sketch with the
// dial's element marked, equation box with that dial's term blank and badged), then two or three panels headed by the
// setting, the term that fills the blank and what the state computes. No URL keys.
import * as ui from "./ui.js";
import { barChart, heatmap } from "./charts.js";
import { ringPlot } from "./ring.js";
import { fiGlyph } from "./sketch.js";
import { resolve } from "./eqbox.js";
import { catColor } from "./palette.js";
import { rail, panelHead, finalState, dataset, stateOf, outputVariances, targetTable, rows, DEG } from "./sec_dials_util.js";

export async function init(root, ctx) {
  await Promise.all([normCard(ctx), shapeCard(ctx), matrixCard(ctx)]);
  for (const el of ctx.$$(".dials-panels")) ctx.renderMath(el);
}

const lower = s => (/^[A-Z][a-z]/.test(s) ? s.charAt(0).toLowerCase() + s.slice(1) : s);   // keep acronyms ("PCA whitening")
function panels(view, n) {
  const el = ui.h("div", { class: `dials-panels n${n}` });
  view.append(el);
  return el;
}

// ---------------------------------------------------------------- ① normalization: decay vs whitening
async function normCard(ctx) {
  const slot = ctx.slot("norm");
  const ids = ["gauss.signed.p2_0", "gauss.signed.p1_0"];
  const [e0, ...fin] = await Promise.all([stateOf(ids[0]), ...ids.map(finalState)]);
  const k = e0.k, sigma = Array.from(e0.theory.input_eigs).slice(0, k);
  slot.replaceChildren();
  const L = rail(slot, { n: 1, base: ids[0], sketch: { mark: "M", markLabel: "this rule" } });
  const P = panels(L.view, 2);
  const heads = [
    { setting: "decay", fill: "$M$", name: resolve(ids[0]).name },
    { setting: "whitening", fill: "$I$", name: resolve(ids[1]).name },
  ];
  const labels = sigma.map((_, i) => String(i + 1));
  heads.forEach((hd, i) => {
    const out = outputVariances(fin[i].Y).slice(0, k), box = ui.h("div", { class: "dials-bars" });
    P.append(ui.h("div", { class: "dials-panel" },
      panelHead({ n: 1, setting: hd.setting, pre: ": the box holds ", fill: hd.fill, post: ` → ${lower(hd.name)}` }), box));
    barChart(box, { labels, height: 160, yrange: [0, 3.2], xlabel: "input direction", ylabel: "variance", legend: false,
      series: [{ name: "input variance", values: sigma, color: "--c-x" }, { name: "output variance", values: out, color: "--c-y" }],
      tooltip: (j) => ui.tipRows(`${hd.setting} · direction ${j + 1}`, [
        { name: "input variance", value: ui.fmt(sigma[j]), color: "--c-x", shape: "square" },
        { name: "output variance", value: ui.fmt(out[j]), color: "--c-y", shape: "square" }]) });
  });
  const lg = ui.legend({ items: [{ label: "input variance", color: "--c-x", shape: "square" }, { label: "output variance", color: "--c-y", shape: "square" }] });
  lg.el.classList.add("dials-legend");
  L.view.append(lg.el);
}

// ---------------------------------------------------------------- ② factor shape: linear, rectified, rectified sparse
async function shapeCard(ctx) {
  const slot = ctx.slot("shape");
  const ids = ["ring.geometric.signed.decay", "ring.geometric.nonneg.decay", "ring.geometric.nonneg_l1.decay"];
  const [ring, ...fin] = await Promise.all([dataset("ring"), ...ids.map(finalState)]);
  slot.replaceChildren();
  const L = rail(slot, { n: 2, base: ids[0], sketch: { mark: "y", markLabel: "response curve" } });
  const P = panels(L.view, 3);
  const q1 = resolve(ids[1]);
  const heads = [
    { setting: "linear", fill: "$0$",
      post: " → principal subspace: in these runs, waves over the whole ring, in an arbitrary rotation" },
    { setting: "rectified", fill: "$y\\ge0$", qualifier: q1.qualifier,
      post: " → symmetric NMF of the input similarities: in these runs, seven bumps that tile the ring" },
    { setting: "rectified sparse", fill: "$y\\ge0,\\ \\lambda\\mathbf 1^{\\top}y$",
      post: " → the same with an activity cost: narrower bumps, started from the rectified tiling" },
  ];
  heads.forEach((hd, i) => ringPanel(P, ring, fin[i].Y, {
    head: panelHead({ n: 2, glyph: fiGlyph(hd.setting), setting: hd.setting, pre: " ", fill: hd.fill, post: hd.post, qualifier: hd.qualifier }),
    name: hd.setting, signed: i === 0, size: 210 }));
}

function ringPanel(parent, ring, Y, { head, name, signed, size, into }) {
  const box = ui.h("div", { class: "dials-ring" });
  const theta = ring.theta, T = ring.T, f = rows(Y);
  const amp = 1.08 * Math.max(...Y.a.map(Math.abs));
  const colors = f.map((_, a) => catColor(a));
  if (into) into.append(box); else parent.append(ui.h("div", { class: "dials-panel" }, head, box));
  // Open with one neuron picked: the one whose largest response sits nearest the top of the ring, so the same place
  // holds one field in every panel and their widths compare at a glance. Pointing shows another; a tap keeps it.
  const peak = r => { let b = 0; for (let t = 1; t < T; t++) if (Math.abs(r[t]) > Math.abs(r[b])) b = t; return theta[b]; };
  const off = th => Math.abs(Math.atan2(Math.sin(th - Math.PI / 2), Math.cos(th - Math.PI / 2)));
  // (signed: the neuron with the deepest negative lobe instead, so the picked curve shows a wave, not the near-constant mode)
  const minOf = r => r.reduce((m, v) => Math.min(m, v), Infinity);
  let sel = signed ? f.reduce((b, r, a) => (minOf(r) < minOf(f[b]) ? a : b), 0)
    : f.reduce((b, r, a) => (off(peak(r)) < off(peak(f[b])) ? a : b), 0);
  const rp = ringPlot(box, { angles: theta, fields: f.map(r => Array.from(r)), size, range: amp, signed, colors, angleTicks: false,
    tooltip: (a, t) => ui.tipRows(`${name} · neuron ${a + 1}`, [
      { name: "stimulus angle", value: `${Math.round(theta[t] * DEG)}°` },
      { name: "response (row of Y)", value: ui.fmt(f[a][t]), color: colors[a], shape: "line" }]),
    onHover: a => rp.highlight(a ?? sel), onClick: a => { if (a != null) sel = a; rp.highlight(sel); } });
  rp.highlight(sel);
  return rp;
}

// ---------------------------------------------------------------- ③ the matrix: geometric vs shifted
async function matrixCard(ctx) {
  const slot = ctx.slot("matrix");
  const ids = ["ring.geometric.nonneg.decay", "ring.shifted.nonneg.decay"];
  const [ring, e1, ...fin] = await Promise.all([dataset("ring"), stateOf(ids[1]), ...ids.map(finalState)]);
  const alpha = e1.spec.alpha, T = ring.T;
  slot.replaceChildren();
  const L = rail(slot, { n: 3, base: ids[0], sketch: { bias: true, mark: "θ", markLabel: "adaptive threshold" } });
  const P = panels(L.view, 2);
  const q0 = resolve(ids[0]);
  const heads = [
    { setting: "geometric", fill: "$K$", alpha: 0, qualifier: q0.qualifier, post: ` → ${lower(q0.name)}` },
    { setting: "shifted", fill: `$K-${alpha}\\cdot\\mathbf 1\\mathbf 1^{\\top}$`, alpha,
      post: " → a nonnegative fit to the shifted target; in these runs the bumps narrow" },
  ];
  // the stimuli in angular order, so the table's diagonal band reads as "nearby stimuli are similar"
  const ord = Array.from({ length: T }, (_, i) => i).sort((a, b) => ring.theta[a] - ring.theta[b]);
  heads.forEach((hd, i) => {
    const K = targetTable(ring.X, hd.alpha), Ko = new Float32Array(T * T);
    for (let s = 0; s < T; s++) for (let t = 0; t < T; t++) Ko[s * T + t] = K[ord[s] * T + ord[t]];
    const hm = ui.h("div", { class: "dials-hm" }), pair = ui.h("div", { class: "dials-pair" }, hm);
    P.append(ui.h("div", { class: "dials-panel" },
      panelHead({ n: 3, setting: hd.setting, pre: ": the box holds ", fill: hd.fill, post: hd.post, qualifier: hd.qualifier }), pair));
    heatmap(hm, { values: Ko, rows: T, cols: T, map: "div", range: [-1, 1], size: 150, colorbar: true,
      tooltip: (s, t) => ui.tipRows(`${hd.setting} target`, [
        { name: "stimuli at", value: `${Math.round(ring.theta[ord[s]] * DEG)}°, ${Math.round(ring.theta[ord[t]] * DEG)}°` },
        { name: "target similarity", value: ui.fmt(Ko[s * T + t]) }]) });
    ringPanel(null, ring, fin[i].Y, { name: hd.setting, signed: false, size: 180, into: pair });
  });
}
