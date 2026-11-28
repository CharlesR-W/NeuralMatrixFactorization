// Section "dials" (What chooses which factorization the circuit computes?). Contract: DESIGN.md; build spec:
// BLUEPRINT3.md section 4 `dials`. Three static cards, one per dial, each a before-and-after of converged states read
// from the fixtures' saved final responses (no live run, no transport). Each card: the context rail (sketch with the
// dial's element marked, equation box with one setting's rule and the dial's terms highlighted), then two or three
// panels, each headed by its setting, the term it puts in the rule and the factorization it gives. No URL keys.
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
  // One dial at a time (tabs), to keep the section short; links to a figure open its tab (main.js, ui.tabs).
  const figs = [["norm", 1, "normalization"], ["shape", 2, "factor shape"], ["matrix", 3, "the similarity table"]]
    .map(([key, n, name]) => ({ id: key, label: `${ui.dialBadgeHtml(n)} ${name}`, panel: ctx.$(`#dials-fig-${key}`) })).filter(it => it.panel);
  const t = ui.tabs({ items: figs, label: "the three dials", value: ctx.param("d", "norm"), onChange: v => ctx.setParams({ d: v }, { keepAnchor: true }) });
  t.el.classList.add("wide", "dials-tabs");
  figs[0].panel.before(t.el);
  ctx.onParams(p => t.set(p.d || "norm"));
}

const lower = s => (/^[A-Z][a-z]/.test(s) ? s.charAt(0).toLowerCase() + s.slice(1) : s);   // keep acronyms ("PCA whitening")
const nameOf = id => lower(resolve(id).name);
function panels(view, n) {
  const el = ui.h("div", { class: `dials-panels n${n}` });
  view.classList.add("dials-view");   // panels centred in the height the rail sets, when the rail is the taller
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
  // the box shows decay's rule without its fit line: under whitening the fit is another expression, not one term
  const L = rail(slot, { n: 1, base: ids[0], sketch: { mark: "M", markLabel: "this rule" }, reveal: ["tiers", "inference", "learning"] });
  const P = panels(L.view, 2);
  const heads = [
    { setting: "decay", term: "$M$", name: nameOf(ids[0]) },
    { setting: "whitening", term: "$I$", name: nameOf(ids[1]) },
  ];
  const labels = sigma.map((_, i) => String(i + 1));
  heads.forEach((hd, i) => {
    const out = outputVariances(fin[i].Y).slice(0, k), box = ui.h("div", { class: "dials-bars" });
    P.append(ui.h("div", { class: "dials-panel" }, panelHead(hd), box));
    barChart(box, { labels, height: 196, yrange: [0, 3.2], xlabel: "input direction", ylabel: "variance", legend: false,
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
  // the box shows the rectified rule, so the constraint is the highlighted term
  const L = rail(slot, { n: 2, base: ids[1], sketch: { mark: "y", markLabel: "response curve" } });
  const P = panels(L.view, 3);
  const heads = [
    { setting: "linear", term: "no constraint", name: nameOf(ids[0]) },
    { setting: "rectified", term: "$y\\ge0$", name: nameOf(ids[1]), qualifier: resolve(ids[1]).qualifier },
    { setting: "rectified sparse", term: "$y\\ge0$ + cost", name: nameOf(ids[2]) },
  ];
  heads.forEach((hd, i) => ringPanel(P, ring, fin[i].Y, {
    head: panelHead({ ...hd, glyph: fiGlyph(hd.setting) }), name: hd.setting, signed: i === 0, size: 216 }));
}

// One panel's ring plot, opened with one neuron picked. For a nonnegative code the stimuli where that neuron is active
// (MATH.md 4.3's support: |y| above 1e-6 of its peak) are drawn as dots on the ring, so a change of width reads at
// a glance even where it lies in tails too low to see in the curves. Pointing shows another neuron; a tap keeps it.
function ringPanel(parent, ring, Y, { head, name, signed, size, into }) {
  const box = ui.h("div", { class: "dials-ring" });
  const theta = ring.theta, T = ring.T, f = rows(Y);
  const amp = 1.08 * Math.max(...Y.a.map(Math.abs));
  const colors = f.map((_, a) => catColor(a));
  if (into) into.append(box); else parent.append(ui.h("div", { class: "dials-panel" }, head, box));
  // the neuron whose largest response sits nearest the top of the ring, so the same place holds one field in every
  // panel (signed: the neuron with the deepest negative lobe instead, so the picked curve shows a wave)
  const peak = r => { let b = 0; for (let t = 1; t < T; t++) if (Math.abs(r[t]) > Math.abs(r[b])) b = t; return theta[b]; };
  const off = th => Math.abs(Math.atan2(Math.sin(th - Math.PI / 2), Math.cos(th - Math.PI / 2)));
  const minOf = r => r.reduce((m, v) => Math.min(m, v), Infinity);
  let sel = signed ? f.reduce((b, r, a) => (minOf(r) < minOf(f[b]) ? a : b), 0)
    : f.reduce((b, r, a) => (off(peak(r)) < off(peak(f[b])) ? a : b), 0);
  const support = a => {
    const r = f[a]; let m = 0; for (const v of r) m = Math.max(m, Math.abs(v));
    return Array.from(r, v => (Math.abs(v) > 1e-6 * m ? colors[a] : null));
  };
  let shown = sel;
  const rp = ringPlot(box, { angles: theta, fields: f.map(r => Array.from(r)), size, range: amp, signed, colors, angleTicks: false,
    dataColors: signed ? null : support(sel),
    tooltip: (a, t) => ui.tipRows(`${name} · neuron ${a + 1}`, [
      { name: "stimulus angle", value: `${Math.round(theta[t] * DEG)}°` },
      { name: "response (row of Y)", value: ui.fmt(f[a][t]), color: colors[a], shape: "line" }]),
    onHover: a => show(a ?? sel), onClick: a => { if (a != null) sel = a; show(sel); } });
  function show(a) { rp.highlight(a); if (!signed && a !== shown) { shown = a; rp.update({ dataColors: support(a) }); } }
  rp.highlight(sel);
  return rp;
}

// ---------------------------------------------------------------- ③ the similarity table: geometric vs shifted
async function matrixCard(ctx) {
  const slot = ctx.slot("matrix");
  const ids = ["ring.geometric.nonneg.decay", "ring.shifted.nonneg.decay"];
  const [ring, e1, ...fin] = await Promise.all([dataset("ring"), stateOf(ids[1]), ...ids.map(finalState)]);
  const alpha = e1.spec.alpha, T = ring.T;
  slot.replaceChildren();
  // the box shows the shifted rule: the threshold's terms and the shifted table are the highlighted ones
  const L = rail(slot, { n: 3, base: ids[1], sketch: { bias: true, mark: "θ", markLabel: "adaptive threshold" } });
  const P = panels(L.view, 2);
  const heads = [
    { setting: "geometric", term: "$K$", alpha: 0, name: nameOf(ids[0]), qualifier: resolve(ids[0]).qualifier },
    { setting: "shifted", term: `$K-${alpha}\\,\\mathbf 1\\mathbf 1^{\\top}$`, alpha, name: nameOf(ids[1]), qualifier: resolve(ids[1]).qualifier },
  ];
  // the stimuli in angular order, so the table's diagonal band reads as "nearby stimuli are similar"
  const ord = Array.from({ length: T }, (_, i) => i).sort((a, b) => ring.theta[a] - ring.theta[b]);
  heads.forEach((hd, i) => {
    const K = targetTable(ring.X, hd.alpha), Ko = new Float32Array(T * T);
    for (let s = 0; s < T; s++) for (let t = 0; t < T; t++) Ko[s * T + t] = K[ord[s] * T + ord[t]];
    const hm = ui.h("div", { class: "dials-hm" }), pair = ui.h("div", { class: "dials-pair" }, hm);
    P.append(ui.h("div", { class: "dials-panel" }, panelHead(hd), pair));
    heatmap(hm, { values: Ko, rows: T, cols: T, map: "div", range: [-1, 1], size: 150, colorbar: true,
      tooltip: (s, t) => ui.tipRows(`${hd.setting} · similarity table`, [
        { name: "stimuli at", value: `${Math.round(ring.theta[ord[s]] * DEG)}°, ${Math.round(ring.theta[ord[t]] * DEG)}°` },
        { name: "table entry", value: ui.fmt(Ko[s * T + t]) }]) });
    ringPanel(null, ring, fin[i].Y, { name: hd.setting, signed: false, size: 200, into: pair });
  });
}
