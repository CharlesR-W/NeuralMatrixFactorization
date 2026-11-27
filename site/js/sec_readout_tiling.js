// Section "readout", figure readout-fig-tiling: reading a rectified ring tiling from its trained weights, in three
// cumulative steps (blueprint 3, readout): 1 the weights (each row of W over the inputs' preferred angles; normalized
// M); 2 what is read from them (each row's circular mean, and each neuron's two strongest normalized links in M);
// 3 the data, to compare (the circuit's responses and their circular means, with two stat tiles). MATH.md 7.2, 7.5.
// At step 1 the weights' column spans the view (data-at on the grid), so the step does not leave the right side empty.
// Data: the seed-0 batch reference end of ring.geometric.nonneg.decay. The context rail holds the sketch and the
// equation box at the end of learning.
import * as ui from "./ui.js";
import * as E from "./engine/index.js";
import { heatmap, svgEl, sized } from "./charts.js";
import { ringPlot } from "./ring.js";
import { P, angleColor } from "./palette.js";
import { sketch } from "./sketch.js";
import { eqbox } from "./eqbox.js";
import { panel, mat, range, DEG, angDiff, f32 } from "./sec_readout_util.js";

const R = E.readouts, C = E.circuit;
const STATE = "ring.geometric.nonneg.decay";
const STEPS = [
  { id: "weights", label: "The weights", text: "The weights only: rows of $W$ over the inputs' preferred angles, and $M$ with each neuron's root-mean-square response divided out.",
    sketch: { mark: ["W", "M"], markLabel: "the weights" }, cap: "Point at or tap a neuron to follow it through every panel." },
  { id: "read", label: "What is read", text: "Read from them: each factor's centre, the circular mean of its row of $W$, and its two strongest normalized links to other neurons.",
    sketch: { mark: ["W", "M"], markLabel: "read these" }, cap: "Ticks mark circular means, not peaks; a link is thicker the larger its entry of normalized $M$." },
  { id: "data", label: "The data", text: "The data, to compare: the circuit's actual responses and their centres.",
    sketch: { mark: "y", markLabel: "compare these" }, cap: "Ticks mark circular means, not peaks. On these tilings each neuron's two strongest links are its two nearest neighbours, which is not guaranteed in general." },
];
const FIRST = STEPS[0].id;
const SELECTED = 3;   // neuron 4 is selected on entry, as in the hero

export async function buildTiling(slot, ctx, m) {
  const [ring, fx] = await Promise.all([m.dataset("ring"), m.fixture(STATE)]);
  const e = m.state(STATE), f = fx.batch.final, spec = C.makeSpec(e.spec);
  const W = mat(f.W), M = mat(f.M), theta = Float64Array.from(f.theta), k = W.r;

  // ---- everything read from the weights alone: order the neurons by their W-row centre
  const wc = R.wRowCentre(W, ring.phi);
  const perm = range(k).sort((a, b) => wc.centre[a] - wc.centre[b]);
  const Wp = new E.Mat(k, W.c), Mp = new E.Mat(k, k);
  perm.forEach((a, i) => { Wp.a.set(W.row(a), i * W.c); perm.forEach((b, j) => { Mp.a[i * k + j] = M.a[a * k + b]; }); });
  const cen = perm.map(a => wc.centre[a]);
  const N = R.coactivation(Mp);
  const nb = range(k).map(a => range(k).filter(b => b !== a).sort((b, c) => N.a[a * k + c] - N.a[a * k + b]).slice(0, 2));
  // ---- the data: the circuit's responses to its stimuli, in the same order (used only from step 3)
  const Y0 = C.infer({ W, M, theta }, ring.X, spec).Y, T = Y0.c, Y = new E.Mat(k, T);
  perm.forEach((a, i) => { Y.a.set(Y0.a.subarray(a * T, (a + 1) * T), i * T); });
  const fc = R.fieldCentre(Y, ring.theta);
  const cErr = Math.max(...range(k).map(a => angDiff(cen[a], fc.centre[a]))) * DEG;
  const near = range(k).map(a => range(k).filter(b => b !== a).sort((b, c) => angDiff(fc.centre[a], fc.centre[b]) - angDiff(fc.centre[a], fc.centre[c])).slice(0, 2));
  const nOk = range(k).filter(a => [...nb[a]].sort().join() === [...near[a]].sort().join()).length;

  // ---- layout: the chips, then the rail (sketch, equation box) and the three columns of the view
  slot.replaceChildren();
  const chips = ui.steps({ parent: slot, label: "Steps", items: STEPS, value: ctx.param("step", FIRST),
    onChange: id => { ctx.setParams({ step: id === FIRST ? null : id }); show(id); },
    onInvalid: () => ctx.setParams({ step: null }, { keepAnchor: true }) });
  const L = ui.simLayout({ parent: slot, side: 260, sideFirst: true });
  const skHost = ui.h("div", { class: "sk-host" }), eqHost = ui.h("div");
  L.side.append(skHost, eqHost);
  const sk = sketch(skHost, { kind: "net", nIn: 4, nOut: 3, glyph: "rectified", ...STEPS[0].sketch });
  const cap = ctx.$("#readout-cap");
  eqbox(eqHost, { state: STATE, mode: "rest", mark: ["learning"] });

  const col = (n, head, ...kids) => ui.h("div", { class: "ro-col", "data-step": n }, ui.h("div", { class: "ro-col-h", text: head }), ...kids);
  const pW = panel("", 'rows of <span class="role" data-role="W">W</span>');
  const pM = panel("", 'normalized <span class="role" data-role="M">M</span>');
  const pG = panel("", "centres and links");
  const pT = panel("", "the circuit's responses");
  const stats = ui.stats({ cols: 2, items: [
    { key: "cen", label: "largest centre error", help: "largest angle between a W row's circular mean and the circular mean of that neuron's responses" },
    { key: "nb", label: "neighbours correct", help: "neurons whose two strongest normalized links in M go to the two neurons with the nearest response centres", role: "M" },
  ] });
  stats.el.classList.add("ro-stats");
  const c1 = col("weights", "1 · the weights", pW.el, pM.el), c2 = col("read", "2 · read from them", pG.el), c3 = col("data", "3 · the data, to compare", pT.el, stats.el);
  const grid = ui.h("div", { class: "ro-grid" }, c1, c2, c3);
  L.view.append(ui.h("div", { class: "ro-view" }, grid));
  chips.ghost(c2, "read"); chips.ghost(c3, "data");
  ctx.renderMath(slot);

  // ---- views; one selection shared by all of them (pointing follows, a tap or click stays)
  const cols = cen.map(t => angleColor(t));
  let pick = SELECTED, hover = null, hsrc = null;
  const rW = ringPlot(pW.body, { angles: ring.phi, fields: Wp.toRows(), colors: cols, range: Math.max(...Wp.a.map(Math.abs)), signed: false, size: 200,
    tooltip: (a, i) => ui.tipRows(`neuron ${a + 1}`, [{ name: "input's preferred angle", value: `${(ring.phi[i] * DEG).toFixed(1)}°` }, { name: "W", value: ui.fmt(Wp.a[a * Wp.c + i]) }]),
    onHover: a => hoverFrom("w", a), onClick: a => clickOn(a) });
  const hM = heatmap(pM.body, { values: f32(N), rows: k, cols: k, map: "div", range: [-1, 1], size: 140, role: "M", colorbar: false,
    rowLabels: range(k).map(a => String(a + 1)), colLabels: range(k).map(a => String(a + 1)),
    tooltip: (i, j, v) => ui.tipRows(`neurons ${i + 1} and ${j + 1}`, [{ name: "normalized M", value: ui.fmt(v) }, { name: "M (raw)", value: ui.fmt(Mp.a[i * k + j]) }]),
    onHover: i => hoverFrom("m", i ?? null), onClick: i => clickOn(i) });
  const graph = neighbourGraph(pG.body, { cen, cols, nb, N: N.a, k, onHover: a => hoverFrom("g", a), onClick: a => clickOn(a) });
  const rT = ringPlot(pT.body, { angles: ring.theta, fields: Y.toRows(), colors: cols, prefs: Array.from(fc.centre), range: Math.max(...Y.a), signed: false, size: 200,
    tooltip: (a, i) => ui.tipRows(`neuron ${a + 1}`, [{ name: "stimulus angle", value: `${Math.round(ring.theta[i] * DEG)}°` }, { name: "response", value: ui.fmt(Y.a[a * T + i]) },
      { name: "circular mean / peak", value: `${(fc.centre[a] * DEG).toFixed(1)}° / ${(fc.peak[a] * DEG).toFixed(0)}°` }]),
    onHover: a => hoverFrom("t", a), onClick: a => clickOn(a) });
  stats.set("cen", cErr < 1e-5 ? "< 10⁻⁵°" : cErr < 0.01 ? `${ui.fmt(cErr, 2)}°` : `${cErr.toFixed(2)}°`);
  stats.set("nb", `${nOk} of ${k}`);

  function sync() {
    const a = hover ?? pick;
    if (hsrc !== "w") rW.highlight(a);
    if (hsrc !== "t") rT.highlight(a);
    if (hsrc !== "g") graph.highlight(a);
    hM.mark(a == null ? null : a, null);
  }
  function hoverFrom(src, a) { hover = a; hsrc = a == null ? null : src; sync(); }
  function clickOn(a) { pick = a; hover = null; hsrc = null; rW.highlight(a); rT.highlight(a); graph.highlight(a); sync(); }

  function show(id) {
    const i = Math.max(0, STEPS.findIndex(s => s.id === id)), s = STEPS[i];
    grid.dataset.at = s.id;
    rW.update({ prefs: i >= 1 ? cen : null });
    sk.update(s.sketch);
    if (cap) { cap.innerHTML = s.cap; ctx.renderMath(cap); }
  }
  show(chips.get()); sync();
  ctx.onParams(q => { chips.set(q.get("step") ?? FIRST); show(chips.get()); });
}

// Neurons on a circle at their W-row centres; each joined to its two strongest normalized links in M (stroke width
// grows with the normalized value). SVG; colours read at draw time, so it redraws on a theme change.
function neighbourGraph(el, st) {
  el.classList.add("chart");
  const host = ui.h("div", { class: "ro-graph" }); el.replaceChildren(host);
  let hl = null;
  function draw(Wd) {
    host.replaceChildren();
    const S = Math.min(200, Wd), c = S / 2, Rr = S / 2 - 26;
    const svg = svgEl("svg", { width: S, height: S, viewBox: `0 0 ${S} ${S}`, role: "img", "aria-label": "Each neuron placed at its W-row centre and joined to its two strongest normalized links in M" }, host);
    svgEl("circle", { cx: c, cy: c, r: Rr, fill: "none", stroke: P.line, "stroke-dasharray": "2 3" }, svg);
    const pos = a => [c + Rr * Math.cos(st.cen[a]), c - Rr * Math.sin(st.cen[a])];
    const seen = new Set();
    for (let a = 0; a < st.k; a++) for (const b of st.nb[a]) {
      const key = a < b ? `${a}-${b}` : `${b}-${a}`; if (seen.has(key)) continue; seen.add(key);
      const [x1, y1] = pos(a), [x2, y2] = pos(b), v = st.N[a * st.k + b], on = hl == null || hl === a || hl === b;
      svgEl("line", { x1, y1, x2, y2, stroke: P.role.M, "stroke-width": (1 + 5 * Math.max(0, v)).toFixed(2), "stroke-linecap": "round", opacity: on ? 0.75 : 0.12 }, svg);
    }
    for (let a = 0; a < st.k; a++) {
      const [x, y] = pos(a), on = hl === a;
      const g = svgEl("g", { style: "cursor: pointer" }, svg);
      svgEl("circle", { cx: x, cy: y, r: on ? 10 : 8.5, fill: P.surface, stroke: st.cols[a], "stroke-width": on ? 3 : 2.2 }, g);
      const t = svgEl("text", { x, y: y + 3.8, "text-anchor": "middle", "font-size": 10.5, "font-family": "Inter, system-ui, sans-serif", fill: P.fg }, g); t.textContent = a + 1;
      g.addEventListener("pointerenter", () => st.onHover?.(a));
      g.addEventListener("pointermove", ev => ui.showTip(ev.clientX, ev.clientY, ui.tipRows(`neuron ${a + 1}`, [{ name: "centre, from W", value: `${(st.cen[a] * DEG).toFixed(1)}°` },
        { name: "two strongest links, from M", value: st.nb[a].map(b => b + 1).join(", ") }])));
      g.addEventListener("pointerleave", () => { st.onHover?.(null); ui.hideTip(); });
      g.addEventListener("click", () => st.onClick?.(a));
    }
  }
  const sz = sized(el, draw);
  return { highlight(a) { if (a === hl) return; hl = a; sz.redraw(); } };
}
