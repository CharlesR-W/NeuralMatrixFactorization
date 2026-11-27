// Section "readout", figure 2: the rectified ring tilings. What a W row gives (its field's circular mean over the
// inputs' preferred angles) and what M gives (normalised co-activation, hence each field's neighbours), against the
// true fields. MATH.md 7.2. Data: seed-0 fixtures of the two rectified ring states.
import * as ui from "./ui.js";
import * as E from "./engine/index.js";
import { heatmap, svgEl, sized } from "./charts.js";
import { ringPlot } from "./ring.js";
import { P, angleColor } from "./palette.js";
import { panel, mat, range, DEG, angDiff, f32 } from "./sec_readout_util.js";

const R = E.readouts, C = E.circuit;
const CODES = [
  { value: "nn", id: "ring.geometric.nonneg.decay", label: "rectified", note: "Rectified neurons, geometric similarity." },
  { value: "nns", id: "ring.shifted.nonneg.decay", label: "rectified shifted", note: "Rectified neurons, shifted similarity ($\\alpha=0.2$), carried by the adaptive threshold $\\theta$." },
];

export async function buildTiling(slot, ctx, m) {
  const st = { code: "nns", rev: false };
  const read = q => {
    st.code = CODES.some(c => c.value === q.get("tc")) ? q.get("tc") : "nns";
    st.rev = q.get("trev") === "1" || q.get("trev") === "true";
  };
  read(ctx.params);
  const ring = await m.dataset("ring");
  const cache = {};
  async function load(code) {
    if (!cache[code]) {
      const c = CODES.find(x => x.value === code), e = m.state(c.id), f = (await m.fixture(c.id)).batch.final;
      cache[code] = { spec: C.makeSpec(e.spec), W: mat(f.W), M: mat(f.M), theta: Float64Array.from(f.theta) };
    }
    return cache[code];
  }

  // ---- layout
  slot.replaceChildren();
  const head = ui.h("div", { class: "ro-controls" });
  const codeDial = ui.dial({ parent: head, label: "code", options: CODES, value: st.code, onChange: v => { st.code = v; write(); draw(); } });
  const revT = ui.toggle({ parent: head, label: "reveal the true fields", value: st.rev, onChange: v => { st.rev = v; write(); draw(); } });
  const stats = ui.stats({ parent: head, cols: 2, items: [
    { key: "cen", label: "W-row centre vs field mean (max)", help: "largest angle between a W row's circular mean and its field's response-weighted circular mean" },
    { key: "nb", label: "neighbours from M correct", help: "neurons whose two most similar fields by normalised M (cosine similarity) are the two with the nearest field centres", role: "M" },
  ] });
  stats.el.classList.add("ro-tl-stats");

  const hov = ui.linked(null);
  const gridA = ui.h("div", { class: "ro-tl-grid" });
  const pW = panel("ro-given", '<span class="role" data-role="W">W</span> rows over the inputs\' angles', "ticks: each row's circular mean");
  const pM = panel("ro-given", 'normalised <span class="role" data-role="M">M</span>', "neurons ordered by their W-row centre");
  const pG = panel("ro-read", "Neighbours read from M", "each neuron joined to the two fields most similar to its own");
  const pT = panel("ro-truth", "True fields", "ticks: each field's circular mean");
  const veil = ui.h("div", { class: "ro-veil" }, ui.h("p", { text: "The circuit's responses are hidden." }));
  const revBtn = ui.h("button", { type: "button", class: "ro-btn", text: "Reveal the true fields" });
  revBtn.addEventListener("click", () => { st.rev = true; revT.set(true); write(); draw(); });
  veil.append(revBtn);
  pT.el.classList.add("ro-col-truth"); pT.el.insertBefore(veil, pT.body);
  gridA.append(pW.el, pM.el, pG.el, pT.el);
  slot.append(head, gridA);
  ctx.renderMath(slot);

  const rW = ringPlot(pW.body, { angles: ring.phi, fields: [], size: 230, onHover: a => hov.set(a, "w") });
  const hM = heatmap(pM.body, { values: [[0]], map: "div", range: [-1, 1], size: 170, xlabel: "neuron b", ylabel: "neuron a", zlabel: "$M_{ab}/\\sqrt{M_{aa}M_{bb}}$", role: "M",
    onHover: i => hov.set(i ?? null, "m") });
  const graph = neighbourGraph(pG.body, { onHover: a => hov.set(a, "g") });
  const rT = ringPlot(pT.body, { angles: ring.theta, fields: [], size: 230, onHover: a => hov.set(a, "t") });
  hov.on((a, src) => {
    if (src !== "w") rW.highlight(a); if (src !== "t") rT.highlight(a);
    if (src !== "g") graph.highlight(a); if (src !== "m") hM.mark(a, null);
  });

  const write = () => ctx.setParams({ tc: st.code === "nns" ? null : st.code, trev: st.rev || null });
  let cur = null, token = 0;
  async function draw() {
    const my = ++token;
    const S = await load(st.code);
    if (my !== token) return;
    codeDial.set(st.code); revT.set(st.rev);
    const { W, M, theta, spec } = S, k = W.r;
    // order the neurons by their W-row centre (weights only)
    const wc = R.wRowCentre(W, ring.phi);
    const perm = range(k).sort((a, b) => wc.centre[a] - wc.centre[b]);
    const Wp = new E.Mat(k, W.c), Mp = new E.Mat(k, k);
    perm.forEach((a, i) => { Wp.a.set(W.row(a), i * W.c); perm.forEach((b, j) => { Mp.a[i * k + j] = M.a[a * k + b]; }); });
    const cen = perm.map(a => wc.centre[a]);
    const cols = cen.map(t => angleColor(t));
    const N = R.coactivation(Mp);
    const nb = range(k).map(a => range(k).filter(b => b !== a).sort((b, c) => N.a[a * k + c] - N.a[a * k + b]).slice(0, 2));
    // the truth: the circuit's responses to its stimuli, in the same order
    const Y0 = C.infer({ W, M, theta }, ring.X, spec).Y;
    const T = Y0.c, Y = new E.Mat(k, T);
    perm.forEach((a, i) => { Y.a.set(Y0.a.subarray(a * T, (a + 1) * T), i * T); });
    const fc = R.fieldCentre(Y, ring.theta);
    const yMax = Math.max(...Y.a);
    cur = { k };
    // ---- draw
    rW.update({ fields: Wp.toRows(), colors: cols, prefs: cen, range: Math.max(...Wp.a.map(Math.abs)), signed: false,
      tooltip: (a, i) => ui.tipRows(`neuron ${a + 1}`, [{ name: "input preferred angle φ", value: `${(ring.phi[i] * DEG).toFixed(1)}°` }, { name: "W_ai", value: ui.fmt(Wp.a[a * Wp.c + i]) }, { name: "row's circular mean", value: `${(cen[a] * DEG).toFixed(1)}°` }]) });
    hM.update({ values: f32(N), rows: k, cols: k, rowLabels: range(k).map(a => String(a + 1)), colLabels: range(k).map(a => String(a + 1)),
      tooltip: (i, j, v) => ui.tipRows(null, [{ name: "neurons a, b", value: `${i + 1}, ${j + 1}` }, { name: "normalised co-activation", value: ui.fmt(v) }, { name: "M_ab (raw)", value: ui.fmt(Mp.a[i * k + j]) }]) });
    graph.update({ cen, cols, nb, N: N.a, k });
    rT.update({ fields: Y.toRows(), colors: cols, prefs: Array.from(fc.centre), range: yMax, signed: false,
      tooltip: (a, i) => ui.tipRows(`neuron ${a + 1}, true field`, [{ name: "stimulus angle", value: `${Math.round(ring.theta[i] * DEG)}°` }, { name: "response", value: ui.fmt(Y.a[a * T + i]) }, { name: "circular mean / peak", value: `${(fc.centre[a] * DEG).toFixed(1)}° / ${(fc.peak[a] * DEG).toFixed(0)}°` }]) });
    pT.el.classList.toggle("ro-hidden", !st.rev);
    if (st.rev) {
      const cErr = Math.max(...range(k).map(a => angDiff(cen[a], fc.centre[a]))) * DEG;
      const near = range(k).map(a => range(k).filter(b => b !== a).sort((b, c) => angDiff(fc.centre[a], fc.centre[b]) - angDiff(fc.centre[a], fc.centre[c])).slice(0, 2));
      const ok = range(k).filter(a => [...nb[a]].sort().join() === [...near[a]].sort().join()).length;
      stats.set("cen", cErr < 1e-3 ? `${ui.fmt(cErr, 2)}°` : `${cErr.toFixed(2)}°`);
      stats.set("nb", `${ok} of ${k} neurons`);
    } else ["cen", "nb"].forEach(key => stats.set(key, "hidden"));
  }
  ctx.onParams(q => { read(q); draw(); });
  window.addEventListener("palettechange", () => { if (slot.isConnected && cur) draw(); });
  await draw();
}

// Neurons on a circle at their W-row centres; each joined to the two fields of greatest normalised co-activation (stroke width = the
// normalised co-activation). SVG; colours read at draw time.
function neighbourGraph(el, o) {
  el.classList.add("chart");
  const host = ui.h("div", { class: "ro-graph" }); el.replaceChildren(host);
  let st = null, hl = null;
  function draw(Wd) {
    host.replaceChildren(); if (!st) return;
    const S = Math.min(230, Wd), c = S / 2, Rr = S / 2 - 26;
    const svg = svgEl("svg", { width: S, height: S, viewBox: `0 0 ${S} ${S}` }, host);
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
      const g = svgEl("g", { style: "cursor: default" }, svg);
      svgEl("circle", { cx: x, cy: y, r: on ? 10 : 8.5, fill: P.surface, stroke: st.cols[a], "stroke-width": on ? 3 : 2.2 }, g);
      const t = svgEl("text", { x, y: y + 3.8, "text-anchor": "middle", "font-size": 10.5, "font-family": "Inter, system-ui, sans-serif", fill: P.fg }, g); t.textContent = a + 1;
      g.addEventListener("pointerenter", () => o.onHover?.(a));
      g.addEventListener("pointermove", ev => ui.showTip(ev.clientX, ev.clientY, ui.tipRows(`neuron ${a + 1}`, [{ name: "W-row centre", value: `${(st.cen[a] * DEG).toFixed(1)}°` },
        { name: "two most similar fields", value: st.nb[a].map(b => b + 1).join(", ") }])));
      g.addEventListener("pointerleave", () => { o.onHover?.(null); ui.hideTip(); });
    }
  }
  const sz = sized(el, draw);
  return { update(s) { st = s; sz.redraw(); }, highlight(a) { hl = a; sz.redraw(); } };
}
