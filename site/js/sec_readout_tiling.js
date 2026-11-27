// Section "readout", figure 2: the ring tilings. What a W row gives (its field's circular mean), what M gives
// (normalised co-activation, hence neighbours; the gain 1/M_aa), what the predicted fields need (the bias), and the
// true fields for comparison. MATH.md 7.2. Data: seed-0 fixtures of the certified ring constrained states.
import * as ui from "./ui.js";
import * as E from "./engine/index.js";
import { heatmap, svgEl, sized } from "./charts.js";
import { ringPlot } from "./ring.js";
import { P, angleColor } from "./palette.js";
import { panel, chips, mat, range, DEG, angDiff, f32 } from "./sec_readout_util.js";

const R = E.readouts, C = E.circuit;
const CODES = [
  { value: "nn", id: "ring.geometric.nonneg.decay", label: "rectified" },
  { value: "nns", id: "ring.shifted.nonneg.decay", label: "rectified, shifted" },
  { value: "sp", id: "ring.geometric.nonneg_l1.decay", label: "sparse rectified" },
  { value: "sps", id: "ring.shifted.nonneg_l1.decay", label: "sparse, shifted" },
  { value: "l1", id: "ring.geometric.l1.decay", label: "signed sparse ($\\ell_1$)" },
];
const NOTE = {
  nn: "$y\\ge0$, no shift: the threshold $\\theta$ stays 0.",
  nns: "$y\\ge0$ with the similarity shift $\\alpha=0.2$, carried by the adaptive threshold $\\theta$.",
  sp: "Threshold-linear f-I curve, $\\lambda=0.005$, no shift (warm start from the dense tiling).",
  sps: "Threshold-linear, $\\lambda=0.01$, shift $\\alpha=0.2$ (warm start from the dense tiling).",
  l1: "Soft threshold, $\\lambda=0.002$: single bumps of either sign; rows are sign-normalised first.",
};

export async function buildTiling(slot, ctx, m) {
  const st = { code: "nns", run: "batch", bias: true, rev: false };
  const read = q => {
    st.code = CODES.some(c => c.value === q.get("tc")) ? q.get("tc") : "nns";
    st.run = q.get("trun") === "online" ? "online" : "batch";
    st.bias = !(q.get("tbias") === "0" || q.get("tbias") === "false");
    st.rev = q.get("trev") === "1" || q.get("trev") === "true";
  };
  read(ctx.params);
  const ring = await m.dataset("ring");
  const cache = {};
  async function load(code) {
    if (!cache[code]) {
      const c = CODES.find(x => x.value === code), e = m.state(c.id), fx = await m.fixture(c.id);
      const pick = o => ({ W: mat(o.W), M: mat(o.M), theta: Float64Array.from(o.theta) });
      cache[code] = { e, spec: C.makeSpec(e.spec), runs: { batch: pick(fx.batch.final), online: fx.online ? pick(fx.online.final) : null }, step: fx.batch.final.step, epochs: fx.online?.epochs };
    }
    return cache[code];
  }

  // ---- layout
  slot.replaceChildren();
  const head = ui.h("div", { class: "ro-controls" });
  const codeDial = ui.dial({ parent: head, label: "code", options: CODES.map(c => ({ value: c.value, label: c.label, note: NOTE[c.value] })), value: st.code, onChange: v => { st.code = v; write(); draw(); } });
  const runDial = ui.dial({ parent: head, label: "weights from", options: [{ value: "batch", label: "batch run", note: "End of the batch reference run." }, { value: "online", label: "online run", note: "Final state of the certified online run (constant rate)." }], value: st.run, onChange: v => { st.run = v; write(); draw(); } });
  const biasT = ui.toggle({ parent: head, label: "predicted fields use the bias $\\theta$", value: st.bias, onChange: v => { st.bias = v; write(); draw(); } });
  const revT = ui.toggle({ parent: head, label: "reveal the true fields", value: st.rev, onChange: v => { st.rev = v; write(); draw(); } });

  const hov = ui.linked(null);
  const gridA = ui.h("div", { class: "ro-tl-grid" });
  const pW = panel("ro-given", '<span class="role" data-role="W">W</span> rows over the inputs\' preferred angles', "given: $W$ and the code's angles $\\phi_i$; ticks = circular mean of each row");
  const pM = panel("ro-given", 'normalised <span class="role" data-role="M">M</span>: $M_{ab}/\\sqrt{M_{aa}M_{bb}}$', "given: $M$; units ordered by their $W$-row centre");
  const pG = panel("ro-read", "Neighbours read from M", "each unit at its $W$-row centre, joined to its two most co-active partners");
  const pF = panel("ro-read", "Predicted fields on the 120 stimulus codes", "frozen weights; needs $\\theta$, $\\psi$, $\\lambda$ and the probe codes");
  const pT = panel("ro-truth", "True fields (the circuit's responses)", "ticks = each field's circular mean over stimulus angle");
  const veil = ui.h("div", { class: "ro-veil" }, ui.h("p", { text: "The circuit's actual responses are hidden." }));
  const revBtn = ui.h("button", { type: "button", class: "ro-btn", text: "Reveal the true fields" });
  revBtn.addEventListener("click", () => { st.rev = true; revT.set(true); write(); draw(); });
  veil.append(revBtn);
  pT.el.classList.add("ro-col-truth"); pT.el.insertBefore(veil, pT.body);
  const pS = panel("ro-stats", "How exact are the readouts?", "");
  gridA.append(pW.el, pM.el, pG.el, pF.el, pT.el, pS.el);
  slot.append(head, gridA);
  const stats = ui.stats({ parent: pS.body, cols: 2, items: [
    { key: "cen", label: "W-row centre vs field circular mean (max)", help: "the readout from W against the true field's response-weighted circular mean" },
    { key: "peak", label: "field peak vs circular mean (max)", help: "how far a mean is from a peak for these fields (3° stimulus grid)" },
    { key: "nb", label: "two neighbours from M = two nearest centres", help: "units whose two most co-active partners are the two units with the nearest field centres" },
    { key: "rate", label: "mean rate βWv vs true ȳ", help: "max |βWv − ȳ| / max ȳ; needs β and the constant-sum vector v" },
    { key: "gain", label: "gain 1/Mₐₐ (f-I slope), range", help: "from M only", role: "M" },
    { key: "wid", label: "median support of the predicted fields", help: "stimuli with response above 1e-6 of the unit's maximum, times 3°" },
  ] });
  const inputs = ui.h("div", { class: "ro-tl-inputs" });
  pS.body.append(inputs);
  ctx.renderMath(slot);

  const rW = ringPlot(pW.body, { angles: Array.from(ring.phi), fields: [], size: 260, onHover: a => hov.set(a, "w") });
  const hM = heatmap(pM.body, { values: [[0]], map: "div", range: [-1, 1], size: 220, xlabel: "unit b", ylabel: "unit a", zlabel: "$M_{ab}/\\sqrt{M_{aa}M_{bb}}$", role: "M",
    onHover: i => hov.set(i ?? null, "m") });
  const graph = neighbourGraph(pG.body, { onHover: a => hov.set(a, "g") });
  const rF = ringPlot(pF.body, { angles: Array.from(ring.theta), fields: [], size: 260, onHover: a => hov.set(a, "f") });
  const rT = ringPlot(pT.body, { angles: Array.from(ring.theta), fields: [], size: 260, onHover: a => hov.set(a, "t") });
  hov.on((a, src) => {
    if (src !== "w") rW.highlight(a); if (src !== "f") rF.highlight(a); if (src !== "t") rT.highlight(a);
    if (src !== "g") graph.highlight(a); if (src !== "m") hM.mark(a, null);
  });

  const write = () => ctx.setParams({ tc: st.code === "nns" ? null : st.code, trun: st.run === "batch" ? null : st.run, tbias: st.bias ? null : false, trev: st.rev || null });
  let cur = null;
  let token = 0;
  async function draw() {
    const my = ++token;
    const S = await load(st.code);
    if (my !== token) return;
    codeDial.set(st.code); revT.set(st.rev); biasT.set(st.bias);
    runDial.setDisabled("online", S.runs.online ? false : "online learning is not certified for this preset");
    if (st.run === "online" && !S.runs.online) st.run = "batch";
    runDial.set(st.run);
    const noTheta = S.spec.alpha === 0;
    biasT.input.disabled = noTheta;
    biasT.el.classList.toggle("disabled", noTheta);
    biasT.el.title = noTheta ? "No shift in this preset: θ stays 0, so dropping it changes nothing" : "";
    let { W, M, theta } = S.runs[st.run];
    const spec = S.spec, k = W.r;
    // sign convention for the signed sparse code, from the weights alone: sign(ȳ_a) = sign(βWv)_a = sign of the row sum
    let signs = new Float64Array(k).fill(1);
    if (spec.psi === "l1") { const s = R.signNormalise(W, M); W = s.W; M = s.M; signs = s.signs; }
    // order the units by their W-row centre (weights only)
    const wc = R.wRowCentre(W, ring.phi);
    const perm = range(k).sort((a, b) => wc.centre[a] - wc.centre[b]);
    const Wp = new E.Mat(k, W.c), Mp = new E.Mat(k, k), thp = new Float64Array(k);
    perm.forEach((a, i) => { Wp.a.set(W.row(a), i * W.c); thp[i] = theta[a] * signs[a]; perm.forEach((b, j) => { Mp.a[i * k + j] = M.a[a * k + b]; }); });
    // with the sign flip, theta flips too (y -> Sy maps the drive Wx - theta to S(Wx - theta)); l1 ships with alpha = 0, so theta = 0
    const cen = perm.map(a => wc.centre[a]);
    const cols = cen.map(t => angleColor(t));
    const N = R.coactivation(Mp);
    const nb = range(k).map(a => range(k).filter(b => b !== a).sort((b, c) => N.a[a * k + c] - N.a[a * k + b]).slice(0, 2));
    const gains = range(k).map(a => 1 / Mp.a[a * k + a]);
    // truth: the circuit's responses on its stimuli, in the same order and sign convention
    const Y0 = C.infer({ W: S.runs[st.run].W, M: S.runs[st.run].M, theta: S.runs[st.run].theta }, ring.X, spec).Y;
    const T = Y0.c, Y = new E.Mat(k, T);
    perm.forEach((a, i) => { for (let t = 0; t < T; t++) Y.a[i * T + t] = signs[a] * Y0.a[a * T + t]; });
    const fc = R.fieldCentre(Y, ring.theta);
    // predicted fields with the weights frozen, with or without the bias
    const F = R.frozenFields(Wp, Mp, st.bias ? thp : new Float64Array(k), spec, ring.X);
    const fs = E.readouts.fieldStats(F, ring.theta), ts = E.readouts.fieldStats(Y, ring.theta);
    const yMax = Math.max(...Y.a.map(Math.abs), ...F.a.map(Math.abs));   // one radial scale for predicted and true fields
    cur = { k, cen, fc, nb };
    // ---- draw
    const wMax = Math.max(...Wp.a.map(Math.abs));
    rW.update({ fields: Wp.toRows(), colors: cols, prefs: cen, range: wMax, signed: false, tooltip: (a, i) => ui.tipRows(`unit ${a + 1}`, [{ name: "input preferred angle φ", value: `${(ring.phi[i] * DEG).toFixed(1)}°` }, { name: "W_ai", value: ui.fmt(Wp.a[a * Wp.c + i]) }, { name: "row's circular mean", value: `${(cen[a] * DEG).toFixed(1)}°` }]) });
    hM.update({ values: f32(N), rows: k, cols: k, rowLabels: range(k).map(a => String(a + 1)), colLabels: range(k).map(a => String(a + 1)),
      tooltip: (i, j, v) => ui.tipRows(null, [{ name: "units a, b", value: `${i + 1}, ${j + 1}` }, { name: "normalised co-activation", value: ui.fmt(v) }, { name: "M_ab (raw)", value: ui.fmt(Mp.a[i * k + j]) }]) });
    graph.update({ cen, cols, nb, N: N.a, k, gains });
    rF.update({ fields: F.toRows(), colors: cols, range: yMax, signed: spec.psi === "l1" ? undefined : false, tooltip: (a, i) => ui.tipRows(`unit ${a + 1}, predicted`, [{ name: "stimulus angle", value: `${Math.round(ring.theta[i] * DEG)}°` }, { name: "response", value: ui.fmt(F.a[a * T + i]) }]) });
    rT.update({ fields: Y.toRows(), colors: cols, prefs: Array.from(fc.centre), range: yMax, signed: spec.psi === "l1" ? undefined : false, tooltip: (a, i) => ui.tipRows(`unit ${a + 1}, true field`, [{ name: "stimulus angle", value: `${Math.round(ring.theta[i] * DEG)}°` }, { name: "response", value: ui.fmt(Y.a[a * T + i]) }, { name: "circular mean / peak", value: `${(fc.centre[a] * DEG).toFixed(1)}° / ${(fc.peak[a] * DEG).toFixed(0)}°` }]) });
    pT.el.classList.toggle("ro-hidden", !st.rev);
    stats.set("gain", `${Math.min(...gains).toFixed(2)}–${Math.max(...gains).toFixed(2)}`);
    stats.set("wid", `${fs.widthMedian}°`, st.bias ? "with θ" : noTheta ? "θ = 0 in this preset" : `without θ (true fields: ${ts.widthMedian}°)`);
    if (st.rev) {
      const cErr = Math.max(...range(k).map(a => angDiff(cen[a], fc.centre[a]))) * DEG;
      const pErr = Math.max(...range(k).map(a => angDiff(fc.peak[a], fc.centre[a]))) * DEG;
      const near = range(k).map(a => range(k).filter(b => b !== a).sort((b, c) => angDiff(fc.centre[a], fc.centre[b]) - angDiff(fc.centre[a], fc.centre[c])).slice(0, 2));
      const ok = range(k).filter(a => [...nb[a]].sort().join() === [...near[a]].sort().join()).length;
      const yb = range(k).map(a => { let s = 0; for (let t = 0; t < T; t++) s += Y.a[a * T + t]; return s / T; });
      const ybc = R.meanRateFromCode(Wp, ring.v, spec);
      const rErr = Math.max(...range(k).map(a => Math.abs(yb[a] - ybc[a]))) / Math.max(...yb.map(Math.abs));
      stats.set("cen", cErr < 1e-3 ? `${ui.fmt(cErr, 2)}°` : `${cErr.toFixed(2)}°`);
      stats.set("peak", `${pErr.toFixed(2)}°`);
      stats.set("nb", `${ok} of ${k} units`);
      stats.set("rate", rErr);
    } else ["cen", "peak", "nb", "rate"].forEach(key => stats.set(key, "hidden"));
    inputs.replaceChildren(ui.h("span", { class: "ro-psub", text: "inputs used: centres " }), chips(["W", "+φ"]), ...(spec.psi === "l1" ? [ui.h("span", { class: "ro-psub", text: " · neighbours " }), chips(["M", "+unit signs (from W)"]), ui.h("span", { class: "ro-psub", text: " · gain " }), chips(["M"])] : [ui.h("span", { class: "ro-psub", text: " · neighbours, gain " }), chips(["M"])]), ui.h("span", { class: "ro-psub", text: " · mean rate " }), chips(["W", "+β", "+v"]),
      ui.h("span", { class: "ro-psub", text: " · predicted fields " }), chips(["W", "M", ...(st.bias && !noTheta ? ["+θ"] : []), "+ψ, λ", "+probe codes"]));
  }
  ctx.onParams(q => { read(q); draw(); });
  window.addEventListener("palettechange", () => { if (slot.isConnected && cur) draw(); });
  await draw();
}

// Units on a circle at their W-row centres; each joined to its two most co-active partners (stroke width = the
// normalised co-activation). SVG; colours read at draw time.
function neighbourGraph(el, o) {
  el.classList.add("chart");
  const host = ui.h("div", { class: "ro-graph" }); el.replaceChildren(host);
  let st = null, hl = null;
  function draw(Wd) {
    host.replaceChildren(); if (!st) return;
    const S = Math.min(260, Wd), c = S / 2, Rr = S / 2 - 26;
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
      g.addEventListener("pointermove", ev => ui.showTip(ev.clientX, ev.clientY, ui.tipRows(`unit ${a + 1}`, [{ name: "W-row centre", value: `${(st.cen[a] * 180 / Math.PI).toFixed(1)}°` },
        { name: "two most co-active", value: st.nb[a].map(b => b + 1).join(", ") }, { name: "gain 1/Mₐₐ", value: st.gains[a].toFixed(3) }])));
      g.addEventListener("pointerleave", () => { o.onHover?.(null); ui.hideTip(); });
    }
  }
  const sz = sized(el, draw);
  return { update(s) { st = s; sz.redraw(); }, highlight(a) { hl = a; sz.redraw(); } };
}
