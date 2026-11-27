// The component kit (#kit): every component with fake data. Section authors copy from here. Nothing here is a
// result: the "fields" are hand-made bumps on a ring, not the output of any learning rule.
import * as ui from "./ui.js";
import { heatmap, lineChart, scatter, barChart, tiles, smallMultiples, linkHeatmaps } from "./charts.js";
import { ringPlot } from "./ring.js";
import { circuit } from "./circuit.js";
import { gradientCss } from "./palette.js";
import { DIALS, PARTS } from "./sections.js";

// ---------------------------------------------------------------- fake data (synthetic, for layout only)
const N = 36, K = 6, TAU = 2 * Math.PI;
const theta = Array.from({ length: N }, (_, i) => TAU * i / N);
// inputs: 4 features of the angle (cos, sin, cos 2θ, sin 2θ); X is 4 x N
const X = [theta.map(Math.cos), theta.map(Math.sin), theta.map(t => 0.6 * Math.cos(2 * t)), theta.map(t => 0.6 * Math.sin(2 * t))];
const gram = A => { const n = A[0].length, G = new Float32Array(n * n); for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { let s = 0; for (const r of A) s += r[i] * r[j]; G[i * n + j] = s; } return G; };
const Kmat = gram(X);
// "learned" fields: rectified bumps tiling the ring; sharpness s in [0, 1] interpolates from blurry to sharp
const field = (a, s) => theta.map(t => { const c = Math.cos(t - TAU * a / K); return Math.max(0, (c - (0.15 + 0.55 * s)) / (1 - (0.15 + 0.55 * s))) * (0.55 + 0.45 * s); });
const fieldsAt = s => Array.from({ length: K }, (_, a) => field(a, s));
const outerSum = F => { const G = new Float32Array(N * N); for (const f of F) for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) G[i * N + j] += f[i] * f[j]; return G; };
const scaleTo = (G, ref) => { let a = 0, b = 0; for (let p = 0; p < G.length; p++) { a += G[p] * ref[p]; b += G[p] * G[p]; } const c = b ? a / b : 1; return G.map(v => v * c); };
// circuit weights implied by the fields: W = F Xᵀ / N (K x 4), M = F Fᵀ / N (K x K)
const Wof = F => F.map(f => X.map(r => r.reduce((s, v, i) => s + v * f[i], 0) / N * 4));
const Mof = F => F.map(f => F.map(g => f.reduce((s, v, i) => s + v * g[i], 0) / N * 4));
const objective = s => 1.2 * Math.exp(-4 * s) + 0.18;

export async function init(root, ctx) {
  swatches(ctx.slot("swatches"));
  dialsDemo(ctx.slot("dials"));
  const sel = ui.linked();                     // one neuron selection shared by every linked view below
  linkedMaps(ctx.slot("linked"));
  normalAndRow(ctx);
  hero(ctx.slot("hero"), sel);
  objects(ctx.slot("objects"), sel);
  scrollyDemo(ctx);
  controlsDemo(ctx.slot("controls"), ctx);
  chartsDemo(ctx.slot("charts"));
  multiples(ctx.slot("multiples"));
  zoo(ctx.slot("zoo"));
}

// ---------------------------------------------------------------- colour reference
function swatches(box) {
  const role = [["x", "--c-x", "input x · X · K"], ["y", "--c-y", "activity y · Y · YᵀY"], ["W", "--c-W", "feedforward W (Hebbian)"], ["M", "--c-M", "lateral M (anti-Hebbian)"]];
  const sw = (v, name, note) => ui.h("div", { class: "sw-item" }, ui.h("i", { style: { "--sw": `var(${v})` } }), ui.h("b", { text: name }), ui.h("span", { text: note }));
  const roles = ui.h("div", { class: "sw-table" }, role.map(([k, v, n]) => sw(v, `role ${k}  (${v})`, n)));
  const cats = ui.h("div", { class: "sw-table" }, Array.from({ length: 8 }, (_, i) => sw(`--c-cat-${i}`, `neuron ${i + 1}  (--c-cat-${i})`, i ? "identity, fixed order" : "identity: first neuron / series")));
  const ramps = ui.h("div");
  const ramp = (name, note) => { const r = ui.h("div", { class: "ramp" }); const paint = () => { r.style.background = gradientCss(name); }; paint(); window.addEventListener("palettechange", paint); return ui.h("div", { class: "ramp-row" }, ui.h("span", { html: `<b>${name}</b>` }), r, ui.h("span"), ui.h("span", { class: "mute", text: note })); };
  ramps.append(ramp("div", "signed values: K, W, M, Gram matrices, residuals (always a symmetric range)"), ramp("seq", "non-negative magnitudes: activity ≥ 0, errors"),
    ramp("ink", "non-negative weights |w|, edge strength"), ramp("cyc", "an angle only: preferred position on the ring"));
  box.append(ui.h("div", { class: "side-h", text: "Roles" }), roles, ui.h("div", { class: "side-h", style: { marginTop: "16px" }, text: "Neuron identity (categorical)" }), cats,
    ui.h("div", { class: "side-h", style: { marginTop: "16px" }, text: "Colour maps" }), ramps);
}

// ---------------------------------------------------------------- parts and dials
// The shell builds these on the page (main.js); here they are drawn from the same PARTS and DIALS for reference.
function dialsDemo(box) {
  const p = PARTS.find(q => q.id === "dials");
  const divider = ui.h("div", { class: "part-head kit-part" }, ui.h("span", { class: "part-k", text: p.label }), ui.h("span", { class: "part-t", text: p.title }),
    ui.h("span", { class: "part-dials" }, DIALS.map(d => ui.dialBadge(d.n))), ui.h("p", { class: "part-b", text: p.blurb }));
  const row = d => ui.h("tr", {}, ui.h("td", {}, ui.dialBadge(d.n)), ui.h("td", { text: d.name }), ui.h("td", { text: d.brain }),
    ui.h("td", {}, ui.roleTag(d.role)), ui.h("td", { html: d.sym }), ui.h("td", {}, ui.h("code", { text: `--c-dial-${d.n}`, style: { whiteSpace: "nowrap" } })));
  const table = ui.h("div", { class: "table-scroll" }, ui.h("table", { class: "data" },
    ui.h("thead", {}, ui.h("tr", {}, ["dial", "factorization", "brain", "acts on", "symbol", "token"].map(t => ui.h("th", { text: t })))),
    ui.h("tbody", {}, DIALS.map(row))));
  const kicker = ui.h("header", { class: "sec-head kit-sample" }, ui.h("p", { class: "sec-kicker" }, ui.dialBadge(1), `${DIALS[0].name} · ${DIALS[0].brain}`),
    ui.h("h2", { text: "Homeostasis picks the normalization" }));
  box.append(ui.h("div", { class: "side-h", text: "Part divider with its blurb (written by the shell from PARTS)" }), divider,
    ui.h("div", { class: "side-h", style: { marginTop: "22px" }, text: "The three dials" }), table,
    ui.h("div", { class: "side-h", style: { marginTop: "22px" }, text: "A dial section's kicker (written by the shell)" }), kicker,
    ui.h("div", { class: "kit-code", text: 'ui.dialBadgeHtml(2)  ->  <span class="dial-badge" data-dial="2" role="img" aria-label="dial 2">2</span>\nui.dialBadge(2)      ->  the same, as an element' }));
  ui.renderMath(box);
}

// ---------------------------------------------------------------- heatmaps with hover linking
function linkedMaps(box) {
  const G = scaleTo(outerSum(fieldsAt(1)), Kmat), m = 2.2;
  const a = ui.h("div"), b = ui.h("div"), c = ui.h("div");
  box.append(...[[a, "K", "data similarity K = XᵀX"], [b, "G", "learned Gram YᵀY"], [c, null, "residual K − YᵀY"]].map(([el, role, t]) =>
    ui.h("div", {}, ui.h("div", { class: "chart-title" }, role ? ui.roleTag(role) : null, ui.h("span", { text: t })), el)));
  const opts = { rows: N, cols: N, map: "div", range: [-m, m], size: 250, xlabel: "data point j", ylabel: "data point i" };
  const hk = heatmap(a, { ...opts, values: Kmat, role: "K", zlabel: "$K_{ij}$" });
  const hg = heatmap(b, { ...opts, values: G, role: "G", zlabel: "$(Y^\\top Y)_{ij}$" });
  const hr = heatmap(c, { ...opts, values: Kmat.map((v, p) => v - G[p]), zlabel: "residual" });
  linkHeatmaps([hk, hg, hr]);
}

function normalAndRow(ctx) {
  lineChart(ctx.slot("normal"), { series: [{ name: "objective", x: Array.from({ length: 60 }, (_, i) => i * 10), y: Array.from({ length: 60 }, (_, i) => objective(i / 59)) }],
    xlabel: "training step", ylabel: "objective", height: 200 });
  barChart(ctx.slot("row-a"), { labels: Array.from({ length: 8 }, (_, i) => `λ${ui.sub(i + 1)}`), values: [3.1, 2.2, 1.4, .9, .5, .3, .2, .1], ylabel: "eigenvalue", height: 160 });
  const r = ringPlot(ctx.slot("row-b"), { angles: theta, fields: fieldsAt(0.8), size: 220, colors: "angle" });
  return r;
}

// ---------------------------------------------------------------- the hero layout with a fake run
function hero(box, sel) {
  const L = ui.simLayout({ parent: box, side: 300 });
  const cview = ui.h("div"); L.view.append(ui.h("div", { class: "chart-title" }, ui.h("span", { text: "The circuit" }), ui.roleTag("x"), ui.h("span", { class: "mute", text: "→" }), ui.roleTag("W"), ui.h("span", { class: "mute", text: "→" }), ui.roleTag("y"), ui.h("span", { class: "mute", text: "with lateral" }), ui.roleTag("M", "−M")), cview);
  let s = 0;
  const F0 = fieldsAt(0);
  const circ = circuit(cview, { nIn: 4, nOut: K, W: Wof(F0), M: Mof(F0), y: F0.map(f => f[0]), x: X.map(r => r[0]), height: 300, wmax: 1.1, mmax: 0.9,
    nodeColors: Array.from({ length: K }, (_, a) => `--c-cat-${a}`), onHover: hit => sel.set(hit?.kind === "y" ? hit.i : null, circ) });
  sel.on((a, src) => { if (src !== circ) circ.highlight(a == null ? null : { kind: "y", i: a }); });
  // the three dials in their order, each with its badge; one setting unavailable, with its reason
  const dials = ui.h("div", { class: "u-controls" });
  const dialLabel = n => `${DIALS[n - 1].name} <span class="mute">· ${DIALS[n - 1].brain}</span>`;
  ui.dial({ parent: dials, label: dialLabel(1), symbol: ui.dialBadgeHtml(1), value: "pca", options: [{ value: "pca", label: "decay", note: "$\\Delta M \\propto yy^\\top - M$ ($p = 2$)" }, { value: "white", label: "whitening", note: "$\\Delta M \\propto yy^\\top - I$ ($p = 1$)" }, { value: "p15", label: "$p = 1.5$" }] });
  ui.dial({ parent: dials, label: dialLabel(2), symbol: ui.dialBadgeHtml(2), value: "nn", options: [{ value: "lin", label: "linear", note: "linear neurons" }, { value: "nn", label: "rectified", note: "rectified neurons, that is nonnegative factors" }, { value: "sp", label: "sparse", note: "linear neurons with an $\\ell_1$ activity cost" }] });
  ui.dial({ parent: dials, label: dialLabel(3), symbol: ui.dialBadgeHtml(3), value: "geo", options: [{ value: "geo", label: "geometric", note: "$K = X^\\top X$" }, { value: "shift", label: "shifted", note: "$K - \\alpha\\,\\mathbf{1}\\mathbf{1}^\\top$" }, { value: "pred", label: "predictive", disabled: true, reason: "not offered with this activity constraint (fake reason)" }] });
  L.side.append(dials);
  const st = ui.stats({ parent: L.side, items: [{ key: "obj", label: "objective", fmt: v => ui.fmtFixed(v, 3) }, { key: "gram", label: "Gram error", fmt: v => ui.fmtPct(v, 1) },
    { key: "w", label: "‖W‖", role: "W", fmt: v => ui.fmtFixed(v, 2) }, { key: "m", label: "‖M‖", role: "M", fmt: v => ui.fmtFixed(v, 2) }] });
  // linked views underneath
  const ringBox = ui.h("div"), lineBox = ui.h("div");
  L.below.append(ui.h("div", {}, ui.h("div", { class: "chart-title", text: "Receptive fields on the ring" }), ringBox),
    ui.h("div", {}, ui.h("div", { class: "chart-title", text: "Objective" }), lineBox));
  const ring = ringPlot(ringBox, { angles: theta, fields: F0, size: 260, range: 1, colors: Array.from({ length: K }, (_, a) => `--c-cat-${a}`), onHover: a => sel.set(a, ring) });
  sel.on((a, src) => { if (src !== ring) ring.highlight(a); });
  const xs = [], ys = [];
  const lc = lineChart(lineBox, { series: [{ name: "objective", x: xs, y: ys }], xrange: [0, 1], yrange: [0, 1.5], xlabel: "time (fake units)", height: 230 });
  const norm = A => Math.sqrt(A.flat().reduce((t, v) => t + v * v, 0));
  const draw = s2 => {
    const F = fieldsAt(s2), W = Wof(F), M = Mof(F);
    circ.update({ W, M, y: F.map(f => f[4]) });
    ring.update({ fields: F });
    st.update({ obj: objective(s2), gram: 0.6 * Math.exp(-3 * s2) + 0.04, w: norm(W), m: norm(M) });
  };
  const tp = ui.transport({ parent: L.side, watch: box.closest("figure"), speeds: [1, 3], replay: true, timeFmt: t => `t = ${ui.fmtFixed(t, 2)}`,
    onTick: k => { s = Math.min(1, s + 0.004 * k); draw(s); xs.push(s); ys.push(objective(s)); if (xs.length % 4 === 0) lc.update({ series: [{ name: "objective", x: xs.slice(), y: ys.slice() }] }); lc.setCursor(s); return { t: s, done: s >= 1, doneLabel: "end of replay" }; },
    onSeek: f => { draw(f.t); lc.setCursor(f.t); },
    onReset: () => { s = 0; xs.length = 0; ys.length = 0; lc.update({ series: [{ name: "objective", x: [], y: [] }] }); draw(0); return { t: 0 }; } });
  tp.reset();
}

// ---------------------------------------------------------------- circuit + ring + tiles, one selection
function objects(box, sel) {
  const F = fieldsAt(0.9), cols = Array.from({ length: K }, (_, a) => `--c-cat-${a}`);
  const top = ui.h("div", { class: "chart-row" }), cBox = ui.h("div", { style: { flex: "1 1 360px", minWidth: "0" } }), rBox = ui.h("div", { style: { flex: "0 1 280px" } });
  top.append(ui.h("div", { style: { flex: "1 1 360px", minWidth: "0" } }, ui.h("div", { class: "chart-title", text: "Circuit (edge colour = sign)" }), cBox),
    ui.h("div", { style: { flex: "0 1 280px" } }, ui.h("div", { class: "chart-title", text: "Fields fₐ on the ring" }), rBox));
  const tBox = ui.h("div", { style: { marginTop: "18px" } });
  box.append(top, ui.h("div", { class: "chart-title", style: { marginTop: "14px" }, text: "Rank-one tiles fₐfₐᵀ, their sum, and the target K" }), tBox);
  const lg = ui.legend({ parent: box, items: [{ label: "input x", color: "--c-x", shape: "input" }, { label: "neuron y", color: "--c-y", shape: "ring" },
    { label: "positive weight", color: "--c-div-7", shape: "line" }, { label: "negative weight", color: "--c-div-1", shape: "line" }, { label: "neuron identity", color: "--c-cat-0", shape: "tile" }] });
  lg.el.style.marginTop = "14px";
  // a signed W for contrast: subtract the mean
  const W = Wof(F).map(r => r.map(v => v - 0.15)), M = Mof(F);
  const c = circuit(cBox, { nIn: 4, nOut: K, W, M, height: 240, nodeColors: cols, onHover: hit => sel.set(hit?.kind === "y" ? hit.i : null, c) });
  const r = ringPlot(rBox, { angles: theta, fields: F, size: 260, colors: cols, prefs: F.map((_, a) => TAU * a / K), onHover: a => sel.set(a, r) });
  const t = tiles(tBox, { factors: F, colors: cols, target: Kmat, tile: 56, onHover: a => sel.set(a, t) });
  sel.on((a, src) => { if (src !== c) c.highlight(a == null ? null : { kind: "y", i: a }); if (src !== r) r.highlight(a); t.highlight(a); });
}

// ---------------------------------------------------------------- scrolly
function scrollyDemo(ctx) {
  const F = fieldsAt(1), G = scaleTo(outerSum(F), Kmat), f1 = F[0], one = outerSum([f1]);
  const hm = heatmap(ctx.slot("scrolly"), { values: Kmat, rows: N, cols: N, map: "div", range: [-2.2, 2.2], size: 420, zlabel: "value" });
  const title = ctx.slot("scrolly-title");
  const steps = [["The data's similarity matrix K.", Kmat], ["One neuron's rank-one tile f₁f₁ᵀ.", one.map(v => v * 2.2)], ["The sum of six tiles, YᵀY.", G], ["The residual K − YᵀY.", Kmat.map((v, p) => v - G[p])]];
  ui.scrolly(ctx.$("#kit-scrolly-demo"), { onStep: i => { title.textContent = steps[i][0]; hm.update({ values: steps[i][1] }); } });
}

// ---------------------------------------------------------------- controls
function controlsDemo(box, ctx) {
  const out = ui.h("div", { class: "kit-code", text: "change a control" });
  const say = (k, v) => { out.textContent = `${k}: ${typeof v === "number" ? ui.fmt(v) : v}`; };
  // URL state: read once with a default, write on change, re-apply when the URL changes from outside
  const psi = ui.dial({ label: "factor shape", symbol: "$\\psi$", value: ctx.param("psi", "nn"), onChange: v => { say("dial", v); ctx.setParams({ psi: v === "nn" ? null : v }); },
    options: [{ value: "lin", label: "linear", note: "linear neurons" }, { value: "nn", label: "rectified", note: "$y = [\\,\\cdot\\,]_+$" }, { value: "sp", label: "sparse", disabled: true, reason: "not offered here (fake reason)" }] });
  ctx.onParams(p => psi.set(p.get("psi") ?? "nn"));
  const col = (title, ...kids) => ui.h("div", { class: "kit-col" }, ui.h("div", { class: "side-h", text: title }), ...kids);
  box.append(
    col("dial (its value is kept in the URL: #kit?kit.psi=lin)", psi.el),
    col("segmented", ui.segmented({ label: "normalization", options: [{ value: "m", label: "decay" }, { value: "i", label: "whitening" }], value: "m", onChange: v => say("segmented", v) }).el),
    col("slider", ui.slider({ label: "exponent $p$", min: 1, max: 3, step: 0.05, value: 2, marks: [{ value: 1, label: "whitening" }, { value: 2, label: "decay" }, { value: 3, label: "3" }], onInput: v => say("p", v) }).el,
      ui.slider({ label: "learning rate $\\eta$", min: 1e-4, max: 1e-1, log: true, value: 1e-2, onInput: v => say("eta", v) }).el),
    col("select and toggle", ui.select({ label: "dataset", options: ["ring", "grid", "trajectory"], value: "ring", onChange: v => say("select", v) }).el,
      ui.toggle({ label: "show residual", value: true, onChange: v => say("toggle", v) }).el),
    col("chips (tours)", ui.chips({ items: [{ id: "a", label: "whitening", note: "$p = 1$: the output spectrum is flat." }, { id: "b", label: "decay", note: "$p = 2$: the top eigenvalues are kept." }], active: "b", onPick: it => say("chip", it.id) }).el),
    col("stat tiles", ui.stats({ items: [{ key: "a", label: "objective" }, { key: "b", label: "W row norm", role: "W" }, { key: "c", label: "M diagonal", role: "M" }, { key: "d", label: "Gram error", fmt: v => ui.fmtPct(v, 1) }] }), out),
    col("legend and colour bar", ui.legend({ items: [{ label: "input x", color: "--c-x", shape: "input" }, { label: "neuron y", color: "--c-y", shape: "ring" }, { label: "W edge", color: "--c-W", shape: "line" }, { label: "M edge", color: "--c-M", shape: "dash" }] }).el,
      ui.colorbar({ map: "div", range: [-1, 1], label: "$W_{aj}$" }).el),
  );
  const tiles0 = box.querySelector(".u-stats");
  if (tiles0) { const st = { a: 0.214, b: 1.02, c: 0.87, d: 0.031 }; tiles0.querySelectorAll(".u-stat-v").forEach((v, i) => { v.textContent = ui.fmt(Object.values(st)[i]); }); }
}

// ---------------------------------------------------------------- charts
function chartsDemo(box) {
  const col = (title, el) => ui.h("div", {}, ui.h("div", { class: "side-h", text: title }), el);
  const a = ui.h("div"), b = ui.h("div"), c = ui.h("div"), d = ui.h("div"), e = ui.h("div");
  box.append(col("heatmap, sequential", a), col("line chart with reference line and cursor", b), col("scatter", c), col("bars", d), col("ring plot (cyclic colour by angle)", e));
  const act = new Float32Array(K * N); fieldsAt(1).forEach((f, a2) => f.forEach((v, i) => { act[a2 * N + i] = v; }));
  heatmap(a, { values: act, rows: K, cols: N, map: "seq", range: [0, 1], size: 300, square: false, cellH: 14, xlabel: "data point", ylabel: "neuron", zlabel: "activity $y_a$", rowLabels: Array.from({ length: K }, (_, i) => `y${ui.sub(i + 1)}`) });
  const lam = [3, 2, 1.2, .7, .4, .25, .15, .1];
  const lc = lineChart(b, { series: [{ name: "learned s", x: lam, y: lam.map(l => l * (0.9 + 0.2 * Math.sin(l * 3))), points: true }, { name: "s = λ^(p−1)", x: lam, y: lam, dash: true }],
    xlog: true, ylog: true, xlabel: "input eigenvalue λ", ylabel: "output eigenvalue s", height: 220, refs: [{ x: 1, label: "λ = 1" }] });
  lc.setCursor(0.5);
  scatter(c, { x: theta.map(Math.cos), y: theta.map(Math.sin), value: theta, map: "cyc", range: [0, TAU], equal: true, height: 220, xlabel: "x₁", ylabel: "x₂" });
  barChart(d, { labels: ["PCA", "white", "NSM", "sparse"], series: [{ name: "circuit", values: [0.21, 0.18, 0.33, 0.29] }, { name: "iterate", values: [0.2, 0.19, 0.31, 0.3] }], ylabel: "objective", height: 200 });
  ringPlot(e, { angles: theta, fields: fieldsAt(0.6), size: 240, colors: "angle" });
}

// ---------------------------------------------------------------- small multiples
function multiples(box) {
  const items = [
    { t: "linear", f: [0, 1, 2, 3].map(k => theta.map(th => Math.cos((k >> 1) + 1 === 1 ? th + (k & 1) * Math.PI / 2 : 2 * th + (k & 1) * Math.PI / 2))) },
    { t: "sparse", f: [0, 1, 2, 3].map(k => theta.map(th => { const v = Math.cos(th - k * Math.PI / 2); return Math.abs(v) > 0.6 ? v : 0; })) },
    { t: "rectified", f: [0, 1, 2, 3].map(k => theta.map(th => 0.5 + 0.5 * Math.cos(th - k * Math.PI / 2))) },
    { t: "rectified sparse", f: [0, 1, 2, 3].map(k => field(k * 1.5, 0.9)) },
  ];
  smallMultiples(box, { items, minWidth: 210, title: it => it.t, sub: () => "4 neurons, fake fields",
    render: (b, it) => ringPlot(b, { angles: theta, fields: it.f, size: 210, range: 1, angleTicks: false }), shared: "All four panels share one radial scale (|response| = 1 at the outer guide)." });
}

// ---------------------------------------------------------------- zoo
function zoo(box) {
  // dial rows in dial order, keyed by the badge: 1 normalization, 2 factor shape, 3 the matrix
  const B = ui.dialBadgeHtml, rows = (a, b, c) => [{ k: B(1), v: a }, { k: B(2), v: b }, { k: B(3), v: c }];
  const cards = [
    { id: "kit-zoo-pca", title: "PCA subspace", dials: rows("decay", "linear", "geometric"), objective: "$\\max\\, \\operatorname{tr}(Y^\\top Y K)$", rule: "$\\Delta W \\propto yx^\\top - W$", readout: "$W^\\top M^{-1} W$", s: 0.2, colors: "cat" },
    { id: "kit-zoo-white", title: "Whitening", dials: rows("whitening", "linear", "geometric"), objective: "$Y^\\top Y \\to$ flat", rule: "$\\Delta M \\propto yy^\\top - I$", readout: "$W^\\top W$", s: 0.4, colors: "cat" },
    { id: "kit-zoo-nsm", title: "Manifold tiling", dials: rows("decay", "rectified", "shifted"), objective: "NSM", rule: "$y = [Wx - My]_+$", readout: "circular mean of $W_a$", s: 0.9, colors: "angle", status: "replay" },
    { id: "kit-zoo-sparse", title: "Sparse factors", dials: rows("decay", "sparse", "geometric"), objective: "$+\\lambda\\lVert Y\\rVert_1$", rule: "threshold $\\lambda$", readout: "—", s: 0.7, colors: "cat" },
  ];
  for (const c of cards) ui.zooCard({ ...c, parent: box, href: "#kit-objects", thumb: el => ringPlot(el, { angles: theta, fields: fieldsAt(c.s).slice(0, 4), size: 150, angleTicks: false, showData: false, colors: c.colors === "angle" ? "angle" : undefined }) });
}
