// The component kit (#kit): every component with fake data. Section authors copy from here. Nothing here is a
// result: the "fields" are hand-made bumps on a ring and the "images" sums of hand-made bars, not the output of any
// learning rule. The kit also runs the shell's self-tests (the resolver gate and the routing cases): each prints a
// table and logs a console error on any failure, so "zero console errors" covers them.
import * as ui from "./ui.js";
import { heatmap, lineChart, scatter, barChart, tiles, smallMultiples, linkHeatmaps, factorPic } from "./charts.js";
import { ringPlot } from "./ring.js";
import { circuit } from "./circuit.js";
import { sketch, fiGlyph } from "./sketch.js";
import { eqbox, resolve, STATES } from "./eqbox.js";
import { gradientCss } from "./palette.js";
import { DIALS, PARTS, PAGES, SECTIONS } from "./sections.js";
import { resolveHash, mergeLinkQuery, navTree } from "./main.js";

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
// the bars toy: six patterns (three horizontal, three vertical bars on a 6 x 6 grid) and 16 images, each a sum of
// two or three bars at amounts between 0.5 and 1 (a fixed seed), so X = A Y exactly
const rng = (s => () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 2 ** 32; })(7);
const A = Array.from({ length: 36 }, (_, p) => { const r = Math.floor(p / 6), c = p % 6; return [r === 1, r === 3, r === 4 ? 0 : r === 5, c === 1, c === 3, c === 5].map(Number); });
const Yc = Array.from({ length: 6 }, () => new Array(16).fill(0));
for (let t = 0; t < 16; t++) { const n = 2 + (rng() < 0.4); const pick = new Set(); while (pick.size < n) pick.add(Math.floor(rng() * 6)); for (const a of pick) Yc[a][t] = +(0.5 + 0.5 * rng()).toFixed(1); }
const Xb = A.map(row => Array.from({ length: 16 }, (_, t) => row.reduce((s, v, a) => s + v * Yc[a][t], 0)));

export async function init(root, ctx) {
  template(ctx.slot("template"));
  dialsDemo(ctx.slot("dials"));
  sketches(ctx.slot("sketch"), ctx.slot("pipes"));
  eqPlay(ctx.slot("eqbox-play"));
  eqCases(ctx.slot("eqbox"));
  railDemo(ctx.slot("rail"), ctx);
  factorDemo(ctx);
  routingTests(ctx.slot("routing"));
  pagesDemo(ctx.slot("pages"));
  swatches(ctx.slot("swatches"));
  const sel = ui.linked();                     // one neuron selection shared by every linked view below
  linkedMaps(ctx.slot("linked"));
  normalAndRow(ctx);
  hero(ctx.slot("hero"), sel);
  objects(ctx.slot("objects"), sel);
  scrollyDemo(ctx);
  controlsDemo(ctx.slot("controls"), ctx);
  chartsDemo(ctx.slot("charts"));
  multiples(ctx.slot("multiples"));
  await eqTests(ctx.slot("eq-tests"));
}
const col = (title, ...kids) => ui.h("div", { class: "kit-col" }, ui.h("div", { class: "side-h", html: title }), ...kids);
const code = text => ui.h("div", { class: "kit-code", text });

// ---------------------------------------------------------------- the section template
function template(box) {
  const head = ui.h("header", { class: "sec-head kit-sample" }, ui.h("h2", { text: "How is a factorization computed?" }),
    ui.h("p", { class: "lede", text: "One common way alternates two steps, named by what they hold fixed." }),
    ui.h("p", { class: "sec-uses", html: 'Uses: <a href="#kit-template">the ring</a> (120 stimuli around a circle, 16 inputs with preferred angles); $K$, how alike each pair of inputs is.' }));
  const fig = ui.h("figure", { class: "fig card" }, ui.h("div", { class: "fig-title fig-q", text: "What do the two steps do, one at a time?" }),
    ui.h("div", { class: "fig-sub", text: "Play, or step one move at a time." }), ui.h("div", { class: "fig-placeholder", style: { "--ph-h": "90px" } }, ui.h("div", {}, ui.h("b", { text: "Placeholder" }), "the viewer")),
    ui.h("figcaption", { text: "How to read the figure, in at most two sentences." }));
  const dialQ = ui.h("div", { class: "fig-title fig-q", html: `${ui.dialBadgeHtml(2)} What does the neuron's response curve choose?` });
  box.append(head, fig, ui.h("div", { class: "side-h", style: { marginTop: "14px" }, text: "a dials figure's question starts with its badge" }), dialQ,
    code('<header class="sec-head"><h2>Question?</h2><p class="lede">Answer.</p>\n  <p class="sec-uses">Uses: <a href="#…">the ring</a> (…); $K$, how alike each pair of inputs is.</p></header>\n<div class="fig-title fig-q">The figure\'s question?</div>'));
  ui.renderMath(head);
}

// ---------------------------------------------------------------- parts and dials
// The shell builds these on the page (main.js); here they are drawn from the same PARTS and DIALS for reference.
function dialsDemo(box) {
  const p = PARTS.find(q => q.id === "circ");
  const divider = ui.h("div", { class: "part-head kit-part" }, ui.h("span", { class: "part-k", text: p.label }), ui.h("span", { class: "part-t", text: p.title }), ui.h("p", { class: "part-b", text: p.blurb }));
  const row = d => ui.h("tr", {}, ui.h("td", {}, ui.dialBadge(d.n)), ui.h("td", { text: d.name }), ui.h("td", { text: d.brain }),
    ui.h("td", {}, ui.roleTag(d.role)), ui.h("td", { html: d.settings.map(s => s.name).join(", ") }), ui.h("td", {}, ui.h("code", { text: `#${d.anchor}`, style: { whiteSpace: "nowrap" } })));
  const table = ui.h("div", { class: "table-scroll" }, ui.h("table", { class: "data" },
    ui.h("thead", {}, ui.h("tr", {}, ["dial", "name (everywhere)", "physiology (dials cards only)", "acts on", "setting names", "its figure"].map(t => ui.h("th", { text: t })))),
    ui.h("tbody", {}, DIALS.map(row))));
  box.append(ui.h("div", { class: "side-h", text: "Part divider with its blurb (written by the shell from PARTS; no badges)" }), divider,
    ui.h("div", { class: "side-h", style: { marginTop: "22px" }, text: "The three dials (DIALS: n, key, sec, anchor, role, name, brain, sym, settings)" }), table,
    code('ui.dialBadgeHtml(2)  ->  <span class="dial-badge" data-dial="2" role="img" aria-label="dial 2">2</span>\nui.dialBadge(2)      ->  the same, as an element'));
  ui.renderMath(box);
}

// ---------------------------------------------------------------- the network sketch
function sketches(box, pipes) {
  const one = (title, opts) => { const host = ui.h("div", { class: "sk-host" }); sketch(host, opts); return col(title, host, code(`sketch(el, ${JSON.stringify(opts).replace(/"(\w+)":/g, "$1: ")})`)); };
  box.append(
    one("one circuit, M marked (versus)", { kind: "net", nIn: 4, nOut: 3, mark: "M", markLabel: "the preconditioner" }),
    one("dial ① card: the lateral rule", { kind: "net", nIn: 4, nOut: 3, mark: "M", markLabel: "this rule" }),
    one("dial ② card: the response curve", { kind: "net", nIn: 4, nOut: 3, glyph: "rectified", mark: "y" }),
    one("dial ③ card: the adaptive threshold", { kind: "net", nIn: 4, nOut: 3, bias: true, mark: "θ", markLabel: "adaptive threshold" }),
    one("readout: W and M", { kind: "net", nIn: 5, nOut: 4, mark: ["W", "M"], markLabel: "read these" }),
    one("size s, no tiers, x̃ input", { kind: "net", nIn: 3, nOut: 2, input: "x̃", tiers: false, size: "s" }),
    col("fiGlyph(shape): the f-I curves", ui.h("div", { style: { display: "flex", gap: "14px", color: "var(--c-y-text)" }, html: ["linear", "rectified", "sparse", "rectified sparse"].map(s => fiGlyph(s)).join("") })),
  );
  // pipelines (the cookbook's wiring), with one compact equation line under each circuit stage
  const p1 = ui.h("div"), p2 = ui.h("div");
  // dashed "offline": not learned by a local rule; solid "block": learned by a local rule, not the page's circuit;
  // the stage variables z, u are not drawn on the arrows (edgeSymbols: true would draw them)
  const s1 = sketch(p1, { kind: "pipe", stages: [{ kind: "data", label: "movie" }, { kind: "offline", label: "delay lines, centring", note: "wiring, not learned" },
    { kind: "circuit", name: "whitening ×2", dials: { 1: "whitening", 2: "linear", 3: "geometric" } }, { kind: "block", label: "associator", note: "Hebbian; future and past at one synapse" },
    { kind: "circuit", name: "PCA", dials: { 1: "decay", 2: "linear", 3: "geometric" } }], edges: ["frames", "windows", "z", "u"], mark: 3 });
  const s2 = sketch(p2, { kind: "pipe", stages: [{ kind: "data", label: "recordings" }, { kind: "circuit", name: "whitening", dials: { 1: "whitening", 2: "linear", 3: "geometric" } },
    { kind: "circuit", name: "rectified", dials: { 1: "decay", 2: "rectified", 3: "geometric" } }], edges: ["x", "z"] });
  const st1 = [null, null, { norm: "whitening", shape: "linear", matrix: "geometric" }, null, { norm: "decay", shape: "linear", matrix: "geometric" }];
  s1.slots.forEach((sl, i) => sl && eqbox(sl, { mode: "compact", state: { settings: st1[i] } }));
  const st2 = [null, { norm: "whitening", shape: "linear", matrix: "geometric" }, { norm: "decay", shape: "rectified", matrix: "geometric" }];
  s2.slots.forEach((sl, i) => sl && eqbox(sl, { mode: "compact", state: { settings: st2[i] } }));
  pipes.append(ui.h("div", { class: "kit-grid" }, col("a pipeline: a dashed stage (not learned), a learned block (the associator, marked)", p1), col("two circuit stages (composition)", p2)),
    code('const s = sketch(el, {kind: "pipe", stages: [...], edges: [...], mark: 3});   // stage kinds: data, offline (dashed), block, circuit\ns.slots.forEach(slot => slot && eqbox(slot, {mode: "compact", state: {settings: {...}}}));'));
}

// ---------------------------------------------------------------- the equation box
const PRESET_IDS = Object.keys(STATES);
function eqPlay(box) {
  const host = ui.h("div", { style: { maxWidth: "360px" } });
  const st = { state: "ring.geometric.nonneg.decay", mode: "circuit", mark: [], online: false, exact: false, compare: false };
  const b = eqbox(host, st);
  const call = code("");
  const show = () => { b.set(st); call.textContent = `eqbox(el, ${JSON.stringify(st)})`; };
  const stateSel = ui.select({ label: "state", value: st.state, options: [...PRESET_IDS, "kmeans", "blank 1 (gauss.signed.p2_0)", "blank 2 (ring.geometric.signed.decay)", "blank 3 (ring.geometric.nonneg.decay)", "not.a.preset"],
    onChange: v => { const m = /^blank (\d) \((.+)\)$/.exec(v); st.state = m ? { blank: +m[1], base: m[2] } : v; if (m) st.mark = [+m[1]]; show(); } });
  const modeSeg = ui.segmented({ label: "mode", value: "circuit", options: ["circuit", "compare", "rest", "compact", "kmeans"], onChange: v => { st.mode = v; show(); } });
  const markSeg = ui.segmented({ label: "mark", value: "none", options: ["none", "1", "2", "3", "changed", "inference", "learning", "fit"],
    onChange: v => { st.mark = v === "none" ? [] : v === "changed" ? "changed" : /^\d$/.test(v) ? [+v] : [v]; show(); } });
  const onl = ui.toggle({ label: "online (one sample)", value: false, onChange: v => { st.online = v; show(); } });
  const exa = ui.toggle({ label: "exact (dropdown forms)", value: false, onChange: v => { st.exact = v; show(); } });
  const cmp = ui.toggle({ label: "compare: true (least-squares rows)", value: false, onChange: v => { st.compare = v; show(); } });
  box.append(ui.h("div", { class: "kit-grid" }, ui.h("div", { class: "kit-col" }, stateSel.el, modeSeg.el, markSeg.el, onl.el, exa.el, cmp.el), ui.h("div", { class: "kit-col" }, host)), call);
  show();
}
function eqCases(box) {
  const cases = [
    ["alternate: k-means, inference marked", { state: "kmeans", mode: "kmeans", mark: ["inference"] }],
    ["hero step 1 (Network): tier labels only", { state: "ring.geometric.nonneg.decay", mode: "compare", reveal: ["tiers"] }],
    ["hero step 2 (Inference)", { state: "ring.geometric.nonneg.decay", mode: "compare", reveal: ["tiers", "inference"], mark: ["inference"] }],
    ["hero step 3 (Learning)", { state: "ring.geometric.nonneg.decay", mode: "compare", reveal: ["tiers", "inference", "learning"], mark: ["learning"] }],
    ["hero step 4 (What it fits)", { state: "ring.geometric.nonneg.decay", mode: "circuit", reveal: ["tiers", "inference", "learning", "fit"], mark: ["fit"] }],
    ["hero All: two dials changed", { state: "ring.shifted.nonneg_l1.decay", mode: "circuit", mark: "changed" }],
    ["dials ① card: the blank", { state: { blank: 1, base: "gauss.signed.p2_0" }, mark: [1] }],
    ["dials ② card: the blank", { state: { blank: 2, base: "ring.geometric.signed.decay" }, mark: [2] }],
    ["dials ③ card: the blank", { state: { blank: 3, base: "ring.geometric.nonneg.decay" }, mark: [3] }],
    ["versus: learning marked", { state: "ring.geometric.signed.decay", mode: "circuit", mark: ["learning"] }],
    ["readout: rest (end of learning)", { state: "ring.geometric.nonneg.decay", mode: "rest" }],
    ["compare: true (on request only; the hero no longer passes it)", { state: "ring.geometric.nonneg.decay", mode: "compare", compare: true, mark: ["learning"] }],
    ["exact: true (for a dropdown)", { state: "ring.shifted.nonneg_l1.decay", exact: true }],
    ["the replay", { state: "gauss.signed.whiten_rho1" }],
    ["a p-family state (not local)", { state: "gauss.signed.p1_25", mark: [1] }],
    ["online: one sample", { state: "ring.shifted.nonneg.decay", online: true, mark: [3] }],
    ["predictive (features computed offline)", { state: "rotation.predictive.nonneg.decay", mark: [3] }],
  ];
  for (const [t, o] of cases) { const host = ui.h("div"); eqbox(host, o); box.append(col(t, host, code(`eqbox(el, ${JSON.stringify(o)})`))); }
  const cmp = ui.h("div", { style: { display: "grid", gap: "6px" } });
  for (const s of [{ norm: "decay", shape: "linear", matrix: "geometric" }, { norm: "whitening", shape: "linear", matrix: "geometric" }, { norm: "decay", shape: "rectified sparse", matrix: "shifted" }]) {
    const host = ui.h("div"); eqbox(host, { mode: "compact", state: { settings: s } }); cmp.append(host);
  }
  box.append(col("compact: one line per circuit stage (cookbook)", cmp, code('eqbox(el, {mode: "compact", state: {settings: {norm, shape, matrix}}})')));
}

// ---------------------------------------------------------------- the resolver gate
// Expected meanings, written by hand from MATH.md 0.4 and 4 and the blueprint's header table. inc: substrings of the
// plain TeX (resolve().text); exc: substrings that must be absent.
const UNC = "of the second moment (uncentred)", OUT = "features computed outside the circuit";
const PLIN = (p, nm) => ({ name: nm, qual: `${UNC}; not a local rule`, nonlocal: true, inc: { learning: ["M^{p-1}", "not local"], fit: ["\\tfrac{p-1}{2p}"] }, exc: { fit: ["Y^\\top Y"] } });
const EXPECT = [
  ["gauss.signed.p1_0", { name: "PCA whitening", qual: UNC, inc: { learning: ["\\langle yy^\\top\\rangle-I"], fit: ["subject to", "\\preceq I"] }, exc: { fit: ["Y^\\top Y"] } }],
  ["gauss.signed.p1_25", PLIN(1.25, "Between PCA and whitening (p = 1.25)")],
  ["gauss.signed.p1_5", PLIN(1.5, "Between PCA and whitening (p = 1.5)")],
  ["gauss.signed.p1_75", PLIN(1.75, "Between PCA and whitening (p = 1.75)")],
  ["gauss.signed.p2_0", { name: "Principal subspace (PCA)", qual: UNC, qualIn: "box", inc: { learning: ["\\langle yy^\\top\\rangle-M"], fit: ["\\lVert K-Y^\\top Y\\rVert^2"] }, exc: { fit: ["Y\\ge0", "T^{-2}"] } }],
  ["gauss.signed.p2_25", PLIN(2.25, "Sharpened PCA (p = 2.25)")],
  ["gauss.signed.p2_5", PLIN(2.5, "Sharpened PCA (p = 2.5)")],
  ["gauss.signed.p2_75", PLIN(2.75, "Sharpened PCA (p = 2.75)")],
  ["gauss.signed.p3_0", PLIN(3, "Sharpened PCA (p = 3)")],
  ["ring.geometric.signed.p1_5", PLIN(1.5, "Between PCA and whitening (p = 1.5)")],
  ["ring.geometric.signed.p3", PLIN(3, "Sharpened PCA (p = 3)")],
  ["gauss.signed.whiten_rho1", { name: "PCA whitening with equal rates", qual: "this run fails: a recording", replay: true, inc: { learning: ["-I"] } }],
  ["ring.geometric.signed.decay", { name: "Principal subspace (PCA)", changed: [], inc: { compact: ["the plain circuit"] } }],
  ["ring.geometric.signed.whiten", { name: "PCA whitening", qual: UNC, changed: [1] }],
  ["ring.geometric.nonneg.decay", { name: "Symmetric NMF of the input similarities", qual: "not NMF of the data", changed: [2], inc: { inference: ["\\arg\\min_{y\\ge0}"], fit: ["K-Y^\\top Y", "subject to", "Y\\ge0"] } }],
  ["ring.geometric.nonneg_l1.decay", { name: "Symmetric NMF of the input similarities, with an activity cost", inc: { inference: ["\\lambda\\mathbf 1^\\top y"], fit: ["with an activity cost", "Y\\ge0"] }, exc: { fit: ["\\lambda"] } }],
  ["ring.geometric.l1.decay", { name: "Similarity fit with an activity cost", inc: { inference: ["\\lambda\\lVert y\\rVert_1"], fit: ["with an activity cost"] }, exc: { fit: ["Y\\ge0", "\\lambda"] } }],
  ["ring.shifted.signed.decay", { name: "Principal subspace of the shifted similarity", changed: [3], inc: { inference: ["-\\theta"], learning: ["\\Delta\\theta\\propto\\alpha\\,\\langle y\\rangle-\\theta"], fit: ["K-Y^\\top Y", "with the shifted table"] }, exc: { fit: ["\\alpha"] } }],
  ["ring.shifted.nonneg.decay", { name: "Symmetric NMF of the shifted similarity", qual: "a nonnegative fit; negative targets cannot be met", changed: [2, 3], inc: { inference: ["x-\\theta"], learning: ["\\Delta\\theta\\propto\\alpha\\,\\langle y\\rangle-\\theta"], fit: ["with the shifted table", "Y\\ge0"] } }],
  ["ring.shifted.nonneg_l1.decay", { name: "Symmetric NMF of the shifted similarity, with an activity cost", changed: [2, 3], inc: { fit: ["with the shifted table", "with an activity cost"] } }],
  ["rotation.predictive.nonneg.decay", { name: "Symmetric NMF of the predictive similarity", qual: OUT, changed: [2, 3], inc: { inference: ["\\tilde x"], learning: ["y\\tilde x^\\top"], fit: ["K-Y^\\top Y", "\\tilde x"] }, exc: { fit: ["cGG"] } }],
  ["rotation.predictive.signed.decay", { name: "Canonical-correlation (CCA) subspace of past scores", qual: OUT, changed: [3], exc: { fit: ["Y\\ge0"] } }],
  ["rotation.shuffled.nonneg.decay", { name: "Symmetric NMF of a shuffled predictive similarity (control)", qual: OUT }],
  ["rotation.increments.nonneg.decay", { name: "Symmetric NMF of the increments' similarities (control)", qual: "", changed: [2], inc: { fit: ["K-Y^\\top Y"] }, exc: { inference: ["\\tilde x"], fit: ["GG"] } }],
  // the two-dial change, the blanks, online, the settings form, k-means and the generic entry
  [{ blank: 1, base: "gauss.signed.p2_0" }, { name: "The term set by normalization", inc: { learning: ["\\langle yy^\\top\\rangle-[1]"], fit: ["[1]"] } }],
  [{ blank: 2, base: "ring.geometric.signed.decay" }, { name: "The term set by factor shape", inc: { inference: ["+[2]"], fit: ["[2]"] } }],
  [{ blank: 3, base: "ring.geometric.nonneg.decay" }, { name: "The term set by the similarity table", inc: { fit: ["[3]-Y^\\top Y", "Y\\ge0"], learning: ["\\langle yy^\\top\\rangle-M"] } }],
  [["ring.shifted.nonneg.decay", { online: true }], { name: "Symmetric NMF of the shifted similarity", inc: { learning: ["yx^\\top-W", "yy^\\top-M", "\\alpha\\,y-\\theta"] }, exc: { learning: ["\\langle"] } }],
  [{ settings: { norm: "whitening", shape: "linear", matrix: "geometric" }, dataset: "ring" }, { id: "ring.geometric.signed.whiten", name: "PCA whitening" }],
  [{ settings: { norm: "decay", shape: "rectified", matrix: "predictive" } }, { id: "rotation.predictive.nonneg.decay", inc: { compact: ["y\\ge0", "\\tilde x"] } }],
  ["kmeans", { kind: "kmeans", name: "k-means (Lloyd's algorithm)", inc: { inference: ["\\lVert x-Ay\\rVert^2", "\\arg\\min_{y\\in\\{e_1,\\dots,e_k\\}}"], learning: ["the mean of its points", "an empty group keeps its centre"], fit: ["\\lVert X-AY\\rVert^2"] } }],
  // the exact forms (exact: true, for dropdowns): coefficients, the cost's λ, the tables as formulas, dormant units
  [["ring.shifted.nonneg_l1.decay", { exact: true }], { inc: { inference: ["over live units"], fit: ["\\tfrac14T^{-2}", "K-\\alpha\\mathbf 1\\mathbf 1^\\top", "\\lambda\\langle\\mathbf 1^\\top y\\rangle", "Y\\ge0"] } }],
  [["rotation.predictive.nonneg.decay", { exact: true }], { inc: { fit: ["cGG^\\top"] } }],
  [["gauss.signed.p2_0", { exact: true }], { inc: { fit: ["\\tfrac14T^{-2}\\lVert K-Y^\\top Y\\rVert^2"] }, exc: { inference: ["over live units"] } }],
  [["ring.geometric.signed.p1_5", { online: true }], { inc: { compact: ["yy^\\top-M^{p-1}", "not local"] }, exc: { compact: ["\\langle"] } }],
  ["not.a.preset", { kind: "unavailable" }],
];
// no constants or prefactors in the default forms of any preset (decision E5): checked for every id below
const NO_CONST = ["\\beta", "\\gamma", "\\eta", "T^{-2}", "T^2", "cGG", "\\mathbf 1\\mathbf 1^\\top", "\\lambda\\langle"];
async function eqTests(box) {
  const rows = [], fails = [];
  const check = (what, ok, got, want) => { rows.push([what, ok, got, want]); if (!ok) fails.push(what); };
  // 1. coverage: the table against the manifest
  try {
    const r = await fetch("data/presets.json", { cache: "no-cache" }), man = await r.json();
    const ids = new Set(man.states.map(s => s.id));
    for (const s of man.states) {
      const t = STATES[s.id];
      check(`${s.id}: in the table`, !!t, t ? "yes" : "missing", "yes");
      if (!t) continue;
      const same = JSON.stringify(t.dials) === JSON.stringify({ matrix: s.dials.matrix, constraint: s.dials.constraint, penalty: s.dials.penalty })
        && t.spec.p === s.spec.p && t.spec.alpha === s.spec.alpha && t.spec.lam === s.spec.lam && t.status === s.status && t.dataset === s.dataset;
      check(`${s.id}: dials, spec, status as the manifest writes them`, same, JSON.stringify({ ...t.dials, ...t.spec, status: t.status }), JSON.stringify({ ...s.dials, p: s.spec.p, alpha: s.spec.alpha, lam: s.spec.lam, status: s.status }));
      const res = resolve(s.id);
      check(`${s.id}: resolves to a named state`, res.kind === "circuit" && !!res.name, res.name, "a name");
    }
    for (const id of Object.keys(STATES)) check(`${id}: in the manifest`, ids.has(id), ids.has(id) ? "yes" : "not in presets.json", "yes");
  } catch (e) { check("data/presets.json loads", false, String(e), "loads"); }
  // 2. meaning
  for (const [state, want] of EXPECT) {
    const [st, opt] = Array.isArray(state) ? state : [state, {}];
    const r = resolve(st, opt), label = (typeof st === "string" ? st : JSON.stringify(st)) + (opt.online ? " (online)" : "") + (opt.exact ? " (exact)" : "");
    if (want.kind) check(`${label}: kind`, r.kind === want.kind, r.kind, want.kind);
    if (want.id) check(`${label}: id`, r.id === want.id, r.id, want.id);
    if (want.name) check(`${label}: header`, r.name === want.name, r.name, want.name);
    if (want.qual !== undefined) check(`${label}: qualifier`, r.qualifier === want.qual, r.qualifier || "—", want.qual || "—");
    if (want.qualIn) check(`${label}: qualifier shown in`, r.qualifierIn === want.qualIn, r.qualifierIn, want.qualIn);
    if (want.replay) check(`${label}: replay`, r.replay === true, String(r.replay), "true");
    if (want.nonlocal) check(`${label}: nonlocal`, r.nonlocal === true, String(r.nonlocal), "true");
    if (want.changed) check(`${label}: dials changed from the plain circuit`, JSON.stringify(r.changed) === JSON.stringify(want.changed), JSON.stringify(r.changed), JSON.stringify(want.changed));
    for (const [f, subs] of Object.entries(want.inc || {})) for (const s of subs) check(`${label}: ${f} has ${s}`, (r.text[f] || "").includes(s), r.text[f], s);
    for (const [f, subs] of Object.entries(want.exc || {})) for (const s of subs) check(`${label}: ${f} lacks ${s}`, !(r.text[f] || "").includes(s), r.text[f], "not " + s);
  }
  for (const id of PRESET_IDS) {
    const t = resolve(id).text, all = [t.inference, t.learning, t.fit, t.compact].join(" ");
    const hit = NO_CONST.filter(c => all.includes(c));
    check(`${id}: no constants in the default forms`, !hit.length, hit.join(", ") || "none", "none");
  }
  report(box, "resolver", rows, fails);
}
function report(box, what, rows, fails) {
  const sum = ui.h("p", { class: "kit-sum" + (fails.length ? " fail" : " pass"), id: `kit-${what}-summary`, text: fails.length ? `${what}: ${fails.length} of ${rows.length} checks FAIL` : `${what}: all ${rows.length} checks pass` });
  const tbl = ui.h("div", { class: "table-scroll kit-tests" }, ui.h("table", { class: "data" }, ui.h("thead", {}, ui.h("tr", {}, ["", "check", "got", "expected"].map(t => ui.h("th", { text: t })))),
    ui.h("tbody", {}, rows.map(([w, ok, got, want]) => ui.h("tr", { class: ok ? "" : "fail" }, ui.h("td", { text: ok ? "✓" : "✗" }), ui.h("td", { text: w }), ui.h("td", {}, ui.h("code", { text: String(got ?? "") })), ui.h("td", {}, ui.h("code", { text: String(want ?? "") })))))));
  const det = ui.h("details", { class: "kit-test-details" }, ui.h("summary", { text: "every check" }), tbl);
  if (fails.length) det.open = true;
  box.replaceChildren(sum, det);
  if (fails.length) console.error(`kit ${what} tests failed:`, fails);
}

// ---------------------------------------------------------------- the context rail with step chips (a fake stepped figure)
function railDemo(box, ctx) {
  const L = ui.simLayout({ parent: box, side: 260, sideFirst: true });
  const skHost = ui.h("div", { class: "sk-host" }), eqHost = ui.h("div");
  L.side.append(skHost, eqHost);
  const sk = sketch(skHost, { kind: "net", nIn: 4, nOut: 3 });
  const bx = eqbox(eqHost, { state: "ring.geometric.nonneg.decay", mode: "compare", reveal: ["tiers"] });
  const items = [
    { id: "net", label: "Network", text: "Four inputs x (squares) drive three neurons y (circles) through W; the arcs are M." },
    { id: "infer", label: "Inference", text: "With the weights fixed, each sample gets one settled response, a column of $Y$." },
    { id: "learn", label: "Learning", text: "Now the synapses change: W follows the average of activity times input, M that of activity times activity." },
    { id: "fit", label: "What it fits", text: "Each row of $Y$ is one factor and adds one rank-one tile." },
    { id: "all", label: "All" },
  ];
  const view = ui.h("div"); L.view.append(view);
  factorPic(view, { M: { values: Xb, label: "data X", sub: "36 pixels × 16 images", role: "x", map: "seq" }, L: { values: A, label: "patterns A", sub: "36 × 6", role: "W", map: "seq" },
    R: { values: Yc, label: "codes Y", sub: "6 × 16", role: "y", map: "seq" }, op: "=", maxPx: 160 });
  const g2 = ui.h("div", { class: "kit-ghosted" }, ui.h("div", { class: "chart-title", text: "added at step 2" }), ui.h("div", { class: "fig-placeholder", style: { "--ph-h": "90px" } }, ui.h("div", { text: "a view for inference" })));
  const g3 = ui.h("div", { class: "kit-ghosted" }, ui.h("div", { class: "chart-title", text: "added at step 3" }), ui.h("div", { class: "fig-placeholder", style: { "--ph-h": "90px" } }, ui.h("div", { text: "a learning curve" })));
  L.below.append(g2, g3);
  const show = id => {
    const k = items.findIndex(x => x.id === id), cmp = k <= 2;
    sk.update({ mark: id === "infer" ? "y" : id === "learn" ? ["W", "M"] : null, markLabel: id === "infer" ? "settles" : id === "learn" ? "change" : "" });
    bx.set({ mode: cmp ? "compare" : "circuit", reveal: ["tiers", "inference", "learning", "fit", "name"].slice(0, id === "all" ? 5 : k + 1), mark: id === "infer" ? ["inference"] : id === "learn" ? ["learning"] : id === "fit" ? ["fit"] : id === "all" ? "changed" : [] });
  };
  const st = ui.steps({ items, value: ctx.param("step", "net"), onChange: id => { show(id); ctx.setParams({ step: id === "net" ? null : id }); },
    onInvalid: () => ctx.setParams({ step: null }, { keepAnchor: true }) });
  box.prepend(st.el);
  st.ghost(g2, "infer"); st.ghost(g3, "learn");
  show(st.get());
  ctx.onParams(q => { st.set(q.get("step") ?? "net"); show(st.get()); });
  box.append(code('const L = ui.simLayout({parent, side: 260, sideFirst: true});   // L.side: sketch, eqbox, controls; L.lead: the hero\'s drawing\nconst st = ui.steps({parent, items, value: ctx.param("step", "net"), onChange: id => { show(id); ctx.setParams({step: id === "net" ? null : id}); }});\nst.ghost(slotEl, "learn");   // a cumulative slot: no space and nothing shown until step "learn"\n// (st.ghost(slotEl, "learn", {reserve: true}) keeps its place, with a ghost label, at >= 900 px: rarely wanted)\n// #kit?kit.step=learn opens at step 3'));
}

// ---------------------------------------------------------------- the factorization picture
function factorDemo(ctx) {
  const out = ctx.slot("factor-sel");
  const fp = factorPic(ctx.slot("factor"), {
    M: { values: Xb, label: "data X", sub: "36 pixels × 16 images", role: "x", map: "seq", range: [0, 2] },
    L: { values: A, label: "patterns A", sub: "36 × 6", role: "W", map: "seq", range: [0, 1] },
    R: { values: Yc, label: "codes Y", sub: "6 × 16", role: "y", map: "seq", range: [0, 1] },
    op: "=", layer: true, onSelect: s => { out.textContent = `selection: ${JSON.stringify(s)}`; },
  });
  fp.select({ sample: 0 });
  out.textContent = "selection: {\"sample\":0} (set silently with fp.select)";
  // K ≈ YᵀY: 7 bumps on 36 points
  const F = fieldsAt(0.8), Y = F.map(f => Float32Array.from(f));
  factorPic(ctx.slot("factor-sym"), { M: { values: scaleTo(outerSum(F), Kmat), rows: N, cols: N, label: "similarity K", sub: "36 × 36", role: "K", map: "div" },
    L: { label: "Yᵀ", sub: "36 × 6", role: "y" }, R: { values: Y, label: "Y", sub: "6 × 36", role: "y", map: "seq" }, sym: true, maxPx: 150, layer: false });
  const r = factorPic(ctx.slot("factor-r"), { R: { values: Y, label: "the table Y", sub: "6 neurons × 36 stimuli", role: "y", map: "seq" }, show: ["R"], maxPx: 240 });
  r.select({ sample: 9 });
}

// ---------------------------------------------------------------- routing tests (the shell's own functions)
const PRESENT = new Set(["hero-fig-main", "hero-deriv-tiles", "dials-fig-norm", "dials-deriv-fi", "readout-deriv-signed", "more-trust", "cookbook", "cookbook-dynamics"]);
const SYN = [PAGES[0], { id: "inference", file: "inference.html", nav: "What the activity computes", title: "A second page", sections: [{ id: "settle", nav: "Settling", part: "x" }], parts: [{ id: "x", label: "Part I", title: "Settling" }] }];
const SYN_OLD = { "zoo-solve": "inference.html#settle-fig?settle.step=two" };
function routingTests(box) {
  const rows = [], fails = [];
  const run = (hash, { present = PRESENT, pages, old } = {}) => {
    const raw = hash.replace(/^#/, ""), qi = raw.indexOf("?");
    const r = resolveHash(qi < 0 ? raw : raw.slice(0, qi), new URLSearchParams(qi < 0 ? "" : raw.slice(qi + 1)), { exists: id => present.has(id), ...(pages ? { pages } : {}), ...(old ? { oldAnchors: old } : {}) });
    return (r.file ? r.file : "") + "#" + (r.anchor || "") + (r.params.toString() ? "?" + r.params.toString() : "");
  };
  const eq = (what, got, want) => { const ok = got === want; rows.push([what, ok, got, want]); if (!ok) fails.push(what); };
  // old anchors (direct loads), with and without a query
  eq("#rankone", run("#rankone"), "#hero-fig-main?hero.step=fit");
  eq("#rankone-fig-tiles with a hero preset", run("#rankone-fig-tiles?hero.preset=ring.geometric.signed.decay"), "#hero-fig-main?hero.preset=ring.geometric.signed.decay&hero.step=fit");
  eq("alias wins for its own key, other keys kept", run("#rankone?hero.step=learn&hero.seed=2&versus.step=plain"), "#hero-fig-main?hero.step=fit&hero.seed=2&versus.step=plain");
  eq("#rankone-deriv-identity", run("#rankone-deriv-identity"), "#hero-deriv-tiles");
  eq("#intro-fig-schematic once it is gone", run("#intro-fig-schematic"), "#hero-fig-main?hero.step=all");
  eq("#intro-fig-schematic while it still exists", run("#intro-fig-schematic", { present: new Set([...PRESENT, "intro-fig-schematic"]) }), "#intro-fig-schematic");
  eq("#intro-thesis", run("#intro-thesis"), "#intro");
  eq("#homeo with an old key", run("#homeo?homeo.p=1.5"), "#dials-fig-norm");
  eq("#homeo-fig-cloud", run("#homeo-fig-cloud"), "#dials-fig-norm");
  eq("#homeo-deriv-target", run("#homeo-deriv-target"), "#dials-deriv-spectrum");
  eq("#homeo-locality-note", run("#homeo-locality-note"), "#dials-deriv-locality");
  eq("#homeo-fig-stability", run("#homeo-fig-stability"), "#dials-deriv-stability");
  eq("#homeo-fig-lookup", run("#homeo-fig-lookup"), "#versus-fig-table");
  eq("#nonlin with its seed key", run("#nonlin?nonlin.seed=3"), "#dials-fig-shape");
  eq("#nonlin-deriv-shape", run("#nonlin-deriv-shape"), "#dials-deriv");
  eq("#nonlin-fi", run("#nonlin-fi"), "#dials-deriv-fi");
  eq("#nonlin-tiling", run("#nonlin-tiling"), "#dials-deriv-width");
  eq("an unlisted nonlin id: its successor", run("#nonlin-fig-gone"), "#dials");
  eq("#similarity with its input key", run("#similarity?similarity.input=pred"), "#dials-fig-matrix");
  eq("#similarity-fig-predictive", run("#similarity-fig-predictive"), "#cookbook-dynamics");
  eq("#similarity-deriv-shift", run("#similarity-deriv-shift"), "#dials-deriv-shift");
  eq("#similarity-deriv-predictive", run("#similarity-deriv-predictive"), "#cookbook-deriv-dynamics");
  eq("#readout-fig-twins", run("#readout-fig-twins"), "#readout-deriv-signed");
  eq("#zoo-grid", run("#zoo-grid"), "#cookbook");
  eq("#zoo-fail", run("#zoo-fail"), "#more-trust");
  eq("#more-deriv-aux", run("#more-deriv-aux"), "#more");
  eq("an unknown id keeps its anchor (lands on its section later)", run("#versus-deriv-online"), "#versus-deriv-online");
  // retired keys
  eq("intro keys dropped", run("#intro?intro.m=whiten&intro.c=nonneg&intro.p=shifted"), "#intro");
  eq("rankone keys dropped", run("#hero?rankone.a=3&rankone.on=1&rankone.n=2"), "#hero");
  eq("readout keys dropped, trev=1 -> step=data", run("#readout?readout.sgr=whiten&readout.sgi=2&readout.sgrev=1&readout.tc=nns&readout.trev=1"), "#readout?readout.step=data");
  eq("versus code=nonneg -> rectified", run("#versus?versus.code=nonneg"), "#versus?versus.step=rectified");
  eq("versus code=signed, brk=none -> linear", run("#versus?versus.code=signed&versus.brk=none"), "#versus?versus.step=linear");
  eq("versus any plain -> plain", run("#versus?versus.code=nonneg&versus.brk=plain"), "#versus?versus.step=plain");
  eq("old and new key together: the new wins", run("#versus?versus.code=nonneg&versus.step=linear"), "#versus?versus.step=linear");
  // the hero's two models
  eq("a zoo card's link, default preset: opens at All", run("#hero?hero.preset=ring.geometric.nonneg.decay"), "#hero?hero.preset=ring.geometric.nonneg.decay&hero.step=all");
  eq("an old hero link with only a seed: All", run("#hero?hero.seed=2"), "#hero?hero.seed=2&hero.step=all");
  eq("an old hero link with only a mode: All", run("#hero-fig-main?hero.mode=online"), "#hero-fig-main?hero.mode=online&hero.step=all");
  eq("round trip: a preset at Network stays at Network", run("#hero?hero.preset=ring.geometric.signed.whiten&hero.step=net"), "#hero?hero.preset=ring.geometric.signed.whiten&hero.step=net");
  eq("a bad step value is left for the section to correct", run("#hero?hero.step=bogus"), "#hero?hero.step=bogus");
  // in-page links
  const cur = new URLSearchParams("hero.preset=ring.geometric.signed.whiten&hero.step=all&versus.step=plain");
  eq("in-page link without ?: carries all state", mergeLinkQuery("#dials-deriv-fi", cur), "#dials-deriv-fi?hero.preset=ring.geometric.signed.whiten&hero.step=all&versus.step=plain");
  eq("in-page link with ?: sets only its sections", mergeLinkQuery("#hero?hero.step=fit", cur), "#hero?versus.step=plain&hero.step=fit");
  eq("in-page link with a dials preset link", mergeLinkQuery("#hero?hero.step=all&hero.preset=ring.shifted.nonneg.decay", cur), "#hero?versus.step=plain&hero.step=all&hero.preset=ring.shifted.nonneg.decay");
  // a second page
  eq("a file#id alias to a second page", run("#zoo-solve?hero.seed=1", { pages: SYN, old: SYN_OLD }), "inference.html#settle-fig?hero.seed=1&settle.step=two&hero.step=all");
  eq("an id of a section on the second page", run("#settle-fig", { pages: SYN }), "inference.html#settle-fig");
  eq("this page's own file is not a second page", run("#zoo-grid", { pages: SYN, old: { "zoo-grid": "index.html#cookbook" } }), "#cookbook");
  report(box, "routing", rows, fails);
}
function pagesDemo(box) {
  const sheet = (pages, title) => {
    const ol = ui.h("ol"); ol.append(...navTree(pages, pages[0]));
    const nav = ui.h("nav", { class: "secnav-sheet kit-sheet", "aria-label": title }, ol);
    nav.addEventListener("click", e => { if (e.target.closest("a")) e.preventDefault(); });
    return col(title, nav);
  };
  box.append(sheet(SYN, "two pages: the Pages list shows"), sheet([PAGES[0]], "one page (today): the Pages list is hidden"));
}

// ---------------------------------------------------------------- colour reference
function swatches(box) {
  const role = [["x", "--c-x", "input x · X · K"], ["y", "--c-y", "activity y · codes Y · YᵀY"], ["W", "--c-W", "feedforward W (Hebbian) · patterns A"], ["M", "--c-M", "lateral M (anti-Hebbian) · AᵀA"]];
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
  return ringPlot(ctx.slot("row-b"), { angles: theta, fields: fieldsAt(0.8), size: 220, colors: "angle" });
}

// ---------------------------------------------------------------- the default sim layout with a fake run
function hero(box, sel) {
  const L = ui.simLayout({ parent: box, side: 300 });
  const cview = ui.h("div"); L.view.append(ui.h("div", { class: "chart-title" }, ui.h("span", { text: "The circuit" }), ui.roleTag("x"), ui.h("span", { class: "mute", text: "→" }), ui.roleTag("W"), ui.h("span", { class: "mute", text: "→" }), ui.roleTag("y"), ui.h("span", { class: "mute", text: "with lateral" }), ui.roleTag("M", "−M")), cview);
  let s = 0;
  const F0 = fieldsAt(0);
  const circ = circuit(cview, { nIn: 4, nOut: K, W: Wof(F0), M: Mof(F0), y: F0.map(f => f[0]), x: X.map(r => r[0]), height: 300, wmax: 1.1, mmax: 0.9,
    nodeColors: Array.from({ length: K }, (_, a) => `--c-cat-${a}`), onHover: hit => sel.set(hit?.kind === "y" ? hit.i : null, circ) });
  sel.on((a, src) => { if (src !== circ) circ.highlight(a == null ? null : { kind: "y", i: a }); });
  // the three dials in their order, each with its badge (the hero's dial controls are one of the badge's places)
  const dials = ui.h("div", { class: "u-controls" });
  const dialLabel = n => DIALS[n - 1].name;   // the dial's one name, with its badge as the symbol (decision E2)
  ui.dial({ parent: dials, label: dialLabel(1), symbol: ui.dialBadgeHtml(1), value: "pca", options: [{ value: "pca", label: "decay", note: "$\\Delta M \\propto yy^\\top - M$ ($p = 2$)" }, { value: "white", label: "whitening", note: "$\\Delta M \\propto yy^\\top - I$ ($p = 1$)" }] });
  ui.dial({ parent: dials, label: dialLabel(2), symbol: ui.dialBadgeHtml(2), value: "nn", options: [{ value: "lin", label: "linear", note: "linear neurons" }, { value: "nn", label: "rectified", note: "rectified neurons, that is nonnegative factors" }, { value: "sp", label: "sparse", note: "linear neurons with an $\\ell_1$ activity cost" }] });
  ui.dial({ parent: dials, label: dialLabel(3), symbol: ui.dialBadgeHtml(3), value: "geo", options: [{ value: "geo", label: "geometric", note: "$K = X^\\top X$" }, { value: "shift", label: "shifted", note: "$K - \\alpha\\,\\mathbf{1}\\mathbf{1}^\\top$" }, { value: "pred", label: "predictive", disabled: true, reason: "not offered with this activity constraint (fake reason)" }] });
  L.side.append(dials);
  const st = ui.stats({ parent: L.side, items: [{ key: "obj", label: "objective", fmt: v => ui.fmtFixed(v, 3) }, { key: "gram", label: "Gram error", fmt: v => ui.fmtPct(v, 1) }] });
  const ringBox = ui.h("div"), lineBox = ui.h("div");
  L.below.append(ui.h("div", {}, ui.h("div", { class: "chart-title", text: "Receptive fields on the ring" }), ringBox),
    ui.h("div", {}, ui.h("div", { class: "chart-title", text: "Objective" }), lineBox));
  const ring = ringPlot(ringBox, { angles: theta, fields: F0, size: 260, range: 1, colors: Array.from({ length: K }, (_, a) => `--c-cat-${a}`), onHover: a => sel.set(a, ring) });
  sel.on((a, src) => { if (src !== ring) ring.highlight(a); });
  const xs = [], ys = [];
  const lc = lineChart(lineBox, { series: [{ name: "objective", x: xs, y: ys }], xrange: [0, 1], yrange: [0, 1.5], xlabel: "time (fake units)", height: 230 });
  const draw = s2 => {
    const F = fieldsAt(s2), W = Wof(F), M = Mof(F);
    circ.update({ W, M, y: F.map(f => f[4]) });
    ring.update({ fields: F });
    st.update({ obj: objective(s2), gram: 0.6 * Math.exp(-3 * s2) + 0.04 });
  };
  // onTick(speed, {manual}): manual is true for the step button, so a slow figure can always advance one move per click
  const tp = ui.transport({ parent: L.side, watch: box.closest("figure"), speeds: [1, 3], replay: true, timeFmt: t => `t = ${ui.fmtFixed(t, 2)}`,
    onTick: (k, { manual }) => { s = Math.min(1, s + (manual ? 0.05 : 0.004 * k)); draw(s); xs.push(s); ys.push(objective(s)); if (xs.length % 4 === 0 || manual) lc.update({ series: [{ name: "objective", x: xs.slice(), y: ys.slice() }] }); lc.setCursor(s); return { t: s, done: s >= 1, doneLabel: "end of replay" }; },
    onSeek: f => { draw(f.t); lc.setCursor(f.t); },
    onReset: () => { s = 0; xs.length = 0; ys.length = 0; lc.update({ series: [{ name: "objective", x: [], y: [] }] }); draw(0); return { t: 0 }; } });
  tp.reset();
}

// ---------------------------------------------------------------- circuit + ring + tiles, one selection
function objects(box, sel) {
  const F = fieldsAt(0.9), cols = Array.from({ length: K }, (_, a) => `--c-cat-${a}`);
  const top = ui.h("div", { class: "chart-row" }), cBox = ui.h("div"), rBox = ui.h("div");
  top.append(ui.h("div", { style: { flex: "1 1 360px", minWidth: "0" } }, ui.h("div", { class: "chart-title", text: "Circuit (edge colour = sign)" }), cBox),
    ui.h("div", { style: { flex: "0 1 280px" } }, ui.h("div", { class: "chart-title", text: "Fields fₐ on the ring" }), rBox));
  const tBox = ui.h("div", { style: { marginTop: "18px" } });
  box.append(top, ui.h("div", { class: "chart-title", style: { marginTop: "14px" }, text: "Rank-one tiles fₐfₐᵀ, their sum, and the target K" }), tBox);
  const lg = ui.legend({ parent: box, items: [{ label: "input x", color: "--c-x", shape: "input" }, { label: "neuron y", color: "--c-y", shape: "ring" },
    { label: "positive weight", color: "--c-div-7", shape: "line" }, { label: "negative weight", color: "--c-div-1", shape: "line" }, { label: "neuron identity", color: "--c-cat-0", shape: "tile" }] });
  lg.el.style.marginTop = "14px";
  const W = Wof(F).map(r => r.map(v => v - 0.15)), M = Mof(F);
  const c = circuit(cBox, { nIn: 4, nOut: K, W, M, height: 240, nodeColors: cols, tiers: true, mark: ["W", "M"], markLabel: "these change", onHover: hit => sel.set(hit?.kind === "y" ? hit.i : null, c) });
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
  const out = code("change a control");
  const say = (k, v) => { out.textContent = `${k}: ${typeof v === "number" ? ui.fmt(v) : v}`; };
  // URL state: read once with a default, write on change, re-apply when the URL changes from outside
  const psi = ui.dial({ label: "factor shape", symbol: "$\\psi$", value: ctx.param("psi", "nn"), onChange: v => { say("dial", v); ctx.setParams({ psi: v === "nn" ? null : v }); },
    options: [{ value: "lin", label: "linear", note: "linear neurons" }, { value: "nn", label: "rectified", note: "$y = [\\,\\cdot\\,]_+$" }, { value: "sp", label: "sparse", disabled: true, reason: "not offered here (fake reason)" }] });
  ctx.onParams(p => psi.set(p.get("psi") ?? "nn"));
  box.append(
    col("dial (its value is kept in the URL: #kit?kit.psi=lin)", psi.el),
    col("segmented", ui.segmented({ label: "normalization", options: [{ value: "m", label: "decay" }, { value: "i", label: "whitening" }], value: "m", onChange: v => say("segmented", v) }).el),
    col("slider", ui.slider({ label: "exponent $p$", min: 1, max: 3, step: 0.05, value: 2, marks: [{ value: 1, label: "whitening" }, { value: 2, label: "decay" }, { value: 3, label: "3" }], onInput: v => say("p", v) }).el,
      ui.slider({ label: "learning rate $\\eta$", min: 1e-4, max: 1e-1, log: true, value: 1e-2, onInput: v => say("eta", v) }).el),
    col("select and toggle", ui.select({ label: "dataset", options: ["ring", "grid", "trajectory"], value: "ring", onChange: v => say("select", v) }).el,
      ui.toggle({ label: "show residual", value: true, onChange: v => say("toggle", v) }).el),
    col("chips (tours)", ui.chips({ items: [{ id: "a", label: "whitening", note: "$p = 1$: the output spectrum is flat." }, { id: "b", label: "decay", note: "$p = 2$: the top eigenvalues are kept." }], active: "b", onPick: it => say("chip", it.id) }).el),
    col("stat tiles (at most two per figure)", ui.stats({ items: [{ key: "a", label: "learning residual" }, { key: "b", label: "Gram error", fmt: v => ui.fmtPct(v, 1) }] }), out),
    col("legend and colour bar", ui.legend({ items: [{ label: "input x", color: "--c-x", shape: "input" }, { label: "neuron y", color: "--c-y", shape: "ring" }, { label: "W edge", color: "--c-W", shape: "line" }, { label: "M edge", color: "--c-M", shape: "dash" }] }).el,
      ui.colorbar({ map: "div", range: [-1, 1], label: "$W_{aj}$" }).el),
  );
  const tiles0 = box.querySelector(".u-stats");
  if (tiles0) { const v = [3.2e-9, 0.031]; tiles0.querySelectorAll(".u-stat-v").forEach((e, i) => { e.textContent = i ? ui.fmtPct(v[i], 1) : ui.fmt(v[i]); }); }
}

// ---------------------------------------------------------------- charts
function chartsDemo(box) {
  const a = ui.h("div"), b = ui.h("div"), c = ui.h("div"), d = ui.h("div"), e = ui.h("div"), f = ui.h("div");
  box.append(col("heatmap, sequential", a), col("line chart with reference line and cursor", b), col("line chart, log y, tickValues [1, 1e-5, 1e-10, 1e-15]", f),
    col("scatter", c), col("bars, two series", d), col("ring plot (cyclic colour by angle)", e));
  const act = new Float32Array(K * N); fieldsAt(1).forEach((fa, a2) => fa.forEach((v, i) => { act[a2 * N + i] = v; }));
  heatmap(a, { values: act, rows: K, cols: N, map: "seq", range: [0, 1], size: 300, square: false, cellH: 14, xlabel: "data point", ylabel: "neuron", zlabel: "activity $y_a$", rowLabels: Array.from({ length: K }, (_, i) => `y${ui.sub(i + 1)}`) });
  const lam = [3, 2, 1.2, .7, .4, .25, .15, .1];
  const lc = lineChart(b, { series: [{ name: "learned s", x: lam, y: lam.map(l => l * (0.9 + 0.2 * Math.sin(l * 3))), points: true }, { name: "s = λ^(p−1)", x: lam, y: lam, dash: true }],
    xlog: true, ylog: true, xlabel: "input eigenvalue λ", ylabel: "output eigenvalue s", height: 220, refs: [{ x: 1, label: "λ = 1" }] });
  lc.setCursor(0.5);
  const steps = Array.from({ length: 120 }, (_, i) => i * 5);
  lineChart(f, { series: [{ name: "Gram gap", x: steps, y: steps.map(t => Math.max(1e-16, Math.exp(-t / 16))) }], ylog: true, yrange: [1e-16, 3], tickValues: [1, 1e-5, 1e-10, 1e-15], xlabel: "learning step", ylabel: "gap", height: 200 });
  scatter(c, { x: theta.map(Math.cos), y: theta.map(Math.sin), value: theta, map: "cyc", range: [0, TAU], equal: true, height: 220, xlabel: "x₁", ylabel: "x₂" });
  barChart(d, { labels: ["1", "2", "3", "4"], series: [{ name: "input variance", values: [3, 2, 1.3, 0.8], color: "--c-x" }, { name: "output variance", values: [3, 2, 1.3, 0.8].map(v => v * 0.98), color: "--c-y" }], ylabel: "variance", height: 200 });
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
  smallMultiples(box, { items, minWidth: 210, title: it => `<span style="color: var(--c-y-text); vertical-align: -6px">${fiGlyph(it.t)}</span> ${it.t}`, sub: () => "4 neurons, fake fields",
    render: (b, it) => ringPlot(b, { angles: theta, fields: it.f, size: 210, range: 1, angleTicks: false }), shared: "All four panels share one radial scale (|response| = 1 at the outer guide)." });
}
