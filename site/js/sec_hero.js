// Section "hero" (Can neurons take these two steps?). Contract: site/DESIGN.md (5.1 the rail, 5.3 the equation box,
// 5.4 the step chips and the hero's two state models); design: blueprint 3, section 4 `hero`, and the fix list
// FIXES3 (H1-H7). Maths: docs/MATH.md 0.1, 0.3, 2, 4.
// One wide stepped figure: 1 Network · 2 Inference · 3 Learning · 4 What it fits, then, set apart, "Try the dials"
// (step id "all"). It grows as steps are reached: step 1 is the circuit drawing alone (its parts named in words); the
// rail gains the equation box at step 2 (one tier more per step), the transport at step 3, and at "Try the dials" the
// three dials and "More controls"; the one stat tile sits beside the row it measures. The main area holds the circuit
// drawing (it is the figure's network sketch: tier labels and mark) beside the ring plot, and under them one row: the
// table Y (steps 2-4), with, at step 4, the rank-one tiles under it, each neuron's row of Y times itself, summing to
// YᵀY ≈ K (the tiles are what step 4 factors: a K ≈ Yᵀ × Y picture at one scale drew Y as a hairline).
// Two state models (binding, DESIGN.md 5.4). The tutorial (steps 1-4) is pinned to ring.geometric.nonneg.decay, seed
// 0, batch: steps 1 and 2 show the saved final weights of its fixture; step 3 owns a live run from its random start;
// step 4 shows that run if it has started, else the saved state. The playground ("Try the dials") is the former
// interactive with its own run, preset, seed, mode and dials. Leaving a step pauses the run it showed; neither model
// changes the other. Each model keeps its own stimulus, sweep and hover state, and Space toggles only the transport
// the step shows (none on a step without one).
// One neuron selection (neuron 4 on entry) is shared by the circuit, the ring, the table Y and the tiles.
// URL keys: step (net | infer | learn | fit | all; none = net, or all when a playground key is present), and the
// playground's preset (state id; none = DEFAULT), seed (0-4; online 0-2), mode ("online"). The steps own `step`; a
// preset load writes only the playground's keys (and the current step, explicitly, when a playground key appears).
import * as ui from "./ui.js";
import { heatmap, lineChart, tiles, factorPic } from "./charts.js";
import { ringPlot } from "./ring.js";
import { circuit } from "./circuit.js";
import { catColor } from "./palette.js";
import { DIALS } from "./sections.js";
import { eqbox } from "./eqbox.js";
import * as E from "./engine/index.js";
import * as C from "./sec_hero_catalog.js";

const TAU = 2 * Math.PI;
const SPEEDS = [1, 4, 16];
const SEEDS = [0, 1, 2, 3, 4], ONLINE_SEEDS = 3;   // online runs were validated for seeds 0-2 only
const DEFAULT = "ring.geometric.nonneg.decay";       // the tutorial's preset, and what "Try the dials" opens on
const PLAY_KEYS = ["preset", "seed", "mode"];
const NEURON0 = 3;                                   // neuron 4 is selected on entry
const STEPS = [   // one sentence each, at most 25 words; no constant or stage variable (FIXES3 E5)
  { id: "net", label: "Network", text: "Sixteen inputs drive seven neurons through feedforward weights $\\cW{W}$; through the lateral weights $\\cM{M}$ the neurons inhibit each other." },
  { id: "infer", label: "Inference", text: "For each stimulus the activity settles to a column of $\\cy{Y}$, solving a problem of least squares' form: $\\cW{W}$ in place of $A^\\top$, $\\cM{M}$ of <span class='hero-nw'>$A^\\top A$.</span>" },
  { id: "learn", label: "Learning", text: "From a random start, $\\cW{W}$ tracks the average of activity times input, $\\cM{M}$ of activity times activity: least squares' averages, never solved for <span class='hero-nw'>$A$.</span>" },
  { id: "fit", label: "What it fits", text: "Each neuron's row of $\\cy{Y}$ gives one tile, its outer product; the tiles sum to $\\cy{Y}^\\top\\cy{Y}$, which the two steps fit to <span class='hero-nw'>$\\cK{K}$.</span>" },
  { id: "all", label: "Try the dials", text: 'Each dial sets one ingredient; the box names what the circuit then computes. <a href="#dials">The next section</a> takes each dial alone.' },
];
// the drawing's words, once each, beside the circuit's role symbols (they replace its tier labels)
const GROUP_WORDS = { x: ["inputs"], y: ["neurons"], W: ["feedforward", "weights"], M: ["lateral", "weights"] };
const STEP_IDS = STEPS.map(s => s.id);
const ALL_TIERS = ["tiers", "inference", "learning", "fit", "name"];
const EQ = {   // the equation box per tutorial step: one tier more each time (the comparison with least squares is in
  // the step sentences and the dropdown, not in the box: FIXES3 H4)
  net: { mode: "circuit", reveal: ["tiers"], mark: [] },
  infer: { mode: "circuit", reveal: ["tiers", "inference"], mark: ["inference"] },
  learn: { mode: "circuit", reveal: ["tiers", "inference", "learning"], mark: ["learning"] },
  fit: { mode: "circuit", reveal: ALL_TIERS, mark: ["fit"] },
};
const MARK = { net: ["y", ""], infer: ["y", "settles"], learn: [["M", "W"], "change"], fit: [null, ""], all: [null, ""] };
// While learning, canvases (ring, the table Y, the factorization picture) redraw every frame; the circuit (SVG) and,
// when shown, W and M at most every 100 ms; tiles, maps, line charts and stat tiles every 200 ms; everything on done,
// seek and pause. ui.every aligns these with the transport readout, so DOM changes share frames.
const domDue = ui.every(100), heavyDue = ui.every(200);
const MAX_PTS = 300;           // points per trace drawn (older points are thinned)
const TILE_MAX_T = 200;        // the tile strip is drawn for datasets of at most this many samples (the ring's 120)
const fmtStep = v => ui.fmtInt(v);
const esc = s => String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const flat = rows => { const r = rows.length, c = rows[0].length, out = new Float64Array(r * c); rows.forEach((row, i) => out.set(row, i * c)); return out; };
const signedOf = S => S.spec.psi === "signed" || S.spec.psi === "l1";

export async function init(root, ctx) {
  const slot = ctx.slot("main");
  const fig = ctx.$("#hero-fig-main");
  const capB = ctx.slot("cap"), capB0 = capB.innerHTML, capEl = capB.closest("figcaption");
  const capA = ctx.slot("capa"), capA0 = capA.innerHTML, subEl = ctx.slot("sub"), sub0 = subEl.innerHTML;
  const m = await E.loadManifest();

  // ------------------------------------------------------------------ static per dataset / per state
  const dsCache = new Map(), stCache = new Map();
  async function dsInfo(name) {
    if (dsCache.has(name)) return dsCache.get(name);
    const ds = await m.dataset(name), T = ds.T, d = ds.d, X = ds.X;
    const kind = ds.theta ? "ring" : ds.phase ? "rotation" : "gauss";
    const angles = kind === "ring" ? Array.from(ds.theta) : kind === "rotation" ? Array.from(ds.phase, v => ((v % TAU) + TAU) % TAU) : null;
    const order = Array.from({ length: T }, (_, i) => i);
    if (kind === "rotation") order.sort((a, b) => angles[a] - angles[b]);
    let xmax = 0; for (const v of X.a) xmax = Math.max(xmax, Math.abs(v));
    let eig = null;
    if (kind === "gauss") {   // eigenbasis of the uncentred second moment C = XX'/T, descending
      const Cm = E.linalg.matmulABt(X, X); for (let i = 0; i < Cm.a.length; i++) Cm.a[i] /= T;
      const { w, V } = E.linalg.eigh(Cm), idx = Array.from({ length: d }, (_, i) => d - 1 - i);
      const Vd = new E.Mat(d, d); idx.forEach((src, dst) => { for (let r = 0; r < d; r++) Vd.a[r * d + dst] = V.a[r * d + src]; });
      eig = { w: idx.map(i => w[i]), V: Vd };
    }
    // rotation data: 400 noisy time steps; the ring plot shows each unit's mean response in 10° bins of the phase
    const NB = 36, bin = kind === "rotation" ? angles.map(t => Math.min(NB - 1, Math.floor(t / TAU * NB))) : null;
    const bins = bin ? { n: NB, of: bin, count: bin.reduce((c, b) => (c[b]++, c), new Float64Array(NB)), angles: Array.from({ length: NB }, (_, b) => (b + 0.5) / NB * TAU) } : null;
    const info = { name, ds, X, T, d, kind, angles, order, xmax, eig, bins };
    dsCache.set(name, info);
    return info;
  }
  async function stInfo(id) {
    if (stCache.has(id)) return stCache.get(id);
    const entry = m.state(id), spec = E.circuit.makeSpec(entry.spec), D = await dsInfo(entry.dataset);
    const maxAbs = (rows, skipDiag) => { let s = 0; rows.forEach((r, i) => r.forEach((v, j) => { if (!(skipDiag && i === j)) s = Math.max(s, Math.abs(v)); })); return s; };
    let wmax = 0, mmax = 0, moff = 0, ymax = 0, fmax = 0, final = null;
    if (entry.status === "replay") {
      const rp = await m.replay(id);
      for (const f of rp.frames) { wmax = Math.max(wmax, maxAbs(f.W)); mmax = Math.max(mmax, maxAbs(f.M)); moff = Math.max(moff, maxAbs(f.M, true)); }
      const last = rp.frames[rp.frames.length - 1], Y = E.circuit.infer(E.circuit.stateFromJSON(last), D.X, spec).Y;
      for (const v of Y.a) ymax = Math.max(ymax, Math.abs(v));
      if (D.kind === "gauss") { const F = filtersEig(E.Mat.from(last.W), E.Mat.from(last.M), D); for (const v of F.a) fmax = Math.max(fmax, Math.abs(v)); }
    } else {
      // ranges from the converged state (early frames may clip): the learned weights are what the colours resolve
      const b = (await m.fixture(id)).batch.final;
      final = b;
      wmax = 1.15 * maxAbs(b.W); mmax = 1.15 * maxAbs(b.M); moff = maxAbs(b.M, true);
      ymax = maxAbs(b.Y);
      if (D.kind === "gauss") { const F = filtersEig(E.Mat.from(b.W), E.Mat.from(b.M), D); for (const v of F.a) fmax = Math.max(fmax, Math.abs(v)); }
    }
    let target = null, gmax = 0;
    if (D.kind !== "gauss") {
      const K = E.circuit.targetGram(D.X, spec), T = D.T, o = D.order;
      target = new Float32Array(T * T);
      for (let s = 0; s < T; s++) for (let t = 0; t < T; t++) { const v = K.a[o[s] * T + o[t]]; target[s * T + t] = v; gmax = Math.max(gmax, Math.abs(v)); }
    }
    const info = { id, entry, spec, D, k: entry.k, wmax, mmax, moff: moff || mmax, ymax: ymax || 1, fmax: fmax || 1, target, gmax: gmax || 1, final,
      theory: entry.theory || null, desc: C.describe(id), dials: C.dialsOf(m, id) };
    info.second = secondStat(info);
    stCache.set(id, info);
    return info;
  }
  function filtersEig(W, M, D) {      // (M^-1 W) V: filters in the input's eigenbasis
    const F = E.readouts.filters(W, M);
    return E.linalg.matmul(F, D.eig.V);
  }

  // ------------------------------------------------------------------ layout
  // steps on top; then the rail (equation box, transport, the playground's controls), the circuit (lead), the ring
  // (view) and the row under them (below). Slots for later steps are ghosted (DESIGN.md 5.4).
  slot.replaceChildren();
  slot.classList.add("hero-ready");
  const stepsHost = ui.h("div", { class: "hero-steps" });
  slot.append(stepsHost);
  const L = ui.simLayout({ parent: slot, side: 260, sideFirst: true });
  L.el.classList.add("hero-sim");
  const panel = (cls, ...kids) => ui.h("div", { class: `hero-panel ${cls || ""}` }, ...kids);
  const title = (...kids) => ui.h("div", { class: "chart-title" }, ...kids);

  // the circuit (lead): it is the figure's network sketch
  const circBox = ui.h("div");
  const savedTag = ui.h("span", { class: "hero-saved", text: "saved trained weights" });
  const stimAng = ui.h("b"), stimTag = ui.h("span", { class: "hero-stim" }, stimAng);
  const legendBox = ui.h("div", { class: "hero-legend" });
  const circPanel = panel("hero-circ", circBox, ui.h("div", { class: "hero-cfoot" }, savedTag, stimTag, legendBox));
  L.lead.append(circPanel);
  // the ring plot, or the Gaussian set's filters (view)
  const fieldBox = ui.h("div"), fieldTitle = title(), fieldNote = ui.h("div", { class: "hero-fnote" }), stimCtl = ui.h("div", { class: "hero-stimctl" });
  const fieldPanel = panel("hero-fields", fieldTitle, fieldBox, stimCtl, fieldNote);
  L.view.append(fieldPanel);
  // the row (below): the table Y, the factorization picture and tiles, or the output covariance; then, at "Try the dials", the
  // closed "Weights and learning curves" disclosure
  const rowBox = ui.h("div", { class: "hero-row" });
  const wBox = ui.h("div"), mBox = ui.h("div"), jBox = ui.h("div"), rBox = ui.h("div"), jTitle = title();
  const insideEl = ui.h("details", { class: "hero-inside" }, ui.h("summary", { text: "Weights and learning curves" }),
    ui.h("div", { class: "hero-inside-body" },
      panel("hero-w", title(ui.roleTag("W"), ui.h("span", { text: "feedforward, Hebbian" })), wBox),
      panel("hero-m", title(ui.roleTag("M"), ui.h("span", { text: "lateral, anti-Hebbian" })), mBox),
      panel("hero-jc", jTitle, jBox),
      panel("hero-rc", title(ui.h("span", { text: "Learning residual, log scale" })), rBox)));
  // the rail: the equation box, the two transports (one shown at a time), the playground's controls
  const eqHost = ui.h("div", { class: "hero-eq" });
  const tutTrBox = ui.h("div", { class: "hero-tr" }), playTrBox = ui.h("div", { class: "hero-tr" });
  const trSlot = ui.h("div", { class: "hero-trslot" }, tutTrBox, playTrBox);
  const dialBox = ui.h("div", { class: "hero-dials" });
  const switchBox = ui.h("div", { class: "hero-switch", "aria-live": "polite" });
  const playBox = ui.h("div", { class: "hero-play" }, dialBox, switchBox);
  L.side.append(eqHost, trSlot, playBox);
  // the stat tile ("Try the dials") sits beside the row it measures (how well YᵀY fits K, or its stand-in), not in the rail
  const statBox = ui.h("div", { class: "hero-stat" });
  L.below.append(ui.h("div", { class: "hero-rowwrap" }, rowBox, statBox), insideEl);
  const eq = eqbox(eqHost, { state: DEFAULT, ...EQ.net });

  // ------------------------------------------------------------------ the two state models
  // stim (index in display order), hover (a pointer is choosing the stimulus) and sweep (the stimulus moves around the
  // data by itself) belong to each model: the playground's sweep toggle never stops the tutorial's sweep
  const model = name => ({ name, id: null, info: null, kind: "live", sim: null, rp: null, ri: 0, seed: 0, mode: "batch", tr: null,
    last: null, segs: [], switches: [], offset: 0, tick: 0, played: false, keptFrom: null, stim: 0, hover: false, sweep: !ui.reducedMotion() });
  const tut = model("tut"), play = model("play");
  let step = null, saved = null, wantMode = "batch", token = 0;
  // which frame the views show, and whether a model's run is what they show
  const showing = md => md === play ? step === "all" : step === "learn" || (step === "fit" && tut.fitRun);
  const current = () => step === "all" ? play : tut;
  const frameNow = () => step === "all" ? play.last : showing(tut) ? tut.last : saved;

  // ------------------------------------------------------------------ the playground's dials, in dial order
  // the three dials show no per-setting note: the equation box marks the term each one changes
  const bare = list => list.map(({ note, ...o }) => o);
  const DIAL_OPTS = { penalty: bare(C.PENALTY.filter(o => o.main)), constraint: bare(C.CONSTRAINT), matrix: bare(C.MATRIX.filter(o => o.hero)) };
  const dials = {};
  for (const D of DIALS) {
    dials[D.key] = ui.dial({ parent: dialBox, symbol: ui.dialBadgeHtml(D.n), label: D.name,   // the dial's one name (FIXES3 E2)
      options: DIAL_OPTS[D.key], value: null, onChange: v => pick({ [D.key]: v }) });
  }
  function pick(change) {
    const d = { ...currentDials(), ...change };
    if (d.penalty == null) d.penalty = "decay";
    const cell = C.cellOf(m, d);
    if (cell.state) load(cell.state, { via: "dial" });
  }
  const currentDials = () => play.info?.dials || C.dialsOf(m, DEFAULT);
  const restartFrom = id => { const e = m.state(id); return e.init.kind === "warm" ? `the converged ${C.describe(e.init.source).short}` : "random weights"; };
  function transitionHint(toId) {
    if (!toId || toId === play.id) return "";
    if (play.kind === "live" && play.mode === "batch" && m.warmTransition(play.id, toId)) return "Keeps W, M and θ if this run has converged";
    return `Restarts from ${restartFrom(toId)}`;
  }
  // a dial whose current settings strike some of its options through says why beside it, as the selected option's
  // note (the full reason still shows on pointing at or focusing a struck option)
  const optName = (dial, v) => (dial === "constraint" ? C.CONSTRAINT_BY : dial === "penalty" ? C.PENALTY_BY : C.MATRIX_BY)[v]?.[dial === "constraint" ? "short" : "label"] ?? v;
  function whyStruck(dial, list, now) {
    const value = now[dial], groups = new Map();
    for (const o of list) if (o.disabled) { const r = C.shortReason(o.reason, dial, now); groups.set(r, [...(groups.get(r) || []), optName(dial, o.value)]); }
    if (!groups.size || !list.some(o => o.value === value)) return list;
    const why = `Struck through: ${[...groups].map(([r, names]) => `${names.join(", ")} (${r})`).join("; ")}.`;
    return list.map(o => (o.value === value ? { ...o, note: o.note ? `${o.note} ${why}` : why } : o));
  }
  function refreshDials() {
    const d = { ...currentDials() }, dd = { ...d, penalty: d.penalty ?? "decay" };
    const opts = (dial, list) => whyStruck(dial, list.map(o => {
      const c = C.cellOf(m, { ...dd, [dial]: o.value });
      return { ...o, disabled: !c.state, reason: C.prettyReason(c.reason), title: c.state ? transitionHint(c.state) : "" };
    }), d);
    const heroM = C.MATRIX_BY[d.matrix]?.hero, mainP = C.PENALTY_BY[d.penalty]?.main;
    dials.matrix.setOptions(opts("matrix", DIAL_OPTS.matrix), heroM ? d.matrix : null); if (!heroM) dials.matrix.set(null);
    dials.mextra.setOptions(opts("matrix", C.MATRIX.filter(o => !o.hero)), heroM ? null : d.matrix); if (heroM) dials.mextra.set(null);
    dials.constraint.setOptions(opts("constraint", DIAL_OPTS.constraint), d.constraint);
    dials.penalty.setOptions(opts("penalty", DIAL_OPTS.penalty), mainP ? d.penalty : null); if (!mainP) dials.penalty.set(null);
    dials.pextra.setOptions(opts("penalty", C.PENALTY.filter(o => !o.main)), d.penalty && !mainP ? d.penalty : null); if (mainP || d.penalty == null) dials.pextra.set(null);
  }

  // ------------------------------------------------------------------ more controls
  const seedSel = ui.select({ label: "seed of the random start", options: SEEDS.map(s => ({ value: s, label: String(s) })), value: 0,
    onChange: v => { play.seed = v; load(play.id, { via: "seed", force: true }); } });
  const modeSeg = ui.segmented({ label: "learning", options: [{ value: "batch", label: "batch" }, { value: "online", label: "online" }], value: "batch",
    onChange: v => { wantMode = v; load(play.id, { via: "mode", force: true }); } });
  const modeHelp = ui.h("div", { class: "u-help" });
  const sweepT = ui.toggle({ label: "sweep the stimulus around the data", value: play.sweep, onChange: v => { play.sweep = v; syncStimCtl(); } });
  dials.pextra = ui.dial({ symbol: ui.dialBadgeHtml(1), label: `${DIALS[0].name}: settings that are not local`, options: C.PENALTY.filter(o => !o.main), value: null, onChange: v => pick({ penalty: v }) });
  dials.mextra = ui.dial({ symbol: ui.dialBadgeHtml(3), label: `${DIALS[2].name}: controls and a Gaussian cloud`, options: C.MATRIX.filter(o => !o.hero), value: null, onChange: v => pick({ matrix: v }) });
  dials.pextra.el.classList.add("hero-extra"); dials.mextra.el.classList.add("hero-extra");
  const more = ui.controls({ parent: playBox, advanced: [seedSel, modeSeg, modeHelp, sweepT, dials.pextra, dials.mextra], advancedLabel: "More controls" });
  const moreEl = more.el.querySelector("details.u-adv");

  // ------------------------------------------------------------------ the circuit, and one selection for every view
  const sel = ui.linked(NEURON0);
  const circTip = hit => {
    const f = frameNow(), S = current().info;
    if (!f || !S) return null;
    const D = S.D, k = S.k, s0 = D.order[Math.min(current().stim, D.T - 1)], on = step !== "net";
    if (hit.kind === "x") return ui.tipRows(`input ${hit.i + 1}`, [{ name: "value for this stimulus", value: on ? ui.fmt(D.X.a[hit.i * D.T + s0]) : "–", color: "--c-x", shape: "square" }]);
    let bj = 0, bv = 0; for (let j = 0; j < D.d; j++) { const v = f.W[hit.i * D.d + j]; if (Math.abs(v) > Math.abs(bv)) { bv = v; bj = j; } }
    return ui.tipRows(`neuron ${hit.i + 1}`, [{ name: "response to this stimulus", value: on && f.Y ? ui.fmt(f.Y[hit.i * D.T + s0]) : "–", color: "--c-y", shape: "dot" },
      { name: `largest weight W, from input ${bj + 1}`, value: ui.fmt(bv), color: "--c-W", shape: "line" },
      { name: "self-weight Mₐₐ (gain 1/Mₐₐ when active)", value: ui.fmt(f.M[hit.i * k + hit.i]), color: "--c-M", shape: "line" }]);
  };
  const pickNeuron = hit => { if (hit?.kind === "y") sel.set(hit.i); };
  const circ = circuit(circBox, { nIn: 16, nOut: 7, W: new Float64Array(112), M: new Float64Array(49), height: 260, tiers: true, tooltip: circTip,
    onHover: pickNeuron, onClick: pickNeuron });
  // words beside the role symbols: the drawing keeps its tier gutter (92 px) and the tier labels are hidden (CSS); the
  // circuit rebuilds its SVG on a resize or a new shape, so the words are added again whenever they are missing
  const labelGroups = () => {
    const svg = circBox.querySelector("svg");
    if (!svg || svg.querySelector(".hero-glab")) return;
    for (const t of svg.querySelectorAll("text.c-grp")) {
      const words = GROUP_WORDS[t.textContent];
      if (!words) continue;
      const x = +t.getAttribute("x") - 10, y = +t.getAttribute("y") - (words.length - 1) * 6.5;
      const lab = document.createElementNS("http://www.w3.org/2000/svg", "text");
      lab.setAttribute("class", "hero-glab"); lab.setAttribute("text-anchor", "end");
      words.forEach((w, i) => { const sp = document.createElementNS("http://www.w3.org/2000/svg", "tspan"); sp.setAttribute("x", x); sp.setAttribute("y", y + i * 13); sp.textContent = w; lab.append(sp); });
      svg.append(lab);
    }
  };
  new MutationObserver(labelGroups).observe(circBox, { childList: true, subtree: true });
  labelGroups();
  // the edges' colour is the sign of the stored entry of W or M (the lateral connection itself is −M)
  legendBox.append(ui.legend({ items: [{ label: "W, M > 0", color: "--c-div-7", shape: "line" }, { label: "W, M < 0", color: "--c-div-1", shape: "line" }] }).el);

  let views = null;   // the per-state charts: {key, S, fields, binned, dataColors, cols}
  let row = null;     // the row's charts: {key, mode, fpY, tl, fpG, fpT, cov, mark}
  let ins = null;     // the disclosure's charts {wmap, mmap, jc, rc}; null until opened and after a state change
  sel.on(a => {
    circ.highlight(a == null ? null : { kind: "y", i: a });
    views?.fields?.highlight?.(a);
    rowSelect(a);
    ins?.wmap.mark(a == null ? null : a, null); ins?.mmap.mark(a == null ? null : a, null);
  });

  // ------------------------------------------------------------------ per-state views: the circuit's shape and the fields
  function buildMain(S) {
    const key = S.id;
    if (views?.key === key) return;
    const D = S.D, k = S.k, cols = Array.from({ length: k }, (_, a) => catColor(a));
    views?.fields?.destroy?.();
    dropInside();
    circ.update({ height: 260, nIn: D.d, nOut: k, W: new Float64Array(k * D.d), M: new Float64Array(k * k), nodeColors: cols, xmax: D.xmax, ymax: S.ymax,
      inLabels: D.kind === "ring" ? Array(D.d).fill("") : Array.from({ length: D.d }, (_, i) => (D.kind !== "rotation" ? "x" : D.name === "rotation_geom" ? "p" : "x̃") + ui.sub(i + 1)) });
    const v = { key, S, k, cols, groups: { rows: cols.map((c, a) => ({ start: a, end: a + 1, color: c })) } };
    fieldBox.replaceChildren(); fieldBox.className = ""; fieldTitle.replaceChildren();   // a ring plot leaves its classes
    if (D.kind === "gauss") {
      fieldTitle.append(ui.h("span", { html: "Filters $F=M^{-1}W$ in the input's eigenbasis" }));
      v.fields = heatmap(fieldBox, { values: new Float64Array(k * D.d), rows: k, cols: D.d, map: "div", range: [-S.fmax * 1.05, S.fmax * 1.05], size: 260, square: true,
        groups: { rows: v.groups.rows }, colLabels: D.eig.w.map((w, i) => `e${ui.sub(i + 1)}`), rowLabels: cols.map((_, a) => `y${ui.sub(a + 1)}`),
        xlabel: "input eigendirection", zlabel: "$(FV)_{ai}$",
        tooltip: (a, i, val) => ui.tipRows(`neuron ${a + 1}, eigendirection ${i + 1}`, [{ name: "input variance σ", value: ui.fmt(D.eig.w[i]) }, { name: "filter weight", value: ui.fmt(val) }]),
        onHover: a => { if (a != null) sel.set(a); } });
      v.fields.highlight = a => v.fields.mark(a == null ? null : a, null);
      ui.renderMath(fieldTitle);
    } else {
      const ring = D.kind === "ring";
      const nPts = ring ? D.T : D.bins.n, dataColors = new Array(nPts).fill(null);
      v.dataColors = dataColors;
      v.binned = ring ? null : Array.from({ length: k }, () => new Float64Array(nPts));
      v.fields = ringPlot(fieldBox, { angles: ring ? D.angles : D.bins.angles, fields: Array.from({ length: k }, () => new Float64Array(nPts)), colors: cols, range: S.ymax * 1.02, size: 260,
        signed: signedOf(S), dataColors,
        tooltip: (a, i) => {
          const f = frameNow();
          if (!ring) { setStim(D.order.findIndex(t => D.bins.of[t] === i), true); return ui.tipRows(`neuron ${a + 1}`, [{ name: "rotation phase", value: `${Math.round(D.bins.angles[i] * 180 / Math.PI - 5)}–${Math.round(D.bins.angles[i] * 180 / Math.PI + 5)}°` }, { name: `mean response (${D.bins.count[i]} steps)`, value: ui.fmt(v.binned[a][i]), color: cols[a], shape: "line" }]); }
          setStim(D.order.indexOf(i), true); return ui.tipRows(`neuron ${a + 1}`, [{ name: "stimulus angle", value: `${Math.round(D.angles[i] * 180 / Math.PI)}°` }, { name: "response", value: ui.fmt(f?.Y ? f.Y[a * D.T + i] : NaN), color: cols[a], shape: "line" }]); },
        onHover: a => { if (a != null) sel.set(a); else current().hover = false; }, onClick: a => { if (a != null) sel.set(a); } });
    }
    views = v;
    if (sel.get() == null || sel.get() >= k) sel.set(Math.min(NEURON0, k - 1));
    circ.highlight({ kind: "y", i: sel.get() }); v.fields.highlight?.(sel.get());
    buildStimCtl(S);
  }

  // the stimulus slider (reduced motion, or the sweep turned off): steps 2 onwards, ordered data only
  let stimSlider = null;
  function buildStimCtl(S) {
    stimCtl.replaceChildren(); stimSlider = null;
    if (S.D.kind === "gauss") return;
    stimSlider = ui.slider({ parent: stimCtl, label: S.D.kind === "ring" ? "stimulus" : "time step", min: 0, max: S.D.T - 1, step: 1, value: Math.min(current().stim, S.D.T - 1),
      fmt: i => S.D.kind === "ring" ? `${Math.round(S.D.angles[S.D.order[i]] * 180 / Math.PI)}°` : String(S.D.order[i]), onInput: v => setStim(Math.round(v), false) });
    syncStimCtl();
  }
  function syncStimCtl() { stimCtl.hidden = !stimSlider || current().sweep || step === "net"; }

  // ------------------------------------------------------------------ the row under the views
  // mode "Y": the table Y with the current stimulus's column outlined and a marker at the selected neuron's row;
  // "fit": the same table, and under it what it factors: each neuron's row times itself (its rank-one tile), the
  // tiles summing to YᵀY ≈ K (on data with more than TILE_MAX_T samples, YᵀY ≈ K as two small pictures); "cov": the
  // Gaussian set's output second moment; "none".
  function rowModeFor(S) {
    if (step === "net") return "none";
    if (step === "infer" || step === "learn") return "Y";
    if (S.D.kind === "gauss") return "cov";
    return S.spec.p === 2 ? "fit" : "Y";   // at p ≠ 2 the fitted table is not K ≈ YᵀY, so it is not drawn
  }
  const yRange = S => signedOf(S) ? { map: "div", range: [-S.ymax, S.ymax] } : { map: "seq", range: [0, S.ymax] };
  // the table the fit targets, named in words (no shift constant or prefactor in a label: FIXES3 E5)
  const targetLabel = S => S.spec.alpha ? "K, shifted" : S.D.kind !== "rotation" || S.D.name === "rotation_geom" ? "K"
    : /shuffl/.test(S.id) ? "K, shuffled" : "K, predictive";
  const sampleWord = D => D.kind === "ring" ? "stimuli" : "time steps";
  function buildYTable(S, parent) {
    const D = S.D, k = S.k, T = D.T;
    const host = ui.h("div", { class: "hero-ytab" }), fpEl = ui.h("div"), mark = ui.h("div", { class: "hero-ymark", "aria-hidden": "true" });
    host.append(fpEl, mark); parent.append(host);
    row.fpY = factorPic(fpEl, { R: { values: row.ybuf, rows: k, cols: T, label: "Y", sub: `${k} neurons × ${T} ${sampleWord(D)}${D.kind === "rotation" ? ", by phase" : ""}`, role: "y", ...yRange(S) },
      show: ["R"], maxPx: 720, layer: false, onSelect: s => { if (s?.factor != null) sel.set(s.factor); } });
    row.mark = mark; row.fpEl = fpEl;
    fpEl.addEventListener("pointermove", ev => { const cv = fpEl.querySelector(".fp-cv"); if (!cv) return; const r = cv.getBoundingClientRect(), j = Math.floor((ev.clientX - r.left) / r.width * T); if (j >= 0 && j < T) setStim(j, true); });
    fpEl.addEventListener("pointerleave", () => { current().hover = false; });
    row.ro = new ResizeObserver(() => placeMark()); row.ro.observe(fpEl);
  }
  function buildRow(S) {
    const mode = rowModeFor(S), key = `${S.id}|${mode}`;
    if (row?.key === key) return;
    dropRow();
    const D = S.D, k = S.k, T = D.T;
    row = { key, mode, S, ybuf: new Float64Array(k * T) };
    rowBox.dataset.mode = mode;
    if (mode === "Y") buildYTable(S, rowBox);
    else if (mode === "fit") {
      const host = ui.h("div", { class: "hero-fit" }), tlEl = ui.h("div", { class: "hero-tiles" });
      rowBox.append(host);
      buildYTable(S, host);
      host.append(tlEl);
      if (T <= TILE_MAX_T) {
        row.facs = Array.from({ length: k }, () => new Float64Array(T));
        row.tl = tiles(tlEl, { factors: row.facs, tile: 44, map: "div", range: [-S.gmax, S.gmax], sum: true, target: S.target, targetLabel: targetLabel(S),
          labels: row.facs.map((_, a) => String(a + 1)), colors: views.cols,
          onHover: a => { if (a != null) sel.set(a); }, onClick: a => { if (a != null) sel.set(a); },
          tooltip: a => ui.tipRows(`neuron ${a + 1}'s tile: its row of Y times itself`, [{ name: "share of the trace of YᵀY", value: tileShare(a) }]) });
      } else {
        row.gram = new Float32Array(T * T);
        const gEl = ui.h("div", { class: "hero-pairpic" }), kEl = ui.h("div", { class: "hero-pairpic" }), pic = (el, values, label, role) => factorPic(el, { M: { values, rows: T, cols: T, label, sub: `${T} × ${T}`, role, map: "div", range: [-S.gmax, S.gmax] }, show: ["M"], maxPx: 120, layer: false });
        tlEl.classList.add("hero-pair");
        tlEl.append(gEl, ui.h("span", { class: "tile-op", text: "≈" }), kEl);
        row.fpG = pic(gEl, row.gram, "YᵀY", "G"); row.fpT = pic(kEl, S.target, targetLabel(S), "K");
      }
    } else if (mode === "cov") {
      const tv = S.theory ? Math.max(...S.theory.output_variance) : 1, box = ui.h("div");
      rowBox.append(ui.h("div", { class: "hero-cov" }, title(ui.roleTag("G", "⟨yyᵀ⟩"), ui.h("span", { text: "output second moment" })), box));
      row.cov = heatmap(box, { values: new Float64Array(k * k), rows: k, cols: k, map: "div", range: [-tv * 1.1, tv * 1.1], size: 180, groups: views.groups, xlabel: "neuron", ylabel: "neuron", zlabel: "$\\langle y_ay_b\\rangle$",
        onHover: a => { if (a != null) sel.set(a); } });
    }
    rowSelect(sel.get());
  }
  function dropRow() {
    if (!row) return;
    [row.fpY, row.tl, row.fpG, row.fpT, row.cov].forEach(c => c?.destroy?.());
    row.ro?.disconnect();
    rowBox.replaceChildren(); row = null;
  }
  function tileShare(a) {
    if (!row?.facs) return "–";
    let tot = 0, mine = 0; row.facs.forEach((f, b) => { let s = 0; for (const v of f) s += v * v; tot += s; if (b === a) mine = s; });
    return tot ? ui.fmtPct(mine / tot, 0) : "–";
  }
  function rowSelect(a) {
    if (!row) return;
    row.tl?.highlight(a);
    if (row.cov) row.cov.mark(a == null ? null : a, null);
    if (row.mark) placeMark();
  }
  function placeMark() {
    if (!row?.mark) return;
    const cv = row.fpEl.querySelector(".fp-cv"), a = sel.get();
    if (!cv || a == null || !cv.offsetHeight) { row.mark.hidden = true; return; }
    const k = row.S.k, cr = cv.getBoundingClientRect(), hr = row.mark.parentElement.getBoundingClientRect();   // against the host, whatever the picture's own positioning
    row.mark.hidden = false;
    row.mark.style.top = `${cr.top - hr.top + (a + 0.5) * cr.height / k}px`; row.mark.style.left = `${cr.left - hr.left}px`;
    row.mark.style.setProperty("--sw", views?.cols?.[a] || "var(--fg)");
    row.mark.textContent = String(a + 1);
  }
  // fill the row's Y buffer (display order) from a frame
  function fillY(f) {
    const S = row.S, D = S.D, k = S.k, T = D.T, o = D.order, b = row.ybuf;
    for (let a = 0; a < k; a++) for (let t = 0; t < T; t++) b[a * T + t] = f.Y[a * T + o[t]];
    if (row.facs) row.facs.forEach((r, a) => r.set(b.subarray(a * T, (a + 1) * T)));
  }
  // YᵀY in display order, for the pair of pictures (data with more samples than the tile strip draws)
  function fillGram() {
    const T = row.S.D.T, k = row.S.k, b = row.ybuf, g = row.gram;
    for (let s = 0; s < T; s++) for (let t = s; t < T; t++) { let v = 0; for (let a = 0; a < k; a++) v += b[a * T + s] * b[a * T + t]; g[s * T + t] = v; g[t * T + s] = v; }
  }

  // ------------------------------------------------------------------ the disclosure: W, M and the learning curves ("Try the dials")
  function dropInside() {
    if (ins) [ins.wmap, ins.mmap, ins.jc, ins.rc].forEach(c => c.destroy?.());
    ins = null;
  }
  function buildInside(S) {
    dropInside();
    const D = S.D, k = S.k, groups = views.groups, xl = play.mode === "online" ? "epochs" : "batch steps";
    const wmap = heatmap(wBox, { values: new Float64Array(k * D.d), rows: k, cols: D.d, map: "div", range: [-S.wmax, S.wmax], size: 330, square: true, groups,
      xlabel: D.kind === "ring" ? "input (preferred angle)" : "input", ylabel: "neuron", zlabel: "$W_{aj}$", colorbar: true,
      tooltip: (a, j, val) => ui.tipRows(`W${ui.sub(a + 1)},${ui.sub(j + 1)}: input ${j + 1} → neuron ${a + 1}`, [{ name: "weight", value: ui.fmt(val) }]),
      onHover: a => { if (a != null) sel.set(a); } });
    const mmap = heatmap(mBox, { values: new Float64Array(k * k), rows: k, cols: k, map: "div", range: [-S.mmax, S.mmax], size: 170, square: true, groups,
      xlabel: "neuron", ylabel: "neuron", zlabel: "$M_{ab}$",
      tooltip: (a, b, val) => ui.tipRows(a === b ? `M${ui.sub(a + 1)}${ui.sub(a + 1)}: self-weight (gain 1/M${ui.sub(a + 1)}${ui.sub(a + 1)} when active)` : `M${ui.sub(a + 1)},${ui.sub(b + 1)}: neurons ${a + 1} and ${b + 1}`, [{ name: "weight", value: ui.fmt(val) }]),
      onHover: a => { if (a != null) sel.set(a); } });
    jTitle.replaceChildren(ui.h("span", { text: S.spec.p === 1 ? "Objective J(Y), smooth part (the constraint is tracked separately)" : "Objective J(Y) of the current setting" }));
    const jc = lineChart(jBox, { series: [], height: 150, xlabel: xl, legend: false });
    const rc = lineChart(rBox, { series: [], height: 150, ylog: true, yrange: [3e-5, 30], xlabel: xl, legend: false });
    ins = { wmap, mmap, jc, rc };
    const a = sel.get(); wmap.mark(a, null); mmap.mark(a, null);
  }
  function ensureInside() {
    if (!insideEl.open || step !== "all" || !play.info) return;
    if (!ins) buildInside(play.info);
    if (play.last) { drawMats(play.last); drawCurves(play.last); }
  }
  insideEl.addEventListener("toggle", ensureInside);
  function drawMats(f) {
    if (!ins || step !== "all") return;
    ins.wmap.update({ values: f.W }); ins.mmap.update({ values: f.M });
  }
  function drawCurves(f) {
    if (!ins || step !== "all") return;
    const segs = play.segs;
    const thin = (xs, ys) => { if (xs.length <= MAX_PTS) return [xs, ys]; const st = Math.ceil(xs.length / MAX_PTS), a = [], b = []; for (let i = 0; i < xs.length; i += st) { a.push(xs[i]); b.push(ys[i]); } a.push(xs[xs.length - 1]); b.push(ys[ys.length - 1]); return [a, b]; };
    const ser = key => segs.map((sg, i) => { const [x, y] = thin(sg.x, sg[key]); return { name: i === segs.length - 1 ? C.describe(sg.id).short.replace(/\$/g, "") : `before: ${C.describe(sg.id).short.replace(/\$/g, "")}`, x, y, color: i === segs.length - 1 ? "--fg" : "--mute-2", width: i === segs.length - 1 ? 2 : 1.5 }; });
    const refs = play.switches.map(x => ({ x, label: "warm switch" }));
    ins.jc.update({ series: ser("J"), refs });
    ins.rc.update({ series: ser("lr"), refs: [...(play.mode === "online" ? [] : [{ y: 1e-4, label: "criterion 10⁻⁴" }]), ...refs] });
    ins.jc.setCursor(f.t); ins.rc.setCursor(f.t);
  }

  // ------------------------------------------------------------------ frames and drawing
  function frameOf(s, id, md) {
    return { t: md.offset + s.n, n: s.n, id, W: s.W.a.slice(), M: s.M.a.slice(), theta: s.theta.slice(), Y: s.Y ? s.Y.a.slice() : null,
      J: s.J, lr: s.learnRes, gram: s.gramErr, wv: s.whitenViol };
  }
  function pushTrace(md, f) {
    const sg = md.segs[md.segs.length - 1];
    if (!sg) return;
    if (sg.x.length && f.t <= sg.x[sg.x.length - 1]) return;
    sg.x.push(f.t); sg.J.push(f.J); sg.lr.push(f.lr);
  }
  const matOf = (a, r, c) => new E.Mat(r, c, a);
  let angText = "";
  function drawLight(f, { circuitToo = true } = {}) {
    if (!f || !views) return;
    const S = views.S, D = S.D, k = S.k;
    if (f.id !== S.id) return;
    const stim = Math.min(current().stim, D.T - 1), s = D.order[stim], on = step !== "net";
    if (circuitToo) {
      let x = null, y = null;
      if (on) {
        x = new Float64Array(D.d); y = new Float64Array(k);
        for (let i = 0; i < D.d; i++) x[i] = D.X.a[i * D.T + s];
        if (f.Y) for (let a = 0; a < k; a++) y[a] = f.Y[a * D.T + s];
      }
      circ.update({ W: f.W, M: f.M, x, y, wmax: S.wmax, mmax: S.moff });
      const ang = D.kind === "ring" ? `Stimulus ${Math.round(D.angles[s] * 180 / Math.PI)}°` : D.kind === "rotation" ? `Time step ${s} (phase ${Math.round(D.angles[s] * 180 / Math.PI)}°)` : `Sample ${s}`;
      if (ang !== angText) { angText = ang; stimAng.textContent = ang; }
      if (stimSlider && +stimSlider.get?.() !== stim) stimSlider.set?.(stim, { silent: true });
    }
    // fields
    if (D.kind === "gauss") views.fields.update({ values: filtersEig(matOf(f.W, k, D.d), matOf(f.M, k, k), D).a });
    else if (f.Y) {
      let fields = Array.from({ length: k }, (_, a) => f.Y.subarray(a * D.T, (a + 1) * D.T));
      if (D.bins) {   // mean response per phase bin
        const B = views.binned; B.forEach(r => r.fill(0));
        for (let t = 0; t < D.T; t++) { const b = D.bins.of[t]; for (let a = 0; a < k; a++) B[a][b] += f.Y[a * D.T + t]; }
        B.forEach(r => { for (let b = 0; b < r.length; b++) r[b] = D.bins.count[b] ? r[b] / D.bins.count[b] : 0; });
        fields = B;
      }
      const dc = views.dataColors; dc.fill(null); if (on) dc[D.bins ? D.bins.of[s] : s] = "--fg";
      views.fields.update({ fields, dataColors: dc });
    }
    // the row's canvases
    if (row && f.Y && row.S.id === f.id) {
      if (row.fpY) { fillY(f); row.fpY.update({ R: { values: row.ybuf } }); row.fpY.select({ sample: stim }); }
    }
  }
  function drawHeavy(f) {
    if (!f || !views || f.id !== views.S.id) return;
    const S = views.S, D = S.D, k = S.k;
    if (row?.tl && f.Y && row.S.id === f.id) { fillY(f); row.tl.update({ factors: row.facs }); }
    if (row?.fpG && f.Y && row.S.id === f.id) { fillY(f); fillGram(); row.fpG.update({ M: { values: row.gram } }); }
    if (row?.cov && f.Y) { const Cyy = E.linalg.matmulABt(matOf(f.Y, k, D.T), matOf(f.Y, k, D.T)); for (let i = 0; i < Cyy.a.length; i++) Cyy.a[i] /= D.T; row.cov.update({ values: Cyy.a }); }
    if (step === "all") { stats?.update({ second: secondValue(S, f) }); drawMats(f); drawCurves(f); }
  }
  const draw = f => { if (!f) return; drawLight(f); drawHeavy(f); };

  // ------------------------------------------------------------------ one stat tile ("Try the dials"): the first that applies of
  // whiteness (p = 1), the spectrum against its prediction (the Gaussian set and the ring's
  // p = 1.5 and p = 3), phase lock (rotation, rectified) and the relative Gram mismatch (everything else, all at p = 2)
  function secondStat(S) {
    // labels and help use unit gains, like the equation box, and no constant (FIXES3 E5)
    if (S.spec.p === 1) return { key: "wv", label: "‖⟨yyᵀ⟩ − I‖", fmt: v => ui.fmt(v, 2), help: "how far the outputs are from white: zero when ⟨yyᵀ⟩ = I" };
    if (S.theory && (S.D.kind === "gauss" || S.spec.p !== 2)) return { key: "spec", label: "spectrum vs prediction", fmt: v => ui.fmtPct(v, 1), help: "largest relative gap between a learned output variance and its predicted value at the principal solution" };
    if (S.D.kind === "rotation" && S.spec.psi !== "signed") return { key: "lock", label: "phase lock (mean)", fmt: v => ui.fmt(v, 3), help: "how strongly each unit's response is concentrated at one phase of the rotation, averaged over units (0: no net preferred phase, 1: a single phase)" };
    return { key: "gram", label: "relative Gram mismatch", fmt: v => ui.fmtPct(v, 1), help: "‖K − YᵀY‖ / ‖K‖, with the setting's table (shifted or predictive) in place of K: zero for an exact fit. The fit term of the objective grows with its square; sparse settings add the activity cost" };
  }
  function secondValue(S, f) {
    switch (S.second.key) {
      case "wv": return f.wv;
      case "gram": return f.gram;
      case "spec": { if (!f.Y) return null; const sp = E.readouts.outputSpectrum(matOf(f.Y, S.k, S.D.T)), th = S.theory.output_variance; return Math.max(...th.map((t, i) => Math.abs(sp[i] - t) / t)); }
      case "lock": { if (!f.Y) return null; const pl = E.readouts.phaseLock(matOf(f.Y, S.k, S.D.T), S.D.ds.phase); return pl.reduce((a, b) => a + b, 0) / pl.length; }
    }
    return null;
  }
  let stats = null;
  function buildStats(S) {
    statBox.replaceChildren();
    stats = ui.stats({ parent: statBox, cols: 1, items: [{ ...S.second, key: "second" }] });   // the transport says when a run converged
  }

  // ------------------------------------------------------------------ the playground's status text
  function modeText(S) {
    const e = S.entry;
    if (!e.online) return "Online learning is not offered for this setting.";
    if (play.mode !== "online") return "Online: one stimulus per update (seeds 0-2).";
    const q = S.D.kind === "gauss" ? { 1: "0.2-1.7%", 2: "0.1-0.4%", 3: "0.5-3.2%" }[S.spec.p] : null;
    return `Online: one stimulus per update in a shuffled order, at a constant rate for ${e.online.epochs} epochs; the weights keep fluctuating and never settle exactly. In the reference runs (seeds 0-2) the final objective was ${q ? `within ${q} of` : "within $5\\times10^{-4}$ (relative) of"} the batch run's of the same seed${q ? `${S.spec.p === 1 ? " (its smooth part)" : ""}, and the output spectrum within ${{ 1: "4.0-6.2%", 2: "4.7-7.1%", 3: "5.5-23.7%" }[S.spec.p]} of the batch spectrum` : ""}.`;
  }
  function setSwitch(html) { switchBox.innerHTML = html; ui.renderMath(switchBox); switchBox.hidden = !html; }
  // start: "restarted" (the note has just named the start), "kept" (a warm switch kept the previous weights), or ""
  // (a first load: the run starts from the setting's own start). Each describes the run now shown, not a default.
  function stateNotes(S, start) {
    const e = S.entry, out = [];
    if (e.init.kind === "warm") out.push(`${start === "restarted" ? "That start is a chosen solution" : start === "kept" ? "Starting from a converged solution is a choice" : `It starts from the converged ${C.describe(e.init.source).short}, a chosen solution`}: from random starts most seeds lost units, and some fewer-unit solutions reach a lower objective.`);
    if (e.id === "ring.geometric.signed.whiten") out.push("Whitening this code is stiff: this setting uses $\\eta_W=0.005$; from random starts 4 of 5 runs converged at 0.01 and none at 0.02.");
    else if (e.note && play.kind !== "replay") out.push(C.prettyReason(e.note, true));
    if (S.D.name === "rotation_geom") out.push("The inputs are the raw increments of the rotation's state, rescaled to unit mean squared norm; no predictive features are involved.");
    else if (S.D.kind === "rotation") out.push("The inputs are predictive features, a fixed linear map of the past increments computed offline from the whole run's uncentred moments: that step is not local, and this is not the learning rule of Zenari and colleagues.");
    return out.join(" ");
  }
  // the gist of the reference runs, one muted line under the ring ("Try the dials"), and the caption's dataset sentence
  function gistText(S) {
    const g = S.desc.gist;
    return g ? `${play.mode === "online" ? "At the end of the batch reference runs:" : "At the end of the reference runs:"} ${g}` : "";
  }
  function captionFor(S) {
    if (!S || S.D.kind === "ring") return capB0;
    if (S.D.kind === "gauss") return "The filters have no stimulus-by-stimulus view: the 400 samples have no order. At the principal fixed point all the filters' weight sits on the first four eigendirections, up to a scaling that depends on the setting and a rotation of the outputs.";
    return "Each curve averages a unit's responses over the time steps in each 10° bin of the rotation phase; the units never see the phase, only their inputs.";
  }

  // ------------------------------------------------------------------ transports (one per model)
  function makeTransport(md, replay) {
    md.tr?.destroy();
    const box = md === tut ? tutTrBox : playTrBox;
    box.replaceChildren();
    md.tr = ui.transport({ parent: box, watch: fig, replay, speeds: replay ? [1, 4] : SPEEDS, speed: replay ? 1 : 4,
      timeFmt: t => `${md.mode === "online" ? "epoch" : "step"} ${fmtStep(t)}`,
      onTick: speed => {
        if (!showing(md)) return null;
        md.tick++;
        let f = null;
        if (md.kind === "replay") {
          if (md.tick % Math.max(1, Math.round(8 / speed)) !== 0) return null;
          if (md.ri >= md.rp.length - 1) return null;
          md.ri++;
          const r = md.rp.frame(md.ri);
          f = frameOf(r, md.id, md);
          if (r.last) { f.done = true; f.doneLabel = `end of the replay: step ${fmtStep(md.rp.finalStep)}, ${md.rp.finalReason === "cap" ? "stopped at the step cap without converging" : md.rp.finalReason}`; }
        } else {
          const s = md.sim.step(speed, { timeBudgetMs: 6 });
          f = frameOf(s, md.id, md);
          const lab = doneLabel(s);
          if (lab) { f.done = true; f.doneLabel = lab; }
          else if (s.overBudget) md.tr.setStatus("slower than the reference runs");
        }
        pushTrace(md, f);
        md.last = f; md.played = true;
        const all = f.done || md.kind === "replay", dom = all || domDue();
        drawLight(f, { circuitToo: dom });
        if (all || (dom && heavyDue())) drawHeavy(f);
        else if (dom) drawMats(f);
        return f;
      },
      onSeek: f => { md.last = f; if (showing(md)) draw(f); },
      onReset: () => {
        md.segs = [{ id: md.id, x: [], J: [], lr: [] }]; md.switches = []; md.offset = 0;
        const f = md.kind === "replay" ? (md.ri = 0, frameOf(md.rp.frame(0), md.id, md)) : frameOf(md.sim.reset({ seed: md.seed }), md.id, md);
        pushTrace(md, f); md.last = f;
        if (md.keptFrom && md.info) {   // the reset button after a warm switch: the run no longer starts from kept weights
          md.keptFrom = null; renderDetails(md.info);
          setSwitch([`<b>Restarted</b> from ${restartFrom(md.id)} (seed ${md.seed}).`, stateNotes(md.info, "restarted")].filter(Boolean).join(" "));
        }
        if (showing(md)) draw(f);
        return f;
      } });
    md.tr._replay = replay;
  }
  function doneLabel(s) {
    if (s.reason === "criterion") return `converged at step ${fmtStep(s.n)}`;
    if (s.reason === "epochs") return `stopped after ${s.n} epochs`;
    if (s.reason === "M_not_pd") return "stopped: M lost positive definiteness";
    if (s.reason === "nonfinite") return "stopped: the weights diverged";
    if (s.reason === "infer_unconverged") return "stopped: inference did not converge";
    return null;
  }

  // ------------------------------------------------------------------ the tutorial (steps 1-4): pinned, seed 0, batch
  async function initTutorial() {
    tut.id = DEFAULT; tut.info = await stInfo(DEFAULT);
    const b = tut.info.final;
    saved = { t: b.step, n: b.step, id: DEFAULT, W: flat(b.W), M: flat(b.M), theta: Float64Array.from(b.theta), Y: flat(b.Y), saved: true };
    tut.sim = await E.createSim(m, DEFAULT, { seed: 0, mode: "batch" });
    makeTransport(tut, false);
    tut.tr.reset();   // the run's step 0, paused; nothing is drawn unless step 3 is showing
  }

  // ------------------------------------------------------------------ the playground: loading a state (a dial or a link)
  // notice: a sentence saying what was requested but not loaded (an unknown preset id); it leads the transition note.
  async function load(id, { via = "dial", force = false, quiet = false, notice = "" } = {}) {
    if (!id) return;
    if (id === play.id && !force) return;
    const my = ++token;
    const entry = m.state(id);
    play.tr?.pause();
    let S;
    try { S = await stInfo(id); } catch (e) { console.error(e); return; }
    if (my !== token) return;
    const prev = play.id, prevInfo = play.info;
    let kind = "reset", reason = "", seedNote = "", modeNote = "";
    if (entry.status === "replay") {
      play.rp = await E.createReplay(m, id); if (my !== token) return;
      if (play.seed !== 0) { seedNote = `The replay is of seed 0, not seed ${play.seed}.`; play.seed = 0; }
      play.sim = null; play.kind = "replay"; play.ri = 0; play.mode = "batch"; reason = "replay";
    } else {
      const mode = wantMode === "online" && entry.online ? "online" : "batch";
      if (wantMode === "online" && !entry.online) { modeNote = "Online learning is not offered for this setting, so it learns in batch mode."; wantMode = "batch"; }
      if (mode === "online" && play.seed >= ONLINE_SEEDS) { seedNote = `Online learning is offered for seeds 0-2, so this run uses seed 0, not seed ${play.seed}.`; play.seed = 0; }
      const sameData = play.kind === "live" && play.sim && play.mode === mode && prevInfo?.D.name === S.D.name && via !== "seed" && via !== "mode" && !seedNote;   // a seed snapped to 0 is a new seed
      if (entry.init.kind === "warm") { setSwitch(`Computing this setting's start (the converged ${C.describe(entry.init.source).short})…`); await E.prepareInit(m, id, play.seed); if (my !== token) return; }
      if (sameData) {
        let res;
        try { res = play.sim.switchTo(id); } catch (e) { console.error(e); return; }
        kind = res.kind; reason = res.reason;
      } else {
        try { play.sim = await E.createSim(m, id, { seed: play.seed, mode }); } catch (e) { console.error(e); return; }
        if (my !== token) return;
        reason = !prevInfo ? "first load" : via === "seed" ? "new seed" : via === "mode" ? "learning mode changed" : prevInfo.D.name !== S.D.name ? "another dataset" : play.kind === "replay" ? "the previous run was a replay" : "learning mode differs";
      }
      play.kind = "live"; play.rp = null; play.mode = mode;
    }
    play.id = id; play.info = S;
    C.heroState.set(id); ctx.emit("hero:state", id);
    // controls for the new state
    buildStats(S);
    modeSeg.set(play.mode); modeSeg.setDisabled("online", !entry.online);
    modeHelp.innerHTML = modeText(S); ui.renderMath(modeHelp);
    seedSel.set(play.seed);
    seedSel.select.disabled = play.kind === "replay";
    [...seedSel.select.options].forEach((o, i) => { o.disabled = play.mode === "online" && i >= ONLINE_SEEDS; });
    refreshDials();
    const d = S.dials || {};
    if ((!C.MATRIX_BY[d.matrix]?.hero || (d.penalty && !C.PENALTY_BY[d.penalty]?.main)) && moreEl) moreEl.open = true;   // the extra settings live in "More controls"
    dropInside();
    // the transition message
    const prevName = prev ? C.describe(prev).short : "";
    let msg = "";
    play.keptFrom = kind === "warm" ? prev : null;
    if (kind === "warm") {
      msg = `<b>Kept</b> $W$, $M$ and $\\theta$ from the converged ${prevName}; steps count on from the switch.`;
      // the run keeps any nonzero threshold (from a shifted run, perhaps several switches back) and lets it decay
      // (MATH.md 2.5); the box shows the new setting only
      if (!S.spec.alpha && play.sim?.state?.theta?.some(v => v !== 0)) msg += " The kept threshold $\\theta$ still acts and decays to zero; the box, which shows the new setting, leaves it out.";
    }
    else if (play.kind === "replay") msg = "<b>Replay</b> of a recorded run, not computed in your browser.";
    else if (prev && via !== "init") {
      const why = reason === "the source has not met its criterion (switching mid-learning resets)" ? ": the previous run had not converged" : "";
      msg = `<b>Restarted</b> from ${restartFrom(id)} (seed ${play.seed})${why}.`;
    }
    setSwitch([notice, seedNote, modeNote, msg, stateNotes(S, kind === "warm" ? "kept" : msg.startsWith("<b>Restarted") ? "restarted" : "")].filter(Boolean).join(" "));
    // the views, if "Try the dials" is showing, before the transport draws into them
    if (step === "all") present();
    // transport
    if (!play.tr || (play.kind === "replay") !== !!play.tr._replay) { makeTransport(play, play.kind === "replay"); play.tr.reset(); }
    else if (kind === "warm") {
      play.offset = play.last ? play.last.t : 0; play.switches.push(play.offset); play.segs.push({ id, x: [], J: [], lr: [] });
      play.tr.clearHistory();
      const f = frameOf(play.sim.snapshot(), id, play); pushTrace(play, f); play.tr.record(f); play.last = f;
      if (showing(play)) draw(f);
    } else play.tr.reset();
    ensureInside();
    renderDetails(S);
    // a reader's change takes the anchor to #hero; a correction of a link's own keys leaves the anchor where it is.
    // A load writes only the playground's keys: the step belongs to the step chips, and a reader may have chosen
    // another step while this load was pending. While a playground key is set the step is written explicitly (a
    // playground key without a step means "Try the dials"), so the current step is written if the URL has none.
    if (!quiet || notice || seedNote || modeNote) {
      const keys = { preset: id === DEFAULT ? null : id, seed: play.seed ? play.seed : null, mode: play.mode === "online" ? "online" : null };
      if (step && Object.values(keys).some(v => v != null) && !ctx.params.has("step")) keys.step = step;
      ctx.setParams(keys, { keepAnchor: quiet });
    }
    if (via !== "init" && step === "all" && !ui.reducedMotion()) { play.tr.play(); play.played = true; }
  }

  function renderDetails(S) {
    const e = S.entry, r = e.rates, sp = S.spec, ex = e.expected?.["steps_to_1e-04"];
    const ar = play.mode === "online" ? { eta_W: e.online.eta, eta_M: e.online.eta * r.eta_M / r.eta_W, eta_theta: e.online.eta * r.eta_theta / r.eta_W } : r;
    const box = ctx.slot("details");
    const dflt = e.init.kind === "random" ? `random $W$ (scale ${e.init.w_scale}), $M=${e.init.m0}I$, $\\theta=0$` : `the converged ${C.describe(e.init.source).short}`;
    box.innerHTML = `<p>"Try the dials": in batch mode each step infers $Y$ for all ${S.D.T} stimuli, then updates $W$, $M$ and $\\theta$ together from the batch averages. "Converged" means a learning residual below $10^{-4}$. A dial change keeps the weights only from a converged run, and only between settings where that was tested; otherwise the circuit restarts, and the note under the dials says which happened.
      <b>Now:</b> <code>${e.id}</code> on ${S.D.ds.label || S.D.name}; $k=${e.k}$ neurons, $\\lambda=${sp.lam}$, $\\alpha=${sp.alpha}$, $p=${sp.p}$, $\\beta=${sp.beta}$, $\\gamma=${sp.gamma}$; ${play.mode === "online" ? "online" : "batch"} rates $\\eta_W=${+ar.eta_W.toPrecision(3)}$, $\\eta_M=${+ar.eta_M.toPrecision(3)}$, $\\eta_\\theta=${+ar.eta_theta.toPrecision(3)}$ ($\\rho=${+(r.eta_M / r.eta_W).toPrecision(3)}$), seed ${play.seed}.
      Start: ${play.keptFrom ? `the weights of the converged ${C.describe(play.keptFrom).short}, kept by a warm switch (the reset button restarts from ${dflt})` : dflt}.
      ${play.kind === "replay" ? "A replay of seed 0's run, which stopped at the step cap; none of the five seeds converged." : ex && ex.min >= 0 ? `Reference runs (batch, seeds 0-4): ${ex.min === ex.max ? ex.min : `${ex.min}-${ex.max}`} steps to converge.` : ""}
      ${e.online ? `Online: rate ${e.online.eta} for ${e.online.epochs} epochs.` : ""}
      The circuit shows the ${S.D.d} input coordinates; feedforward and off-diagonal lateral edges are drawn when above 3% of a fixed reference scale for each edge type, and self-weights are not drawn.</p>`;
    ui.renderMath(box);
  }

  // ------------------------------------------------------------------ the steps
  // present(): build the views for the model the current step shows and draw its frame
  function present() {
    const md = current(), S = md.info;
    if (!S) return;
    buildMain(S);
    buildRow(S);
    const all = step === "all";
    eq.set(all ? { state: play.id, mode: "circuit", reveal: ALL_TIERS, mark: "changed", online: play.mode === "online" }
      : { state: DEFAULT, online: false, ...EQ[step] });
    fieldNote.innerHTML = all ? gistText(S) : ""; ui.renderMath(fieldNote);
    fieldNote.hidden = !all || !fieldNote.innerHTML;
    capB.innerHTML = captionFor(all ? S : null); ui.renderMath(capB);
    const ringNow = !all || S.D.kind === "ring";   // the tutorial is always the ring
    capA.innerHTML = ringNow ? capA0 : "A node's fill shows its value for the current sample."; ui.renderMath(capA);
    subEl.innerHTML = ringNow ? sub0 : "Point at a neuron to follow it.";
    draw(frameNow());
    placeMark(); requestAnimationFrame(() => requestAnimationFrame(placeMark));   // after the picture's own layout
  }
  // the step sentence keeps the height of the longest one at the current width, so nothing under it moves between
  // steps; everything else a step adds appears below or beside what is already there (DESIGN.md 5.4)
  let lineW = 0;
  function fitLine() {
    const line = st?.line, w = line?.clientWidth;
    if (!w || w === lineW) return;
    lineW = w;
    const probe = line.cloneNode(true), txt = probe.querySelector(".step-text");
    Object.assign(probe.style, { position: "absolute", visibility: "hidden", width: `${w}px`, minHeight: "0", left: "0", top: "0" });
    line.parentNode.append(probe);
    let hMax = 0;
    for (const it of STEPS) { txt.innerHTML = it.text; ui.renderMath(txt); probe.querySelector(".step-next").hidden = it.id === "all"; hMax = Math.max(hMax, probe.offsetHeight); }
    probe.remove();
    line.style.minHeight = `${hMax}px`;
  }
  function show(id, { user = false } = {}) {
    const prev = step;
    if (id === prev && views) { present(); return; }
    step = id;
    // leaving a step pauses the run it showed (hiding a transport does not pause it)
    if ((prev === "learn" || prev === "fit") && tut.tr?.playing) tut.tr.pause();
    if (prev === "all" && id !== "all") play.tr?.pause();
    if (id === "fit") tut.fitRun = !!(tut.last && tut.last.n > 0);
    // what the rail shows
    const trShown = id === "learn" || (id === "fit" && tut.fitRun) || id === "all";
    tutTrBox.hidden = id === "all"; playTrBox.hidden = id !== "all";
    trSlot.classList.toggle("hero-tr-off", !trShown && id === "fit");
    insideEl.hidden = id !== "all";
    L.el.dataset.step = id;
    capEl.hidden = id === "net";
    // the circuit drawing's mark (the sketch's mark: what the step asks the reader to look at)
    const [mk, ml] = MARK[id];
    circ.update({ mark: mk, markLabel: ml });
    savedTag.hidden = !(id === "net" || id === "infer" || (id === "fit" && !tut.fitRun));
    stimTag.hidden = id === "net";
    syncStimCtl();
    present();
    if (id === "all") ensureInside();
    // a reader who steps into a run sees it run once; a link opens it paused
    if (user && !ui.reducedMotion()) {
      if (id === "learn" && !tut.played && tut.last?.n === 0) { tut.tr.play(); tut.played = true; }
      if (id === "all" && !play.played) { play.tr?.play(); play.played = true; }
    }
  }
  // Both transports watch the figure (so either runs while any of it is on screen), and each toggles on Space anywhere
  // in it. One handler, ahead of theirs (capture), stops Space from reaching them and toggles only the transport the
  // step shows; on a step without one Space does nothing here (the page scrolls as usual). Space on a control keeps
  // its own meaning.
  const shownTransport = () => step === "all" ? play.tr : step === "learn" || (step === "fit" && tut.fitRun) ? tut.tr : null;
  fig.addEventListener("keydown", e => {
    if (e.key !== " ") return;
    e.stopImmediatePropagation();
    if (e.target.closest?.("input, select, textarea, button, summary, a, [contenteditable]")) return;
    const tr = shownTransport();
    if (!tr) return;
    e.preventDefault(); tr.toggle();
  }, { capture: true });
  const hasPlay = q => PLAY_KEYS.some(k => q.has(k));
  const stepOf = q => q.get("step") ?? (hasPlay(q) ? "all" : "net");
  const writeStep = id => ctx.setParams({ step: id === "net" && !hasPlay(ctx.params) ? null : id });

  // ------------------------------------------------------------------ the stimulus sweep and stimulus hover
  function setStim(i, hover) {
    const md = current();
    if (i == null || i < 0) { md.hover = false; return; }
    md.hover = !!hover; if (md.stim !== i) { md.stim = i; drawLight(frameNow()); }
  }
  let acc = 0;
  ui.animate(fig, dt => {
    const S = views?.S, md = current();
    if (!md.sweep || md.hover || !S || S.D.kind === "gauss" || step === "net") return;
    acc += dt;                                   // at most ~20 redraws a second
    if (acc < 0.05) return;
    md.stim = (Math.min(md.stim, S.D.T - 1) + Math.max(1, Math.round(acc * (S.D.kind === "rotation" ? 60 : 24)))) % S.D.T; acc = 0;
    if (!(showing(md) && md.tr?.playing)) drawLight(frameNow());   // while playing, the next tick draws it
  });

  // ------------------------------------------------------------------ URL state and start-up
  // An id that is not in the manifest is not replaced silently: the default loads and the note says so.
  const readParams = q => {
    const want = q.get("preset");
    const known = !want || (m.has(want) && C.dialsOf(m, want));
    const sd = +(q.get("seed") ?? 0);
    return { id: known ? (want || DEFAULT) : DEFAULT, unknown: known ? null : want,
      seed: SEEDS.includes(sd) ? sd : 0, mode: q.get("mode") === "online" ? "online" : "batch" };
  };
  const unknownNote = p => p.unknown ? `<b>No preset “${esc(p.unknown)}”</b> is offered here, so the circuit shows the ${C.describe(DEFAULT).short} instead.` : "";

  await initTutorial();
  let st = null;
  st = ui.steps({ parent: stepsHost, items: STEPS, value: stepOf(ctx.params),
    onChange: id => { show(id, { user: true }); writeStep(id); },
    onInvalid: () => ctx.setParams({ step: hasPlay(ctx.params) ? "net" : null }, { keepAnchor: true }) });
  const p0 = readParams(ctx.params);
  play.seed = p0.seed; wantMode = p0.mode;
  // slots that a later step adds take no space before it (the ring and the row from step 2, the transport from 3, the
  // dials at "Try the dials"); the equation box joins at step 2, so step 1 is the drawing alone
  for (const [el, at] of [[eqHost, "infer"], [fieldPanel, "infer"], [rowBox, "infer"], [trSlot, "learn"], [playBox, "all"], [statBox, "all"]]) st.ghost(el, at);
  new ResizeObserver(fitLine).observe(st.line); fitLine();
  document.fonts?.ready.then(() => { lineW = 0; fitLine(); });
  document.fonts?.addEventListener?.("loadingdone", () => { lineW = 0; fitLine(); });   // KaTeX's fonts load lazily
  step = st.get();                                   // load() needs to know whether "Try the dials" is showing
  await load(p0.id, { via: "init", force: true, quiet: true, notice: unknownNote(p0) });
  step = null; show(st.get());
  if (st.get() === "all" && !ui.reducedMotion()) { play.tr.play(); play.played = true; }   // a link to "Try the dials": the playground runs, as the page's centrepiece
  ctx.onParams(q => {
    st.set(stepOf(q)); show(st.get());
    const p = readParams(q);
    const changed = p.seed !== play.seed || p.mode !== wantMode;
    play.seed = p.seed; wantMode = p.mode;
    if (p.id !== play.id || changed || p.unknown) load(p.id, { via: changed ? "seed" : "link", force: true, quiet: true, notice: unknownNote(p) });
  });
  window.addEventListener("palettechange", () => { drawLight(frameNow()); placeMark(); });
}
