// Section "hero" (One circuit, three dials). Contract: DESIGN.md; maths: docs/MATH.md 2, 4, 9.
// One bleed figure. View: the circuit beside the learned responses, then the target similarity beside the responses'
// Gram matrix (Gaussian set: the filters and the output covariance). Side: what is loaded, the three dials in dial
// order, the transition note, the transport, two stat tiles and "More controls". Under it a closed disclosure with W,
// M and the learning curves, built only when opened. Every run comes from the JS engine on a state of the lab's
// manifest (data/presets.json): live where the manifest says live, a labelled replay otherwise; a dial change keeps
// the weights only on a certified warm transition from a converged run. A requested state is loaded as itself or the
// page says that it is not offered; it is never replaced silently.
// URL keys: preset (state id), seed (0-4; online runs 0-2), mode ("online").
import * as ui from "./ui.js";
import { heatmap, lineChart, linkHeatmaps } from "./charts.js";
import { ringPlot } from "./ring.js";
import { circuit } from "./circuit.js";
import { catColor } from "./palette.js";
import { DIALS } from "./sections.js";
import * as E from "./engine/index.js";
import * as C from "./sec_hero_catalog.js";

const TAU = 2 * Math.PI;
const SPEEDS = [1, 4, 16];
const SEEDS = [0, 1, 2, 3, 4], ONLINE_SEEDS = 3;   // online runs were validated for seeds 0-2 only
// While learning, the fields (canvas) redraw every frame; the circuit (SVG) and, when shown, W and M at most every
// 100 ms; the T x T maps, line charts and stat tiles every 200 ms; everything on done, seek and pause. ui.every aligns
// these with the transport readout, so DOM changes share frames.
const domDue = ui.every(100), heavyDue = ui.every(200);
const MAX_PTS = 300;           // points per trace drawn (older points are thinned)
const fmtStep = v => ui.fmtInt(v);
const SUPS = { "-": "⁻", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" };
const sup = n => String(n).split("").map(c => SUPS[c] ?? c).join("");
const fmtSci = v => { if (!Number.isFinite(v)) return "n/a"; if (v === 0) return "0"; const [mt, e] = v.toExponential(1).split("e"); return `${mt.replace("-", "−")}×10${sup(+e)}`; };
const esc = s => String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

export async function init(root, ctx) {
  const slot = ctx.slot("main");
  const fig = ctx.$("#hero-fig-main");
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
    let wmax = 0, mmax = 0, moff = 0, ymax = 0, fmax = 0;
    if (entry.status === "replay") {
      const rp = await m.replay(id);
      for (const f of rp.frames) { wmax = Math.max(wmax, maxAbs(f.W)); mmax = Math.max(mmax, maxAbs(f.M)); moff = Math.max(moff, maxAbs(f.M, true)); }
      const last = rp.frames[rp.frames.length - 1], Y = E.circuit.infer(E.circuit.stateFromJSON(last), D.X, spec).Y;
      for (const v of Y.a) ymax = Math.max(ymax, Math.abs(v));
      if (D.kind === "gauss") { const F = filtersEig(E.Mat.from(last.W), E.Mat.from(last.M), D); for (const v of F.a) fmax = Math.max(fmax, Math.abs(v)); }
    } else {
      // ranges from the converged state (early frames may clip): the learned weights are what the colours resolve
      const b = (await m.fixture(id)).batch.final;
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
    const info = { id, entry, spec, D, k: entry.k, wmax, mmax, moff: moff || mmax, ymax: ymax || 1, fmax: fmax || 1, target, gmax: gmax || 1,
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
  slot.replaceChildren();
  slot.classList.add("hero-ready");
  const L = ui.simLayout({ parent: slot, side: 330 });
  const panel = (cls, ...kids) => ui.h("div", { class: `hero-panel ${cls || ""}` }, ...kids);
  const title = (...kids) => ui.h("div", { class: "chart-title" }, ...kids);

  // view row 1: the circuit and the fields
  const circBox = ui.h("div"), fieldBox = ui.h("div"), fieldTitle = title(), fieldNote = ui.h("div", { class: "hero-fnote mute" });
  const circTitle = title(ui.h("span", { text: "The circuit" }), ui.roleTag("x"), ui.h("span", { class: "mute", text: "→" }), ui.roleTag("W"), ui.h("span", { class: "mute", text: "→" }), ui.roleTag("y"), ui.h("span", { class: "mute", text: "with lateral" }), ui.roleTag("M", "−M"));
  const circNote = ui.h("div", { class: "hero-cnote" });
  const legendBox = ui.h("div", { class: "hero-legend" });
  L.view.append(ui.h("div", { class: "hero-top" },
    panel("hero-circ", circTitle, circBox, ui.h("div", { class: "hero-cfoot" }, circNote, legendBox)),
    panel("hero-fields", fieldTitle, fieldBox, fieldNote)));
  // view row 2: the target similarity beside the responses' Gram matrix (or the output covariance)
  const gTargetBox = ui.h("div"), gRespBox = ui.h("div"), gTargetTitle = title(), gRespTitle = title();
  const gNote = ui.h("div", { class: "hero-gnote mute" });
  const pT = panel("hero-gt", gTargetTitle, gTargetBox), pR = panel("hero-gr", gRespTitle, gRespBox);
  L.view.append(ui.h("div", { class: "hero-grams" }, pT, pR, gNote));

  // side: what is loaded, the dials, the transition note, transport, two stat tiles; "More controls" below them
  const nowBox = ui.h("div", { class: "hero-now", "aria-live": "polite" });
  const dialBox = ui.h("div", { class: "hero-dials" });
  const switchBox = ui.h("div", { class: "hero-switch", "aria-live": "polite" });
  const trBox = ui.h("div", { class: "hero-tr" });
  const statBox = ui.h("div");
  L.side.append(nowBox, dialBox, switchBox, trBox, statBox);

  // under the views: W, M and the learning curves, built lazily
  const wBox = ui.h("div"), mBox = ui.h("div"), jBox = ui.h("div"), rBox = ui.h("div"), jTitle = title();
  const insideEl = ui.h("details", { class: "hero-inside" }, ui.h("summary", { text: "Weights and learning curves" }),
    ui.h("div", { class: "hero-inside-body" },
      panel("hero-w", title(ui.roleTag("W"), ui.h("span", { text: "feedforward, Hebbian" })), wBox),
      panel("hero-m", title(ui.roleTag("M"), ui.h("span", { text: "lateral, anti-Hebbian" })), mBox),
      panel("hero-jc", jTitle, jBox),
      panel("hero-rc", title(ui.h("span", { text: "Learning residual, log scale" })), rBox)));
  L.view.append(insideEl);

  // ------------------------------------------------------------------ state
  const sel = ui.linked();            // hovered neuron, shared by the circuit, the fields, W and M
  const run = { id: null, info: null, kind: "live", sim: null, rp: null, ri: 0, seed: 0, mode: "batch" };
  let wantMode = "batch", token = 0, first = true, tr = null, tick = 0, last = null;
  let stim = 0, stimHover = false, sweepOn = !ui.reducedMotion();
  let segs = [], switches = [], offset = 0;
  let views = null;                  // per-state charts of the view
  let ins = null;                    // charts in the disclosure {wmap, mmap, jc, rc}; null until opened and after a state change

  // ------------------------------------------------------------------ the three dials, in dial order
  const DIAL_OPTS = { penalty: C.PENALTY, constraint: C.CONSTRAINT, matrix: C.MATRIX.filter(o => o.hero) };
  const dials = {};
  for (const D of DIALS) {
    dials[D.key] = ui.dial({ parent: dialBox, symbol: ui.dialBadgeHtml(D.n), label: `${D.name} <span class="mute">· ${D.brain}</span>`,
      options: DIAL_OPTS[D.key], value: null, onChange: v => pick({ [D.key]: v }) });
  }
  function pick(change) {
    const d = { ...currentDials(), ...change };
    if (d.penalty == null) d.penalty = "decay";
    const cell = C.cellOf(m, d);
    if (cell.state) load(cell.state, { via: "dial" });
  }
  const currentDials = () => run.info?.dials || C.dialsOf(m, C.BASELINE);
  function transitionHint(toId) {
    if (!toId || toId === run.id) return "";
    if (run.kind === "live" && run.mode === "batch" && m.warmTransition(run.id, toId)) return "Certified warm start: keeps W, M and θ if this batch run has converged";
    return "Restarts the circuit from this setting's own initial condition";
  }
  function refreshDials() {
    const d = { ...currentDials() }, dd = { ...d, penalty: d.penalty ?? "decay" };
    const opts = (dial, list) => list.map(o => {
      const c = C.cellOf(m, { ...dd, [dial]: o.value });
      return { ...o, disabled: !c.state, reason: C.prettyReason(c.reason), title: c.state ? transitionHint(c.state) : "" };
    });
    const hero = C.MATRIX_BY[d.matrix]?.hero;
    dials.matrix.setOptions(opts("matrix", DIAL_OPTS.matrix), hero ? d.matrix : null); if (!hero) dials.matrix.set(null);
    dials.extra.setOptions(opts("matrix", C.MATRIX.filter(o => !o.hero)), hero ? null : d.matrix); if (hero) dials.extra.set(null);
    dials.constraint.setOptions(opts("constraint", C.CONSTRAINT), d.constraint);
    dials.penalty.setOptions(opts("penalty", C.PENALTY), d.penalty); if (d.penalty == null) dials.penalty.set(null);
  }

  // ------------------------------------------------------------------ more controls
  const seedSel = ui.select({ label: "seed of the random start", options: SEEDS.map(s => ({ value: s, label: String(s) })), value: 0,
    onChange: v => { run.seed = v; load(run.id, { via: "seed", force: true }); } });
  const modeSeg = ui.segmented({ label: "learning", options: [{ value: "batch", label: "batch" }, { value: "online", label: "online" }], value: "batch",
    onChange: v => { wantMode = v; load(run.id, { via: "mode", force: true }); } });
  const modeHelp = ui.h("div", { class: "u-help" });
  const sweepT = ui.toggle({ label: "sweep the stimulus around the data", value: sweepOn, onChange: v => { sweepOn = v; } });
  dials.extra = ui.dial({ label: "or: predictive controls, a Gaussian set", options: C.MATRIX.filter(o => !o.hero), value: null, onChange: v => pick({ matrix: v }) });
  dials.extra.el.classList.add("hero-extra");
  const more = ui.controls({ parent: L.side, advanced: [seedSel, modeSeg, modeHelp, sweepT, dials.extra], advancedLabel: "More controls" });
  const moreEl = more.el.querySelector("details.u-adv");

  // ------------------------------------------------------------------ fixed widgets
  const circTip = hit => {
    if (!last || !run.info) return null;
    const S = run.info, D = S.D, k = S.k, s0 = D.order[Math.min(stim, D.T - 1)];
    if (hit.kind === "x") return ui.tipRows(`input ${hit.i + 1}`, [{ name: "value for this stimulus", value: ui.fmt(D.X.a[hit.i * D.T + s0]), color: "--c-x", shape: "square" }]);
    let bj = 0, bv = 0; for (let j = 0; j < D.d; j++) { const v = last.W[hit.i * D.d + j]; if (Math.abs(v) > Math.abs(bv)) { bv = v; bj = j; } }
    return ui.tipRows(`neuron ${hit.i + 1}`, [{ name: "response to this stimulus", value: last.Y ? ui.fmt(last.Y[hit.i * D.T + s0]) : "–", color: "--c-y", shape: "dot" },
      { name: `largest weight W, from input ${bj + 1}`, value: ui.fmt(bv), color: "--c-W", shape: "line" },
      { name: "self-weight M (gain 1/M)", value: ui.fmt(last.M[hit.i * k + hit.i]), color: "--c-M", shape: "line" }]);
  };
  const circ = circuit(circBox, { nIn: 16, nOut: 7, W: new Float64Array(112), M: new Float64Array(49), height: 260, tooltip: circTip,
    onHover: hit => sel.set(hit?.kind === "y" ? hit.i : null, circ) });
  sel.on((a, src) => {
    if (src !== circ) circ.highlight(a == null ? null : { kind: "y", i: a });
    if (views?.fields?.highlight && src !== views.fields) views.fields.highlight(a);
    ins?.wmap.mark(a == null ? null : a, null); ins?.mmap.mark(a == null ? null : a, null);
  });
  legendBox.append(ui.legend({ items: [
    { label: "input x", color: "--c-x", shape: "input" }, { label: "neuron y", color: "--c-y", shape: "ring" },
    { label: "entry of W or M > 0", color: "--c-div-7", shape: "line" }, { label: "entry < 0", color: "--c-div-1", shape: "line" }] }).el);

  // ------------------------------------------------------------------ per-state views
  function buildViews(S) {
    const D = S.D, k = S.k, cols = Array.from({ length: k }, (_, a) => catColor(a));
    const groups = { rows: cols.map((c, a) => ({ start: a, end: a + 1, color: c })) };
    views?.destroy?.();
    dropInside();
    circ.update({ nIn: D.d, nOut: k, W: new Float64Array(k * D.d), M: new Float64Array(k * k), nodeColors: cols, xmax: D.xmax, ymax: S.ymax,
      inLabels: D.kind === "ring" ? null : Array.from({ length: D.d }, (_, i) => (D.kind === "rotation" ? "x̃" : "x") + ui.sub(i + 1)) });
    const v = { k, cols, groups };
    // fields
    fieldBox.replaceChildren(); fieldBox.className = ""; fieldTitle.replaceChildren();   // a ring plot leaves its classes
    if (D.kind === "gauss") {
      fieldTitle.append(ui.h("span", { html: "Filters $F=M^{-1}W$ in the input's eigenbasis" }));
      v.fields = heatmap(fieldBox, { values: new Float64Array(k * D.d), rows: k, cols: D.d, map: "div", range: [-S.fmax * 1.05, S.fmax * 1.05], size: 300, square: true,
        groups: { rows: groups.rows }, colLabels: D.eig.w.map((w, i) => `e${ui.sub(i + 1)}`), rowLabels: cols.map((_, a) => `y${ui.sub(a + 1)}`),
        xlabel: "input eigendirection (variance 3, 2, 1.3, 0.8, …)", zlabel: "$(FV)_{ai}$",
        tooltip: (a, i, val) => ui.tipRows(`neuron ${a + 1}, eigendirection ${i + 1}`, [{ name: "input variance σ", value: ui.fmt(D.eig.w[i]) }, { name: "filter weight", value: ui.fmt(val) }]),
        onHover: a => sel.set(a, v.fields) });
      v.fields.highlight = a => v.fields.mark(a == null ? null : a, null);
      fieldNote.innerHTML = "At the principal fixed point all the weight sits on the first four eigendirections, in an arbitrary rotation.";
      ui.renderMath(fieldTitle);
    } else {
      const ring = D.kind === "ring";
      fieldTitle.append(ui.h("span", { text: ring ? "Each neuron's response to the 120 ring stimuli" : "Mean response against the rotation's phase" }));
      const nPts = ring ? D.T : D.bins.n, dataColors = new Array(nPts).fill(null);
      v.dataColors = dataColors;
      v.binned = ring ? null : Array.from({ length: k }, () => new Float64Array(nPts));
      v.fields = ringPlot(fieldBox, { angles: ring ? D.angles : D.bins.angles, fields: Array.from({ length: k }, () => new Float64Array(nPts)), colors: cols, range: S.ymax * 1.02, size: 260,
        signed: S.spec.psi === "signed" || S.spec.psi === "l1", dataColors,
        tooltip: (a, i) => {
          if (!ring) { setStim(D.order.findIndex(t => D.bins.of[t] === i), true); return ui.tipRows(`neuron ${a + 1}`, [{ name: "rotation phase", value: `${Math.round(D.bins.angles[i] * 180 / Math.PI - 5)}–${Math.round(D.bins.angles[i] * 180 / Math.PI + 5)}°` }, { name: `mean response (${D.bins.count[i]} steps)`, value: ui.fmt(v.binned[a][i]), color: cols[a], shape: "line" }]); }
          setStim(D.order.indexOf(i), true); return ui.tipRows(`neuron ${a + 1}`, [{ name: "stimulus angle", value: `${Math.round(D.angles[i] * 180 / Math.PI)}°` }, { name: "response", value: ui.fmt(last ? last.Y[a * D.T + i] : NaN), color: cols[a], shape: "line" }]); },
        onHover: a => { sel.set(a, v.fields); if (a == null) stimHover = false; } });
      fieldNote.innerHTML = ring
        ? (S.spec.psi === "nonneg" || S.spec.psi === "nonneg_l1" ? "Ticks outside the ring: the circular mean of each neuron's row of $W$ over the inputs' preferred angles; at a fixed point it equals the field's circular mean (not its peak) up to the code's aliasing." : "Dots on the base circle are the stimuli; the dark dot is the one shown in the circuit.")
        : "Each curve averages a unit's responses over the time steps in each 10° bin of the rotation phase; the units never see the phase, only their inputs.";
    }
    ui.renderMath(fieldNote);
    // the target similarity and the responses' Gram matrix, or the output covariance
    gTargetBox.replaceChildren(); gRespBox.replaceChildren(); gTargetTitle.replaceChildren(); gRespTitle.replaceChildren();
    if (D.kind === "gauss") {
      gTargetTitle.append(ui.roleTag("G", "⟨yyᵀ⟩"), ui.h("span", { text: "output covariance" }));
      const tv = S.theory ? Math.max(...S.theory.output_variance) : 1;
      v.cov = heatmap(gTargetBox, { values: new Float64Array(k * k), rows: k, cols: k, map: "div", range: [-tv * 1.1, tv * 1.1], size: 200, groups, xlabel: "neuron", ylabel: "neuron", zlabel: "$\\langle y_ay_b\\rangle$" });
      pR.hidden = true;
      gNote.textContent = "No stimulus-by-stimulus view for this dataset: its 400 samples have no order.";
    } else {
      pR.hidden = false;
      const ring = D.kind === "ring";
      const tgtLabel = S.spec.alpha ? "$(\\gamma/\\beta)K_\\alpha$" : D.name === "rotation_pred" ? "$cGG^\\top$" : "$K$";
      gTargetTitle.append(ui.roleTag("K"), ui.h("span", { html: `target ${tgtLabel}` }));
      gRespTitle.append(ui.roleTag("G"), ui.h("span", { text: "the responses' Gram matrix" }));
      const lab = ring ? "stimulus" : "time step (sorted by phase)";
      const common = { rows: D.T, cols: D.T, map: "div", range: [-S.gmax, S.gmax], size: 190, xlabel: lab, ylabel: lab,
        tooltip: (s, t, val) => ui.tipRows(null, [{ name: ring ? "stimuli" : "time steps", value: ring ? `${Math.round(D.angles[s] * 180 / Math.PI)}°, ${Math.round(D.angles[t] * 180 / Math.PI)}°` : `${D.order[s]}, ${D.order[t]}` }, { name: "value", value: ui.fmt(val) }]) };
      v.gt = heatmap(gTargetBox, { ...common, values: S.target, role: "K", zlabel: "target", onHover: (s) => setStim(s, s != null) });
      v.gr = heatmap(gRespBox, { ...common, values: new Float32Array(D.T * D.T), role: "G", zlabel: "$(Y^\\top Y)_{st}$", onHover: (s) => setStim(s, s != null) });
      linkHeatmaps([v.gt, v.gr]);
      gNote.innerHTML = S.spec.p === 2
        ? `At $p=2$ the objective's fitting term is the squared distance between these two maps, divided by $4\\gamma T^2$ (eq. 3)${S.spec.psi === "l1" || S.spec.psi === "nonneg_l1" ? "; the activity cost $\\langle\\psi\\rangle$ comes on top" : ""}.`
        : S.spec.p === 1 ? "With the whitening target the lateral weights enforce the constraint $C_{yy}\\preceq\\gamma I$ instead of fitting these maps; they are shown for comparison."
        : "At $p\\ne2$ the objective is eq. 2, not the distance between these maps; they are shown for comparison.";
    }
    ui.renderMath(gNote); ui.renderMath(gTargetTitle); ui.renderMath(gRespTitle);
    v.destroy = () => { [v.fields, v.gt, v.gr, v.cov].forEach(c => c?.destroy?.()); };
    views = v;
  }

  // ------------------------------------------------------------------ the disclosure: W, M and the learning curves
  // Built for the current state when opened; a new state drops them (and rebuilds them at once if it is open).
  function dropInside() {
    if (ins) [ins.wmap, ins.mmap, ins.jc, ins.rc].forEach(c => c.destroy?.());
    ins = null;
  }
  function buildInside(S) {
    dropInside();
    const D = S.D, k = S.k, groups = views.groups, xl = run.mode === "online" ? "epochs" : "batch steps";
    const wmap = heatmap(wBox, { values: new Float64Array(k * D.d), rows: k, cols: D.d, map: "div", range: [-S.wmax, S.wmax], size: 330, square: true, groups,
      xlabel: D.kind === "ring" ? "input (preferred angle)" : "input", ylabel: "neuron", zlabel: "$W_{aj}$", colorbar: true,
      tooltip: (a, j, val) => ui.tipRows(`W${ui.sub(a + 1)},${ui.sub(j + 1)}: input ${j + 1} → neuron ${a + 1}`, [{ name: "weight", value: ui.fmt(val) }]),
      onHover: a => sel.set(a, wmap) });
    const mmap = heatmap(mBox, { values: new Float64Array(k * k), rows: k, cols: k, map: "div", range: [-S.mmax, S.mmax], size: 170, square: true, groups,
      xlabel: "neuron", ylabel: "neuron", zlabel: "$M_{ab}$",
      tooltip: (a, b, val) => ui.tipRows(a === b ? `M${ui.sub(a + 1)}${ui.sub(a + 1)}: self-weight (gain 1/M)` : `M${ui.sub(a + 1)},${ui.sub(b + 1)}: neurons ${a + 1} and ${b + 1}`, [{ name: "weight", value: ui.fmt(val) }]),
      onHover: a => sel.set(a, mmap) });
    jTitle.replaceChildren(ui.h("span", { text: S.spec.p === 1 ? "Objective J(Y), smooth part (the constraint is tracked separately)" : "Objective J(Y) of the current setting" }));
    const jc = lineChart(jBox, { series: [], height: 150, xlabel: xl, legend: false });
    const rc = lineChart(rBox, { series: [], height: 150, ylog: true, yrange: [3e-5, 30], xlabel: xl, legend: false });
    ins = { wmap, mmap, jc, rc };
  }
  function ensureInside() {
    if (!insideEl.open || !run.info) return;
    if (!ins) buildInside(run.info);
    if (last) { drawMats(last); drawCurves(last); }
  }
  insideEl.addEventListener("toggle", ensureInside);
  function drawMats(f) {
    if (!ins) return;
    ins.wmap.update({ values: f.W }); ins.mmap.update({ values: f.M });
  }
  function drawCurves(f) {
    if (!ins) return;
    const thin = (xs, ys) => { if (xs.length <= MAX_PTS) return [xs, ys]; const st = Math.ceil(xs.length / MAX_PTS), a = [], b = []; for (let i = 0; i < xs.length; i += st) { a.push(xs[i]); b.push(ys[i]); } a.push(xs[xs.length - 1]); b.push(ys[ys.length - 1]); return [a, b]; };
    const ser = key => segs.map((sg, i) => { const [x, y] = thin(sg.x, sg[key]); return { name: i === segs.length - 1 ? C.describe(sg.id).short.replace(/\$/g, "") : `before: ${C.describe(sg.id).short.replace(/\$/g, "")}`, x, y, color: i === segs.length - 1 ? "--fg" : "--mute-2", width: i === segs.length - 1 ? 2 : 1.5 }; });
    const refs = switches.map(x => ({ x, label: "warm switch" }));
    ins.jc.update({ series: ser("J"), refs });
    ins.rc.update({ series: ser("lr"), refs: [...(run.mode === "online" ? [] : [{ y: 1e-4, label: "criterion 10⁻⁴" }]), ...refs] });
    ins.jc.setCursor(f.t); ins.rc.setCursor(f.t);
  }

  // ------------------------------------------------------------------ frames and drawing
  function frameOf(s, id) {
    return { t: offset + s.n, n: s.n, id, W: s.W.a.slice(), M: s.M.a.slice(), theta: s.theta.slice(), Y: s.Y ? s.Y.a.slice() : null,
      J: s.J, lr: s.learnRes, gram: s.gramErr, wv: s.whitenViol };
  }
  function pushTrace(f) {
    const sg = segs[segs.length - 1];
    if (!sg) return;
    if (sg.x.length && f.t <= sg.x[sg.x.length - 1]) return;
    sg.x.push(f.t); sg.J.push(f.J); sg.lr.push(f.lr);
  }
  const matOf = (a, r, c) => new E.Mat(r, c, a);
  let circNoteText = "";
  function drawLight(f, { circuitToo = true } = {}) {
    if (!f || !views) return;
    const S = stCache.get(f.id), D = S.D, k = S.k;
    const s = D.order[Math.min(stim, D.T - 1)];
    if (circuitToo) {
      const x = new Float64Array(D.d), y = new Float64Array(k);
      for (let i = 0; i < D.d; i++) x[i] = D.X.a[i * D.T + s];
      if (f.Y) for (let a = 0; a < k; a++) y[a] = f.Y[a * D.T + s];
      circ.update({ W: f.W, M: f.M, x, y, wmax: S.wmax, mmax: S.moff });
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
      const dc = views.dataColors; dc.fill(null); dc[D.bins ? D.bins.of[s] : s] = "--fg";
      const prefs = D.kind === "ring" && (S.spec.psi === "nonneg" || S.spec.psi === "nonneg_l1") ? Array.from(E.readouts.wRowCentre(matOf(f.W, k, D.d), D.ds.phi).centre) : null;
      views.fields.update({ fields, dataColors: dc, prefs });
    }
    if (circuitToo) {
      const note = D.kind === "ring" ? `Stimulus at ${Math.round(D.angles[s] * 180 / Math.PI)}°: node fill is the input and the response to it.` : D.kind === "rotation" ? `Time step ${s} (phase ${Math.round(D.angles[s] * 180 / Math.PI)}°): node fill is the input and the response to it.` : `Sample ${s}: node fill is the input and the response to it.`;
      if (note !== circNoteText) { circNoteText = note; circNote.textContent = note; }
    }
  }
  function drawHeavy(f) {
    if (!f || !views) return;
    const S = stCache.get(f.id), D = S.D, k = S.k;
    if (f.Y && views.gr) {
      const T = D.T, o = D.order, G = views.gbuf?.length === T * T ? views.gbuf : (views.gbuf = new Float32Array(T * T));
      for (let si = 0; si < T; si++) for (let ti = si; ti < T; ti++) { let v = 0; const a0 = o[si], b0 = o[ti]; for (let a = 0; a < k; a++) v += f.Y[a * T + a0] * f.Y[a * T + b0]; G[si * T + ti] = v; G[ti * T + si] = v; }
      views.gr.update({ values: G });
    }
    if (f.Y && views.cov) { const Cyy = E.linalg.matmulABt(matOf(f.Y, k, D.T), matOf(f.Y, k, D.T)); for (let i = 0; i < Cyy.a.length; i++) Cyy.a[i] /= D.T; views.cov.update({ values: Cyy.a }); }
    stats?.update({ lr: f.lr, second: secondValue(S, f) });
    drawMats(f); drawCurves(f);
  }
  const draw = f => { if (!f) return; last = f; drawLight(f); drawHeavy(f); };

  // ------------------------------------------------------------------ two stat tiles: the learning residual, and the
  // first that applies of whiteness (p = 1), the spectrum against its prediction (the Gaussian set and the ring's
  // p = 1.5 and p = 3), phase lock (rotation, rectified) and the relative Gram mismatch (everything else, all at p = 2)
  function secondStat(S) {
    if (S.spec.p === 1) return { key: "wv", label: "‖⟨yyᵀ⟩ − γI‖", fmt: v => ui.fmt(v, 2), help: "how far the outputs are from white: zero when every kept mode meets the target" };
    if (S.theory && (S.D.kind === "gauss" || S.spec.p !== 2)) return { key: "spec", label: "spectrum vs prediction", fmt: v => ui.fmtPct(v, 1), help: "largest relative gap between a learned output variance and its prediction γ(σ/β)^(p−1) at the principal solution" };
    if (S.D.kind === "rotation" && S.spec.psi !== "signed") return { key: "lock", label: "phase lock (mean)", fmt: v => ui.fmt(v, 3), help: "how strongly each unit's response is concentrated at one phase of the rotation, averaged over units (0: none, 1: a single phase)" };
    return { key: "gram", label: "relative Gram mismatch", fmt: v => ui.fmtPct(v, 1), help: "e = ‖A − YᵀY‖ / ‖A‖ with A = (γ/β)K_α. At p = 2 the objective's fitting term is ‖A‖²e²/(4γT²), plus a constant; sparse settings add the activity cost" };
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
    stats = ui.stats({ parent: statBox, cols: 2, items: [
      { key: "lr", label: "learning residual", fmt: fmtSci, help: "max of ‖⟨yxᵀ⟩ − βW‖/‖βW‖, ‖⟨yyᵀ⟩ − γM^(p−1)‖/‖γM^(p−1)‖ and the θ term (manifest conventions.learn_residual): zero at a fixed point" },
      { ...S.second, key: "second" }] });
  }

  // ------------------------------------------------------------------ status text
  function nowText(S) {
    const d = S.desc, offDial = S.dials && S.dials.penalty == null;
    nowBox.innerHTML = `<div class="hero-now-k">In the circuit now</div><div class="hero-now-t">${d.title}${run.kind === "replay" ? ' <span class="zoo-status">replay</span>' : ""}</div>`
      + (offDial ? `<div class="hero-now-g">Not a setting of the normalization dial, which offers $p=1$, $1.5$, $2$ and $3$: this $p=${S.spec.p}$ comes from the p-family of <a href="#homeo">dial 1</a>.</div>` : "")
      + (d.gist ? `<div class="hero-now-g"><span class="hero-now-src">In these runs:</span> ${d.gist}</div>` : "");
    ui.renderMath(nowBox);
  }
  function modeText(S) {
    const e = S.entry;
    if (!e.online) return "Online learning is not certified for this preset; it runs in batch mode.";
    if (run.mode !== "online") return "Online learning is certified for this preset (one stimulus per update, seeds 0-2).";
    const q = S.D.kind === "gauss" ? { 1: "0.2-1.7%", 2: "0.1-0.4%", 3: "0.5-3.2%" }[S.spec.p] : null;
    return `Online: one stimulus per update in a shuffled order, at a constant rate for the certified ${e.online.epochs} epochs; the weights keep fluctuating around the fixed point. In the reference runs (seeds 0-2, the only ones validated online) the endpoint objective was ${q ? `within ${q} of` : "within $5\\times10^{-4}$ (relative) of"} the batch run's of the same seed${q ? `${S.spec.p === 1 ? " (its smooth part)" : ""}, and the output spectrum within ${{ 1: "4.0-6.2%", 2: "4.7-7.1%", 3: "5.5-23.7%" }[S.spec.p]} of the batch spectrum` : ""}.`;
  }
  function setSwitch(html) { switchBox.innerHTML = html; ui.renderMath(switchBox); switchBox.hidden = !html; }
  function stateNotes(S) {
    const e = S.entry, out = [];
    if (e.init.kind === "warm") out.push(`Starts from the converged ${C.describe(e.init.source).short}, a chosen solution: from random starts most seeds lost units, and some fewer-unit solutions reach a lower objective.`);
    if (e.id === "ring.geometric.signed.whiten") out.push("Whitening this code is stiff: the preset uses $\\eta_W=0.005$; from random starts 4 of 5 runs converged at 0.01 and none at 0.02.");
    else if (e.note && run.kind !== "replay") out.push(C.prettyReason(e.note, true));
    if (S.D.name === "rotation_geom") out.push("The inputs are the raw increments $p_t$, rescaled to unit mean squared norm; no predictive features are involved.");
    else if (S.D.kind === "rotation") out.push("The features $\\tilde x=Bp$ were computed offline from inverse covariances of the whole run: that step is not local, and this is not the learning rule of Zenari and colleagues.");
    return out.join(" ");
  }

  // ------------------------------------------------------------------ transport
  function makeTransport(replay) {
    tr?.destroy();
    trBox.replaceChildren();
    tr = ui.transport({ parent: trBox, watch: fig, replay, autoplay: first, speeds: replay ? [1, 4] : SPEEDS, speed: replay ? 1 : 4,
      timeFmt: t => `${run.mode === "online" ? "epoch" : "step"} ${fmtStep(t)}`,
      onTick: speed => {
        tick++;
        let f = null;
        if (run.kind === "replay") {
          if (tick % Math.max(1, Math.round(8 / speed)) !== 0) return null;
          if (run.ri >= run.rp.length - 1) return null;
          run.ri++;
          const r = run.rp.frame(run.ri);
          f = frameOf(r, run.id);
          if (r.last) { f.done = true; f.doneLabel = `end of the replay: step ${fmtStep(run.rp.finalStep)}, ${run.rp.finalReason === "cap" ? "stopped at the step cap without converging" : run.rp.finalReason}`; }
        } else {
          const s = run.sim.step(speed, { timeBudgetMs: 6 });
          f = frameOf(s, run.id);
          const lab = doneLabel(s);
          if (lab) { f.done = true; f.doneLabel = lab; }
          else if (s.overBudget) tr.setStatus("past the validated step budget");
        }
        pushTrace(f);
        last = f;
        const all = f.done || run.kind === "replay", dom = all || domDue();
        drawLight(f, { circuitToo: dom });
        if (all || (dom && heavyDue())) drawHeavy(f);
        else if (dom) drawMats(f);
        return f;
      },
      onSeek: f => { draw(f); },
      onReset: () => {
        segs = [{ id: run.id, x: [], J: [], lr: [] }]; switches = []; offset = 0;
        const f = run.kind === "replay" ? (run.ri = 0, frameOf(run.rp.frame(0), run.id)) : frameOf(run.sim.reset({ seed: run.seed }), run.id);
        pushTrace(f); draw(f);
        return f;
      } });
    first = false;
  }
  function doneLabel(s) {
    if (s.reason === "criterion") {
      const ex = run.info.entry.expected?.["steps_to_1e-04"], fresh = segs.length === 1;
      return `converged at step ${fmtStep(s.n)}${fresh && ex ? ` (validation seeds: ${ex.min === ex.max ? ex.min : `${ex.min}-${ex.max}`})` : ""}`;
    }
    if (s.reason === "epochs") return `${s.n} epochs: the certified length of an online run`;
    if (s.reason === "M_not_pd") return "stopped: M lost positive definiteness";
    if (s.reason === "nonfinite") return "stopped: the weights diverged";
    if (s.reason === "infer_unconverged") return "stopped: inference did not converge";
    return null;
  }

  // ------------------------------------------------------------------ loading a state (a dial change or a link)
  // notice: a sentence saying what was requested but not loaded (an unknown preset id); it leads the transition note.
  async function load(id, { via = "dial", force = false, quiet = false, notice = "" } = {}) {
    if (!id) return;
    if (id === run.id && !force) return;
    const my = ++token;
    const entry = m.state(id);
    tr?.pause();
    let S;
    try { S = await stInfo(id); } catch (e) { console.error(e); return; }
    if (my !== token) return;
    const prev = run.id, prevInfo = run.info;
    let kind = "reset", reason = "", seedNote = "", modeNote = "";
    if (entry.status === "replay") {
      run.rp = await E.createReplay(m, id); if (my !== token) return;
      if (run.seed !== 0) { seedNote = `The replay is the run of seed 0, not seed ${run.seed}.`; run.seed = 0; }
      run.sim = null; run.kind = "replay"; run.ri = 0; run.mode = "batch"; reason = "replay";
    } else {
      const mode = wantMode === "online" && entry.online ? "online" : "batch";
      if (wantMode === "online" && !entry.online) { modeNote = "Online learning is not certified for this preset, so it learns in batch mode."; wantMode = "batch"; }
      if (mode === "online" && run.seed >= ONLINE_SEEDS) { seedNote = `Online runs were validated for seeds 0-2 only, so this run uses seed 0, not seed ${run.seed}.`; run.seed = 0; }
      const sameData = run.kind === "live" && run.sim && run.mode === mode && prevInfo?.D.name === S.D.name && via !== "seed" && via !== "mode" && !seedNote;   // a seed snapped to 0 is a new seed
      if (entry.init.kind === "warm") { setSwitch(`Computing this preset's start (the converged ${C.describe(entry.init.source).short})…`); await E.prepareInit(m, id, run.seed); if (my !== token) return; }
      if (sameData) {
        let res;
        try { res = run.sim.switchTo(id); } catch (e) { console.error(e); return; }
        kind = res.kind; reason = res.reason;
      } else {
        try { run.sim = await E.createSim(m, id, { seed: run.seed, mode }); } catch (e) { console.error(e); return; }
        if (my !== token) return;
        reason = !prevInfo ? "first load" : via === "seed" ? "new seed" : via === "mode" ? "learning mode changed" : prevInfo.D.name !== S.D.name ? "another dataset" : run.kind === "replay" ? "the previous run was a replay" : "learning mode differs";
      }
      run.kind = "live"; run.rp = null; run.mode = mode;
    }
    run.id = id; run.info = S;
    C.heroState.set(id); ctx.emit("hero:state", id);
    // views and controls for the new state
    buildViews(S);
    buildStats(S);
    nowText(S);
    modeSeg.set(run.mode); modeSeg.setDisabled("online", !entry.online);
    modeHelp.innerHTML = modeText(S); ui.renderMath(modeHelp);
    seedSel.set(run.seed);
    seedSel.select.disabled = run.kind === "replay";
    [...seedSel.select.options].forEach((o, i) => { o.disabled = run.mode === "online" && i >= ONLINE_SEEDS; });
    refreshDials();
    if (!C.MATRIX_BY[S.dials.matrix]?.hero && moreEl) moreEl.open = true;   // the extra matrices live in "More controls"
    // the transition message
    const prevName = prev ? C.describe(prev).short : "";
    let msg = "";
    if (kind === "warm") msg = `<b>Warm start.</b> Kept $W$, $M$ and $\\theta$ from the converged run of the previous setting (${prevName}), a certified transition. Steps count on from the switch.`;
    else if (run.kind === "replay") msg = `<b>Replay.</b> A precomputed run of the reference code, not computed in your browser. ${C.prettyReason(entry.note, true)}`;
    else if (prev && via !== "init") {
      const why = reason === "the source has not met its criterion (switching mid-learning resets)" ? "the previous run had not converged, and switching mid-learning is not certified"
        : reason === "not a certified warm transition" ? `${prevName} → this setting is not a certified warm transition`
        : reason === "warm transitions are certified from batch runs only" ? "warm transitions are certified from batch runs only" : reason;
      msg = `<b>Restarted</b> from this preset's own initial condition (seed ${run.seed}): ${why}.`;
    }
    setSwitch([notice, seedNote, modeNote, msg, stateNotes(S)].filter(Boolean).join(" "));
    // transport
    if (!tr || (run.kind === "replay") !== !!tr._replay) { makeTransport(run.kind === "replay"); tr._replay = run.kind === "replay"; tr.reset(); }
    else if (kind === "warm") {
      offset = last ? last.t : 0; switches.push(offset); segs.push({ id, x: [], J: [], lr: [] });
      tr.clearHistory();
      const f = frameOf(run.sim.snapshot(), id); pushTrace(f); tr.record(f); draw(f);
    } else tr.reset();
    ensureInside();
    renderDetails(S);
    if (!quiet || notice || seedNote || modeNote) ctx.setParams({ preset: id === C.BASELINE ? null : id, seed: run.seed ? run.seed : null, mode: run.mode === "online" ? "online" : null });
    if (via !== "init" && !ui.reducedMotion()) tr.play();
  }

  function renderDetails(S) {
    const e = S.entry, r = e.rates, sp = S.spec, ex = e.expected?.["steps_to_1e-04"];
    const ar = run.mode === "online" ? { eta_W: e.online.eta, eta_M: e.online.eta * r.eta_M / r.eta_W, eta_theta: e.online.eta * r.eta_theta / r.eta_W } : r;
    const box = ctx.slot("details");
    box.innerHTML = `In batch mode each step infers $Y$ for all ${S.D.T} stimuli (a Cholesky solve for signed outputs, coordinate descent to a residual of $10^{-10}$ otherwise), then updates $W$, $M$ and $\\theta$ together from the batch averages. "Converged" means a learning residual below $10^{-4}$, the manifest's criterion for the browser. A dial change keeps the weights only where a warm start from a converged run was validated; otherwise the circuit restarts, and the note under the dials says which happened.
      <br><b>Now:</b> <code>${e.id}</code> on ${S.D.ds.label || S.D.name}; $k=${e.k}$ neurons, $\\lambda=${sp.lam}$, $\\alpha=${sp.alpha}$, $p=${sp.p}$, $\\beta=${sp.beta}$, $\\gamma=${sp.gamma}$; ${run.mode === "online" ? "online" : "batch"} rates $\\eta_W=${+ar.eta_W.toPrecision(3)}$, $\\eta_M=${+ar.eta_M.toPrecision(3)}$, $\\eta_\\theta=${+ar.eta_theta.toPrecision(3)}$ ($\\rho=${+(r.eta_M / r.eta_W).toPrecision(3)}$), seed ${run.seed}.
      Start: ${e.init.kind === "random" ? `random $W$ (scale ${e.init.w_scale}), $M=${e.init.m0}I$, $\\theta=0$` : `the converged ${e.init.source}`}.
      ${run.kind === "replay" ? "A replay of seed 0's run, which stopped at the step cap; none of the five validation seeds crossed the criterion." : ex && ex.min >= 0 ? `Validation (batch, seeds 0-4): ${ex.min}-${ex.max} steps to the criterion; step budget ${e.live_budget_steps}.` : ""}
      ${e.online ? `Online recipe: rate ${e.online.eta} for ${e.online.epochs} epochs.` : ""}
      The circuit shows the ${S.D.d} input coordinates; feedforward and off-diagonal lateral edges are drawn when above 3% of a fixed display scale (the converged weights' largest entry), and self-weights are not drawn.`;
    ui.renderMath(box);
  }

  // ------------------------------------------------------------------ the stimulus sweep and stimulus hover
  function setStim(i, hover) {
    if (i == null || i < 0) { stimHover = false; return; }
    stimHover = !!hover; if (stim !== i) { stim = i; drawLight(last); }
  }
  let acc = 0;
  ui.animate(fig, dt => {
    if (!sweepOn || stimHover || !run.info || run.info.D.kind === "gauss") return;
    acc += dt;                                   // at most ~20 redraws a second
    if (acc < 0.05) return;
    stim = (stim + Math.max(1, Math.round(acc * (run.info.D.kind === "rotation" ? 60 : 24)))) % run.info.D.T; acc = 0;
    if (!tr?.playing) drawLight(last);   // while playing, the next tick draws it
  });

  // ------------------------------------------------------------------ URL state
  // An id that is not in the manifest is not replaced silently: the baseline loads and the note says so.
  const readParams = q => {
    const want = q.get("preset");
    const known = !want || (m.has(want) && C.dialsOf(m, want));
    const sd = +(q.get("seed") ?? 0);
    return { id: known ? (want || C.BASELINE) : C.BASELINE, unknown: known ? null : want,
      seed: SEEDS.includes(sd) ? sd : 0, mode: q.get("mode") === "online" ? "online" : "batch" };
  };
  const unknownNote = p => p.unknown ? `<b>No preset “${esc(p.unknown)}”</b> is offered here, so the circuit shows the PCA subspace instead.` : "";
  const p0 = readParams(ctx.params);
  run.seed = p0.seed; wantMode = p0.mode;
  await load(p0.id, { via: "init", force: true, quiet: true, notice: unknownNote(p0) });
  ctx.onParams(q => {
    const p = readParams(q);
    const changed = p.seed !== run.seed || p.mode !== wantMode;
    run.seed = p.seed; wantMode = p.mode;
    if (p.id !== run.id || changed || p.unknown) load(p.id, { via: changed ? "seed" : "link", force: true, quiet: true, notice: unknownNote(p) });
  });
  window.addEventListener("palettechange", () => drawLight(last));
}
