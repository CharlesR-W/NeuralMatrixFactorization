// Section "versus" (Is the learning rule an algorithm, or only like one?). Contract: DESIGN.md; maths: MATH.md 3.
// One stepped figure (versus-pair): a preset's circuit learning beside a factorization iterate started from the
// circuit's own start (MATH.md 3.5). Steps, each a view of the same two-sided layout: 1 linear code with the exact
// preconditioned iterate; 2 rectified code with the iterate and its memory term; 3 linear code with plain gradient
// descent and a fitted step (MATH.md 3.4). The context rail holds the sketch, the equation box and the transport.
// The correspondence table (versus-fig-table) is static HTML in the fragment.
import * as ui from "./ui.js";
import { lineChart, heatmap } from "./charts.js";
import { ringPlot } from "./ring.js";
import { catColor } from "./palette.js";
import { sketch } from "./sketch.js";
import { eqbox } from "./eqbox.js";
import * as E from "./engine/index.js";

// Ring codes with a measured plain-gradient fit (MATH.md 3.4: c fitted on seed 0 at the circuit's rate).
const CODES = {
  signed: { state: "ring.geometric.signed.decay", c: 4.18, horizon: 400 },
  nonneg: { state: "ring.geometric.nonneg.decay", c: 12.5, horizon: 800 },
};
const STEPS = [
  { id: "linear", label: "Linear", code: "signed", plain: false, glyph: "linear", markLabel: "the preconditioner",
    text: "Linear neurons: the circuit's code and the algorithm's agree to rounding at every step." },
  { id: "rectified", label: "Rectified", code: "nonneg", plain: false, glyph: "rectified", markLabel: "the preconditioner",
    text: "Rectified neurons: the algorithm needs one extra term, a memory of how far each silent neuron's net drive fell short of firing at the previous step; with it they agree to rounding." },
  { id: "plain", label: "Without <i>M</i>", code: "signed", plain: true, glyph: "linear", markLabel: "left out",
    text: "Plain gradient descent, without $M$, even with its step size fitted to the circuit: in this run the codes drift apart." },
];
const FIRST = STEPS[0].id;
const EXACT = 1e-9;   // a relative code difference below this is rounding (inference is solved to 1e-12)
const SELECTED = 3;   // neuron 4 is selected on entry, as in the hero

export async function init(root, ctx) {
  const slot = ctx.slot("pair");
  const m = await E.loadManifest();
  const codes = Object.values(CODES);
  const [fixtures, ring] = await Promise.all([Promise.all(codes.map(c => m.fixture(c.state))), m.dataset("ring")]);
  const ref = {};   // per state: converged seed-0 reference (Gram norm for the gap, colour ranges)
  codes.forEach((c, i) => {
    const f = fixtures[i].batch.final, Y = E.Mat.from(f.Y), M = E.Mat.from(f.M);
    let ymax = 0; for (const v of Y.a) ymax = Math.max(ymax, Math.abs(v));
    let mall = 0; for (const v of M.a) mall = Math.max(mall, Math.abs(v));
    ref[c.state] = { gramNorm: E.linalg.frob(E.linalg.matmulABt(Y, Y)), ymax, mall };
  });

  // ------------------------------------------------------------------ layout: chips, then the rail and the view
  slot.replaceChildren();
  const stepOf = id => STEPS.find(s => s.id === id) || STEPS[0];
  const chips = ui.steps({ parent: slot, label: "Comparisons", items: STEPS, value: ctx.param("step", FIRST),
    onChange: id => { ctx.setParams({ step: id === FIRST ? null : id }); rebuild(); },
    onInvalid: () => ctx.setParams({ step: null }, { keepAnchor: true }) });
  const L = ui.simLayout({ parent: slot, side: 260, sideFirst: true });
  const skHost = ui.h("div", { class: "sk-host" }), eqHost = ui.h("div"), trHost = ui.h("div", { class: "versus-tr" });
  L.side.append(skHost, eqHost, trHost);
  const sk = sketch(skHost, { kind: "net", nIn: 4, nOut: 3, mark: "M", markLabel: STEPS[0].markLabel, glyph: "linear" });
  const box = eqbox(eqHost, { state: CODES.signed.state, mode: "circuit", mark: ["learning"] });

  const tr = ui.transport({
    parent: trHost, watch: ctx.$("#versus-fig-pair"), autoplay: true, speeds: [1, 4, 16], speed: 4,
    timeFmt: t => `step ${ui.fmtInt(t)}`,
    onTick: speed => tick(speed),
    onReset: () => resetRun(),
    onSeek: f => { drawFrame(f); if (run?.chartStale) drawChart(); },
  });

  const mkPanel = side => {
    const eq = ui.h("div", { class: "versus-eq" });
    const code = ui.h("div", { class: "versus-code" });
    const matBox = ui.h("div", { class: "versus-mat" });
    const matTitle = ui.h("div", { class: "chart-title" });
    const name = ui.h("span", { class: "versus-pname" });
    const p = ui.h("div", { class: `versus-panel versus-${side}` },
      ui.h("div", { class: "versus-ptitle" }, ui.h("span", { class: "versus-pk", text: side === "left" ? "Circuit" : "Algorithm" }), name),
      eq,
      ui.h("div", { class: "versus-views" },
        ui.h("div", { class: "versus-codebox" }, ui.h("div", { class: "chart-title", html: "code <i>Y</i>" }), code),
        ui.h("div", { class: "versus-matbox" }, matTitle, matBox)));
    return { el: p, eq, code, matBox, matTitle, name };
  };
  const Lp = mkPanel("left"), Rp = mkPanel("right");
  const badgeSym = ui.h("span", { class: "versus-badge-sym" }), badgeVal = ui.h("span", { class: "versus-badge-val" }), badgeK = ui.h("span", { class: "versus-badge-k" });
  const badge = ui.h("div", { class: "versus-badge", title: "max |Y_c − Y_i| over all entries, relative to the largest circuit response at this step" }, badgeSym, badgeVal, badgeK);
  const pair = ui.h("div", { class: "versus-pair" }, Lp.el, badge, Rp.el);
  const scope = ui.h("p", { class: "versus-scope", html: "On the training set, with exact batch inference, matched effective decay rates and the same start; $G$ is the gradient of the fit with respect to the codes $Y$, times the number of stimuli $T$." });

  const cGap = ui.h("div");
  const chartBox = ui.h("div", { class: "versus-chart" }, ui.h("div", { class: "chart-title" }, ui.h("span", { html: "Gap between the two codes' $Y^\\top Y$" }), ui.h("span", { class: "mute", text: "relative, log scale" })), cGap);
  L.view.append(ui.h("div", { class: "versus-view" }, scope, pair, chartBox));
  ctx.renderMath(slot);

  const gapChart = lineChart(cGap, { series: [], ylog: true, yrange: [1e-17, 10], tickValues: [1, 1e-5, 1e-10, 1e-15], xlabel: "step", ylabel: "gap", height: 124, legend: false, yfmt: pow10,
    refs: [{ y: 1e-13, label: "rounding level", color: "--mute-2" }] });

  // ------------------------------------------------------------------ selection: hover follows, a tap or click stays
  let run = null, views = null, gen = 0, started = false;
  let pick = SELECTED, hover = null, hsrc = null;
  function syncSel() {
    if (!views) return;
    const a = hover ?? pick;
    if (hsrc !== "l") views.lCode.highlight(a);
    if (hsrc !== "r") views.rCode.highlight(a);
    views.lMat.mark(a == null ? null : a, null); views.rMat.mark(a == null ? null : a, null);
  }
  const onHover = src => a => { hover = a; hsrc = a == null ? null : src; syncSel(); };
  const onClick = a => { pick = a; hover = null; hsrc = null; views.lCode.highlight(a); views.rCode.highlight(a); syncSel(); };

  // ------------------------------------------------------------------ the run
  function config() {
    const s = stepOf(chips.get()), code = CODES[s.code], e = m.state(code.state), signed = e.spec.psi === "signed";
    const eta = e.rates.eta_W;
    return { step: s, code, e, signed, eta, plain: s.plain, precond: s.plain ? "none" : signed ? "ema" : "ema_memory", s: s.plain ? code.c * eta : eta, horizon: code.horizon };
  }

  async function rebuild() {
    const my = ++gen;
    const cfg = config();
    sk.update({ glyph: cfg.step.glyph, markLabel: cfg.step.markLabel });
    box.set({ state: cfg.code.state, mark: cfg.signed ? ["learning"] : ["learning", 2] });
    const sim = await E.createSim(m, cfg.e.id, { seed: 0, mode: "batch" });
    if (my !== gen) return;
    run = { cfg, sim, it: null, xs: [], gap: [] };
    buildViews(cfg);
    describe(cfg);
    tr.reset();
    if (started && !ui.reducedMotion()) tr.play();
    started = true;
  }

  function resetRun() {
    if (!run) return null;
    const { sim, cfg } = run;
    sim.reset({ seed: 0 });
    run.it = E.iterateFromState(sim.state, sim.X, sim.spec, { s: cfg.s, precond: cfg.precond, etaP: cfg.eta });
    run.xs = []; run.gap = [];
    const s0 = sim.snapshot({ gram: false });
    record(s0, run.it.snapshot({ gram: false }));
    let m0 = 0; for (const v of s0.Y.a) m0 = Math.max(m0, Math.abs(v));
    const rg = 1.05 * Math.max(ref[cfg.e.id].ymax, m0);   // covers the start and the converged code, so nothing is clipped
    views.lCode.update({ range: rg }); views.rCode.update({ range: rg });
    const f = frameOf();
    drawChart();
    return f;
  }

  function record(a, b) {
    run.xs.push(a.n); run.gap.push(gramGap(a.Y, b.Y) / ref[run.cfg.e.id].gramNorm);
  }

  function tick(speed) {
    if (!run || !run.it) return null;
    const { sim, it, cfg } = run, t0 = performance.now();
    let stop = null;
    for (let i = 0; i < speed; i++) {
      if (sim.n >= cfg.horizon) { stop = "horizon"; break; }
      const a = sim.step(1, { stopAtCriterion: false, stopAtEnd: true });
      const b = it.step(1);
      if (a.reason !== "running" && a.reason !== "epochs" && a.reason !== "criterion") { stop = a.reason; break; }
      if (b.reason !== "running") { stop = "iterate " + b.reason; break; }
      record(sim.snapshot({ gram: false }), it.snapshot({ gram: false }));
      if (performance.now() - t0 > 9) break;
    }
    const end = !!stop || sim.n >= cfg.horizon;
    const dom = end || domDue();
    if (end || (dom && chartDue())) drawChart(); else run.chartStale = true;
    const f = frameOf(!end && !dom);
    if (end) { f.done = true; f.doneLabel = stop && stop !== "horizon" ? `stopped: ${stop}` : `end (${ui.fmtInt(cfg.horizon)} steps)`; }
    return f;
  }

  // while playing: the two matrices (canvas) every frame, the two codes (canvas) every other frame, the badge at most
  // every 100 ms and the chart every 300 ms (ui.every aligns these with the transport readout); everything on reset,
  // seek, pause and at the end
  const domDue = ui.every(100), chartDue = ui.every(300);
  function frameOf(canvasOnly = false) {
    const a = run.sim.snapshot({ gram: false }), b = run.it.snapshot({ gram: false });
    const i = run.xs.length - 1;
    const f = { t: a.n, i, Yc: a.Y.copy(), Yi: b.Y.copy(), M: a.M.copy(), P: b.P ? b.P.copy() : covOf(b.Y), code: codeDiff(a.Y, b.Y) };
    drawFrame(f, canvasOnly);
    return f;
  }

  // ------------------------------------------------------------------ views
  function buildViews(cfg) {
    const k = cfg.e.k, r = ref[cfg.e.id];
    const colors = Array.from({ length: k }, (_, a) => catColor(a));
    const codeView = (box, src) => ringPlot(box, { angles: ring.theta, fields: [], size: 158, range: r.ymax * 1.05, colors, signed: cfg.signed,
      tooltip: (a, i) => ui.tipRows(`neuron ${a + 1}`, [{ name: "stimulus angle", value: `${Math.round(ring.theta[i] * 180 / Math.PI)}°` }]),
      onHover: onHover(src), onClick });
    Lp.code.replaceChildren(); Rp.code.replaceChildren(); Lp.matBox.replaceChildren(); Rp.matBox.replaceChildren();
    const mrange = [-1.25 * r.mall, 1.25 * r.mall];
    const matTip = name => (i, j, v) => ui.tipRows(`${name}, neurons ${i + 1} and ${j + 1}`, [{ name: "value", value: ui.fmt(v) }]);
    views = {
      lCode: codeView(Lp.code, "l"), rCode: codeView(Rp.code, "r"),
      lMat: heatmap(Lp.matBox, { values: new Float64Array(k * k), rows: k, cols: k, map: "div", range: mrange, size: 118, colorbar: false, role: "M", tooltip: matTip("M") }),
      rMat: heatmap(Rp.matBox, { values: new Float64Array(k * k), rows: k, cols: k, map: "div", range: mrange, size: 118, colorbar: false, role: cfg.plain ? null : "M",
        tooltip: matTip(cfg.plain ? "⟨yyᵀ⟩" : "preconditioner") }),
    };
    Lp.matTitle.replaceChildren(ui.roleTag("M"), ui.h("span", { class: "mute", text: "lateral weights" }));
    Rp.matTitle.replaceChildren(...(cfg.plain ? [ui.h("span", { class: "versus-mt", text: "⟨yyᵀ⟩ of the code (inside the gradient only)" })]
      : [ui.roleTag("M"), ui.h("span", { class: "mute", text: "preconditioner" })]));
    syncSel();
  }

  function describe(cfg) {
    const eta = num(cfg.eta), Mn = "\\cM{M}_{n+1}", G = "G(\\cy{Y}_n)";
    Lp.name.textContent = "batch learning";
    Lp.eq.innerHTML = `<div class="versus-pars">$\\eta_W=\\eta_M=a=${eta}$</div>`;
    const ema = `<div>$${Mn}=(1-a)\\cM{M}_n+a\\,\\langle \\cy{y}\\cy{y}^\\top\\rangle_n$</div>`;
    let req;
    if (cfg.plain) {
      Rp.name.textContent = "plain gradient descent";
      req = `<div>$\\cy{Y}_{n+1}=\\cy{Y}_n-s\\,${G}$</div><div>$s=c\\,a=${num(cfg.code.c)}\\times${eta}=${num(cfg.s)}$ <span class="versus-fitbadge">fitted</span></div>`;
    } else if (cfg.signed) {
      Rp.name.innerHTML = "preconditioned by <i>M</i>";
      req = `<div>$\\cy{Y}_{n+1}=\\cy{Y}_n-a\\,${Mn}^{-1}\\,${G}$</div>${ema}`;
    } else {
      Rp.name.textContent = "preconditioned, with memory";
      req = `<div>$\\cy{y}_{n+1}=\\arg\\min_{\\cy{y}\\ge0}\\tfrac12\\cy{y}^\\top ${Mn}\\cy{y}-\\cy{y}^\\top b_n$</div>` +
        `<div>$b_n=${Mn}\\cy{y}_n-a\\,G_n+\\underbrace{(1-a)\\,h_n}_{\\text{memory}}$</div>${ema}`;
    }
    Rp.eq.innerHTML = req;
    ctx.renderMath(Lp.eq); ctx.renderMath(Rp.eq);
  }

  function drawFrame(f, canvasOnly = false) {
    if (!views || !f) return;
    views.lMat.update({ values: f.M.a }); views.rMat.update({ values: f.P.a });
    if (canvasOnly && (drawFrame.n = (drawFrame.n || 0) + 1) % 2) return;   // the two codes at ~30 Hz, together
    views.lCode.update({ fields: f.Yc.toRows() }); views.rCode.update({ fields: f.Yi.toRows() });
    if (canvasOnly) return;
    const exact = f.code < EXACT;
    badge.classList.toggle("is-equal", f.i === 0 || exact);
    setText(badgeSym, f.i === 0 ? "=" : exact ? "≈" : "≠");
    setText(badgeVal, f.i === 0 ? "same start" : fmtSci(f.code));
    setText(badgeK, f.i === 0 ? "" : exact ? "codes agree to rounding" : "largest code difference");
    gapChart.setCursor(f.t);
  }

  function drawChart() {
    run.chartStale = false;
    gapChart.update({ series: [{ name: "gap", x: run.xs.slice(1), y: run.gap.slice(1).map(v => Math.max(v, 1e-17)), color: "--fg", width: 1.8 }], xrange: [0, run.cfg.horizon] });
  }

  ctx.onParams(q => { const before = chips.get(); chips.set(q.get("step") ?? FIRST); if (chips.get() !== before) rebuild(); });
  await rebuild();
}

const setText = (el, s) => { if (el.textContent !== s) el.textContent = s; };

// ‖Y_cᵀY_c − Y_iᵀY_i‖_F computed as ‖DᵀY_c + Y_iᵀD‖_F (D = Y_c − Y_i) through k × k products, so that a gap at
// rounding level is not lost to cancellation between two large Gram norms.
function gramGap(Yc, Yi) {
  const k = Yc.r, T = Yc.c;
  const D = new Float64Array(k * T);
  for (let i = 0; i < D.length; i++) D[i] = Yc.a[i] - Yi.a[i];
  const dot = (A, a, B, b) => { let s = 0; const oa = a * T, ob = b * T; for (let t = 0; t < T; t++) s += A[oa + t] * B[ob + t]; return s; };
  let pp = 0, qq = 0, pq = 0;
  const DD = new Float64Array(k * k), Bc = new Float64Array(k * k), Bi = new Float64Array(k * k);
  for (let a = 0; a < k; a++) for (let b = 0; b < k; b++) { DD[a * k + b] = dot(D, a, D, b); Bc[a * k + b] = dot(D, a, Yc.a, b); Bi[a * k + b] = dot(D, a, Yi.a, b); }
  for (let a = 0; a < k; a++) for (let b = 0; b < k; b++) {
    pp += DD[a * k + b] * dot(Yc.a, a, Yc.a, b);
    qq += DD[a * k + b] * dot(Yi.a, a, Yi.a, b);
    pq += Bc[a * k + b] * Bi[b * k + a];
  }
  return Math.sqrt(Math.max(0, pp + 2 * pq + qq));
}
function codeDiff(A, B) { let d = 0, m = 0; for (let i = 0; i < A.a.length; i++) { d = Math.max(d, Math.abs(A.a[i] - B.a[i])); m = Math.max(m, Math.abs(A.a[i])); } return m ? d / m : 0; }
function covOf(Y) { const C = E.linalg.matmulABt(Y, Y); for (let i = 0; i < C.a.length; i++) C.a[i] /= Y.c; return C; }
function num(v) { return +(+v).toPrecision(3) + ""; }
function fmtSci(v, d = 1) {
  if (!Number.isFinite(v)) return "n/a";
  if (v === 0) return "0";
  if (v >= 1e-2 && v < 10) return ui.fmtPct(v, v < 0.1 ? 1 : 0);
  const e = Math.floor(Math.log10(v)), mnt = v / Math.pow(10, e);
  const sup = String(e).replace("-", "⁻").replace(/\d/g, c => "⁰¹²³⁴⁵⁶⁷⁸⁹"[c]);
  return d === 0 ? `10${sup}` : `${mnt.toFixed(d)}×10${sup}`;
}
function pow10(v) { const e = Math.round(Math.log10(v)); return "10" + String(e).replace("-", "⁻").replace(/\d/g, c => "⁰¹²³⁴⁵⁶⁷⁸⁹"[c]); }
