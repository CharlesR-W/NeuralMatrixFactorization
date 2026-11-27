// Section "versus" (Neuron vs algorithm, side by side). Contract: DESIGN.md section 2; maths: MATH.md section 3.
// Figure 1 (versus-pair): a certified preset's circuit learning live, beside the factorization iterate initialised from
// the circuit's start (MATH.md 3.5), with one "break the match" control. Figure 2 (versus-table): the parameter
// correspondence, built in sec_versus_table.js.
import * as ui from "./ui.js";
import { lineChart, heatmap } from "./charts.js";
import { ringPlot } from "./ring.js";
import { circuit } from "./circuit.js";
import { catColor } from "./palette.js";
import * as E from "./engine/index.js";
import { buildTable } from "./sec_versus_table.js";

// Ring codes with a measured plain-gradient fit (MATH.md 3.4: c fitted on seed 0 at the circuit's rate).
const CODES = [
  { id: "signed", state: "ring.geometric.signed.decay", label: "signed", c: 4.18, horizon: 400 },
  { id: "shsigned", state: "ring.shifted.signed.decay", label: "signed, shifted", c: 4.79, horizon: 400 },
  { id: "nonneg", state: "ring.geometric.nonneg.decay", label: "rectified", c: 12.5, horizon: 800 },
  { id: "shnonneg", state: "ring.shifted.nonneg.decay", label: "rectified, shifted", c: 14.0, horizon: 600 },
  { id: "l1", state: "ring.geometric.l1.decay", label: "sparse, ℓ₁", c: 9.5, horizon: 2000 },
];
const GAUSS = { id: "gauss", state: "gauss.signed.p2_0", label: "Gaussian, ρ = 2", horizon: 400 };
const BREAKS = [
  { value: "none", label: "nothing", note: "The exact identity: same step $\\eta$, the circuit's own $M$ as preconditioner." },
  { value: "decay", label: "unmatch the decays", note: "Switches to the Gaussian preset, the only certified $p=2$ state with $\\eta_M\\gamma=2\\,\\eta_W\\beta$. Its code is not on a ring." },
  { value: "hyst", label: "drop the hysteresis", note: "The preconditioned iterate without the hysteresis term $(1-s)(\\psi(y)-h_n^\\top y)$, so the penalty is also scaled by $s$." },
  { value: "plain", label: "drop the preconditioner", note: "Plain proximal gradient with the step $s=c\\eta$ fitted on seed 0 (MATH.md 3.4); for constrained codes the memory term goes too." },
  { value: "online", label: "go online", note: "The circuit learns from one sample at a time; the iterate takes batch steps of $\\eta_b=1-(1-\\eta_o)^T$ (heuristic, unfitted)." },
];
const DEFAULTS = { code: "signed", brk: "none" };

export async function init(root, ctx) {
  const slot = ctx.slot("pair");
  const m = await E.loadManifest();
  const ids = [...CODES.map(c => c.state), GAUSS.state];
  const [fixtures, ring, gauss] = await Promise.all([Promise.all(ids.map(id => m.fixture(id))), m.dataset("ring"), m.dataset("gauss")]);
  const ref = {};   // per state: converged seed-0 reference (Gram norm for the gap, colour ranges)
  ids.forEach((id, i) => {
    const f = fixtures[i].batch.final, Y = E.Mat.from(f.Y), W = E.Mat.from(f.W), M = E.Mat.from(f.M);
    const C = E.linalg.matmulABt(Y, Y);
    let ymax = 0; for (const v of Y.a) ymax = Math.max(ymax, Math.abs(v));
    let wmax = 0; for (const v of W.a) wmax = Math.max(wmax, Math.abs(v));
    let mmax = 0; for (let a = 0; a < M.r; a++) for (let b = 0; b < M.r; b++) if (a !== b) mmax = Math.max(mmax, Math.abs(M.a[a * M.r + b]));
    let mall = 0; for (const v of M.a) mall = Math.max(mall, Math.abs(v));
    ref[id] = { gramNorm: E.linalg.frob(C), ymax, wmax, mmax, mall };
  });

  // ------------------------------------------------------------------ state and URL
  const st = { ...DEFAULTS, hov: null };
  const readParams = q => {
    const c = q.get("code"), b = q.get("brk");
    st.code = CODES.some(x => x.id === c) ? c : DEFAULTS.code;
    st.brk = BREAKS.some(x => x.value === b) ? b : DEFAULTS.brk;
    if (!available(st.code, st.brk).ok) st.brk = DEFAULTS.brk;
  };
  const writeParams = () => ctx.setParams({ code: st.code === DEFAULTS.code ? null : st.code, brk: st.brk === DEFAULTS.brk ? null : st.brk });
  function available(codeId, brk) {
    const code = CODES.find(c => c.id === codeId), e = m.state(code.state);
    const signed = e.spec.psi === "signed";
    if (brk === "hyst" && signed) return { ok: false, reason: "signed codes have no hysteresis term ($H\\equiv0$): the memoryless iterate is already the exact one." };
    if (brk === "online" && !e.online) return { ok: false, reason: "online learning is not certified for this preset." };
    return { ok: true };
  }
  readParams(ctx.params);

  // ------------------------------------------------------------------ layout
  slot.replaceChildren();
  const head = ui.h("div", { class: "versus-controls" });
  const codeSeg = ui.segmented({ parent: head, label: "code", options: CODES.map(c => ({ value: c.id, label: c.label, title: c.state })), value: st.code,
    onChange: v => { st.code = v; if (st.brk === "decay" || !available(st.code, st.brk).ok) st.brk = "none"; writeParams(); rebuild(); } });
  const brkDial = ui.dial({ parent: head, label: "break the match", options: BREAKS, value: st.brk,
    onChange: v => { st.brk = v; writeParams(); rebuild(); } });
  const tr = ui.transport({
    watch: ctx.$("#versus-fig-pair"), autoplay: true, speeds: [1, 4, 16], speed: 4,
    timeFmt: t => `step ${ui.fmtInt(t)}`,
    onTick: speed => tick(speed),
    onReset: () => resetRun(),
    onSeek: f => { drawFrame(f); if (run?.chartsStale) drawCharts(); },
  });
  const presetLine = ui.h("div", { class: "versus-preset" });
  const ctlRight = ui.h("div", { class: "versus-ctl-right" }, tr.el, presetLine);
  head.append(ctlRight);

  // two panels
  const mkPanel = (side) => {
    const eq = ui.h("div", { class: "versus-eq" });
    const diag = ui.h("div", { class: "versus-diag" });
    const code = ui.h("div", { class: "versus-code" });
    const matBox = ui.h("div", { class: "versus-mat" });
    const matTitle = ui.h("div", { class: "chart-title" });
    const p = ui.h("div", { class: `versus-panel versus-${side}` },
      ui.h("div", { class: "versus-ptitle" }, ui.h("span", { class: "versus-pk", text: side === "left" ? "Neurons" : "Algorithm" }), ui.h("span", { class: "versus-pname" })),
      eq, side === "left" ? diag : ui.h("div", { class: "versus-rnote" }),
      ui.h("div", { class: "versus-views" }, ui.h("div", { class: "versus-codebox" }, ui.h("div", { class: "chart-title versus-codetitle" }), code), ui.h("div", { class: "versus-matbox" }, matTitle, matBox)));
    return { el: p, eq, diag, rnote: p.querySelector(".versus-rnote"), code, matBox, matTitle, name: p.querySelector(".versus-pname"), codeTitle: p.querySelector(".versus-codetitle") };
  };
  const L = mkPanel("left"), R = mkPanel("right");
  const gapBadge = ui.h("div", { class: "versus-badge" }, ui.h("span", { class: "versus-badge-sym" }), ui.h("span", { class: "versus-badge-val" }), ui.h("span", { class: "versus-badge-k", text: "Gram gap" }));
  const pair = ui.h("div", { class: "versus-pair" }, L.el, gapBadge, R.el);

  const stats = ui.stats({ cols: 5, items: [
    { key: "gap", label: "Gram gap now", fmt: v => fmtSci(v), help: "‖Y_cᵀY_c − Y_iᵀY_i‖_F relative to the converged code's ‖YᵀY‖_F" },
    { key: "mean", label: "mean gap so far", fmt: v => fmtSci(v) },
    { key: "code", label: "code difference now", fmt: v => fmtSci(v), help: "max |Y_c − Y_i| over all entries, relative to the largest circuit response at this step" },
    { key: "Jc", label: "J, circuit", fmt: v => ui.fmt(v, 6), role: "y" },
    { key: "Ji", label: "J, iterate", fmt: v => ui.fmt(v, 6) },
  ] });
  stats.el.classList.add("versus-stats");

  const charts = ui.h("div", { class: "chart-row versus-charts" });
  const cGap = ui.h("div"), cJ = ui.h("div"), cE = ui.h("div");
  charts.append(
    ui.h("div", { class: "versus-cgap" }, ui.h("div", { class: "chart-title" }, ui.h("span", { text: "Gram gap between the two codes" }), ui.h("span", { class: "mute", text: "log scale" })), cGap),
    ui.h("div", {}, ui.h("div", { class: "chart-title" }, ui.h("span", { html: "Objective $J(Y)$" })), cJ),
    ui.h("div", {}, ui.h("div", { class: "chart-title" }, ui.h("span", { text: "Gram error" }), ui.h("span", { class: "mute", html: "$\\lVert K_\\alpha-Y^\\top Y\\rVert/\\lVert K_\\alpha\\rVert$" })), cE));
  slot.append(head, pair, stats.el, charts);
  ctx.renderMath(slot);

  const gapChart = lineChart(cGap, { series: [], ylog: true, yrange: [1e-17, 10], xlabel: "step (online: epoch)", ylabel: "relative gap", height: 210, legend: false, yfmt: pow10,
    refs: [{ y: 1e-13, label: "rounding level", color: "--mute-2" }] });
  const jChart = lineChart(cJ, { series: [], xlabel: "step", height: 210, legend: true, yfmt: v => ui.fmt(v, 3) });
  const eChart = lineChart(cE, { series: [], xlabel: "step", height: 210, legend: true, yfmt: v => ui.fmtPct(v, 0) });

  // ------------------------------------------------------------------ run
  let run = null, views = null, gen = 0, started = false;
  const sel = ui.linked(null);
  sel.on((a, src) => { if (!views) return; if (src !== "l") views.lCode.highlight?.(a); if (src !== "r") views.rCode.highlight?.(a); if (src !== "c") views.circ.highlight(a == null ? null : { kind: "y", i: a }); });

  function config() {
    const code = st.brk === "decay" ? GAUSS : CODES.find(c => c.id === st.code);
    const e = m.state(code.state), signed = e.spec.psi === "signed";
    const online = st.brk === "online";
    const eta = e.rates.eta_W, ds = e.dataset === "ring" ? ring : gauss;
    let precond = signed ? "ema" : "ema_memory", s = eta, etaP = eta, iterName = "preconditioned by a running average";
    if (st.brk === "decay") { precond = "ema"; s = e.rates.eta_W * e.spec.beta; etaP = e.rates.eta_M * e.spec.gamma; }
    if (st.brk === "hyst") { precond = "ema"; iterName = "preconditioned, no memory term"; }
    if (st.brk === "plain") { precond = "none"; s = code.c * eta; iterName = "plain proximal gradient"; }
    if (online) { const eo = e.online.eta, T = ds.T; s = etaP = (1 - Math.pow(1 - eo * e.spec.beta, T)) / e.spec.beta; }
    const horizon = online ? e.online.epochs : code.horizon;
    return { code, e, signed, online, eta, ds, precond, s, etaP, iterName, horizon };
  }

  async function rebuild() {
    const my = ++gen;
    codeSeg.set(st.code);
    brkDial.setOptions(BREAKS.map(b => { const a = available(st.code, b.value); return { ...b, disabled: !a.ok, reason: a.reason }; }), st.brk);
    codeSeg.el.classList.toggle("versus-off", st.brk === "decay");
    const cfg = config();
    const sim = await E.createSim(m, cfg.e.id, { seed: 0, mode: cfg.online ? "online" : "batch" });
    if (my !== gen) return;
    run = { cfg, sim, it: null, xs: [], gap: [], Jc: [], Ji: [], Ec: [], Ei: [], sum: 0 };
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
    run.it = E.iterateFromState(sim.state, sim.X, sim.spec, { s: cfg.s, precond: cfg.precond, etaP: cfg.etaP });
    run.xs = []; run.gap = []; run.Jc = []; run.Ji = []; run.Ec = []; run.Ei = []; run.sum = 0; run.ticks = 0;
    const s0 = sim.snapshot();
    record(s0, run.it.snapshot());
    if (views && views.lCode.update && run.cfg.ds.name === "ring") {   // a range that covers the start and the converged code, so nothing is clipped
      let m0 = 0; for (const v of s0.Y.a) m0 = Math.max(m0, Math.abs(v));
      const rg = 1.05 * Math.max(ref[run.cfg.e.id].ymax, m0);
      views.lCode.update({ range: rg }); views.rCode.update({ range: rg });
    }
    const f = frameOf();
    drawCharts();
    return f;
  }

  function record(a, b) {
    const g = gramGap(a.Y, b.Y) / ref[run.cfg.e.id].gramNorm;
    run.xs.push(a.n); run.gap.push(g); run.Jc.push(a.J); run.Ji.push(b.J); run.Ec.push(a.gramErr); run.Ei.push(b.gramErr);
    if (a.n > 0) run.sum += g;
  }

  function tick(speed) {
    if (!run || !run.it) return null;
    const { sim, it, cfg } = run, t0 = performance.now();
    let a = null, b = null, stop = null;
    for (let i = 0; i < speed; i++) {
      if (sim.n >= cfg.horizon) { stop = "horizon"; break; }
      a = sim.step(1, { stopAtCriterion: false, stopAtEnd: true });
      b = it.step(1);
      if (a.reason !== "running" && a.reason !== "epochs" && a.reason !== "criterion") { stop = a.reason; break; }
      if (b.reason !== "running") { stop = "iterate " + b.reason; break; }
      record(a, b);
      if (performance.now() - t0 > 9) break;
    }
    const end = !!stop || sim.n >= cfg.horizon;
    const dom = end || domDue();
    if (end || (dom && chartsDue())) drawCharts(); else run.chartsStale = true;
    const f = frameOf(!end, dom);
    if (end) { f.done = true; f.doneLabel = stop && stop !== "horizon" ? `stopped: ${stop}` : `end of the horizon (${ui.fmtInt(cfg.horizon)} ${cfg.online ? "epochs" : "steps"})`; }
    return f;
  }

  // lazy (while playing): the matrices (canvas) every frame, the two codes (canvas) every other frame, the circuit,
  // stat tiles and badge at most every 100 ms, the three line charts every 300 ms (ui.every aligns these with the
  // transport readout); everything on reset, seek, pause and at the end
  const domDue = ui.every(100), chartsDue = ui.every(300);
  function frameOf(lazy = false, dom = true) {
    const { sim, it } = run, a = sim.snapshot({ gram: false }), b = it.snapshot({ gram: false });
    const i = run.xs.length - 1;
    const f = { t: a.n, i, Yc: a.Y.copy(), Yi: b.Y.copy(), W: a.W.copy(), M: a.M.copy(), P: b.P ? b.P.copy() : covOf(b.Y), gap: run.gap[i], Jc: run.Jc[i], Ji: run.Ji[i], mean: i > 0 ? run.sum / i : NaN, code: codeDiff(a.Y, b.Y) };
    drawFrame(f, lazy && !dom);
    return f;
  }

  // ------------------------------------------------------------------ views
  function buildViews(cfg) {
    const k = cfg.e.k, d = cfg.ds.d, onRing = cfg.ds.name === "ring", r = ref[cfg.e.id];
    const colors = Array.from({ length: k }, (_, a) => catColor(a));
    const codeView = (box, src) => onRing
      ? ringPlot(box, { angles: cfg.ds.theta, fields: [], size: 250, range: r.ymax * 1.05, colors, signed: cfg.signed || cfg.e.spec.psi === "l1",
          tooltip: (a, i) => ui.tipRows(`neuron ${a + 1}`, [{ name: "stimulus angle", value: `${Math.round(cfg.ds.theta[i] * 180 / Math.PI)}°` }]),
          onHover: a => sel.set(a, src) })
      : heatmap(box, { values: new Float64Array(k * cfg.ds.T), rows: k, cols: cfg.ds.T, map: "div", range: [-r.ymax, r.ymax], square: false, cellH: 16, size: 320,
          xlabel: "sample t", ylabel: "neuron", colorbar: false, role: "G", tooltip: (i, j, v) => ui.tipRows(`neuron ${i + 1}, sample ${j + 1}`, [{ name: "y", value: ui.fmt(v) }]),
          onHover: i => sel.set(i, src) });
    L.code.replaceChildren(); R.code.replaceChildren(); L.diag.replaceChildren(); L.matBox.replaceChildren(); R.matBox.replaceChildren();
    const mrange = [-1.25 * r.mall, 1.25 * r.mall];
    views = {
      lCode: codeView(L.code, "l"), rCode: codeView(R.code, "r"),
      circ: circuit(L.diag, { nIn: d, nOut: k, W: new Float64Array(k * d), M: new Float64Array(k * k), height: 150, wmax: r.wmax, mmax: r.mmax, nodeColors: colors,
        onHover: hit => sel.set(hit && hit.kind === "y" ? hit.i : null, "c") }),
      lMat: heatmap(L.matBox, { values: new Float64Array(k * k), rows: k, cols: k, map: "div", range: mrange, size: 132, colorbar: false, role: "M",
        tooltip: (i, j, v) => ui.tipRows(`M, entry (${i + 1}, ${j + 1})`, [{ name: "value", value: ui.fmt(v) }]) }),
      rMat: heatmap(R.matBox, { values: new Float64Array(k * k), rows: k, cols: k, map: "div", range: mrange, size: 132, colorbar: false,
        tooltip: (i, j, v) => ui.tipRows(`entry (${i + 1}, ${j + 1})`, [{ name: "value", value: ui.fmt(v) }]) }),
    };
    if (views.lCode.highlight === undefined && views.lCode.mark) { views.lCode.highlight = a => views.lCode.mark(a, null); views.rCode.highlight = a => views.rCode.mark(a, null); }
    L.codeTitle.replaceChildren(ui.h("span", { text: onRing ? "Each neuron's response over the ring" : "The code Y (neurons × samples)" }));
    R.codeTitle.replaceChildren(ui.h("span", { text: onRing ? "The factor Y, row by row" : "The factor Y" }));
    L.matTitle.replaceChildren(ui.roleTag("M"), ui.h("span", { class: "mute", text: "lateral weights" }));
    R.matTitle.replaceChildren(ui.h("span", { text: cfg.precond === "none" ? "⟨yyᵀ⟩ of the factor" : "preconditioner P" }), ui.h("span", { class: "mute", text: cfg.precond === "none" ? "(in the gradient only)" : "" }));
  }

  function describe(cfg) {
    const e = cfg.e, r = e.rates, sp = e.spec;
    const psiTxt = { signed: "signed", nonneg: "rectified", l1: "soft threshold", nonneg_l1: "threshold-linear" }[sp.psi];
    L.name.textContent = `the circuit, ${cfg.online ? "online" : "batch"} learning`;
    R.name.textContent = cfg.iterName;
    const act = sp.psi === "signed" ? (sp.alpha ? "\\cy{y}=\\cM{M}^{-1}(\\cW{W}\\cx{x}-\\theta)" : "\\cy{y}=\\cM{M}^{-1}\\cW{W}\\cx{x}") : `\\cy{y}=\\arg\\min\\tfrac12\\cy{y}^\\top\\cM{M}\\cy{y}-\\cy{y}^\\top(\\cW{W}\\cx{x}-\\theta)+\\psi(\\cy{y})`;
    const yx = cfg.online ? "\\cy{y}\\cx{x}^\\top" : "\\langle\\cy{y}\\cx{x}^\\top\\rangle", yy = cfg.online ? "\\cy{y}\\cy{y}^\\top" : "\\langle\\cy{y}\\cy{y}^\\top\\rangle";
    const etaW = cfg.online ? e.online.eta : r.eta_W, etaM = cfg.online ? e.online.eta * r.eta_M / r.eta_W : r.eta_M;
    L.eq.innerHTML = `<div>$${act}$</div><div>$\\Delta\\cW{W}=${num(etaW)}\\,(${yx}-\\cW{W})$</div><div>$\\Delta\\cM{M}=${num(etaM)}\\,(${yy}-\\cM{M})$</div>` +
      (sp.alpha ? `<div>$\\Delta\\theta=${num(etaW)}\\,(${num(sp.alpha)}\\,${cfg.online ? "\\cy{y}" : "\\langle\\cy{y}\\rangle"}-\\theta)$</div>` : "");
    const G = "G(\\cy{Y}_n)";
    let req;
    if (cfg.precond === "none") req = `<div>$\\cy{Y}_{n+1}=\\mathrm{prox}_{s\\psi}\\big(\\cy{Y}_n-s\\,${G}\\big)$</div><div>$s=c\\,\\eta=${num(CODES.find(c => c.id === st.code).c)}\\times${num(cfg.eta)}=${num(cfg.s)}$ <span class="versus-fitbadge">fitted</span></div>`;
    else if (cfg.precond === "ema" && cfg.signed) req = `<div>$\\cy{Y}_{n+1}=\\cy{Y}_n-s\\,P_{n+1}^{-1}\\,${G}$</div><div>$P_{n+1}=(1-r)P_n+r\\,\\langle\\cy{y}\\cy{y}^\\top\\rangle_n$</div><div class="versus-pars">$s=${num(cfg.s)}$, $r=${num(cfg.etaP)}$, $P_0=\\cM{M}_0$</div>`;
    else if (cfg.precond === "ema") req = `<div>$\\cy{y}_{n+1}=\\arg\\min\\tfrac12\\cy{y}^\\top P\\cy{y}-\\cy{y}^\\top(P\\cy{y}_n-s\\,G_n)+s\\,\\psi(\\cy{y})$</div><div>$P_{n+1}=(1-s)P_n+s\\,\\langle\\cy{y}\\cy{y}^\\top\\rangle_n$, $s=${num(cfg.s)}$</div><div class="versus-pars">memory term $(1-s)H_n$ dropped</div>`;
    else req = `<div>$\\cy{y}_{n+1}=\\arg\\min\\tfrac12\\cy{y}^\\top P\\cy{y}-\\cy{y}^\\top\\big(P\\cy{y}_n-s\\,G_n+(1-s)\\,h_n\\big)+\\psi(\\cy{y})$</div><div>$P_{n+1}=(1-s)P_n+s\\,\\langle\\cy{y}\\cy{y}^\\top\\rangle_n$, $s=${num(cfg.s)}$</div><div class="versus-pars">$h_n$: the previous step's subgradient</div>`;
    R.eq.innerHTML = req;
    const notes = {
      none: "No feedforward weights: the iterate works on the factor $Y$ and the preconditioner $P$ alone" + (cfg.signed ? "." : ", plus the memory $h_n$.") + " $P$ is updated exactly as the circuit updates $M$.",
      decay: "The preconditioner averages at rate $r=\\eta_M\\gamma=" + num(cfg.etaP) + "$, the step is $s=\\eta_W\\beta=" + num(cfg.s) + "$. With unequal decays the circuit's step has an extra term in $M_nY_n$.",
      hyst: "This is the current metric-proximal step without the stored subgradient. In the circuit a silent unit switches on from a slowly moving drive; here it responds to the current gradient step.",
      plain: "No preconditioner. The ideal lateral weights $M_*=\\langle yy^\\top\\rangle/\\gamma$ enter only through the gradient, and the single step size $s$ has to stand in for $M^{-1}$.",
      online: "One iterate step per online epoch. The circuit's weights move after every sample, so within an epoch its activities do not stay fixed.",
    };
    R.rnote.innerHTML = notes[st.brk];
    ctx.renderMath(L.eq); ctx.renderMath(R.eq); ctx.renderMath(R.rnote);
    const ratio = r.eta_M * sp.gamma / (r.eta_W * sp.beta);
    const bits = [`<code>${e.id}</code>`, psiTxt, `k = ${e.k}`,
      cfg.online ? `online, η<sub>o</sub> = ${num(e.online.eta)}, ${e.online.epochs} epochs; iterate step η<sub>b</sub> = ${num(cfg.s)}` : `η = ${num(r.eta_W)}`,
      ratio === 1 ? "decays matched (η<sub>M</sub>γ = η<sub>W</sub>β)" : `decays unmatched: η<sub>M</sub>γ = ${num(r.eta_M * sp.gamma)}, η<sub>W</sub>β = ${num(r.eta_W * sp.beta)}`];
    presetLine.innerHTML = bits.join(" · ");
  }

  let drawn = 0;
  function drawFrame(f, canvasOnly = false) {
    if (!views || !f) return;
    const toRows = Y => { const out = [], T = Y.c; for (let a = 0; a < Y.r; a++) out.push(Y.a.subarray(a * T, (a + 1) * T)); return out; };
    if (canvasOnly && drawn++ % 2) { views.lMat.update({ values: f.M.a }); views.rMat.update({ values: f.P.a }); return; }   // the two codes at ~30 Hz, together
    if (views.lCode.update && run.cfg.ds.name === "ring") { views.lCode.update({ fields: toRows(f.Yc) }); views.rCode.update({ fields: toRows(f.Yi) }); }
    else { views.lCode.update({ values: f.Yc.a }); views.rCode.update({ values: f.Yi.a }); }
    views.lMat.update({ values: f.M.a }); views.rMat.update({ values: f.P.a });
    if (canvasOnly) return;
    views.circ.update({ W: f.W.a, M: f.M.a });
    stats.update({ gap: f.gap, mean: f.mean, code: f.code, Jc: f.Jc, Ji: f.Ji });
    const exact = f.gap < 1e-12;
    gapBadge.classList.toggle("is-equal", exact);
    gapBadge.querySelector(".versus-badge-sym").textContent = f.i === 0 ? "=" : exact ? "≈" : "≠";
    gapBadge.querySelector(".versus-badge-val").textContent = f.i === 0 ? "same start" : exact ? "Grams agree" : fmtSci(f.gap);
    gapBadge.querySelector(".versus-badge-k").textContent = f.i > 0 && exact ? "to rounding" : "Gram gap";
    [gapChart, jChart, eChart].forEach(c => c.setCursor(f.t));
  }

  function drawCharts() {
    run.chartsStale = false;
    const xs = run.xs, h = run.cfg.horizon;
    const gx = xs.slice(1), gy = run.gap.slice(1).map(v => Math.max(v, 1e-17));
    gapChart.update({ series: [{ name: "gap", x: gx, y: gy, color: "--fg", width: 1.8 }], xrange: [0, h] });
    jChart.update({ xrange: [0, h], series: [{ name: "circuit", x: xs, y: run.Jc, color: "--c-y", width: 2.6 }, { name: "iterate", x: xs, y: run.Ji, color: "--fg", width: 1.5, dash: true }] });
    eChart.update({ xrange: [0, h], yrange: [0, 1], series: [{ name: "circuit", x: xs, y: run.Ec, color: "--c-y", width: 2.6 }, { name: "iterate", x: xs, y: run.Ei, color: "--fg", width: 1.5, dash: true }] });
  }

  ctx.onParams(q => { const c = st.code, b = st.brk; readParams(q); if (c !== st.code || b !== st.brk) rebuild(); });
  await rebuild();

  // ------------------------------------------------------------------ figure 2
  buildTable(ctx.slot("table"), ctx);
}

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
function num(v) { return +v.toPrecision(3) + ""; }
function fmtSci(v, d = 1) {
  if (!Number.isFinite(v)) return "n/a";
  if (v === 0) return "0";
  if (v >= 1e-2 && v < 10) return ui.fmtPct(v, v < 0.1 ? 1 : 0);
  const e = Math.floor(Math.log10(v)), mnt = v / Math.pow(10, e);
  const sup = String(e).replace("-", "⁻").replace(/\d/g, c => "⁰¹²³⁴⁵⁶⁷⁸⁹"[c]);
  return d === 0 ? `10${sup}` : `${mnt.toFixed(d)}×10${sup}`;
}
function pow10(v) { const e = Math.round(Math.log10(v)); if (e % 3 !== 0) return ""; return "10" + String(e).replace("-", "⁻").replace(/\d/g, c => "⁰¹²³⁴⁵⁶⁷⁸⁹"[c]); }
