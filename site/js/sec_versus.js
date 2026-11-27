// Section "versus" (The circuit runs a factorization algorithm). Contract: DESIGN.md section 2; maths: MATH.md section 3.
// One live figure (versus-pair): a preset's circuit learning beside a factorization iterate started from the circuit's
// own start (MATH.md 3.5), either the exact preconditioned iterate or plain gradient with a fitted step (MATH.md 3.4).
// The correspondence table (versus-fig-table) is static HTML in the fragment.
import * as ui from "./ui.js";
import { lineChart, heatmap } from "./charts.js";
import { ringPlot } from "./ring.js";
import { catColor } from "./palette.js";
import * as E from "./engine/index.js";

// Ring codes with a measured plain-gradient fit (MATH.md 3.4: c fitted on seed 0 at the circuit's rate).
const CODES = [
  { id: "signed", state: "ring.geometric.signed.decay", label: "linear", c: 4.18, horizon: 400 },
  { id: "nonneg", state: "ring.geometric.nonneg.decay", label: "rectified", c: 12.5, horizon: 800 },
];
const ALGOS = [
  { value: "none", label: "preconditioned (exact)", note: "The circuit's own $M$ as the preconditioner, and the same step $a$." },
  { value: "plain", label: "plain gradient, fitted step", note: "No preconditioner and a step $s=c\\,a$ fitted to the circuit; for rectified codes the memory term goes too." },
];
const DEFAULTS = { code: "signed", brk: "none" };
const EXACT = 1e-9;   // a relative code difference below this is rounding (inference is solved to 1e-12)

export async function init(root, ctx) {
  const slot = ctx.slot("pair");
  const m = await E.loadManifest();
  const [fixtures, ring] = await Promise.all([Promise.all(CODES.map(c => m.fixture(c.state))), m.dataset("ring")]);
  const ref = {};   // per state: converged seed-0 reference (Gram norm for the gap, colour ranges)
  CODES.forEach((c, i) => {
    const f = fixtures[i].batch.final, Y = E.Mat.from(f.Y), M = E.Mat.from(f.M);
    let ymax = 0; for (const v of Y.a) ymax = Math.max(ymax, Math.abs(v));
    let mall = 0; for (const v of M.a) mall = Math.max(mall, Math.abs(v));
    ref[c.state] = { gramNorm: E.linalg.frob(E.linalg.matmulABt(Y, Y)), ymax, mall };
  });

  // ------------------------------------------------------------------ state and URL (old values fall back to the defaults)
  const st = { ...DEFAULTS };
  const readParams = q => {
    const c = q.get("code"), b = q.get("brk");
    st.code = CODES.some(x => x.id === c) ? c : DEFAULTS.code;
    st.brk = ALGOS.some(x => x.value === b) ? b : DEFAULTS.brk;
  };
  const writeParams = () => ctx.setParams({ code: st.code === DEFAULTS.code ? null : st.code, brk: st.brk === DEFAULTS.brk ? null : st.brk });
  readParams(ctx.params);

  // ------------------------------------------------------------------ layout
  slot.replaceChildren();
  const head = ui.h("div", { class: "versus-controls" });
  const codeSeg = ui.segmented({ parent: head, label: "code", options: CODES.map(c => ({ value: c.id, label: c.label, title: c.state })), value: st.code,
    onChange: v => { st.code = v; writeParams(); rebuild(); } });
  const algDial = ui.dial({ parent: head, label: "algorithm", options: ALGOS, value: st.brk,
    onChange: v => { st.brk = v; writeParams(); rebuild(); } });
  const tr = ui.transport({
    watch: ctx.$("#versus-fig-pair"), autoplay: true, speeds: [1, 4, 16], speed: 4,
    timeFmt: t => `step ${ui.fmtInt(t)}`,
    onTick: speed => tick(speed),
    onReset: () => resetRun(),
    onSeek: f => { drawFrame(f); if (run?.chartStale) drawChart(); },
  });
  head.append(ui.h("div", { class: "versus-ctl-tr" }, tr.el));

  const mkPanel = side => {
    const eq = ui.h("div", { class: "versus-eq" });
    const code = ui.h("div", { class: "versus-code" });
    const matBox = ui.h("div", { class: "versus-mat" });
    const matTitle = ui.h("div", { class: "chart-title" });
    const name = ui.h("span", { class: "versus-pname" });
    const p = ui.h("div", { class: `versus-panel versus-${side}` },
      ui.h("div", { class: "versus-ptitle" }, ui.h("span", { class: "versus-pk", text: side === "left" ? "Circuit" : "Algorithm" }), name),
      eq,
      ui.h("div", { class: "versus-views" }, ui.h("div", { class: "versus-codebox" }, ui.h("div", { class: "chart-title", text: side === "left" ? "Each neuron's response over the ring" : "The code Y, row by row" }), code),
        ui.h("div", { class: "versus-matbox" }, matTitle, matBox)));
    return { el: p, eq, code, matBox, matTitle, name };
  };
  const L = mkPanel("left"), R = mkPanel("right");
  const badgeSym = ui.h("span", { class: "versus-badge-sym" }), badgeVal = ui.h("span", { class: "versus-badge-val" }), badgeK = ui.h("span", { class: "versus-badge-k" });
  const badge = ui.h("div", { class: "versus-badge", title: "max |Y_c − Y_i| over all entries, relative to the largest circuit response at this step" }, badgeSym, badgeVal, badgeK);
  const pair = ui.h("div", { class: "versus-pair" }, L.el, badge, R.el);

  const cGap = ui.h("div");
  const chartBox = ui.h("div", { class: "versus-chart" }, ui.h("div", { class: "chart-title" }, ui.h("span", { text: "Gap between the two codes' similarity matrices" }), ui.h("span", { class: "mute", html: "$\\lVert Y_c^\\top Y_c-Y_i^\\top Y_i\\rVert_F$, relative, log scale" })), cGap);
  slot.append(head, pair, chartBox);
  ctx.renderMath(slot);

  const gapChart = lineChart(cGap, { series: [], ylog: true, yrange: [1e-17, 10], xlabel: "step", ylabel: "relative gap", height: 190, legend: false, yfmt: pow10,
    refs: [{ y: 1e-13, label: "rounding level", color: "--mute-2" }] });

  // ------------------------------------------------------------------ run
  let run = null, views = null, gen = 0, started = false;
  const sel = ui.linked(null);
  sel.on((a, src) => { if (!views) return; if (src !== "l") views.lCode.highlight(a); if (src !== "r") views.rCode.highlight(a); });

  function config() {
    const code = CODES.find(c => c.id === st.code), e = m.state(code.state), signed = e.spec.psi === "signed";
    const eta = e.rates.eta_W, plain = st.brk === "plain";
    return { code, e, signed, eta, plain, precond: plain ? "none" : signed ? "ema" : "ema_memory", s: plain ? code.c * eta : eta, horizon: code.horizon };
  }

  async function rebuild() {
    const my = ++gen;
    codeSeg.set(st.code); algDial.set(st.brk);
    const cfg = config();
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
    if (end) { f.done = true; f.doneLabel = stop && stop !== "horizon" ? `stopped: ${stop}` : `end of the horizon (${ui.fmtInt(cfg.horizon)} steps)`; }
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
    const codeView = (box, src) => ringPlot(box, { angles: ring.theta, fields: [], size: 180, range: r.ymax * 1.05, colors, signed: cfg.signed,
      tooltip: (a, i) => ui.tipRows(`neuron ${a + 1}`, [{ name: "stimulus angle", value: `${Math.round(ring.theta[i] * 180 / Math.PI)}°` }]),
      onHover: a => sel.set(a, src) });
    L.code.replaceChildren(); R.code.replaceChildren(); L.matBox.replaceChildren(); R.matBox.replaceChildren();
    const mrange = [-1.25 * r.mall, 1.25 * r.mall];
    views = {
      lCode: codeView(L.code, "l"), rCode: codeView(R.code, "r"),
      lMat: heatmap(L.matBox, { values: new Float64Array(k * k), rows: k, cols: k, map: "div", range: mrange, size: 132, colorbar: false, role: "M",
        tooltip: (i, j, v) => ui.tipRows(`M, entry (${i + 1}, ${j + 1})`, [{ name: "value", value: ui.fmt(v) }]) }),
      rMat: heatmap(R.matBox, { values: new Float64Array(k * k), rows: k, cols: k, map: "div", range: mrange, size: 132, colorbar: false,
        tooltip: (i, j, v) => ui.tipRows(`entry (${i + 1}, ${j + 1})`, [{ name: "value", value: ui.fmt(v) }]) }),
    };
    L.matTitle.replaceChildren(ui.roleTag("M"), ui.h("span", { class: "mute", text: "lateral weights" }));
    R.matTitle.replaceChildren(...(cfg.plain ? [ui.h("span", { text: "⟨yyᵀ⟩ of the code" }), ui.h("span", { class: "mute", text: "(in the gradient only)" })]
      : [ui.roleTag("M"), ui.h("span", { class: "mute", text: "preconditioner" })]));
  }

  function describe(cfg) {
    const r = cfg.e.rates, eta = num(r.eta_W);
    L.name.textContent = "batch learning";
    R.name.textContent = cfg.plain ? "plain proximal gradient" : "preconditioned by a running average";
    const act = cfg.signed ? "\\cy{y}=\\cM{M}^{-1}\\cW{W}\\cx{x}" : "\\cy{y}=\\arg\\min_{\\cy{y}\\ge0}\\tfrac12\\cy{y}^\\top\\cM{M}\\cy{y}-\\cy{y}^\\top\\cW{W}\\cx{x}";
    L.eq.innerHTML = `<div>$${act}$</div><div>$\\Delta\\cW{W}=${eta}\\,(\\langle\\cy{y}\\cx{x}^\\top\\rangle-\\cW{W})$</div><div>$\\Delta\\cM{M}=${num(r.eta_M)}\\,(\\langle\\cy{y}\\cy{y}^\\top\\rangle-\\cM{M})$</div>`;
    const G = "G(\\cy{Y}_n)";
    let req;
    const Mn = "\\cM{M}_{n+1}", ema = `<div>$${Mn}=(1-a)\\cM{M}_n+a\\,\\langle\\cy{y}\\cy{y}^\\top\\rangle_n$</div>`;
    if (cfg.plain) req = `<div>$\\cy{Y}_{n+1}=${cfg.signed ? `\\cy{Y}_n-s\\,${G}` : `\\big[\\cy{Y}_n-s\\,${G}\\big]_+`}$</div><div>$s=c\\,a=${num(cfg.code.c)}\\times${eta}=${num(cfg.s)}$ <span class="versus-fitbadge">fitted</span></div>`;
    else if (cfg.signed) req = `<div>$\\cy{Y}_{n+1}=\\cy{Y}_n-a\\,${Mn}^{-1}\\,${G}$</div>${ema}<div class="versus-pars">$a=${eta}$; $\\cM{M}_0$ is the circuit's</div>`;
    else req = `<div>$\\cy{y}_{n+1}=\\arg\\min_{\\cy{y}\\ge0}\\tfrac12\\cy{y}^\\top ${Mn}\\cy{y}-\\cy{y}^\\top b_n$</div><div>$b_n=${Mn}\\cy{y}_n-a\\,G_n+(1-a)\\,h_n$</div>${ema}<div class="versus-pars">$a=${eta}$; $h_n$: the previous step's subgradient (the memory term)</div>`;
    R.eq.innerHTML = req;
    ctx.renderMath(L.eq); ctx.renderMath(R.eq);
  }

  let drawn = 0;
  function drawFrame(f, canvasOnly = false) {
    if (!views || !f) return;
    views.lMat.update({ values: f.M.a }); views.rMat.update({ values: f.P.a });
    if (canvasOnly && drawn++ % 2) return;   // the two codes at ~30 Hz, together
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

  ctx.onParams(q => { const c = st.code, b = st.brk; readParams(q); if (c !== st.code || b !== st.brk) rebuild(); });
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
function num(v) { return +v.toPrecision(3) + ""; }
function fmtSci(v, d = 1) {
  if (!Number.isFinite(v)) return "n/a";
  if (v === 0) return "0";
  if (v >= 1e-2 && v < 10) return ui.fmtPct(v, v < 0.1 ? 1 : 0);
  const e = Math.floor(Math.log10(v)), mnt = v / Math.pow(10, e);
  const sup = String(e).replace("-", "⁻").replace(/\d/g, c => "⁰¹²³⁴⁵⁶⁷⁸⁹"[c]);
  return d === 0 ? `10${sup}` : `${mnt.toFixed(d)}×10${sup}`;
}
function pow10(v) { const e = Math.round(Math.log10(v)); if (e % 5 !== 0) return ""; return "10" + String(e).replace("-", "⁻").replace(/\d/g, c => "⁰¹²³⁴⁵⁶⁷⁸⁹"[c]); }
