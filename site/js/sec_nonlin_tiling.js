// Section "nonlin", figure 3: tiling, honestly. Measured support widths against the similarity shift alpha and the
// l1 threshold lambda (MATH.md 4.3, 4.5); the fields of a selected certified state unrolled over angle; and the
// spacing of field centres for seven units (certified) against nine units (a scan in which the tiling was uneven).
import * as ui from "./ui.js";
import * as E from "./engine/index.js";
import { lineChart } from "./charts.js";
import { catColor } from "./palette.js";
import { dotChart, range, DEG } from "./sec_nonlin_util.js";

// Certified states (widths read from the manifest) and scan values (MATH.md 4.3 / 4.5; lab/results/ring_k7_scan.json,
// groups N-a* (eta 0.3) and NL-warm-*; medians over seeds 0-4). Scan values are embedded: lab/ is not deployed.
const CERT = {
  "ring.geometric.nonneg.decay": { alpha: 0, lam: 0, label: "dense, α = 0" },
  "ring.shifted.nonneg.decay": { alpha: 0.2, lam: 0, label: "dense, α = 0.2" },
  "ring.geometric.nonneg_l1.decay": { alpha: 0, lam: 0.005, label: "sparse, α = 0, λ = 0.005" },
  "ring.shifted.nonneg_l1.decay": { alpha: 0.2, lam: 0.01, label: "sparse, α = 0.2, λ = 0.01" },
};
const SCAN_ALPHA = [{ alpha: 0.1, w: 135 }, { alpha: 0.3, w: 108 }];
const SCAN_LAM = [{ alpha: 0, lam: 0.01, w: 147 }, { alpha: 0, lam: 0.02, w: 132 }, { alpha: 0.2, lam: 0.005, w: 117 }, { alpha: 0.2, lam: 0.02, w: 102 }];
// k = 9, alpha = 0, rho = 1, nonnegative, decay: spacing CV of the 12 runs (seeds 0-3 at eta 0.05, 0.1, 0.2), all
// stopped at the 20000-step cap (lab/results/ring_k9_scan.json, groups nn-k9-a0.0-e*-r1). MATH.md 4.3: 0.10-0.17.
const K9_CV = [0.1522, 0.1119, 0.1704, 0.1468, 0.1448, 0.1079, 0.1579, 0.1403, 0.1383, 0.1031, 0.1546, 0.1375];

export async function tilingFigure(ctx, m) {
  const slot = ctx.slot("tiling");
  const ring = await m.dataset("ring");
  const ids = Object.keys(CERT);
  const fx = Object.fromEntries(await Promise.all(ids.map(async id => [id, await m.fixture(id)])));
  const med = a => { const v = [...a].sort((p, q) => p - q), n = v.length; return n % 2 ? v[(n - 1) / 2] : (v[n / 2 - 1] + v[n / 2]) / 2; };
  const wOf = id => med(m.state(id).expected.width_median.all);   // median over seeds 0-4 of each seed's median support
  let sel = ids.includes(ctx.param("state", "")) ? ctx.param("state", "") : "ring.shifted.nonneg.decay";

  slot.replaceChildren();
  const top = ui.h("div", { class: "chart-row nonlin-tilerow" });
  const aBox = ui.h("div"), lBox = ui.h("div");
  top.append(
    ui.h("div", {}, ui.h("div", { class: "chart-title", html: "<span>Width against the shift</span><span class=\"mute\">$\\lambda=0$</span>" }), aBox),
    ui.h("div", {}, ui.h("div", { class: "chart-title", html: "<span>Width against the threshold</span><span class=\"mute\">warm start from the dense tiling</span>" }), lBox));
  const key = ui.legend({ items: [{ label: "certified state (click to show)", color: "--fg", shape: "dot" }, { label: "measured in a scan, no certified state", color: "--mute", shape: "ring" }] });
  key.el.classList.add("nonlin-key");
  const fieldHead = ui.h("div", { class: "chart-title" });
  const fieldBox = ui.h("div", { class: "nonlin-unrolled" });
  const stats = ui.stats({ cols: 4, items: [
    { key: "width", label: "support (median)", fmt: v => `${Math.round(v)}°`, help: "number of stimuli with |f_a| > 10⁻⁶ of the unit's peak, times 3°" },
    { key: "active", label: "units active per stimulus", fmt: v => ui.fmtFixed(v, 2), help: "mean over the 120 stimuli of the number of live units whose response exceeds 10⁻⁶ of their own peak (the same threshold as the support)" },
    { key: "cv", label: "spacing CV", fmt: v => ui.fmt(v, 2), help: "coefficient of variation of the gaps between neighbouring field centres; 0 is even" },
    { key: "gram", label: "Gram error", fmt: v => ui.fmtPct(v, 0), help: "‖K_α − YᵀY‖ / ‖K_α‖ (Frobenius); for the α = 0.2 states K_α has negative entries, which YᵀY ≥ 0 cannot match" },
  ] });
  const cvHead = ui.h("div", { class: "chart-title nonlin-cvhead", html: "<span>How evenly the field centres are spaced</span><span class=\"mute\">spacing CV, log scale; lower is more even</span>" });
  const cvBox = ui.h("div");
  slot.append(top, key.el, fieldHead, fieldBox, stats.el, cvHead, cvBox);

  // ---------------------------------------------------------------- the two width charts
  const tipCert = id => ui.tipRows(CERT[id].label, [{ name: "support (median, seeds 0-4)", value: `${wOf(id)}°` }, { name: "state", value: id }], "click to show its fields");
  const tipScan = (s, txt) => ui.tipRows(txt, [{ name: "support (median, seeds 0-4)", value: `${s.w}°` }], "measured in a parameter scan; no certified state to show");
  const pick = p => { sel = p.id; ctx.setParams({ state: sel === "ring.shifted.nonneg.decay" ? null : sel }); drawSel(); };
  const aPts = () => [
    ...["ring.geometric.nonneg.decay", "ring.shifted.nonneg.decay"].map(id => ({ x: CERT[id].alpha, y: wOf(id), id, color: "--fg", tip: tipCert(id) })),
    ...SCAN_ALPHA.map(s => ({ x: s.alpha, y: s.w, filled: false, color: "--mute", tip: tipScan(s, `dense, α = ${s.alpha}`) })),
  ];
  const lPts = () => [
    ...ids.map(id => ({ x: CERT[id].lam, y: wOf(id), id, color: CERT[id].alpha ? "--c-cat-1" : "--c-cat-0", tip: tipCert(id) })),
    ...SCAN_LAM.map(s => ({ x: s.lam, y: s.w, filled: false, color: s.alpha ? "--c-cat-1" : "--c-cat-0", tip: tipScan(s, `sparse, α = ${s.alpha}, λ = ${s.lam}`) })),
  ];
  const lineA = () => [{ points: [...aPts()].sort((p, q) => p.x - q.x), color: "--mute-2" }];
  const lineL = () => [0, 0.2].map(al => ({ color: al ? "--c-cat-1" : "--c-cat-0", points: lPts().filter(p => (p.id ? CERT[p.id].alpha : SCAN_LAM.find(s => s.lam === p.x && s.w === p.y)?.alpha) === al).sort((p, q) => p.x - q.x) }));
  const ca = dotChart(aBox, { points: aPts(), lines: lineA(), xrange: [-0.02, 0.32], yrange: [80, 280], xlabel: "similarity shift α", ylabel: "support (degrees)", height: 220, onPick: pick, selected: sel, xfmt: v => ui.fmt(v, 2) });
  const cl = dotChart(lBox, { points: lPts(), lines: lineL(), xrange: [-0.001, 0.0215], yrange: [80, 280], xlabel: "ℓ1 threshold λ", ylabel: "support (degrees)", height: 220, onPick: pick, selected: sel, xfmt: v => ui.fmt(v, 2),
  });
  const lk = ui.legend({ items: [{ label: "α = 0", color: "--c-cat-0", shape: "line" }, { label: "α = 0.2", color: "--c-cat-1", shape: "line" }] });
  lBox.append(lk.el);

  // ---------------------------------------------------------------- the selected state's fields
  const xs = Array.from(ring.theta, t => t * DEG);
  const lc = lineChart(fieldBox, { series: [], x: xs, xrange: [0, 360], yrange: [0, 1], xlabel: "stimulus angle (degrees)", ylabel: "response fₐ", height: 210, legend: false });
  function drawSel() {
    ca.update({ selected: sel }); cl.update({ selected: sel });
    const e = m.state(sel), Y = E.linalg.Mat.from(fx[sel].batch.final.Y), T = Y.c;
    const fs = E.readouts.fieldStats(Y, ring.theta);
    let peak = 0; for (const v of Y.a) peak = Math.max(peak, v);
    lc.update({ series: range(Y.r).map(a => ({ name: `neuron ${a + 1}`, y: Array.from(Y.row(a)), color: catColor(a), width: 1.6 })), yrange: [0, peak * 1.05] });
    // units active per stimulus, with the support threshold of fieldStats (per unit, 1e-6 of its own peak)
    let act = 0;
    for (let t = 0; t < T; t++) for (let a = 0; a < Y.r; a++) {
      if (!fs.live[a]) continue;
      let am = 0; for (let s = 0; s < T; s++) am = Math.max(am, Math.abs(Y.a[a * T + s]));
      if (Math.abs(Y.a[a * T + t]) > 1e-6 * am) act++;
    }
    const gram = E.circuit.gramError(Y, ring.X, E.circuit.makeSpec(e.spec));
    stats.update({ width: fs.widthMedian, active: act / T, cv: fs.spacingCV, gram });
    fieldHead.innerHTML = `<span>Fields of ${CERT[sel].label}</span><span class="mute">seed 0, final reference state from the manifest (<code>${sel}</code>)</span>`;
  }

  // ---------------------------------------------------------------- spacing: seven units against nine
  const groups = [
    { label: "k = 7, dense, α = 0 (5 seeds)", short: "k=7, dense, α=0", vals: m.state("ring.geometric.nonneg.decay").expected.spacing_cv.all },
    { label: "k = 7, dense, α = 0.2 (5 seeds)", short: "k=7, dense, α=0.2", vals: m.state("ring.shifted.nonneg.decay").expected.spacing_cv.all },
    { label: "k = 7, sparse, α = 0 (5 seeds)", short: "k=7, sparse, α=0", vals: m.state("ring.geometric.nonneg_l1.decay").expected.spacing_cv.all },
    { label: "k = 7, sparse, α = 0.2 (5 seeds)", short: "k=7, sparse, α=0.2", vals: m.state("ring.shifted.nonneg_l1.decay").expected.spacing_cv.all },
    { label: "k = 9, dense, α = 0 (scan, 12 runs)", short: "k=9, α=0 (scan)", vals: K9_CV, scan: true, strong: true },
  ];
  dotChart(cvBox, {
    groups: groups.map(g => ({ label: g.label, short: g.short, strong: g.strong })), xlog: true, xrange: [1e-5, 1], height: 210,
    xlabel: "spacing CV of the field centres", xfmt: v => (v >= 0.001 ? ui.fmt(v, 1) : `10${["⁻⁵", "⁻⁴"][Math.round(Math.log10(v)) + 5] ?? ""}`),
    bars: [{ g: 4, lo: 0.10, hi: 0.17, color: "--mute-2" }],
    points: groups.flatMap((g, i) => g.vals.map(v => ({ g: i, x: v, jitter: true, r: 3.6, color: "--fg", filled: !g.scan,
      tip: ui.tipRows(g.label, [{ name: "spacing CV", value: ui.fmt(v, 3) }], g.scan ? "stopped at the 20000-step cap, still drifting; no certified state, so no fields are drawn" : "certified state, validation seed") }))),
  });

  ctx.onParams(q => { const s = q.get("state"); sel = ids.includes(s) ? s : "ring.shifted.nonneg.decay"; drawSel(); });
  ctx.renderMath(slot);
  drawSel();
}
