// Section "nonlin" (The nonlinearity picks the factor shape). Contract: DESIGN.md section 2.
// Figure 1 (this file): the 2 x 2 of activity constraints (signed / nonnegative x dense / sparse) on the ring, four
// certified circuits learning live in the browser with the JS engine; fields on the ring, rank-one tiles beneath.
// Figure 2: sec_nonlin_fi.js (penalty <-> f-I curve). Figure 3: sec_nonlin_tiling.js (widths, uneven tiling).
import * as ui from "./ui.js";
import * as E from "./engine/index.js";
import { tiles } from "./charts.js";
import { ringPlot } from "./ring.js";
import { catColor } from "./palette.js";
import { fiGlyph, range } from "./sec_nonlin_util.js";
import { fiFigure } from "./sec_nonlin_fi.js";
import { tilingFigure } from "./sec_nonlin_tiling.js";

// The four cells. `wait`: the cell starts from another cell's weights at that cell's criterion (manifest init.kind warm).
const CELLS = [
  { key: "sd", id: "ring.geometric.signed.decay", psi: "signed", row: 0, col: 0, name: "Signed, dense", fi: "linear",
    note: "A rotation of the constant mode and harmonics 1-3 (any rotation fits equally well); in these runs each neuron covers the whole ring with several sign lobes." },
  { key: "ss", id: "ring.geometric.l1.decay", psi: "l1", row: 0, col: 1, name: "Signed, sparse", fi: "soft threshold",
    note: "In these runs, single bumps of either sign (flipping a neuron's sign is a symmetry). A unit can fall silent and stay silent: seed 2 keeps six." },
  { key: "nd", id: "ring.geometric.nonneg.decay", psi: "nonneg", row: 1, col: 0, name: "Nonnegative, dense", fi: "rectified",
    note: "In these runs, seven single bumps, evenly spaced; where the tiling sits on the ring depends on the seed." },
  { key: "ns", id: "ring.geometric.nonneg_l1.decay", psi: "nonneg_l1", row: 1, col: 1, name: "Nonnegative, sparse", fi: "threshold-linear", wait: "nd",
    note: "Narrower bumps in these runs. Warm start: it begins from the dense tiling's weights, which keeps all seven units; some random starts end with fewer units and a lower objective, so this is a chosen solution." },
];
const SEEDS = [0, 1, 2, 3, 4];
const BUDGET_MS = 10;          // engine time per animation frame, shared by the running cells
// While playing: the ring plots (canvas) every other frame, half of them in each, the stat tiles and status lines at most every 100 ms, the
// tile strips every 300 ms (ui.every aligns these with the transport readout); everything on done, seek and pause.
const domDue = ui.every(100), heavyDue = ui.every(300);

export async function init(root, ctx) {
  const m = await E.loadManifest();
  await Promise.all([grid(ctx, m), fiFigure(ctx, m), tilingFigure(ctx, m)]);
}

async function grid(ctx, m) {
  const slot = ctx.slot("grid");
  const ring = await m.dataset("ring");
  const fixtures = await Promise.all(CELLS.map(c => m.fixture(c.id)));
  const theta = Array.from(ring.theta), T = ring.T;
  const K = E.circuit.targetGram(ring.X, E.circuit.makeSpec({ alpha: 0 }));
  const K32 = Float32Array.from(K.a);
  // fixed ring scale per cell: the seed-0 converged code's largest |response|, so frames are comparable
  const amp = fixtures.map(f => 1.08 * Math.max(...f.batch.final.Y.flat().map(Math.abs)));

  // ---------------------------------------------------------------- URL state: seed
  let seed = clampSeed(ctx.param("seed", 0));
  function clampSeed(s) { s = Math.round(+s); return SEEDS.includes(s) ? s : 0; }

  // ---------------------------------------------------------------- layout
  slot.replaceChildren();
  const head = ui.h("div", { class: "nonlin-head" });
  const tp = ui.transport({
    parent: head, watch: slot.closest("figure"), autoplay: true, speeds: [1, 4, 16], speed: 4,
    timeFmt: t => `step ${ui.fmtInt(t)}`,
    onTick: sp => tick(sp), onSeek: f => drawFrame(f, true), onReset: () => resetAll(),
  });
  const seedSeg = ui.segmented({ parent: head, label: "random seed", options: SEEDS.map(s => ({ value: s, label: String(s) })), value: seed,
    onChange: v => { seed = v; ctx.setParams({ seed: v === 0 ? null : v }); tp.reset(); } });
  head.append(ui.h("p", { class: "nonlin-clock mute", html: "One step is one batch update of each circuit at its own certified rate, so the panels do not share a common learning speed; each stops when its learning residual falls below $10^{-4}$." }));

  const gridEl = ui.h("div", { class: "nonlin-grid" });
  gridEl.append(ui.h("div", { class: "nonlin-corner" }),
    ui.h("div", { class: "nonlin-colh", html: "<b>dense</b><span>no activity cost</span>" }),
    ui.h("div", { class: "nonlin-colh", html: "<b>sparse</b><span>+ ℓ1 cost $\\lambda$ per unit of activity</span>" }),
    ui.h("div", { class: "nonlin-rowh r0", html: "<b>signed</b><span>$y$ any sign</span>" }),
    ui.h("div", { class: "nonlin-rowh r1", html: "<b>nonnegative</b><span>$y \\ge 0$</span>" }));
  slot.append(head, gridEl);

  const cells = CELLS.map((c, i) => {
    const e = m.state(c.id), sp = e.spec;
    const init = e.init.kind === "warm" ? "warm start from the dense tiling" : `random start, $W_0$ entries $\\sim N(0,${e.init.w_scale}^2)$`;
    const recipe = [`$\\eta=${e.rates.eta_W}$`, sp.lam ? `$\\lambda=${sp.lam}$` : null, init].filter(Boolean).join(" · ");
    const status = ui.h("span", { class: "nonlin-status" });
    const ringBox = ui.h("div", { class: "nonlin-ring" }), tileBox = ui.h("div", { class: "nonlin-tiles" });
    const st = ui.stats({ cols: 2, items: [
      { key: "live", label: "live units", fmt: v => `${v} of 7` },
      { key: "width", label: "support (median)", fmt: v => (Number.isFinite(v) ? `${Math.round(v)}°` : "–"), help: "stimuli with |f_a| above 10⁻⁶ of the unit's peak, times 3°; not a contiguous arc" },
      { key: "gram", label: "Gram error", fmt: v => ui.fmtPct(v, 1), help: "‖K − YᵀY‖ / ‖K‖ (Frobenius)" },
      { key: "n", label: "steps", fmt: v => ui.fmtInt(v) },
    ] });
    const el = ui.h("div", { class: `nonlin-cell r${c.row} c${c.col}`, "data-cell": c.key },
      ui.h("div", { class: "nonlin-cellhead" },
        ui.h("span", { class: "nonlin-glyph", html: fiGlyph(c.psi, c.fi) }),
        ui.h("div", { class: "nonlin-cellname" }, ui.h("b", { text: c.name }), ui.h("span", { class: "mute", text: ` · ${c.fi} neurons` })),
        status),
      ui.h("div", { class: "nonlin-recipe mute", html: recipe }),
      ui.h("div", { class: "nonlin-cellbody" }, ringBox, ui.h("div", { class: "nonlin-side" }, st.el, ui.h("p", { class: "nonlin-note", text: c.note }))),
      tileBox);
    gridEl.append(el);
    const colors = range(e.k).map(a => catColor(a));
    const rp = ringPlot(ringBox, { angles: theta, fields: [], size: 250, range: amp[i], signed: sp.psi === "signed" || sp.psi === "l1", colors, angleTicks: false,
      tooltip: (a, t) => ui.tipRows(`${c.name.toLowerCase()} · neuron ${a + 1}`, [{ name: "stimulus angle", value: `${Math.round(theta[t] * 180 / Math.PI)}°` }, { name: "response fₐ", value: ui.fmt(cell.Y ? cell.Y[a * T + t] : NaN), color: colors[a], shape: "line" }]),
      onHover: a => { cell.hl = a; tl.highlight(a); } });
    const tl = tiles(tileBox, { factors: [], tile: 40, range: [-1, 1], sum: true, target: K32, targetLabel: "K", colors,
      onHover: a => { cell.hl = a; rp.highlight(a); tl.highlight(a); },
      tooltip: a => ui.tipRows(`neuron ${a + 1}'s tile`, [{ name: "share of trace YᵀY", value: cell.Y ? ui.fmtPct(share(cell.Y, a), 0) : "–" }]) });
    const cell = { ...c, entry: e, el, status, rp, tl, st, sim: null, Y: null, n: 0, reason: "running", hl: null, colors, tileBox };
    return cell;
  });
  ctx.renderMath(slot);
  function share(Y, a) { let s = 0, sa = 0; for (let b = 0; b < 7; b++) for (let t = 0; t < T; t++) { const v = Y[b * T + t] ** 2; s += v; if (b === a) sa += v; } return s ? sa / s : 0; }

  // tile size follows the cell width (9 tiles and 8 operators per row)
  const sizeTiles = () => cells.forEach(c => { const w = c.tileBox.clientWidth; if (!w) return; const narrow = w < 400, n = narrow ? 8 : 9, ts = Math.max(22, Math.min(50, Math.floor((w - (n - 1) * 24) / n))); if (ts !== c.ts || narrow !== c.narrow) { c.ts = ts; c.narrow = narrow; c.tl.update({ tile: ts, target: narrow ? null : K32 }); } });
  new ResizeObserver(sizeTiles).observe(gridEl);

  // ---------------------------------------------------------------- simulation
  function makeSims() {
    for (const c of cells) {
      c.sim = c.wait ? null : new E.Sim(m, c.entry, ring, { seed });
      c.started = !c.wait;
    }
  }
  function startWaiting() {
    for (const c of cells) if (c.wait && !c.started) {
      const src = cells.find(s => s.key === c.wait);
      if (src.sim && src.sim.converged) {
        const s0 = src.sim.state;
        c.sim = new E.Sim(m, c.entry, ring, { seed, init: { W: s0.W.copy(), M: s0.M.copy(), theta: s0.theta.slice() } });
        c.started = true; c.warmFrom = src.sim.n;
      }
    }
  }
  function frame() {
    const t = Math.max(...cells.map(c => (c.sim ? c.sim.n + (c.warmFrom || 0) : 0)));
    const out = { t, cells: cells.map(c => c.sim ? { Y: c.sim.Y.a.slice(), n: c.sim.n, reason: c.sim.reason, conv: c.sim.converged, fc: c.sim.firstCrossing, gram: c.sim.snapshot().gramErr } : null) };
    out.done = cells.every(c => c.sim && (c.sim.done || c.sim.reason !== "running"));
    if (out.done) { const bad = cells.filter(c => c.sim.reason !== "criterion"); out.doneLabel = bad.length ? `stopped: ${bad.map(c => `${c.name.toLowerCase()} ${c.sim.reason}`).join(", ")}` : "all four converged (learning residual < 10⁻⁴)"; }
    return out;
  }
  let ticks = 0;
  function tick(speed) {
    ticks++;
    const run = cells.filter(c => c.sim && !c.sim.done && c.sim.reason === "running");
    for (const c of run) c.sim.step(speed, { timeBudgetMs: BUDGET_MS / run.length });
    startWaiting();
    const f = frame();
    if (f.done) drawFrame(f, true);
    else { const dom = domDue(), heavy = dom && heavyDue(); drawFrame(f, heavy, !dom); }
    return f;
  }
  function resetAll() {
    seedSeg.set(seed);
    for (const c of cells) c.warmFrom = 0;
    makeSims();
    const f = frame();
    drawFrame(f, true);
    return f;
  }

  // ---------------------------------------------------------------- drawing
  // canvasOnly (while playing, between the throttled frames): the ring plots only
  function drawFrame(f, heavy, canvasOnly = false) {
    cells.forEach((c, i) => {
      const s = f.cells[i];
      if (!s) {
        if (canvasOnly && c.waitShown) return;
        c.waitShown = true;
        c.Y = null; c.rp.update({ fields: [] }); if (heavy) c.tl.update({ factors: [] });
        c.status.className = "nonlin-status wait"; c.status.textContent = "waiting for the dense tiling";
        c.st.update({ live: null, width: null, gram: null, n: null });
        c.el.classList.add("waiting");
        return;
      }
      if (canvasOnly && s.reason !== "running" && c.drawnN === s.n) return;   // a finished cell: nothing moved
      if (canvasOnly && (ticks + i) % 2) return;   // between throttled frames each ring redraws every other frame (~30 Hz)
      c.Y = s.Y; c.waitShown = false; c.drawnN = s.n;
      const rows = range(7).map(a => s.Y.subarray(a * T, (a + 1) * T));
      c.rp.update({ fields: rows });
      if (canvasOnly) return;
      c.el.classList.remove("waiting");
      const Ym = new E.Mat(7, T, s.Y);
      const fs = E.readouts.fieldStats(Ym, ring.theta);
      c.st.update({ live: fs.nLive, width: fs.widthMedian, gram: s.gram, n: s.n });
      if (heavy && !(s.reason !== "running" && c.tilesN === s.n)) { c.tilesN = s.n;   // a finished cell's tiles are already drawn
        c.tl.update({ factors: rows }); if (c.hl != null) c.tl.highlight(c.hl); }
      const done = s.reason === "criterion";
      c.status.className = "nonlin-status " + (done ? "ok" : s.reason === "running" ? "run" : "bad");
      c.status.textContent = done ? `converged at step ${s.fc ?? s.n}` : s.reason === "running" ? "learning" : `stopped: ${s.reason}`;
    });
  }

  ctx.onParams(q => { const s = clampSeed(q.get("seed") ?? 0); if (s !== seed) { seed = s; tp.reset(); } });
  tp.reset();
  sizeTiles();
}
