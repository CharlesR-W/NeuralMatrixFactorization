// Section "rankone" (Each active neuron adds one rank-one tile). Contract: DESIGN.md section 2.
// One wide figure: the ring dataset with each rectified neuron's response f_a, the selected neuron's tile f_a f_aᵀ
// drawn as an outer product (f_a along the top and the left edge), and the strip of seven tiles whose sum YᵀY sits
// next to the data's similarity K. Hover-linked; clicking a tile takes it out of the sum.
// Data: the lab's ring dataset and the seed-0 converged state of ring.geometric.nonneg.decay.
import * as ui from "./ui.js";
import { tiles, sized, hidpi } from "./charts.js";
import { ringPlot } from "./ring.js";
import { P, lut, catColor, withAlpha } from "./palette.js";

const DEG = 180 / Math.PI;
const PIN0 = 3;   // the neuron enlarged by default: neuron 4, whose bump sits mid-diagonal (neuron 1's wraps round the corners)

export async function init(root, ctx) {
  const slot = ctx.slot("tiles");
  const get = p => fetch(p).then(r => { if (!r.ok) throw new Error(`${p}: HTTP ${r.status}`); return r.json(); });
  const [ds, fnn] = await Promise.all([get("data/fixtures/dataset_ring.json"), get("data/fixtures/ring.geometric.nonneg.decay.json")]);

  // ---------------------------------------------------------------- data
  const X = ds.X, theta = ds.theta, T = theta.length, d = X.length;
  const K = new Float64Array(T * T);
  for (let s = 0; s < T; s++) for (let t = s; t < T; t++) { let v = 0; for (let i = 0; i < d; i++) v += X[i][s] * X[i][t]; K[s * T + t] = K[t * T + s] = v; }
  const Knorm = Math.hypot(...K);
  const F = orderByAngle(fnn.batch.final.Y, theta);
  const k = F.length, all = (1 << k) - 1;

  // ---------------------------------------------------------------- state (URL keys: on, a; an old n is still read)
  const st = { on: new Set(range(k)), pin: PIN0, hov: null };
  const readParams = q => {
    const on = q.get("on"), n = q.get("n");
    if (on != null && /^[0-9]+$/.test(on)) st.on = new Set(range(k).filter(a => (+on >> a) & 1));
    else st.on = new Set(range(Math.max(0, Math.min(k, n == null ? k : Math.round(+n) || 0))));   // old links: the first n tiles
    const a = +(q.get("a") ?? PIN0 + 1) - 1; st.pin = Number.isInteger(a) && a >= 0 && a < k ? a : PIN0;   // 1-based in the URL
  };
  readParams(ctx.params);
  const mask = () => [...st.on].reduce((m, a) => m | (1 << a), 0);
  // every write clears the retired keys n and code, which setParams would otherwise keep from an old link
  const writeParams = () => ctx.setParams({ on: mask() === all ? null : mask(), n: null, code: null, a: st.pin === PIN0 ? null : st.pin + 1 });
  const shown = () => st.hov ?? st.pin;
  const colorOf = a => catColor(a);

  // ---------------------------------------------------------------- layout
  slot.replaceChildren();
  // ring | enlarged tile | the strip of tiles (wrapping), the stat tile and the note
  const ringBox = ui.h("div"), opBox = ui.h("div"), stripBox = ui.h("div", { class: "rankone-strip" });
  const opTitle = ui.h("div", { class: "chart-title" });
  const stats = ui.stats({ cols: 1, items: [{ key: "err", label: "Gram error", fmt: v => ui.fmtPct(v, 1), help: "‖K − (sum of the tiles in it)‖ / ‖K‖ (Frobenius norms): the size of the residual relative to K" }] });
  const note = ui.h("p", { class: "rankone-note" });
  slot.append(ui.h("div", { class: "rankone-row" },
    ui.h("div", { class: "rankone-ring" }, ui.h("div", { class: "chart-title" }, ui.h("span", { text: "Each neuron's response around the ring" })), ringBox),
    ui.h("div", { class: "rankone-op" }, opTitle, opBox),
    ui.h("div", { class: "rankone-side" },
      ui.h("div", { class: "chart-title" }, ui.h("span", { text: "The tiles, their sum and the data's similarity" })), stripBox,
      ui.h("div", { class: "rankone-foot" }, stats.el, note))));

  // ---------------------------------------------------------------- the ring
  const ring = ringPlot(ringBox, {
    angles: theta, fields: F, size: 260, range: 1, colors: range(k).map(colorOf),
    tooltip: (a, i) => ui.tipRows(`neuron ${a + 1}${st.on.has(a) ? "" : " (out of the sum)"}`, [
      { name: "stimulus angle", value: `${Math.round(theta[i] * DEG)}°` },
      { name: "response fₐ", value: ui.fmt(F[a][i]), color: colorOf(a), shape: "line" }], "click to pin this neuron"),
    onHover: a => { st.hov = a; drawSelection(); },
    onClick: a => { if (a != null) { st.pin = a; st.hov = null; writeParams(); drawSelection(); } },
  });

  // ---------------------------------------------------------------- the outer product f_a f_aᵀ; a hovered cell marks its two stimuli on the ring
  const op = outerProduct(opBox, {
    T, theta,
    onCell: c => ring.update({ dataColors: c ? theta.map((_, i) => (i === c[0] || i === c[1] ? "--fg" : null)) : undefined }),
  });

  // ---------------------------------------------------------------- the strip of tiles, = YᵀY ≈ K
  const strip = tiles(stripBox, {
    factors: [], tile: 64, range: [-1, 1], sum: true, target: Float32Array.from(K), targetLabel: "K",
    onHover: a => { st.hov = a; drawSelection(); },
    onClick: a => { st.on.has(a) ? st.on.delete(a) : st.on.add(a); writeParams(); drawSums(); drawSelection(); },
    tooltip: a => ui.tipRows(`neuron ${a + 1}`, [{ name: "in the sum", value: st.on.has(a) ? "yes" : "no" },
      { name: "share of the full seven-tile trace", value: ui.fmtPct(dot(F[a], F[a]) / F.reduce((s, f) => s + dot(f, f), 0), 0) }], st.on.has(a) ? "click to take it out" : "click to put it back"),
  });
  let tileSize = 0;
  // below 420 px: five tiles to a row, so the last row holds f₆, f₇, the sum and K (no "≈" left at a row end)
  const sizeStrip = () => { const w = stripBox.clientWidth, ts = w < 420 ? Math.max(32, Math.min(52, Math.floor((w - 106) / 5))) : w < 600 ? 56 : 72; if (w && ts !== tileSize) { tileSize = ts; strip.update({ tile: ts }); } };

  // ---------------------------------------------------------------- drawing
  function drawSelection() {
    const a = shown();
    ring.highlight(a); strip.highlight(st.hov);
    ui.setKids(opTitle, ui.h("i", { class: "rankone-sw", style: { "--sw": colorOf(a) } }), ui.h("span", { text: `Neuron ${a + 1}'s tile` }), ui.h("span", { class: "mute", html: "$f_a f_a^\\top$" }),
      st.on.has(a) ? null : ui.h("span", { class: "mute", text: "(out of the sum)" }));
    ctx.renderMath(opTitle);
    op.update({ f: F[a], color: colorOf(a) });
  }
  function drawSums() {
    const G = new Float64Array(T * T);
    for (const a of st.on) addOuter(G, F[a]);
    stats.update({ err: distF(K, G) / Knorm });
    const out = range(k).filter(a => !st.on.has(a)).map(a => a + 1);
    note.textContent = !out.length ? "All seven tiles are in the sum." : out.length === k ? "No tiles in the sum, so the sum is zero." :
      `Out of the sum: neuron${out.length > 1 ? "s" : ""} ${out.join(", ")}. The sum and the error now cover only the other tiles.`;
    strip.update({ factors: F, off: range(k).map(a => !st.on.has(a)), labels: range(k).map(a => (st.on.has(a) ? `f${ui.sub(a + 1)}f${ui.sub(a + 1)}ᵀ` : "off")) });
    if (st.hov != null) strip.highlight(st.hov);
    ring.update({ colors: range(k).map(a => (st.on.has(a) ? colorOf(a) : "--c-other")) });
  }
  window.addEventListener("palettechange", () => { if (slot.isConnected) drawSelection(); });
  new ResizeObserver(sizeStrip).observe(stripBox);
  ctx.onParams(q => { readParams(q); st.hov = null; drawSums(); drawSelection(); });
  drawSums(); drawSelection();
}

// ---------------------------------------------------------------- outer-product view (canvas)
// The tile f fᵀ (f ≥ 0) with f drawn along the top edge (as a function of t) and down the left edge (as a function of
// s), so that entry (s, t) sits where the two profiles meet. Crosshair at a hovered cell; reports hovers on the tile.
function outerProduct(el, o) {
  el.classList.add("chart");
  const cv = ui.h("canvas", { class: "rankone-opcv" }); el.replaceChildren(cv);
  const off = document.createElement("canvas");
  let st = { f: null, color: "#888", cross: null, ...o }, g = null;
  function paintOff() {
    const n = st.T, f = st.f; if (!f) return;
    off.width = n; off.height = n;
    const c = off.getContext("2d"), im = c.createImageData(n, n), dd = im.data, tab = lut("div");
    for (let i = 0, p = 0; i < n; i++) for (let j = 0; j < n; j++, p += 4) {
      const q = Math.max(0, Math.min(255, Math.round((f[i] * f[j] + 1) / 2 * 255))) * 4;
      dd[p] = tab[q]; dd[p + 1] = tab[q + 1]; dd[p + 2] = tab[q + 2]; dd[p + 3] = 255;
    }
    c.putImageData(im, 0, 0);
  }
  function draw(W) {
    const f = st.f; if (!f) return;
    const S = Math.min(W, 270), band = 40, gap = 6, L = band + gap + 12, Tm = band + gap + 4;
    const N = Math.max(80, S - L - 4), H = Tm + N + 22;
    const ctx = hidpi(cv, L + N + 4, H);
    g = { L, Tm, N };
    ctx.imageSmoothingEnabled = false; ctx.drawImage(off, L, Tm, N, N);
    ctx.strokeStyle = P.line; ctx.lineWidth = 1; ctx.strokeRect(L - .5, Tm - .5, N + 1, N + 1);
    const n = st.T, amp = band - 4;
    // the two profiles, zero line along the tile's edge
    const y0 = Tm - gap, x0 = L - gap;
    ctx.strokeStyle = P.axis; ctx.beginPath(); ctx.moveTo(L, y0); ctx.lineTo(L + N, y0); ctx.moveTo(x0, Tm); ctx.lineTo(x0, Tm + N); ctx.stroke();
    const px = j => L + (j + .5) / n * N;
    const prof = horiz => {
      ctx.beginPath();
      for (let j = 0; j < n; j++) { const v = Math.max(-1, Math.min(1, f[j])); if (horiz) { const x = px(j), y = y0 - v * amp; j ? ctx.lineTo(x, y) : ctx.moveTo(x, y); } else { const y = px(j) - L + Tm, x = x0 - v * amp; j ? ctx.lineTo(x, y) : ctx.moveTo(x, y); } }
    };
    for (const horiz of [true, false]) {
      prof(horiz);
      if (horiz) { ctx.lineTo(px(n - 1), y0); ctx.lineTo(px(0), y0); } else { ctx.lineTo(x0, px(n - 1) - L + Tm); ctx.lineTo(x0, px(0) - L + Tm); }
      ctx.closePath(); ctx.fillStyle = withAlpha(st.color, 0.16); ctx.fill();
      prof(horiz); ctx.strokeStyle = st.color; ctx.lineWidth = 1.8; ctx.lineJoin = "round"; ctx.stroke();
    }
    ctx.fillStyle = P.mute; ctx.font = "italic 12px 'Source Serif 4', Georgia, serif"; ctx.textAlign = "left"; ctx.textBaseline = "top";
    ctx.fillText("f(t)", L + N - 26, 1);
    ctx.save(); ctx.translate(1, Tm + N); ctx.rotate(-Math.PI / 2); ctx.fillText("f(s)", 0, 0); ctx.restore();
    ctx.font = "11px Inter, system-ui, sans-serif"; ctx.textAlign = "center"; ctx.fillStyle = P.mute;
    ctx.fillText("entry (s, t) = f(s) · f(t)", L + N / 2, Tm + N + 6);
    if (st.cross) {
      const [i, j] = st.cross, x = px(j), y = px(i) - L + Tm;
      ctx.strokeStyle = P.fg; ctx.lineWidth = 1; ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(x, y0 - band); ctx.lineTo(x, y); ctx.moveTo(x0 - band, y); ctx.lineTo(x, y); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = P.fg;
      for (const [cx, cy] of [[x, y0 - Math.max(-1, Math.min(1, f[j])) * amp], [x0 - Math.max(-1, Math.min(1, f[i])) * amp, y], [x, y]]) { ctx.beginPath(); ctx.arc(cx, cy, 2.8, 0, 2 * Math.PI); ctx.fill(); }
    }
  }
  const pick = ev => {
    if (!g) return null; const r = cv.getBoundingClientRect(), x = ev.clientX - r.left - g.L, y = ev.clientY - r.top - g.Tm;
    if (x < 0 || y < 0 || x >= g.N || y >= g.N) return null;
    return [Math.floor(y / g.N * st.T), Math.floor(x / g.N * st.T)];
  };
  cv.addEventListener("pointermove", ev => {
    const c = pick(ev);
    if (!c) { if (st.cross) { st.cross = null; sz.redraw(); o.onCell?.(null); } ui.hideTip(); return; }
    if (!st.cross || st.cross[0] !== c[0] || st.cross[1] !== c[1]) { st.cross = c; sz.redraw(); o.onCell?.(c); }
    const [i, j] = c, deg = v => `${Math.round(st.theta[v] * DEG)}°`;
    ui.showTip(ev.clientX, ev.clientY, ui.tipRows(null, [{ name: "stimuli s, t", value: `${deg(i)}, ${deg(j)}` }, { name: "f(s)", value: ui.fmt(st.f[i]) }, { name: "f(t)", value: ui.fmt(st.f[j]) },
      { name: "f(s) · f(t)", value: ui.fmt(st.f[i] * st.f[j]) }]));
  });
  cv.addEventListener("pointerleave", () => { if (st.cross) { st.cross = null; sz.redraw(); o.onCell?.(null); } ui.hideTip(); });
  const sz = sized(el, draw, paintOff);
  return {
    update(p) { const nf = p.f && p.f !== st.f; st = { ...st, ...p }; if (nf) paintOff(); sz.redraw(); },
  };
}

// ---------------------------------------------------------------- small linear algebra
function range(n) { return Array.from({ length: n }, (_, i) => i); }
function dot(a, b) { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; }
function distF(A, B) { let s = 0; for (let p = 0; p < A.length; p++) { const e = A[p] - B[p]; s += e * e; } return Math.sqrt(s); }
function addOuter(G, f) { const n = f.length; for (let i = 0; i < n; i++) { const fi = f[i]; if (fi) for (let j = 0; j < n; j++) G[i * n + j] += fi * f[j]; } }

// rows of a nonnegative code, ordered by the circular mean of each response around the ring
function orderByAngle(Y, theta) {
  const mean = r => { let sx = 0, sy = 0; r.forEach((v, i) => { sx += v * Math.cos(theta[i]); sy += v * Math.sin(theta[i]); }); return (Math.atan2(sy, sx) + 2 * Math.PI) % (2 * Math.PI); };
  return Y.map(r => [mean(r), Float64Array.from(r)]).sort((p, q) => p[0] - q[0]).map(p => p[1]);
}
