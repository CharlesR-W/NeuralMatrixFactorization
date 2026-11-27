// Section "rankone" (A neuron is a rank-one factor). Contract: DESIGN.md section 2.
// One wide figure: the ring dataset with each neuron's response f_a, the selected neuron's tile f_a f_aᵀ drawn as an
// outer product (f_a along the top and the left edge), the strip of seven tiles whose sum is YᵀY, and the matrices
// K, YᵀY (of the neurons currently in the sum) and K − YᵀY, all hover-linked.
// Data: the lab's certified ring fixtures (seed-0 converged states); all linear algebra here is small and inline.
import * as ui from "./ui.js";
import { heatmap, linkHeatmaps, lineChart, tiles, sized, hidpi } from "./charts.js";
import { ringPlot } from "./ring.js";
import { P, lut, catColor, withAlpha } from "./palette.js";

const DEG = 180 / Math.PI;
const CODES = [
  { id: "nn", label: "nonnegative", title: "Rectified neurons, y ≥ 0 (ring.geometric.nonneg.decay)" },
  { id: "pca", label: "signed · principal axes", title: "The signed code rotated to principal axes: same YᵀY" },
  { id: "learned", label: "signed · as learned", title: "The signed code exactly as the circuit learned it (ring.geometric.signed.decay)" },
];
const CODE_NOTE = {
  nn: "Rectified neurons. Each tile is a block on the diagonal: a neuron adds similarity only between stimuli it responds to together.",
  pca: "Signed neurons, rotated to principal axes. The first tile is the constant mode; the next six are three pairs of waves, each pair finer than the last.",
  learned: "The same signed code as the circuit learned it: a seed-dependent mixture of the principal axes. With all seven tiles in, its sum equals the principal-axes sum.",
};

export async function init(root, ctx) {
  const slot = ctx.slot("tiles");
  const get = p => fetch(p).then(r => { if (!r.ok) throw new Error(`${p}: HTTP ${r.status}`); return r.json(); });
  const [ds, fsg, fnn] = await Promise.all([get("data/fixtures/dataset_ring.json"), get("data/fixtures/ring.geometric.signed.decay.json"), get("data/fixtures/ring.geometric.nonneg.decay.json")]);

  // ---------------------------------------------------------------- data
  const X = ds.X, theta = ds.theta, T = theta.length, d = X.length;
  const K = new Float64Array(T * T);
  for (let s = 0; s < T; s++) for (let t = s; t < T; t++) { let v = 0; for (let i = 0; i < d; i++) v += X[i][s] * X[i][t]; K[s * T + t] = K[t * T + s] = v; }
  const Knorm = Math.hypot(...K);
  const Ysg = fsg.batch.final.Y, Ynn = fnn.batch.final.Y;
  const codes = {
    nn: orderByAngle(Ynn, theta),
    pca: principalAxes(Ysg, theta),
    learned: Ysg.map(r => Float64Array.from(r)),
  };
  const k = Ysg.length;
  // Gram error of the first n tiles, for every code (the small line chart)
  const curve = {};
  for (const id in codes) {
    const G = new Float64Array(T * T), out = [norm2(K) / Knorm];
    for (const f of codes[id]) { addOuter(G, f, 1); out.push(distF(K, G) / Knorm); }
    curve[id] = out;
  }

  // ---------------------------------------------------------------- state (URL keys: code, n, on, a)
  const st = { code: "nn", on: new Set(range(k)), pin: 0, hov: null, cell: null, mag: false };
  const readParams = q => {
    const c = q.get("code"); st.code = codes[c] ? c : "nn";
    const on = q.get("on"), n = q.get("n");
    if (on != null && /^[0-9]+$/.test(on)) st.on = new Set(range(k).filter(a => (+on >> a) & 1));
    else st.on = new Set(range(Math.max(0, Math.min(k, n == null ? k : Math.round(+n) || 0))));
    const a = +(q.get("a") ?? 1) - 1; st.pin = Number.isInteger(a) && a >= 0 && a < k ? a : 0;   // 1-based in the URL
  };
  readParams(ctx.params);
  const isPrefix = () => range(st.on.size).every(a => st.on.has(a));
  const writeParams = () => ctx.setParams({
    code: st.code === "nn" ? null : st.code,
    n: isPrefix() && st.on.size !== k ? st.on.size : null,
    on: isPrefix() ? null : [...st.on].reduce((m, a) => m | (1 << a), 0),
    a: st.pin ? st.pin + 1 : null,
  });
  const shown = () => st.hov ?? st.pin;
  const F = () => codes[st.code];
  const signed = () => st.code !== "nn";
  const colorOf = a => catColor(a);

  // ---------------------------------------------------------------- layout
  slot.replaceChildren();
  const head = ui.h("div", { class: "rankone-controls" });
  const codeSeg = ui.segmented({ parent: head, label: "code", options: CODES.map(c => ({ value: c.id, label: c.label, title: c.title })), value: st.code,
    onChange: v => { st.code = v; writeParams(); drawAll(); } });
  const nSl = ui.slider({ parent: head, label: "neurons in the sum (first $n$)", min: 0, max: k, step: 1, value: st.on.size, fmt: v => `${v} of ${k}`,
    marks: range(k + 1).map(v => ({ value: v, label: String(v) })),
    onInput: v => { st.on = new Set(range(Math.round(v))); writeParams(); drawSums(); } });
  const stats = ui.stats({ parent: head, cols: 2, items: [{ key: "n", label: "tiles in the sum", fmt: v => ui.fmtInt(v) },
    { key: "err", label: "Gram error", fmt: v => ui.fmtPct(v, 1), help: "‖K − YᵀY‖ / ‖K‖ (Frobenius norms): the size of the residual relative to K" }] });
  const note = ui.h("p", { class: "rankone-note" });

  const rowA = ui.h("div", { class: "rankone-rowA" });
  const ringBox = ui.h("div"), opBox = ui.h("div");
  const opTitle = ui.h("div", { class: "chart-title" });
  rowA.append(
    ui.h("div", { class: "rankone-ring" }, ui.h("div", { class: "chart-title" }, ui.h("span", { text: "The 120 stimuli on the ring, and each neuron's response" })), ringBox),
    ui.h("div", { class: "rankone-op" }, opTitle, opBox),
    ui.h("div", { class: "rankone-side" }, note));

  const stripBox = ui.h("div", { class: "rankone-strip" });
  const stripHead = ui.h("div", { class: "chart-title" }, ui.h("span", { text: "The rank-one tiles" }), ui.h("span", { class: "mute", text: "click a tile to take it out of the sum or put it back" }));

  const rowC = ui.h("div", { class: "chart-row rankone-maps" });
  const kBox = ui.h("div"), gBox = ui.h("div"), rBox = ui.h("div"), cBox = ui.h("div");
  const magT = ui.toggle({ label: "residual colours × 10", value: false, onChange: v => { st.mag = v; drawSums(); } });
  rowC.append(
    ui.h("div", {}, ui.h("div", { class: "chart-title" }, ui.roleTag("K"), ui.h("span", { text: "the data's similarity" })), kBox),
    ui.h("div", {}, ui.h("div", { class: "chart-title" }, ui.roleTag("G"), ui.h("span", { class: "rankone-gsub", text: "sum of the tiles" })), gBox),
    ui.h("div", {}, ui.h("div", { class: "chart-title" }, ui.h("span", { html: "residual $K - Y^\\top Y$" })), rBox, ui.h("div", { class: "rankone-mag" }, magT.el)),
    ui.h("div", { class: "rankone-curve" }, ui.h("div", { class: "chart-title" }, ui.h("span", { text: "Gram error with the first n tiles" })), cBox));
  slot.append(head, rowA, stripHead, stripBox, rowC);
  ctx.renderMath(slot);

  // ---------------------------------------------------------------- the ring
  const ring = ringPlot(ringBox, {
    angles: theta, fields: F(), size: 300, range: 1, colors: range(k).map(colorOf),
    tooltip: (a, i) => ui.tipRows(`neuron ${a + 1}${st.on.has(a) ? "" : " (out of the sum)"}`, [
      { name: "stimulus angle", value: `${Math.round(theta[i] * DEG)}°` },
      { name: "response fₐ", value: ui.fmt(F()[a][i]), color: colorOf(a), shape: "line" }], "click to pin this neuron"),
    onHover: a => { st.hov = a; drawSelection(); },
    onClick: a => { if (a != null) { st.pin = a; st.hov = null; writeParams(); drawSelection(); } },
  });

  // ---------------------------------------------------------------- the outer product f_a f_aᵀ
  const op = outerProduct(opBox, {
    T, theta,
    onCell: c => { st.cell = c; linkCell("op"); },
  });

  // ---------------------------------------------------------------- the strip of tiles
  const strip = tiles(stripBox, {
    factors: [], tile: 64, range: [-1, 1], sum: false,
    onHover: a => { st.hov = a; drawSelection(); },
    onClick: a => { st.on.has(a) ? st.on.delete(a) : st.on.add(a); nSl.set(st.on.size); writeParams(); drawSums(); },
    tooltip: a => ui.tipRows(`neuron ${a + 1}`, [{ name: "in the sum", value: st.on.has(a) ? "yes" : "no" },
      { name: "share of the full seven-tile trace", value: ui.fmtPct(dot(F()[a], F()[a]) / F().reduce((s, f) => s + dot(f, f), 0), 0) }], st.on.has(a) ? "click to take it out" : "click to put it back"),
  });
  let tileSize = 0;
  const sizeStrip = () => { const w = stripBox.clientWidth, ts = w < 480 ? 40 : w < 900 ? 60 : 84; if (w && ts !== tileSize) { tileSize = ts; strip.update({ tile: ts }); markOff(); } };

  // ---------------------------------------------------------------- the three matrices and the curve
  const G = new Float32Array(T * T), R = new Float32Array(T * T), Kf = K32(K);
  const ang = i => `${Math.round(theta[i] * DEG)}°`;
  const tip = (i, j) => {
    const rows = [{ name: "stimuli s, t", value: `${ang(i)}, ${ang(j)}` }, { name: "K", value: ui.fmt(K[i * T + j]), color: "--c-x", shape: "square" },
      { name: "YᵀY", value: ui.fmt(G[i * T + j]), color: "--c-y", shape: "square" }, { name: "K − YᵀY", value: ui.fmt(R[i * T + j]) }];
    const parts = [...st.on].map(a => [a, F()[a][i] * F()[a][j]]).filter(p => Math.abs(p[1]) > 5e-3).sort((p, q) => Math.abs(q[1]) - Math.abs(p[1])).slice(0, 3);
    return ui.tipRows(null, rows.concat(parts.map(([a, v]) => ({ name: `neuron ${a + 1} adds`, value: ui.fmt(v), color: colorOf(a), shape: "square" }))));
  };
  const hmOpts = { rows: T, cols: T, map: "div", size: 250, xlabel: "stimulus t", ylabel: "stimulus s", tooltip: tip };
  const hk = heatmap(kBox, { ...hmOpts, values: K32(K), range: [-1, 1], role: "K", zlabel: "$K_{st}$", onHover: (i, j) => { st.cell = i == null ? null : [i, j]; linkCell("hm"); } });
  const hg = heatmap(gBox, { ...hmOpts, values: G, range: [-1, 1], role: "G", zlabel: "$(Y^\\top Y)_{st}$", onHover: (i, j) => { st.cell = i == null ? null : [i, j]; linkCell("hm"); } });
  const hr = heatmap(rBox, { ...hmOpts, values: R, range: [-1, 1], zlabel: "$K - Y^\\top Y$", onHover: (i, j) => { st.cell = i == null ? null : [i, j]; linkCell("hm"); } });
  linkHeatmaps([hk, hg, hr]);
  const ns = range(k + 1);
  const lc = lineChart(cBox, { series: [], x: ns, xrange: [0, k], yrange: [0, 1], xlabel: "first n tiles in the sum", ylabel: "Gram error", height: 230, yfmt: v => ui.fmtPct(v, 0), legend: true });

  function linkCell(src) {
    const c = st.cell;
    if (src === "op") { [hk, hg, hr].forEach(m => m.mark(c ? c[0] : null, c ? c[1] : null)); }
    else op.cross(c);
    ring.update({ dataColors: c ? theta.map((_, i) => (i === c[0] || i === c[1] ? "--fg" : null)) : undefined });
  }

  // ---------------------------------------------------------------- drawing
  function drawSelection() {
    const a = shown(), f = F()[a];
    ring.highlight(a); strip.highlight(st.hov);
    opTitle.replaceChildren(...[ui.h("i", { class: "rankone-sw", style: { "--sw": colorOf(a) } }), ui.h("span", { text: `Neuron ${a + 1}'s tile` }), ui.h("span", { class: "mute", html: "$f_a f_a^\\top$" }),
      st.on.has(a) ? null : ui.h("span", { class: "mute", text: "(out of the sum)" })].filter(Boolean));
    ctx.renderMath(opTitle);
    op.update({ f, color: colorOf(a), signed: signed() });
  }
  function drawSums() {
    G.fill(0); const f64 = new Float64Array(T * T);
    for (const a of st.on) addOuter(f64, F()[a], 1);
    for (let p = 0; p < T * T; p++) { G[p] = f64[p]; R[p] = K[p] - f64[p]; }
    const err = distF(K, f64) / Knorm;
    hg.update({ values: G }); hr.update({ values: R, range: st.mag ? [-0.1, 0.1] : [-1, 1] });
    strip.update({ factors: F(), labels: range(k).map(a => (st.on.has(a) ? `f${ui.sub(a + 1)}f${ui.sub(a + 1)}ᵀ` : "off")) });
    markOff();
    if (st.hov != null) strip.highlight(st.hov);
    stats.update({ n: st.on.size, err });
    ring.update({ colors: range(k).map(a => (st.on.has(a) ? colorOf(a) : "--c-other")) });
    const prefixN = isPrefix() ? st.on.size : null;
    lc.update({ series: CODES.map(c => ({ name: c.label, y: curve[c.id], color: c.id === st.code ? "--fg" : "--mute-2", width: c.id === st.code ? 2.2 : 1.3, dash: c.id !== st.code, dots: c.id === st.code })) });
    lc.setCursor(prefixN ?? null);
  }
  // The strip shows every neuron's real tile (those out of the sum faded), so its own sum would be wrong: it is built
  // with sum: false and the "= YᵀY ≈ K" cells are appended here, painted on the strip's colour scale.
  function markOff() {
    const wrap = stripBox.querySelector(".tiles"); if (!wrap) return;
    wrap.querySelectorAll(".tile:not(.agg)").forEach((el, a) => el.classList.toggle("rankone-off", !st.on.has(a)));
    wrap.querySelectorAll(".rankone-agg").forEach(e => e.remove());
    const cell = (vals, label) => { const cv = ui.h("canvas"); paintDiv(cv, vals, T); return ui.h("div", { class: "tile agg rankone-agg" }, cv, ui.h("span", { class: "tile-lab", text: label })); };
    wrap.append(ui.h("span", { class: "tile-op rankone-agg", text: "=" }), cell(G, "YᵀY"), ui.h("span", { class: "tile-op rankone-agg", text: "≈" }), cell(Kf, "K"));
  }
  function drawAll() {
    codeSeg.set(st.code); nSl.set(st.on.size);
    note.textContent = CODE_NOTE[st.code];
    ring.update({ fields: F() });
    drawSums(); drawSelection();
  }
  window.addEventListener("palettechange", () => { if (slot.isConnected) { markOff(); drawSelection(); } });
  new ResizeObserver(sizeStrip).observe(stripBox);
  ctx.onParams(q => { readParams(q); st.hov = null; drawAll(); });
  drawAll();
}

// ---------------------------------------------------------------- outer-product view (canvas)
// The tile f fᵀ with f drawn along the top edge (as a function of t) and down the left edge (as a function of s), so
// that entry (s, t) sits where the two profiles meet. Crosshair at a hovered cell; reports hovers on the tile.
function outerProduct(el, o) {
  el.classList.add("chart");
  const cv = ui.h("canvas", { class: "rankone-opcv" }); el.replaceChildren(cv);
  const off = document.createElement("canvas");
  let st = { f: null, color: "#888", signed: false, cross: null, ...o }, g = null;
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
    const S = Math.min(W, 330), band = 46, gap = 6, L = band + gap + 12, Tm = band + gap + 4;
    const N = Math.max(80, S - L - 4), H = Tm + N + 22;
    const ctx = hidpi(cv, L + N + 4, H);
    g = { L, Tm, N, band, gap };
    ctx.imageSmoothingEnabled = false; ctx.drawImage(off, L, Tm, N, N);
    ctx.strokeStyle = P.line; ctx.lineWidth = 1; ctx.strokeRect(L - .5, Tm - .5, N + 1, N + 1);
    const n = st.T, amp = st.signed ? band / 2 - 2 : band - 4;
    // top profile: f(t) over the tile's columns; zero line at the bottom (nonneg) or the middle (signed)
    const y0 = st.signed ? Tm - gap - band / 2 : Tm - gap, x0 = L - gap - (st.signed ? band / 2 : 0);
    ctx.strokeStyle = P.axis; ctx.beginPath(); ctx.moveTo(L, y0); ctx.lineTo(L + N, y0); ctx.moveTo(x0, Tm); ctx.lineTo(x0, Tm + N); ctx.stroke();
    const px = j => L + (j + .5) / n * N;
    const prof = (horiz) => {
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
      ctx.beginPath(); ctx.moveTo(x, y0 - (st.signed ? band / 2 : band)); ctx.lineTo(x, y); ctx.moveTo(x0 - (st.signed ? band / 2 : band), y); ctx.lineTo(x, y); ctx.stroke(); ctx.setLineDash([]);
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
    const [i, j] = c, d = v => `${Math.round(st.theta[v] * DEG)}°`;
    ui.showTip(ev.clientX, ev.clientY, ui.tipRows(null, [{ name: "stimuli s, t", value: `${d(i)}, ${d(j)}` }, { name: "f(s)", value: ui.fmt(st.f[i]) }, { name: "f(t)", value: ui.fmt(st.f[j]) },
      { name: "f(s) · f(t)", value: ui.fmt(st.f[i] * st.f[j]) }]));
  });
  cv.addEventListener("pointerleave", () => { if (st.cross) { st.cross = null; sz.redraw(); o.onCell?.(null); } ui.hideTip(); });
  const sz = sized(el, draw, paintOff);
  return {
    update(p) { const nf = p.f && p.f !== st.f; st = { ...st, ...p }; if (nf || p.signed != null) paintOff(); sz.redraw(); },
    cross(c) { st.cross = c; sz.redraw(); },
  };
}

// ---------------------------------------------------------------- small linear algebra
function range(n) { return Array.from({ length: n }, (_, i) => i); }
function dot(a, b) { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; }
function norm2(A) { let s = 0; for (const v of A) s += v * v; return Math.sqrt(s); }
function distF(A, B) { let s = 0; for (let p = 0; p < A.length; p++) { const e = A[p] - B[p]; s += e * e; } return Math.sqrt(s); }
function addOuter(G, f, c) { const n = f.length; for (let i = 0; i < n; i++) { const fi = c * f[i]; if (fi) for (let j = 0; j < n; j++) G[i * n + j] += fi * f[j]; } }
function K32(K) { return Float32Array.from(K); }
function paintDiv(cv, a, n) {
  cv.width = n; cv.height = n;
  const c = cv.getContext("2d"), im = c.createImageData(n, n), d = im.data, tab = lut("div");
  for (let p = 0; p < n * n; p++) { const q = Math.max(0, Math.min(255, Math.round((a[p] + 1) / 2 * 255))) * 4; d[4 * p] = tab[q]; d[4 * p + 1] = tab[q + 1]; d[4 * p + 2] = tab[q + 2]; d[4 * p + 3] = 255; }
  c.putImageData(im, 0, 0);
}

// rows of a nonnegative code, ordered by the circular mean of each response around the ring
function orderByAngle(Y, theta) {
  const mean = r => { let sx = 0, sy = 0; r.forEach((v, i) => { sx += v * Math.cos(theta[i]); sy += v * Math.sin(theta[i]); }); return (Math.atan2(sy, sx) + 2 * Math.PI) % (2 * Math.PI); };
  return Y.map(r => [mean(r), Float64Array.from(r)]).sort((p, q) => p[0] - q[0]).map(p => p[1]);
}

// The signed code in principal axes: rows u_iᵀ Y for the eigenvectors u_i of Y Yᵀ, by decreasing variance; the
// constant mode made positive; each pair of equal eigenvalues rotated so its first row is in cosine phase.
function principalAxes(Y, theta) {
  const k = Y.length, T = Y[0].length;
  const S = range(k).map(a => range(k).map(b => dot(Y[a], Y[b])));
  const { vals, vecs } = jacobi(S);
  const idx = range(k).sort((a, b) => vals[b] - vals[a]);
  const rows = idx.map(c => { const r = new Float64Array(T); for (let a = 0; a < k; a++) { const u = vecs[a][c]; for (let t = 0; t < T; t++) r[t] += u * Y[a][t]; } return r; });
  const lam = idx.map(c => vals[c]);
  for (let i = 0; i < k; i++) {
    if (i + 1 < k && Math.abs(lam[i] - lam[i + 1]) <= 1e-4 * lam[i]) {
      const A = rows[i], B = rows[i + 1];
      let best = 1, bp = -1;
      for (let m = 1; m <= 6; m++) { let p = 0; for (const r of [A, B]) { let c = 0, s = 0; for (let t = 0; t < T; t++) { c += r[t] * Math.cos(m * theta[t]); s += r[t] * Math.sin(m * theta[t]); } p += c * c + s * s; } if (p > bp) { bp = p; best = m; } }
      let ca = 0, cb = 0; for (let t = 0; t < T; t++) { const c = Math.cos(best * theta[t]); ca += A[t] * c; cb += B[t] * c; }
      const nrm = Math.hypot(ca, cb) || 1, c0 = ca / nrm, c1 = cb / nrm;
      const r0 = new Float64Array(T), r1 = new Float64Array(T);
      for (let t = 0; t < T; t++) { r0[t] = c0 * A[t] + c1 * B[t]; r1[t] = -c1 * A[t] + c0 * B[t]; }
      let sn = 0; for (let t = 0; t < T; t++) sn += r1[t] * Math.sin(best * theta[t]);
      if (sn < 0) r1.forEach((v, t) => { r1[t] = -v; });
      rows[i] = r0; rows[i + 1] = r1; i++;
    } else {
      if (rows[i].reduce((p, v) => p + v, 0) < 0) rows[i].forEach((v, t) => { rows[i][t] = -v; });
    }
  }
  return rows;
}

// Cyclic Jacobi eigen-decomposition of a small symmetric matrix: {vals[i], vecs[row][i]} (columns are eigenvectors).
function jacobi(A0) {
  const n = A0.length, A = A0.map(r => r.slice()), V = range(n).map(i => range(n).map(j => (i === j ? 1 : 0)));
  for (let sweep = 0; sweep < 60; sweep++) {
    let off = 0; for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) off += A[i][j] * A[i][j];
    if (off < 1e-30) break;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
      if (Math.abs(A[p][q]) < 1e-300) continue;
      const th = (A[q][q] - A[p][p]) / (2 * A[p][q]), t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1)), c = 1 / Math.sqrt(t * t + 1), s = t * c;
      for (let r = 0; r < n; r++) { const a = A[r][p], b = A[r][q]; A[r][p] = c * a - s * b; A[r][q] = s * a + c * b; }
      for (let r = 0; r < n; r++) { const a = A[p][r], b = A[q][r]; A[p][r] = c * a - s * b; A[q][r] = s * a + c * b; }
      for (let r = 0; r < n; r++) { const a = V[r][p], b = V[r][q]; V[r][p] = c * a - s * b; V[r][q] = s * a + c * b; }
    }
  }
  return { vals: range(n).map(i => A[i][i]), vecs: V };
}
