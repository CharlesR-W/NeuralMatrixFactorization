// Hand-written chart primitives (canvas for big data, SVG for axes-heavy small data). No dependencies.
// Every chart: const c = kind(containerEl, opts); c.update(dataOrOpts); c.destroy().
// Charts fill their container's width, redraw on resize and on a theme change ("palettechange"), are HiDPI-sharp,
// and show a tooltip on hover. API and examples: DESIGN.md section 8.
// heatmap, lineChart, scatter, barChart, imageGrid, filmstrip, tiles (rank-one tiles), smallMultiples, linkHeatmaps.
import { P, lut, cmap, rgbToCss, catColor, hexToRgb, resolve } from "./palette.js";
import { h, fmt, showTip, hideTip, tipRows, colorbar, legend, renderMath } from "./ui.js";

const NS = "http://www.w3.org/2000/svg";
export function svgEl(tag, attrs = {}, parent) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) if (attrs[k] != null) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
}
const txt = (parent, x, y, s, attrs = {}) => { const t = svgEl("text", { x, y, ...attrs }, parent); t.textContent = s; return t; };

// ---------------------------------------------------------------- scales and ticks
export function scale(kind, d0, d1, r0, r1) {
  let f, inv;
  if (kind === "log") {
    const a = Math.log10(d0), b = Math.log10(d1);
    f = v => r0 + (Math.log10(v) - a) / ((b - a) || 1) * (r1 - r0);
    inv = p => Math.pow(10, a + (p - r0) / (r1 - r0) * (b - a));
  } else {
    f = v => r0 + (v - d0) / ((d1 - d0) || 1) * (r1 - r0);
    inv = p => d0 + (p - r0) / ((r1 - r0) || 1) * (d1 - d0);
  }
  f.inv = inv; f.kind = kind; f.domain = [d0, d1];
  return f;
}
export function niceTicks(lo, hi, n = 5) {
  const span = hi - lo || 1, step0 = span / n, mag = Math.pow(10, Math.floor(Math.log10(step0)));
  const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => span / s <= n + .5) || 10 * mag;
  const out = [];
  for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + 1e-9 * span; v += step) out.push(+v.toFixed(10));
  return out;
}
export function logTicks(lo, hi) {
  const out = [];
  for (let e = Math.floor(Math.log10(lo)); Math.pow(10, e) <= hi * 1.0001; e++) if (Math.pow(10, e) >= lo * 0.9999) out.push(Math.pow(10, e));
  if (out.length < 2) { const m = [1, 2, 5]; out.length = 0; for (let e = Math.floor(Math.log10(lo)); Math.pow(10, e) <= hi; e++) for (const k of m) { const v = k * Math.pow(10, e); if (v >= lo * .9999 && v <= hi * 1.0001) out.push(v); } }
  return out;
}
const finite = a => a.filter(Number.isFinite);
const extent = (arr, log) => { let lo = Infinity, hi = -Infinity; for (const v of arr) { if (!Number.isFinite(v) || (log && v <= 0)) continue; if (v < lo) lo = v; if (v > hi) hi = v; } return lo <= hi ? [lo, hi] : [log ? 1 : 0, log ? 10 : 1]; };
const pad = ([lo, hi], f = .05) => { const d = (hi - lo) || Math.abs(hi) || 1; return [lo - d * f, hi + d * f]; };

// ---------------------------------------------------------------- HiDPI canvas + resize plumbing
export function hidpi(canvas, w, hgt) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
  canvas.width = Math.round(w * dpr); canvas.height = Math.round(hgt * dpr);
  canvas.style.width = w + "px"; canvas.style.height = hgt + "px";
  const ctx = canvas.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return ctx;
}
// calls draw(width) now (if visible), whenever the container's width changes, and after a theme change (first
// running onTheme(), e.g. to repaint an offscreen buffer). Returns {redraw, disconnect}. Exported for ring.js etc.
// redraw() reuses the width last measured (the ResizeObserver keeps it current) instead of reading clientWidth, so
// a chart updated many times per frame does not force a synchronous layout of the page each time.
export function sized(el, draw, onTheme) {
  let w = 0, queued = false;
  const run = () => { queued = false; const cw = Math.floor(el.clientWidth); if (cw > 0) { w = cw; draw(cw); } };
  const ro = new ResizeObserver(es => {
    const cr = es[es.length - 1].contentRect, cw = Math.floor(el.clientWidth);
    if (cr.width === 0 && cr.height === 0) { w = 0; return; }   // hidden: measure again when shown
    if (cw > 0 && cw !== w && !queued) { queued = true; requestAnimationFrame(run); }
  });
  ro.observe(el);
  const theme = () => { onTheme?.(); const cw = Math.floor(el.clientWidth); if (cw > 0) { w = cw; draw(cw); } };
  window.addEventListener("palettechange", theme);
  run();
  return { redraw: () => { if (w > 0) { draw(w); return; } const cw = Math.floor(el.clientWidth); if (cw > 0) { w = cw; draw(cw); } }, disconnect: () => { ro.disconnect(); window.removeEventListener("palettechange", theme); } };
}
let measureCtx = null;
const textWidth = (s, font = "10.5px Inter, system-ui, sans-serif") => {
  measureCtx = measureCtx || document.createElement("canvas").getContext("2d"); measureCtx.font = font; return measureCtx.measureText(String(s)).width;
};
const mapOf = m => (typeof m === "function" ? m : cmap(m || "seq"));

// ---------------------------------------------------------------- heatmap
// heatmap(el, {values, rows, cols, map: "seq"|"ink"|"div"|fn(t)->[r,g,b], range: [lo, hi], size?, square?: true,
//              groups?: {rows: [{start, end, label?, color?}], cols?: same (defaults to rows when square)},
//              rowLabels?, colLabels?, xlabel?, ylabel?, zlabel?, colorbar?: true, role?, tooltip?(i, j, v), onHover?, onClick?})
// values: Float32Array (row-major, rows*cols) or array of rows. NaN cells are drawn in the wash colour.
// range is FIXED by default when given (so frames are comparable); without it: [-m, m] for "div", [min, max] else.
// role: "K" | "G" | "W" | "M" | "x" | "y" draws a thin role-coloured rule above the matrix (which object it is).
// update({values, range?, groups?, ...}) re-renders; update(values) is shorthand. Fast to ~1500x1500.
// Linking: mark(i, j) outlines a cell from outside (i or j null = a whole column or row; mark(null) clears);
// onHover(i, j, v) / onHover(null) reports the reader's hover. linkHeatmaps([a, b, ...]) wires same-shape maps.
export function heatmap(el, o) {
  el.classList.add("chart");
  const wrap = h("div", { class: "hm-wrap" }); const cv = h("canvas"); wrap.append(cv); el.replaceChildren(wrap);
  let st = { colorbar: true, square: true, ...o }, cb = null, geom = null, hover = null, ext = null, drawnRange = null;
  const off = document.createElement("canvas");
  const lab = h("div", { class: "hm-labels" }); wrap.append(lab);
  if (st.colorbar) { cb = colorbar({ map: typeof st.map === "string" ? st.map : "seq", label: st.zlabel, range: [0, 1] }); el.append(cb.el); }

  const get = (i, j) => { const v = st.values; return v ? (ArrayBuffer.isView(v) ? v[i * st.cols + j] : v[i][j]) : NaN; };
  function normalise() {
    const v = st.values;
    if (v && !ArrayBuffer.isView(v)) { st.rows = v.length; st.cols = v[0]?.length || 0; }
    if (!st.range) {
      let lo = Infinity, hi = -Infinity;
      for (let i = 0; i < st.rows; i++) for (let j = 0; j < st.cols; j++) { const x = get(i, j); if (Number.isFinite(x)) { if (x < lo) lo = x; if (x > hi) hi = x; } }
      if (!(lo <= hi)) { lo = 0; hi = 1; }
      st._range = st.map === "div" ? [-Math.max(Math.abs(lo), Math.abs(hi)) || 1, Math.max(Math.abs(lo), Math.abs(hi)) || 1] : [lo, hi === lo ? lo + 1 : hi];
    } else st._range = st.range;
  }
  let offImg = null;   // reused between frames of the same shape
  function paintOff() {
    const R = st.rows, C = st.cols; if (!R || !C) return;
    if (off.width !== C || off.height !== R) { off.width = C; off.height = R; offImg = null; }
    const ctx = off.getContext("2d"), img = offImg || (offImg = ctx.createImageData(C, R)), d = img.data;
    const table = typeof st.map === "function" ? null : lut(st.map || "seq");
    const f = table ? null : st.map;
    const [lo, hi] = st._range, k = 255 / ((hi - lo) || 1);
    const nan = hexToRgb(P.wash);
    for (let i = 0, p = 0; i < R; i++) for (let j = 0; j < C; j++, p += 4) {
      const x = get(i, j);
      if (!Number.isFinite(x)) { d[p] = nan[0]; d[p + 1] = nan[1]; d[p + 2] = nan[2]; d[p + 3] = 255; continue; }
      if (table) { const q = Math.max(0, Math.min(255, Math.round((x - lo) * k))) * 4; d[p] = table[q]; d[p + 1] = table[q + 1]; d[p + 2] = table[q + 2]; d[p + 3] = 255; }
      else { const c = f((x - lo) / ((hi - lo) || 1)); d[p] = c[0]; d[p + 1] = c[1]; d[p + 2] = c[2]; d[p + 3] = 255; }
    }
    ctx.putImageData(img, 0, 0);
  }
  function draw(W) {
    const R = st.rows, C = st.cols; if (!R || !C) return;
    const gr = st.groups?.rows, gc = st.groups?.cols || (st.square && R === C ? gr : null);
    const band = gr || gc ? 6 : 0;
    const showRL = st.rowLabels, showCL = st.colLabels;
    // provisional cell size decides which labels fit (cell labels need >= 9 px rows / 11 px columns)
    const guessS = Math.min(st.size || 520, W - 60), fitR0 = guessS / Math.max(R, st.square ? C : 1) >= 9, fitC0 = guessS / C >= 11;
    const rowTexts = showRL && fitR0 ? st.rowLabels : gr && !fitR0 ? gr.map(g => g.label || "") : [];
    const hasColText = (showCL && fitC0) || (gc && !fitC0 && gc.some(g => g.label));
    const lw = rowTexts.length ? Math.ceil(Math.max(...rowTexts.map(textWidth))) + 6 : 0;
    const ml = (st.ylabel ? 18 : 0) + lw + band + 2;
    const mb = (st.xlabel ? 18 : 0) + band + (hasColText ? 15 : 0) + 2;
    const maxS = Math.min(st.size || 520, W - ml - 4);
    let cw = maxS / C, chh = st.square ? cw : (st.cellH || cw);
    if (st.square && R > C) { chh = cw = maxS / R; }
    const mw = cw * C, mh = chh * R;
    const Wt = Math.ceil(ml + mw + 2), Ht = Math.ceil(mh + mb + 2);
    geom = { ml, mt: 1, cw, chh, mw, mh, Wt, Ht, gr, gc, band, ctx: hidpi(cv, Wt, Ht) };
    paintCanvas();
    // labels (HTML so they stay crisp and selectable): only those that fit
    lab.replaceChildren();
    const fitR = fitR0, fitC = fitC0;
    if (showRL && fitR) st.rowLabels.forEach((s, i) => lab.append(h("span", { style: { right: `${Wt - ml + band + 4}px`, top: `${1 + (i + .5) * chh - 5}px` } }, s)));
    if (showCL && fitC) st.colLabels.forEach((s, j) => lab.append(h("span", { style: { left: `${ml + (j + .5) * cw}px`, top: `${mh + band + 5}px`, transform: "translateX(-50%)" } }, s)));
    if (gr && !fitR) gr.forEach(g => g.label && lab.append(h("span", { style: { right: `${Wt - ml + band + 4}px`, top: `${1 + (g.start + g.end) / 2 * chh - 5}px` } }, g.label)));
    if (gc && !fitC) gc.forEach(g => g.label && lab.append(h("span", { style: { left: `${ml + (g.start + g.end) / 2 * cw}px`, top: `${mh + band + 5}px`, transform: "translateX(-50%)" } }, g.label)));
    if (st.xlabel) lab.append(h("span", { class: "hm-axis", style: { left: `${ml + mw / 2}px`, top: `${Ht - 13}px`, transform: "translateX(-50%)" } }, st.xlabel));
    if (st.ylabel) lab.append(h("span", { class: "hm-axis", style: { left: "7px", top: `${1 + mh / 2}px`, transform: "translate(-50%, -50%) rotate(-90deg)" } }, st.ylabel));
    wrap.style.width = Wt + "px"; wrap.style.height = Ht + "px";
    if (cb) { cb.set({ range: st._range, label: st.zlabel, map: typeof st.map === "string" ? st.map : "seq", ticks: st.ticks, fmt: st.cbfmt }); cb.el.style.marginLeft = ml + "px"; cb.el.style.width = Math.min(220, Math.max(90, mw)) + "px"; }
    drawnRange = st._range;
  }
  // the canvas only (matrix, group bands, marks), on the geometry of the last draw(): a new frame of values, a mark
  // or a hover moves no label and resizes nothing
  function paintCanvas() {
    if (!geom) return;
    const { ctx, ml, cw, chh, mw, mh, Wt, Ht, gr, gc, band } = geom;
    ctx.clearRect(0, 0, Wt, Ht);
    ctx.imageSmoothingEnabled = cw < 1 || chh < 1;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(off, ml, 1, mw, mh);
    // group separators (between groups) and side bands with group colours
    ctx.strokeStyle = P.surface; ctx.lineWidth = 1.5;
    const seps = (gs, horiz) => gs && gs.forEach(g => { if (g.start > 0) { ctx.beginPath(); if (horiz) { const y = 1 + g.start * chh; ctx.moveTo(ml, y); ctx.lineTo(ml + mw, y); } else { const x = ml + g.start * cw; ctx.moveTo(x, 1); ctx.lineTo(x, 1 + mh); } ctx.stroke(); } });
    seps(gr, true); seps(gc, false);
    if (gr) gr.forEach((g, k) => { ctx.fillStyle = g.color || (k % 2 ? P.mute2 : P.ink2); ctx.fillRect(ml - band, 1 + g.start * chh + .5, 3.5, (g.end - g.start) * chh - 1); });
    if (gc) gc.forEach((g, k) => { ctx.fillStyle = g.color || (k % 2 ? P.mute2 : P.ink2); ctx.fillRect(ml + g.start * cw + .5, 1 + mh + band - 3.5, (g.end - g.start) * cw - 1, 3.5); });
    if (ext) {   // external mark: a cell, a row band or a column band
      const [ei, ej] = ext; ctx.strokeStyle = P.fg; ctx.lineWidth = 1.5; ctx.setLineDash([3, 2]);
      if (ei != null && ej != null) ctx.strokeRect(ml + ej * cw, 1 + ei * chh, Math.max(cw, 2), Math.max(chh, 2));
      else if (ei != null) ctx.strokeRect(ml + .5, 1 + ei * chh, mw - 1, Math.max(chh, 2));
      else if (ej != null) ctx.strokeRect(ml + ej * cw, 1.5, Math.max(cw, 2), mh - 1);
      ctx.setLineDash([]);
    }
    if (hover) { ctx.strokeStyle = P.fg; ctx.lineWidth = 1.25; ctx.strokeRect(ml + hover[1] * cw, 1 + hover[0] * chh, Math.max(cw, 2), Math.max(chh, 2)); }
    if (st.role) { ctx.fillStyle = P.role[st.role] || P.fg; ctx.fillRect(ml, 0, mw, 1); }
  }
  const pick = ev => {
    if (!geom) return null;
    const r = cv.getBoundingClientRect(), x = ev.clientX - r.left - geom.ml, y = ev.clientY - r.top - geom.mt;
    const j = Math.floor(x / geom.cw), i = Math.floor(y / geom.chh);
    return i >= 0 && j >= 0 && i < st.rows && j < st.cols ? [i, j] : null;
  };
  cv.addEventListener("pointermove", ev => {
    const p = pick(ev);
    if (!p) { if (hover) { hover = null; repaint(); st.onHover?.(null); api._linkHover?.(null); } hideTip(); return; }
    const [i, j] = p, v = get(i, j);
    if (!hover || hover[0] !== i || hover[1] !== j) { hover = p; repaint(); st.onHover?.(i, j, v); api._linkHover?.(i, j); }
    const content = st.tooltip ? st.tooltip(i, j, v) : tipRows(null, [
      { name: st.ylabel || "row", value: st.rowLabels ? st.rowLabels[i] : i },
      { name: st.xlabel || "col", value: st.colLabels ? st.colLabels[j] : j },
      { name: (st.zlabel || "value").replace(/\$/g, ""), value: fmt(v) }]);
    showTip(ev.clientX, ev.clientY, content);
  });
  cv.addEventListener("pointerleave", () => { hover = null; hideTip(); repaint(); st.onHover?.(null); api._linkHover?.(null); });
  cv.addEventListener("click", ev => { const p = pick(ev); if (p && st.onClick) st.onClick(p[0], p[1], get(p[0], p[1])); });
  normalise(); paintOff();
  const sz = sized(el, draw, paintOff);
  const repaint = () => (geom ? paintCanvas() : sz.redraw());
  const sameRange = (a, b) => a && b && a[0] === b[0] && a[1] === b[1];
  const api = {
    el,
    update(d) {
      if (ArrayBuffer.isView(d) || Array.isArray(d)) d = { values: d };
      // new values of the same shape at the same colour range: repaint the canvas only
      const valuesOnly = Object.keys(d).every(k => k === "values" || (k === "range" && sameRange(d.range, st._range)));
      const shape0 = st.rows + "x" + st.cols;
      st = { ...st, ...d }; normalise(); paintOff();
      if (valuesOnly && geom && shape0 === st.rows + "x" + st.cols && sameRange(st._range, drawnRange)) paintCanvas();
      else sz.redraw();
    },
    mark(i, j = null) { const n = i == null && j == null ? null : [i, j]; if (ext === n || (ext && n && ext[0] === n[0] && ext[1] === n[1])) return; ext = n; repaint(); },
    get range() { return st._range; },
    get shape() { return [st.rows, st.cols]; },
    destroy() { sz.disconnect(); el.replaceChildren(); },
  };
  return api;
}

// linkHeatmaps([hmA, hmB, ...], {mode: "cell" | "row" | "col" | "transpose"}): hovering a cell in one outlines the
// matching cell (or row / column) in the others. Pass the onHover you would otherwise set as opts.onHover to each
// heatmap via `hm.onHoverChain` if you also need it; linkHeatmaps wraps any existing onHover.
export function linkHeatmaps(maps, { mode = "cell" } = {}) {
  maps.forEach(a => a._linkHover = (i, j) => maps.forEach(b => {
    if (b === a) return;
    if (i == null) b.mark(null);
    else if (mode === "row") b.mark(i, null);
    else if (mode === "col") b.mark(null, j);
    else if (mode === "transpose") b.mark(j, i);
    else b.mark(i, j);
  }));
}

// ---------------------------------------------------------------- line chart (SVG)
// lineChart(el, {x?, series: [{name, y, x?, color?, dash?, width?, band?: [lo[], hi[]], dots?, points?, r?}], xlog?, ylog?,
//                xrange?, yrange?, xlabel?, ylabel?, height?: 220, xfmt?, yfmt?, refs?: [{x|y, label?, color?}],
//                cursor?: x, legend?: auto, xname?, tooltip?(x) -> element | null, tickValues?: [y values],
//                xTickValues?: [x values]})
// tickValues: the y ticks (and gridlines) are drawn only at these values (within the range), e.g. a log axis with
// ticks at 1e0, 1e-5, 1e-10 and 1e-15 only; xTickValues the same for x.
// `points: true` draws a series as dots only (a scatter over a curve); `dots: true` adds dots to a line.
// `tooltip(x)` (opt-in) replaces the default hover box (every series at the nearest x) with your own content.
// Series colours default to the categorical order. update({...}) merges and redraws; setCursor(x) moves the
// vertical "now" marker (for linking to a transport) without a full redraw.
export function lineChart(el, o) {
  el.classList.add("chart");
  const host = h("div"); el.replaceChildren(host);
  let st = { height: 220, ...o }, svg = null, X = null, Y = null, cursorLine = null, lg = null;
  let lastKey = "", lastFmt = null, parts = null, series = [];
  const xsOf = s => s.x || st.x || s.y.map((_, i) => i);
  const ok = (xv, yv) => Number.isFinite(xv) && Number.isFinite(yv) && (!st.xlog || xv > 0) && (!st.ylog || yv > 0);
  // one series' marks: the band and the line as path data, dots or points as circles (rebuilt)
  const bandD = (s, xs) => {
    let d = "";
    xs.forEach((xv, i) => { if (ok(xv, s.band[1][i])) d += (d ? "L" : "M") + X(xv).toFixed(1) + "," + Y(s.band[1][i]).toFixed(1); });
    for (let i = xs.length - 1; i >= 0; i--) if (ok(xs[i], s.band[0][i])) d += "L" + X(xs[i]).toFixed(1) + "," + Y(s.band[0][i]).toFixed(1);
    return d ? d + "Z" : "";
  };
  const lineD = (s, xs) => { let d = "", pen = false; xs.forEach((xv, i) => { const yv = s.y[i]; if (!ok(xv, yv)) { pen = false; return; } d += (pen ? "L" : "M") + X(xv).toFixed(1) + "," + Y(yv).toFixed(1); pen = true; }); return d; };
  const circles = (gg, s, xs) => { if (s.dots || s.points) xs.forEach((xv, i) => { if (ok(xv, s.y[i])) svgEl("circle", { cx: X(xv), cy: Y(s.y[i]), r: s.r || 3, fill: s.color, stroke: P.surface, "stroke-width": 1, opacity: s.points ? .85 : 1 }, gg); }); };
  function draw(W) {
    const Hh = st.height;
    series = st.series.map((s, i) => ({ ...s, color: resolve(s.color) || catColor(i) }));
    const m = { l: st.ylabel ? 56 : 42, r: 12, t: 8, b: st.xlabel ? 38 : 22 };
    const allX = series.flatMap(xsOf), allY = series.flatMap(s => [...s.y, ...(s.band ? [...s.band[0], ...s.band[1]] : [])]);
    const nd = ([a, b], log) => (a < b ? [a, b] : log ? [a / 10, b * 10] : [a - 1, b + 1]);   // a single point still gets an axis
    const xr = st.xrange || nd(extent(allX, st.xlog), st.xlog), yr = st.yrange || (st.ylog ? nd(extent(allY, true), true) : pad(extent(allY)));
    const showLegend = st.legend ?? series.length > 1;
    // same frame (size, axes, references, series styles, legend, theme): move the marks only, build nothing
    const key = JSON.stringify([W, Hh, xr, yr, !!st.xlog, !!st.ylog, st.xlabel ?? "", st.ylabel ?? "", P.fg, P.surface, st.tickValues ?? null, st.xTickValues ?? null,
      (st.refs || []).map(r => [r.x, r.y, r.label, r.color]), series.map(s => [s.name, s.color, !!s.dash, s.width, !!s.points, !!s.dots, s.r, !!s.band]), showLegend]);
    if (key === lastKey && parts && lastFmt[0] === st.xfmt && lastFmt[1] === st.yfmt) {
      series.forEach((s, i) => {
        const p = parts[i], xs = xsOf(s);
        if (p.band) p.band.setAttribute("d", bandD(s, xs));
        if (p.line) p.line.setAttribute("d", lineD(s, xs));
        if (s.dots || s.points) { p.gg.querySelectorAll("circle").forEach(c => c.remove()); circles(p.gg, s, xs); }
      });
      if (st.cursor != null) api.setCursor(st.cursor);
      return;
    }
    lastKey = key; lastFmt = [st.xfmt, st.yfmt];
    host.replaceChildren();
    svg = svgEl("svg", { width: W, height: Hh, viewBox: `0 0 ${W} ${Hh}`, role: "img", "aria-label": st.ylabel || "line chart" }, host);
    X = scale(st.xlog ? "log" : "linear", xr[0], xr[1], m.l, W - m.r);
    Y = scale(st.ylog ? "log" : "linear", yr[0], yr[1], Hh - m.b, m.t);
    const yfmt = st.yfmt || (v => fmt(v)), xfmt = st.xfmt || (v => fmt(v));
    // tickValues / xTickValues: draw ticks (and gridlines) only at these values, e.g. [1, 1e-5, 1e-10, 1e-15]
    const within = (v, [a, b]) => v >= Math.min(a, b) * (1 - 1e-9) && v <= Math.max(a, b) * (1 + 1e-9);
    const yt = st.tickValues ? st.tickValues.filter(v => within(v, yr)) : st.ylog ? logTicks(yr[0], yr[1]) : niceTicks(yr[0], yr[1], Math.max(3, Math.round(Hh / 55)));
    const xt = st.xTickValues ? st.xTickValues.filter(v => within(v, xr)) : st.xlog ? logTicks(xr[0], xr[1]) : niceTicks(xr[0], xr[1], Math.max(3, Math.round(W / 90)));
    const g = svgEl("g", { class: "grid" }, svg);
    yt.forEach(v => svgEl("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v) }, g));
    const ax = svgEl("g", { class: "axis" }, svg);
    svgEl("line", { x1: m.l, x2: W - m.r, y1: Hh - m.b + .5, y2: Hh - m.b + .5 }, ax);
    yt.forEach(v => txt(svg, m.l - 6, Y(v) + 3.5, yfmt(v), { "text-anchor": "end" }));
    xt.forEach(v => { svgEl("line", { x1: X(v), x2: X(v), y1: Hh - m.b, y2: Hh - m.b + 4 }, ax); txt(svg, X(v), Hh - m.b + 15, xfmt(v), { "text-anchor": "middle" }); });
    if (!st.ylog && yr[0] < 0 && yr[1] > 0) svgEl("line", { x1: m.l, x2: W - m.r, y1: Y(0), y2: Y(0), class: "zero" }, svg);
    if (st.xlabel) txt(svg, (m.l + W - m.r) / 2, Hh - 4, st.xlabel, { "text-anchor": "middle", class: "ttl" });
    if (st.ylabel) txt(svg, 0, 0, st.ylabel, { "text-anchor": "middle", class: "ttl", transform: `translate(12,${(m.t + Hh - m.b) / 2}) rotate(-90)` });
    for (const r of st.refs || []) {
      if (r.y != null) { svgEl("line", { x1: m.l, x2: W - m.r, y1: Y(r.y), y2: Y(r.y), stroke: resolve(r.color) || P.mute2, "stroke-dasharray": "3 3" }, svg); if (r.label) txt(svg, W - m.r - 2, Y(r.y) - 4, r.label, { "text-anchor": "end" }); }
      if (r.x != null) { svgEl("line", { x1: X(r.x), x2: X(r.x), y1: m.t, y2: Hh - m.b, stroke: resolve(r.color) || P.mute2, "stroke-width": r.color ? 1.4 : 1, "stroke-dasharray": "3 3" }, svg); if (r.label) txt(svg, X(r.x) + 4, m.t + 10, r.label); }
    }
    const clip = svgEl("clipPath", { id: (st._cid = st._cid || "c" + Math.random().toString(36).slice(2)) }, svgEl("defs", {}, svg));
    svgEl("rect", { x: m.l, y: m.t - 2, width: W - m.l - m.r, height: Hh - m.t - m.b + 4 }, clip);
    const plot = svgEl("g", { "clip-path": `url(#${st._cid})` }, svg);
    parts = series.map(s => {
      const gg = svgEl("g", {}, plot), xs = xsOf(s), p = { gg, band: null, line: null };
      if (s.band) p.band = svgEl("path", { d: bandD(s, xs), fill: s.color, opacity: .13 }, gg);   // an empty band draws nothing
      if (!s.points) p.line = svgEl("path", { d: lineD(s, xs), fill: "none", stroke: s.color, "stroke-width": s.width || 2, "stroke-linejoin": "round", "stroke-linecap": "round", "stroke-dasharray": s.dash ? "5 4" : null }, gg);
      circles(gg, s, xs);
      return p;
    });
    const groups = parts.map(p => p.gg);
    cursorLine = svgEl("line", { y1: m.t, y2: Hh - m.b, stroke: P.fg, "stroke-width": 1.25, "stroke-dasharray": "2 2", opacity: 0 }, svg);
    if (st.cursor != null) api.setCursor(st.cursor);
    // hover: crosshair + every series' value at the nearest x
    const cross = svgEl("line", { y1: m.t, y2: Hh - m.b, stroke: P.fg, "stroke-width": 1, opacity: 0 }, svg);
    const dots = series.map(s => svgEl("circle", { r: 4, fill: s.color, stroke: P.surface, "stroke-width": 2, opacity: 0 }, svg));
    const hit = svgEl("rect", { x: m.l, y: 0, width: W - m.l - m.r, height: Hh, fill: "transparent" }, svg);
    hit.addEventListener("pointermove", ev => {
      const r = svg.getBoundingClientRect(), xv = X.inv(ev.clientX - r.left);
      cross.setAttribute("x1", X(xv)); cross.setAttribute("x2", X(xv)); cross.setAttribute("opacity", .25);
      const rows = series.map((s, si) => {
        const xs = xsOf(s); let bi = -1, bd = Infinity;
        xs.forEach((x, i) => { if (!ok(x, s.y[i])) return; const dd = Math.abs(X(x) - X(xv)); if (dd < bd) { bd = dd; bi = i; } });
        if (bi < 0) { dots[si].setAttribute("opacity", 0); return null; }
        dots[si].setAttribute("cx", X(xs[bi])); dots[si].setAttribute("cy", Y(s.y[bi])); dots[si].setAttribute("opacity", 1);
        return { name: s.name || "", value: yfmt(s.y[bi]), color: s.color, x: xs[bi] };
      }).filter(Boolean);
      const custom = st.tooltip ? st.tooltip(xv) : null;
      if (custom) showTip(ev.clientX, ev.clientY, custom);
      else if (rows.length) {
        // series sampled at different x: head with the pointer's x, and each value tagged with its own x
        const same = rows.every(r => r.x === rows[0].x), xn = st.xname || st.xlabel || "x";
        showTip(ev.clientX, ev.clientY, same ? tipRows(`${xn} = ${xfmt(rows[0].x)}`, rows)
          : tipRows(`${xn} ≈ ${xfmt(xv)}`, rows.map(r => ({ ...r, value: `${r.value} (at ${xfmt(r.x)})` }))));
      }
    });
    hit.addEventListener("pointerleave", () => { cross.setAttribute("opacity", 0); dots.forEach(d => d.setAttribute("opacity", 0)); hideTip(); });
    if (showLegend) {
      lg = legend({ items: series.map((s, i) => ({ label: s.name, color: s.color, shape: s.points ? "dot" : s.dash ? "dash" : "line",
        onHover: on => groups.forEach((gg, j) => gg.setAttribute("opacity", on && j !== i ? .15 : 1)) })) });
      lg.el.classList.add("chart-legend"); lg.el.style.marginLeft = m.l + "px"; host.append(lg.el);
    }
    st._m = m; st._H = Hh;
  }
  const api = {
    el,
    update(d) { st = { ...st, ...d }; sz.redraw(); },
    setCursor(x) {
      st.cursor = x; if (!cursorLine || !X) return;
      if (x == null || !Number.isFinite(X(x))) { cursorLine.setAttribute("opacity", 0); return; }
      cursorLine.setAttribute("x1", X(x)); cursorLine.setAttribute("x2", X(x)); cursorLine.setAttribute("opacity", .8);
    },
    destroy() { sz.disconnect(); el.replaceChildren(); },
  };
  const sz = sized(el, draw);
  return api;
}

// ---------------------------------------------------------------- scatter (canvas)
// scatter(el, {x, y, color?: css[] | css, category?: int[] (palette P.cat, -1 = other), value?: number[], map?, range?,
//              size?: px | px[], shape?: ("dot"|"square")[], anchors?: [{x, y, label, color}], xrange?, yrange?, equal?,
//              xlabel?, ylabel?, height?: 320, tooltip?(i), onHover?(i|null), onSelect?(i|null)})
// Points have a 1 px surface ring so overlaps stay legible. highlight(i) rings a point (null clears).
export function scatter(el, o) {
  el.classList.add("chart");
  const cv = h("canvas"); el.replaceChildren(cv);
  let st = { height: 320, size: 3.5, ...o }, proj = null, hl = null, hov = null;
  const colorAt = i => {
    if (st.color) return resolve(typeof st.color === "string" ? st.color : st.color[i]);
    if (st.category) return catColor(st.category[i]);
    if (st.value) { const [lo, hi] = st.range || extent(st.value); return rgbToCss(mapOf(st.map)((st.value[i] - lo) / ((hi - lo) || 1))); }
    return P.interior;
  };
  function draw(W) {
    const Hh = st.height, m = { l: st.ylabel ? 50 : 38, r: 10, t: 8, b: st.xlabel ? 36 : 22 };
    const ctx = hidpi(cv, W, Hh);
    const n = st.x.length, ax = [...st.x, ...(st.anchors || []).map(a => a.x)], ay = [...st.y, ...(st.anchors || []).map(a => a.y)];
    let xr = st.xrange || pad(extent(ax)), yr = st.yrange || pad(extent(ay));
    let pw = W - m.l - m.r, ph = Hh - m.t - m.b;
    if (st.equal) { // same data units per pixel on both axes
      const sx = (xr[1] - xr[0]) / pw, sy = (yr[1] - yr[0]) / ph, s = Math.max(sx, sy);
      const cx = (xr[0] + xr[1]) / 2, cy = (yr[0] + yr[1]) / 2; xr = [cx - s * pw / 2, cx + s * pw / 2]; yr = [cy - s * ph / 2, cy + s * ph / 2];
    }
    const X = scale("linear", xr[0], xr[1], m.l, W - m.r), Y = scale("linear", yr[0], yr[1], Hh - m.b, m.t);
    // axes
    ctx.font = "11px Inter, system-ui, sans-serif"; ctx.fillStyle = P.mute; ctx.strokeStyle = P.line; ctx.lineWidth = 1;
    const xt = niceTicks(xr[0], xr[1], Math.max(3, Math.round(W / 90))), yt = niceTicks(yr[0], yr[1], Math.max(3, Math.round(Hh / 60)));
    ctx.textAlign = "center"; xt.forEach(v => { ctx.beginPath(); ctx.moveTo(Math.round(X(v)) + .5, m.t); ctx.lineTo(Math.round(X(v)) + .5, Hh - m.b); ctx.stroke(); ctx.fillText(fmt(v), X(v), Hh - m.b + 14); });
    ctx.textAlign = "right"; yt.forEach(v => { ctx.beginPath(); ctx.moveTo(m.l, Math.round(Y(v)) + .5); ctx.lineTo(W - m.r, Math.round(Y(v)) + .5); ctx.stroke(); ctx.fillText(fmt(v), m.l - 6, Y(v) + 3.5); });
    ctx.fillStyle = P.ink2; ctx.font = "560 11.5px Inter, system-ui, sans-serif";
    if (st.xlabel) { ctx.textAlign = "center"; ctx.fillText(st.xlabel, (m.l + W - m.r) / 2, Hh - 4); }
    if (st.ylabel) { ctx.save(); ctx.translate(12, (m.t + Hh - m.b) / 2); ctx.rotate(-Math.PI / 2); ctx.textAlign = "center"; ctx.fillText(st.ylabel, 0, 0); ctx.restore(); }
    // points
    proj = new Float32Array(2 * n);
    for (let i = 0; i < n; i++) {
      const px = X(st.x[i]), py = Y(st.y[i]); proj[2 * i] = px; proj[2 * i + 1] = py;
      if (!Number.isFinite(px) || !Number.isFinite(py)) continue;
      const r = Array.isArray(st.size) || ArrayBuffer.isView(st.size) ? st.size[i] : st.size, sq = st.shape && st.shape[i] === "square";
      ctx.beginPath(); if (sq) ctx.rect(px - r, py - r, 2 * r, 2 * r); else ctx.arc(px, py, r, 0, 2 * Math.PI);
      ctx.fillStyle = colorAt(i); ctx.fill(); ctx.lineWidth = 1; ctx.strokeStyle = P.surface; ctx.stroke();
    }
    for (const a of st.anchors || []) {
      const px = X(a.x), py = Y(a.y);
      ctx.fillStyle = a.color || P.boundary; ctx.fillRect(px - 5, py - 5, 10, 10); ctx.lineWidth = 1.5; ctx.strokeStyle = P.fg; ctx.strokeRect(px - 5, py - 5, 10, 10);
      if (a.label) { ctx.fillStyle = P.fg; ctx.font = "600 12px Inter, system-ui, sans-serif"; ctx.textAlign = "left"; ctx.fillText(a.label, px + 8, py - 6); }
    }
    for (const [i, col] of [[hl, P.fg], [hov, P.fg]]) {
      if (i == null || !proj) continue;
      ctx.beginPath(); ctx.arc(proj[2 * i], proj[2 * i + 1], (Array.isArray(st.size) ? st.size[i] : st.size) + 3, 0, 2 * Math.PI); ctx.lineWidth = 1.5; ctx.strokeStyle = col; ctx.stroke();
    }
  }
  const nearest = ev => {
    if (!proj) return null;
    const r = cv.getBoundingClientRect(), x = ev.clientX - r.left, y = ev.clientY - r.top;
    let bi = null, bd = 100; // within 10 px
    for (let i = 0; i < proj.length / 2; i++) { const dx = proj[2 * i] - x, dy = proj[2 * i + 1] - y, d = dx * dx + dy * dy; if (d < bd) { bd = d; bi = i; } }
    return bi;
  };
  cv.addEventListener("pointermove", ev => {
    const i = nearest(ev);
    if (i !== hov) { hov = i; sz.redraw(); st.onHover?.(i); }
    if (i == null) { hideTip(); return; }
    showTip(ev.clientX, ev.clientY, st.tooltip ? st.tooltip(i) : tipRows(`point ${i}`, [{ name: st.xlabel || "x", value: fmt(st.x[i]) }, { name: st.ylabel || "y", value: fmt(st.y[i]) }]));
  });
  cv.addEventListener("pointerleave", () => { hov = null; hideTip(); sz.redraw(); st.onHover?.(null); });
  cv.addEventListener("click", ev => { const i = nearest(ev); st.onSelect?.(i); });
  const sz = sized(el, draw);
  return { el, update(d) { st = { ...st, ...d }; sz.redraw(); }, highlight(i) { hl = i; sz.redraw(); }, destroy() { sz.disconnect(); el.replaceChildren(); } };
}

// ---------------------------------------------------------------- bar chart (SVG)
// barChart(el, {labels, values?: number[], series?: [{name, values, color?}], colors?: css[] (per bar, single
//               series), color?, overlay?: {values, name, color?}, yrange?, xlabel?, ylabel?, height?: 180,
//               yfmt?, tooltip?(i, seriesIndex), labelEvery?})
// Signed values get a zero line. `overlay` draws a second quantity as ink dots joined by a thin line (e.g. an
// eigenvector over the same boundary neurons as the bars). update({...}) merges and redraws.
export function barChart(el, o) {
  el.classList.add("chart");
  const host = h("div"); el.replaceChildren(host);
  let st = { height: 180, ...o };
  function draw(W) {
    host.replaceChildren();
    const Hh = st.height, L = st.labels.length;
    const series = (st.series || [{ name: st.name || "", values: st.values, color: st.color || P.ink2 }]).map(s => ({ ...s, color: resolve(s.color) }));
    const all = [...series.flatMap(s => s.values), ...(st.overlay ? st.overlay.values : []), 0];
    const yr = st.yrange || pad(extent(all), .06);
    const m = { l: st.ylabel ? 50 : 38, r: 6, t: 6, b: (st.xlabel ? 34 : 18) + (st.compact ? -4 : 0) };
    const svg = svgEl("svg", { width: W, height: Hh, viewBox: `0 0 ${W} ${Hh}` }, host);
    const Y = scale("linear", yr[0], yr[1], Hh - m.b, m.t), bw = (W - m.l - m.r) / L, yfmt = st.yfmt || (v => fmt(v));
    const g = svgEl("g", { class: "grid" }, svg);
    const yt = niceTicks(yr[0], yr[1], Math.max(2, Math.round(Hh / 50)));
    yt.forEach(v => { svgEl("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v) }, g); txt(svg, m.l - 5, Y(v) + 3.5, yfmt(v), { "text-anchor": "end" }); });
    const y0 = Y(Math.max(yr[0], Math.min(yr[1], 0)));
    const ns = series.length, gap = Math.min(2, bw * .15), sw = (bw - gap) / ns;
    series.forEach((s, si) => s.values.forEach((v, i) => {
      if (!Number.isFinite(v)) return;
      const x = m.l + i * bw + gap / 2 + si * sw, y = Y(v), hgt = Math.abs(y - y0);
      const col = resolve(st.colors && ns === 1 ? st.colors[i] : s.color) || catColor(si);
      const r = svgEl("rect", { x: x.toFixed(2), y: Math.min(y, y0).toFixed(2), width: Math.max(.8, sw - (ns > 1 ? .5 : 0)).toFixed(2), height: Math.max(.5, hgt).toFixed(2), fill: col, rx: Math.min(1.5, sw / 4) }, svg);
      r.addEventListener("pointermove", ev => showTip(ev.clientX, ev.clientY, st.tooltip ? st.tooltip(i, si) :
        tipRows(st.labels[i], [{ name: s.name || st.ylabel || "value", value: yfmt(v), color: col, shape: "square" }, ...(st.overlay ? [{ name: st.overlay.name || "overlay", value: yfmt(st.overlay.values[i]), color: resolve(st.overlay.color) || P.fg }] : [])])));
      r.addEventListener("pointerleave", hideTip);
    }));
    svgEl("line", { x1: m.l, x2: W - m.r, y1: y0, y2: y0, class: "zero" }, svg);
    if (st.overlay) {
      const oc = resolve(st.overlay.color) || P.fg; let d = "";
      st.overlay.values.forEach((v, i) => { if (Number.isFinite(v)) d += (d ? "L" : "M") + (m.l + (i + .5) * bw).toFixed(1) + "," + Y(v).toFixed(1); });
      svgEl("path", { d, fill: "none", stroke: oc, "stroke-width": 1, opacity: .7 }, svg);
      st.overlay.values.forEach((v, i) => { if (Number.isFinite(v)) svgEl("circle", { cx: m.l + (i + .5) * bw, cy: Y(v), r: Math.min(2.6, bw / 3 + .8), fill: oc, stroke: P.surface, "stroke-width": 1, "pointer-events": "none" }, svg); });
    }
    const every = st.labelEvery || Math.max(1, Math.ceil(L / Math.max(1, Math.floor((W - m.l - m.r) / 22))));
    st.labels.forEach((s, i) => { if (i % every === 0) txt(svg, m.l + (i + .5) * bw, Hh - m.b + 12, s, { "text-anchor": "middle" }); });
    if (st.xlabel) txt(svg, (m.l + W - m.r) / 2, Hh - 4, st.xlabel, { "text-anchor": "middle", class: "ttl" });
    if (st.ylabel) txt(svg, 0, 0, st.ylabel, { "text-anchor": "middle", class: "ttl", transform: `translate(11,${(m.t + Hh - m.b) / 2}) rotate(-90)` });
    if (st.legend ?? (ns > 1 || st.overlay)) {
      const items = st.series ? series.map((s, i) => ({ label: s.name, color: s.color || catColor(i), shape: "square" })) : [{ label: st.name || st.ylabel || "value", color: st.color || P.ink2, shape: "square" }];
      if (st.overlay) items.push({ label: st.overlay.name || "overlay", color: resolve(st.overlay.color) || P.fg, shape: "dot" });
      const lg = legend({ items }); lg.el.classList.add("chart-legend"); lg.el.style.marginLeft = m.l + "px"; host.append(lg.el);
    }
  }
  const sz = sized(el, draw);
  return { el, update(d) { st = { ...st, ...d }; sz.redraw(); }, destroy() { sz.disconnect(); el.replaceChildren(); } };
}

// ---------------------------------------------------------------- image grid
// imageGrid(el, {arrays?: Float32Array[] (each w*h, row-major), w, h, map?: "div"|"seq"|"ink", range?: [lo,hi] |
//                "tile" (each tile its own symmetric/min-max range) — default: one shared range over all tiles,
//                sprite?: {src, tileW, tileH, cols}, indices?: int[] (sprite tiles to show),
//                labels?: string[], colors?: css[] (a swatch line under each tile), tile?: 44 (min px),
//                rows?: [{label, count}] (labelled rows: tiles in order, `count` per row, fixed tile size),
//                tooltip?(i), onHover?(i|null), onClick?(i)})
// Tiles from Float32 arrays are rendered through the colour map; sprite tiles are copied from the PNG.
export function imageGrid(el, o) {
  el.classList.add("chart");
  let st = { tile: 44, ...o }, sel = null, spriteImg = null, spriteSrc = null;
  const grid = h("div", { class: "img-grid" }); el.replaceChildren(grid);
  async function loadSprite() {
    if (!st.sprite || spriteSrc === st.sprite.src) return spriteImg;
    spriteSrc = st.sprite.src; spriteImg = new Image(); spriteImg.src = st.sprite.src;
    await spriteImg.decode(); return spriteImg;
  }
  async function build() {
    grid.style.setProperty("--tile", st.tile + "px");
    grid.classList.toggle("ig-rows", !!st.rows);
    const n = st.arrays ? st.arrays.length : (st.indices || []).length;
    let range = st.range, table = lut(st.map || (st.arrays ? "div" : "seq"));
    if (st.arrays && !range) { // shared range over all tiles
      let m = 0, lo = Infinity, hi = -Infinity;
      st.arrays.forEach(a => { for (const v of a) if (Number.isFinite(v)) { m = Math.max(m, Math.abs(v)); lo = Math.min(lo, v); hi = Math.max(hi, v); } });
      range = (st.map || "div") === "div" ? [-m || -1, m || 1] : [lo, hi];
    }
    const img = st.sprite ? await loadSprite() : null;
    grid.replaceChildren();
    // labelled rows: tiles are taken in order, `count` per row, each row headed by its label
    let rowHost = grid, rowLeft = 0, ri = -1;
    for (let i = 0; i < n; i++) {
      if (st.rows && rowLeft === 0 && ri + 1 < st.rows.length) {
        ri += 1; rowLeft = st.rows[ri].count;
        rowHost = h("div", { class: "ig-row-tiles" });
        grid.append(h("div", { class: "ig-row" }, h("div", { class: "ig-row-label", html: st.rows[ri].label || "" }), rowHost));
      }
      const tile = h("div", { class: "ig-tile" }), cv = h("canvas"); tile.append(cv);
      if (st.arrays) {
        const a = st.arrays[i], W = st.w, H = st.h; cv.width = W; cv.height = H;
        let [lo, hi] = range === "tile" ? (() => { let m = 0, l = Infinity, u = -Infinity; for (const v of a) { m = Math.max(m, Math.abs(v)); l = Math.min(l, v); u = Math.max(u, v); } return (st.map || "div") === "div" ? [-m || -1, m || 1] : [l, u]; })() : range;
        const ctx = cv.getContext("2d"), im = ctx.createImageData(W, H), d = im.data, k = 255 / ((hi - lo) || 1);
        for (let p = 0; p < W * H; p++) { const q = Math.max(0, Math.min(255, Math.round((a[p] - lo) * k))) * 4; d[4 * p] = table[q]; d[4 * p + 1] = table[q + 1]; d[4 * p + 2] = table[q + 2]; d[4 * p + 3] = 255; }
        ctx.putImageData(im, 0, 0);
      } else if (img) {
        const { tileW, tileH, cols } = st.sprite, idx = st.indices[i];
        cv.width = tileW; cv.height = tileH;
        cv.getContext("2d").drawImage(img, (idx % cols) * tileW, Math.floor(idx / cols) * tileH, tileW, tileH, 0, 0, tileW, tileH);
      }
      if (st.labels?.[i] != null) tile.append(h("span", { class: "ig-lab" }, st.labels[i]));
      if (st.colors?.[i]) tile.append(h("i", { class: "ig-sw", style: { "--sw": resolve(st.colors[i]) } }));
      tile.classList.toggle("sel", sel === i);
      tile.addEventListener("pointermove", ev => { st.onHover?.(i); if (st.tooltip) showTip(ev.clientX, ev.clientY, st.tooltip(i)); });
      tile.addEventListener("pointerleave", () => { st.onHover?.(null); hideTip(); });
      tile.addEventListener("click", () => st.onClick?.(i));
      rowHost.append(tile); if (st.rows) rowLeft -= 1;
    }
    if (st.rows) renderMath(grid);
    st._range = range;
  }
  const ready = build();
  window.addEventListener("palettechange", () => { if (el.isConnected) build(); });
  return {
    el, ready,
    update(d) { st = { ...st, ...d }; return build(); },
    select(i) { sel = i; grid.querySelectorAll(".ig-tile").forEach((t, k) => t.classList.toggle("sel", k === i)); },
    get range() { return st._range; },
    destroy() { el.replaceChildren(); },
  };
}

// ---------------------------------------------------------------- filmstrip: one heatmap over snapshots
// filmstrip(el, {frames: [values...] (each as for heatmap), frameLabels: string[], sliderLabel?: "checkpoint",
//                range: [lo, hi] (FIXED across frames; computed over all frames if omitted), thumbs?: true,
//                fps?: 4, value?: index, onFrame?(i), ...any heatmap option})
// A slider (with play) steps through the frames; a row of thumbnails (click to jump) shows the whole run at once.
export function filmstrip(el, o) {
  el.classList.add("chart");
  let st = { thumbs: true, fps: 4, sliderLabel: "snapshot", ...o }, k = o.value ?? o.frames.length - 1, timer = 0;
  if (!st.range) {
    let lo = Infinity, hi = -Infinity;
    for (const f of st.frames) for (const v of (ArrayBuffer.isView(f) ? f : f.flat())) if (Number.isFinite(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
    st.range = st.map === "div" ? [-Math.max(Math.abs(lo), Math.abs(hi)), Math.max(Math.abs(lo), Math.abs(hi))] : [lo, hi];
  }
  const play = h("button", { type: "button", class: "u-tbtn", "aria-label": "Play through snapshots", html: PLAY });
  const inp = h("input", { type: "range", min: 0, max: st.frames.length - 1, step: 1, value: k, class: "fs-slider", "aria-label": st.sliderLabel });
  const lab = h("span", { class: "fs-label" });
  const bar = h("div", { class: "fs-bar" }, play, h("span", { class: "u-name" }, st.sliderLabel), inp, lab);
  const hmHost = h("div"), thumbs = h("div", { class: "fs-thumbs" });
  el.replaceChildren(bar, hmHost, ...(st.thumbs ? [thumbs] : []));
  const { frames, frameLabels, thumbs: _t, fps, value, onFrame, sliderLabel, ...hmOpts } = st;
  const hm = heatmap(hmHost, { ...hmOpts, values: frames[k] });
  const table = lut(typeof st.map === "string" ? st.map : "seq"), [lo, hi] = st.range;
  if (st.thumbs) frames.forEach((f, i) => {
    const R = ArrayBuffer.isView(f) ? st.rows : f.length, C = ArrayBuffer.isView(f) ? st.cols : f[0].length;
    const cv = h("canvas", { width: C, height: R, title: frameLabels?.[i] ?? String(i) }), ctx = cv.getContext("2d"), im = ctx.createImageData(C, R);
    for (let r = 0; r < R; r++) for (let c = 0; c < C; c++) {
      const v = ArrayBuffer.isView(f) ? f[r * C + c] : f[r][c], q = Math.max(0, Math.min(255, Math.round((v - lo) / ((hi - lo) || 1) * 255))) * 4, p = 4 * (r * C + c);
      im.data[p] = table[q]; im.data[p + 1] = table[q + 1]; im.data[p + 2] = table[q + 2]; im.data[p + 3] = 255;
    }
    ctx.putImageData(im, 0, 0);
    const b = h("button", { type: "button", class: "fs-thumb" }, cv, h("span", {}, frameLabels?.[i] ?? String(i)));
    b.addEventListener("click", () => { stop(); go(i); });
    thumbs.append(b);
  });
  const go = i => {
    k = i; inp.value = i; lab.textContent = frameLabels?.[i] ?? String(i);
    hm.update({ values: frames[i] });
    thumbs.querySelectorAll(".fs-thumb").forEach((t, j) => t.classList.toggle("on", j === i));
    onFrame?.(i);
  };
  const stop = () => { clearInterval(timer); timer = 0; play.innerHTML = PLAY; };
  play.addEventListener("click", () => {
    if (timer) return stop();
    if (k >= frames.length - 1) go(0);
    play.innerHTML = PAUSE;
    timer = setInterval(() => { if (k >= frames.length - 1) stop(); else go(k + 1); }, 1000 / fps);
  });
  inp.addEventListener("input", () => { stop(); go(+inp.value); });
  go(k);
  return { el, heatmap: hm, go, get index() { return k; }, destroy() { stop(); hm.destroy(); el.replaceChildren(); } };
}
const PLAY = '<svg viewBox="0 0 16 16" width="13" height="13" aria-hidden="true"><path d="M4.5 2.6v10.8L13 8z" fill="currentColor"/></svg>';
const PAUSE = '<svg viewBox="0 0 16 16" width="13" height="13" aria-hidden="true"><rect x="3.5" y="2.8" width="3.2" height="10.4" rx=".8" fill="currentColor"/><rect x="9.3" y="2.8" width="3.2" height="10.4" rx=".8" fill="currentColor"/></svg>';

// ---------------------------------------------------------------- rank-one tiles: Y'Y = sum_a f_a f_a'
// tiles(el, {factors: Float32Array[] (each length n: neuron a's response f_a over the n data points),
//            colors?: css[] (neuron identity; default catColor), labels?: string[], map?: "div" | "seq",
//            range?: [lo, hi] (default: one symmetric range over all tiles and the sum), sum?: true (append "= Σ"),
//            target?: Float32Array (n*n, e.g. K; appended after the sum as "≈ K", or "vs K" while a tile is off), targetLabel?: "K",
//            off?: boolean[] (tiles drawn faded with a dashed outline and left out of the sum),
//            tile?: 64 (px), onHover?(a | null), onClick?(a), tooltip?(a)})
// Each tile is the outer product f_a f_a^T drawn as an n x n heatmap with the neuron's colour as a bar underneath:
// "a neuron's rank-one tile". highlight(a) frames one tile (linked views); update({...}) redraws.
export function tiles(el, o) {
  el.classList.add("chart");
  const wrap = h("div", { class: "tiles" }); el.replaceChildren(wrap);
  let st = { tile: 64, sum: true, map: "div", targetLabel: "K", ...o }, hl = null, cells = [];
  const outer = f => { const n = f.length, out = new Float32Array(n * n); for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) out[i * n + j] = f[i] * f[j]; return out; };
  let table = null;   // the colour table, built once per build()
  function paint(cv, a, n, range) {
    const tag = `${st.map}|${range[0]}|${range[1]}`;
    if (a === st.target && cv._src === a && cv._tag === tag) return;   // the fixed target tile: already painted
    if (cv.width !== n || cv.height !== n || !cv._img) { cv.width = n; cv.height = n; cv._img = cv.getContext("2d").createImageData(n, n); }
    const ctx = cv.getContext("2d"), im = cv._img, d = im.data, [lo, hi] = range, k = 255 / ((hi - lo) || 1);
    for (let p = 0; p < n * n; p++) { const q = Math.max(0, Math.min(255, Math.round((a[p] - lo) * k))) * 4; d[4 * p] = table[q]; d[4 * p + 1] = table[q + 1]; d[4 * p + 2] = table[q + 2]; d[4 * p + 3] = 255; }
    ctx.putImageData(im, 0, 0);
    cv._src = a; cv._tag = tag;
  }
  let shapeKey = "", canvases = [];   // with the same tiles, labels and sizes, update() repaints the canvases in place
  function build(theme = false) {
    const F = st.factors || [], n = F[0]?.length || 0; if (!n) { wrap.replaceChildren(); shapeKey = ""; return; }
    table = lut(st.map);
    const outs = F.map(outer), total = new Float32Array(n * n), isOff = i => !!st.off?.[i];
    outs.forEach((a, i) => { if (!isOff(i)) for (let p = 0; p < a.length; p++) total[p] += a[p]; });
    let range = st.range;
    if (!range) { let m = 0, lo = Infinity, hi = -Infinity; for (const a of [...outs, total, ...(st.target ? [st.target] : [])]) for (const v of a) { m = Math.max(m, Math.abs(v)); lo = Math.min(lo, v); hi = Math.max(hi, v); } range = st.map === "div" ? [-m || -1, m || 1] : [lo, hi]; }
    const key = JSON.stringify([n, F.length, st.tile, st.sum, !!st.target, st.targetLabel, st.labels || null, (st.colors || []).map(c => resolve(c)), (st.off || []).map(Boolean)]);
    if (!theme && key === shapeKey && canvases.length) {
      const arrs = [...outs, ...(st.sum ? [total] : []), ...(st.target ? [st.target] : [])];
      arrs.forEach((a, i) => paint(canvases[i], a, n, range));
      st._range = range;
      return;
    }
    shapeKey = key; canvases = [];
    wrap.style.setProperty("--tile", st.tile + "px");
    wrap.replaceChildren(); cells = [];
    const cell = (arr, label, color, a) => {
      const cv = h("canvas"), c = h("div", { class: "tile" + (a == null ? " agg" : isOff(a) ? " off" : "") }, cv, color ? h("i", { class: "tile-sw", style: { "--sw": color } }) : null, label ? h("span", { class: "tile-lab", html: label }) : null);
      paint(cv, arr, n, range); canvases.push(cv);
      if (a != null) {
        c.addEventListener("pointerenter", () => st.onHover?.(a));
        c.addEventListener("pointermove", ev => { if (st.tooltip) showTip(ev.clientX, ev.clientY, st.tooltip(a)); });
        c.addEventListener("pointerleave", () => { st.onHover?.(null); hideTip(); });
        c.addEventListener("click", () => st.onClick?.(a));
        cells[a] = c;
      }
      return c;
    };
    outs.forEach((a, i) => { if (i) wrap.append(h("span", { class: "tile-op" }, "+")); wrap.append(cell(a, st.labels?.[i] ?? `f${sub1(i)}f${sub1(i)}ᵀ`, resolve(st.colors?.[i]) ?? catColor(i), i)); });
    if (st.sum) { wrap.append(h("span", { class: "tile-op" }, "=")); wrap.append(cell(total, (st.off || []).some(Boolean) ? "partial sum" : "YᵀY", null, null)); }
    if (st.target) { wrap.append(h("span", { class: "tile-op" }, (st.off || []).some(Boolean) ? "vs" : "≈")); wrap.append(cell(st.target, st.targetLabel, null, null)); }   // a partial sum is compared with the target, not claimed to approximate it
    renderMath(wrap);
    if (hl != null) cells[hl]?.classList.add("sel");
    st._range = range;
  }
  const sub1 = i => String(i + 1).split("").map(c => "₀₁₂₃₄₅₆₇₈₉"[+c]).join("");
  build();
  window.addEventListener("palettechange", () => { if (el.isConnected) build(true); });
  return {
    el,
    update(d) { st = { ...st, ...d }; build(); },
    highlight(a) { hl = a; cells.forEach((c, i) => c?.classList.toggle("sel", i === a)); wrap.classList.toggle("has-sel", a != null); },
    get range() { return st._range; },
    destroy() { el.replaceChildren(); },
  };
}

// ---------------------------------------------------------------- small multiples
// smallMultiples(el, {items: any[], render(box, item, i) -> chart | void, title?(item, i) -> html, sub?(item, i) -> html,
//                     minWidth?: 180 (px per panel), shared?: html (one line under the grid, e.g. "shared colour range"),
//                     onHover?(i | null)})
// A grid of equal panels, one per item; each panel gets a title, an optional sub-line and an empty box that
// render() fills (with a heatmap, a line chart, a ring plot, ...). Always give the panels one shared scale and
// say so in `shared` or the caption. Returns {cells: [{el, box, chart}], update(items), highlight(i)}.
export function smallMultiples(el, o) {
  el.classList.add("chart");
  let st = { minWidth: 180, ...o }, cells = [];
  function build() {
    cells.forEach(c => c.chart?.destroy?.());
    const grid = h("div", { class: "multiples", style: { "--panel-w": st.minWidth + "px" } });
    el.replaceChildren(grid);
    cells = st.items.map((it, i) => {
      const box = h("div", { class: "mp-box" });
      const t = st.title ? h("div", { class: "mp-title", html: st.title(it, i) }) : null;
      const s2 = st.sub ? h("div", { class: "mp-sub", html: st.sub(it, i) }) : null;
      const cellEl = h("div", { class: "mp-cell" }, t, s2, box);
      if (st.onHover) { cellEl.addEventListener("pointerenter", () => st.onHover(i)); cellEl.addEventListener("pointerleave", () => st.onHover(null)); }
      grid.append(cellEl);
      return { el: cellEl, box, chart: null };
    });
    if (st.shared) el.append(h("div", { class: "mp-shared", html: st.shared }));
    renderMath(el);
    cells.forEach((c, i) => { c.chart = st.render(c.box, st.items[i], i) || null; });
  }
  build();
  return {
    el, get cells() { return cells; },
    update(d) { st = { ...st, ...d }; build(); },
    highlight(i) { cells.forEach((c, k) => c.el.classList.toggle("sel", k === i)); },
    destroy() { cells.forEach(c => c.chart?.destroy?.()); el.replaceChildren(); },
  };
}

// ---------------------------------------------------------------- the factorization picture (blueprint 3.4)
// factorPic(el, {M, L, R, op?: "≈" | "=", sym?: false, show?: ["M", "L", "R"], maxPx?: 220, layer?: true, onSelect?(sel)})
//   M, L, R: {values, rows?, cols?, label, sub?, role?: "x" | "y" | "W" | "M" | "K" | "G", map?: "div" | "seq", range?}
//     values: row-major Float32Array (rows * cols) or an array of rows. M is the table ("data X"), L the left factor
//     ("patterns A", d x k) and R the right factor ("codes Y", k x T). With sym: true, L is drawn as the transpose of
//     R (K ≈ YᵀY) and may be omitted (or given without values, for its label).
//   show: the blocks drawn, any subset in this order (e.g. ["R"] for the table Y alone).
//   maxPx: the largest block side; the other sides scale with their dimensions (minimum 12 px), and everything
//     shrinks to fit the container. Below 600 px of container width the blocks stack: M, then the operator, then
//     L × R (and the layer panel).
//   layer: selecting factor a shows its rank-one layer (column a of L times row a of R) in a fourth, smaller panel,
//     on M's colour scale; its place is kept while nothing is selected.
//   onSelect(sel): sel = {factor: a} | {sample: t} | null, from the pointer (point at a block), a tap, or the keyboard
//     (the picture is focusable: ← → move the sample, ↑ ↓ the factor, Esc clears). A selection persists until the next.
//     Pointing at M picks its column (a sample); at L its column (a factor); at R its row (a factor).
// Selecting factor a outlines column a of L and row a of R; sample t outlines column t of M and of R (and row t of L
// when sym). Methods: update({M?, L?, R?}) (values and ranges only: repaints the canvases, never relayouts; for a
// new `show`, `sym` or shape, destroy() and build a new one), select(sel) (silent: never calls onSelect), destroy().
// What a factor looks like in the data's own terms (images, points, traces, a curve on a ring) is the caller's job.
export function factorPic(el, o) {
  el.classList.add("chart", "fp");
  let st = { op: "≈", sym: false, show: ["M", "L", "R"], maxPx: 220, layer: true, ...o };
  const specs = { M: { ...(o.M || {}) }, L: { ...(o.L || {}) }, R: { ...(o.R || {}) } };
  let sel = null;
  const shapeOf = s => {
    const v = s.values;
    if (v && !ArrayBuffer.isView(v)) return [v.length, v[0]?.length || 0];
    return [s.rows || 0, s.cols || 0];
  };
  const getter = s => { const v = s.values, [, C] = shapeOf(s); return v ? (ArrayBuffer.isView(v) ? (i, j) => v[i * C + j] : (i, j) => v[i][j]) : () => NaN; };
  // L under sym: the transpose of R
  const dims = k => {
    if (k === "L" && st.sym) { const [r, c] = shapeOf(specs.R); return [c, r]; }
    return shapeOf(specs[k]);
  };
  const at = k => {
    if (k === "L" && st.sym) { const g = getter(specs.R); return (i, j) => g(j, i); }
    return getter(specs[k]);
  };
  const specOf = k => (k === "L" && st.sym ? { ...specs.R, ...stripVals(specs.L), values: null } : specs[k]);
  const stripVals = s => { const { values, ...rest } = s || {}; return rest; };
  const rangeOf = k => {
    const s = specOf(k); if (s.range) return s.range;
    const [R, C] = dims(k), g = at(k); let lo = Infinity, hi = -Infinity;
    for (let i = 0; i < R; i++) for (let j = 0; j < C; j++) { const v = g(i, j); if (Number.isFinite(v)) { if (v < lo) lo = v; if (v > hi) hi = v; } }
    if (!(lo <= hi)) { lo = 0; hi = 1; }
    const map = mapNameOf(k, lo);
    if (map === "div") { const m = Math.max(Math.abs(lo), Math.abs(hi)) || 1; return [-m, m]; }
    return [lo, hi === lo ? lo + 1 : hi];
  };
  const mapNameOf = (k, lo) => specOf(k).map || (lo < 0 ? "div" : "seq");

  const shown = ["M", "L", "R"].filter(k => st.show.includes(k) && (k !== "L" || st.sym || specs.L.values));
  const root = h("div", { class: "fp-row", tabindex: "0", role: "group", "aria-label": "factorization picture: " + shown.map(k => specOf(k).label || k).join(", ") });
  el.replaceChildren(root);
  const blocks = {};
  const opEl = t => h("span", { class: "fp-op", "aria-hidden": "true", text: t });
  for (const k of shown) {
    const s = specOf(k), cv = h("canvas", { class: "fp-cv" });
    const lab = h("div", { class: "fp-lab" }, h("span", { class: "fp-name", "data-role": s.role || null, html: s.label || "" }), s.sub ? h("span", { class: "fp-sub", html: s.sub }) : null);
    const blk = h("div", { class: "fp-blk", "data-k": k }, h("i", { class: "fp-rule", "data-role": s.role || null }), cv, lab);
    blocks[k] = { k, cv, blk, off: document.createElement("canvas"), geom: null };
  }
  const hasLayer = st.layer && shown.includes("L") && shown.includes("R") && (shown.includes("M") || specs.M.values);
  let layer = null;
  if (hasLayer) {
    const cv = h("canvas", { class: "fp-cv" }), name = h("span", { class: "fp-name" }), subl = h("span", { class: "fp-sub" });
    layer = { cv, name, subl, blk: h("div", { class: "fp-blk fp-layer" }, h("i", { class: "fp-rule" }), cv, h("div", { class: "fp-lab" }, name, subl)), geom: null };
  }
  // arrangement: M op L × R [layer]; stacked below 600 px: M / op / L × R / layer
  const lineA = h("div", { class: "fp-line" }), lineB = h("div", { class: "fp-line" });
  function arrange(stacked) {
    lineA.replaceChildren(); lineB.replaceChildren(); root.replaceChildren();
    const hasM = !!blocks.M, factors = ["L", "R"].filter(k => blocks[k]);
    const prod = [];
    factors.forEach((k, i) => { if (i) prod.push(opEl("×")); prod.push(blocks[k].blk); });
    if (!stacked) {
      if (hasM) lineA.append(blocks.M.blk);
      if (hasM && factors.length) lineA.append(opEl(st.op));
      lineA.append(...prod);
      if (layer) lineA.append(layer.blk);
      root.append(lineA);
    } else {
      if (hasM) lineA.append(blocks.M.blk);
      root.append(lineA);
      if (hasM && factors.length) root.append(h("div", { class: "fp-line fp-opline" }, opEl(st.op)));
      lineB.append(...prod);
      if (layer) lineB.append(layer.blk);
      root.append(lineB);
    }
    root.classList.toggle("stacked", stacked);
  }
  // sizes: one scale s (px per entry) for every block, capped at maxPx for the largest side, shrunk to fit width W
  const OP = 26, GAP = 10, MIN = 12;
  function layout(W) {
    const stacked = W < 600;
    const ks = Object.keys(blocks);
    const big = Math.max(1, ...ks.flatMap(k => dims(k)));
    let s = st.maxPx / big;
    const size = (k, sc) => { const [r, c] = dims(k); return [Math.max(MIN, c * sc), Math.max(MIN, r * sc)]; };
    const widthAt = sc => {
      const w = k => (blocks[k] ? size(k, sc)[0] : 0);
      const lw = layer ? Math.max(MIN, dims("M")[1] * sc * 0.5) : 0;
      const prod = w("L") + w("R") + (blocks.L && blocks.R ? OP + 2 * GAP : 0) + (layer ? lw + GAP : 0);
      return stacked ? Math.max(w("M"), prod) : w("M") + (blocks.M && (blocks.L || blocks.R) ? OP + 2 * GAP : 0) + prod;
    };
    for (let it = 0; it < 4; it++) { const tw = widthAt(s); if (tw <= W - 2) break; s *= Math.max(0.2, (W - 2) / tw); }
    arrange(stacked);
    for (const k of ks) {
      const [w, hh] = size(k, s), b = blocks[k];
      b.geom = { w, hh, ctx: hidpi(b.cv, w, hh) };
      b.blk.style.minWidth = w + "px"; b.blk.firstChild.style.width = w + "px";
    }
    if (layer) {
      const [R, C] = dims("M").length && blocks.M ? dims("M") : [dims("L")[0], dims("R")[1]];
      const w = Math.max(MIN, C * s * 0.5), hh = Math.max(MIN, R * s * 0.5);
      layer.geom = { w, hh, ctx: hidpi(layer.cv, w, hh), R, C };
      layer.blk.style.minWidth = w + "px"; layer.blk.firstChild.style.width = w + "px";
    }
    paintAll();
  }
  // values -> offscreen image (one pixel per entry) -> scaled without smoothing
  function paintOff(off, R, C, g, map, range) {
    if (!R || !C) return;
    if (off.width !== C || off.height !== R) { off.width = C; off.height = R; }
    const c2 = off.getContext("2d"), img = c2.createImageData(C, R), d = img.data, table = lut(map), [lo, hi] = range, k = 255 / ((hi - lo) || 1), nan = hexToRgb(P.wash);
    for (let i = 0, p = 0; i < R; i++) for (let j = 0; j < C; j++, p += 4) {
      const v = g(i, j);
      if (!Number.isFinite(v)) { d[p] = nan[0]; d[p + 1] = nan[1]; d[p + 2] = nan[2]; d[p + 3] = 255; continue; }
      const q = Math.max(0, Math.min(255, Math.round((v - lo) * k))) * 4; d[p] = table[q]; d[p + 1] = table[q + 1]; d[p + 2] = table[q + 2]; d[p + 3] = 255;
    }
    c2.putImageData(img, 0, 0);
  }
  function paintBlock(b) {
    if (!b.geom) return;
    const [R, C] = dims(b.k), range = rangeOf(b.k), map = mapNameOf(b.k, range[0]);
    paintOff(b.off, R, C, at(b.k), map, range);
    const { ctx, w, hh } = b.geom;
    ctx.clearRect(0, 0, w, hh); ctx.imageSmoothingEnabled = false;
    ctx.drawImage(b.off, 0, 0, w, hh);
    ctx.strokeStyle = P.line; ctx.lineWidth = 1; ctx.strokeRect(.5, .5, w - 1, hh - 1);
    // the selection: factor a = column a of L, row a of R; sample t = column t of M and R (row t of L when sym)
    const cw = w / C, ch = hh / R, out = (x, y, ww, hgt) => { ctx.lineWidth = 3; ctx.strokeStyle = P.surface; ctx.strokeRect(x, y, ww, hgt); ctx.lineWidth = 1.5; ctx.strokeStyle = P.fg; ctx.strokeRect(x, y, ww, hgt); };
    if (sel?.factor != null) {
      const a = sel.factor;
      if (b.k === "L" && a < C) out(a * cw + .75, .75, Math.max(cw - 1.5, 1.5), hh - 1.5);
      if (b.k === "R" && a < R) out(.75, a * ch + .75, w - 1.5, Math.max(ch - 1.5, 1.5));
    }
    if (sel?.sample != null) {
      const t = sel.sample;
      if ((b.k === "M" || b.k === "R") && t < C) out(t * cw + .75, .75, Math.max(cw - 1.5, 1.5), hh - 1.5);
      if (b.k === "L" && st.sym && t < R) out(.75, t * ch + .75, w - 1.5, Math.max(ch - 1.5, 1.5));
    }
  }
  function paintLayer() {
    if (!layer?.geom) return;
    const { ctx, w, hh, R, C } = layer.geom, a = sel?.factor;
    ctx.clearRect(0, 0, w, hh);
    const [, kL] = dims("L");
    if (a == null || a >= kL) {
      ctx.fillStyle = P.wash; ctx.fillRect(0, 0, w, hh);
      layer.name.textContent = "a layer"; layer.subl.textContent = "select a factor";
      return;
    }
    const gL = at("L"), gR = at("R"), range = blocks.M ? rangeOf("M") : null;
    const off = layer.off || (layer.off = document.createElement("canvas"));
    let rg = range; if (!rg) { let m = 0; for (let i = 0; i < R; i++) for (let j = 0; j < C; j++) m = Math.max(m, Math.abs(gL(i, a) * gR(a, j))); rg = [-(m || 1), m || 1]; }
    paintOff(off, R, C, (i, j) => gL(i, a) * gR(a, j), blocks.M ? mapNameOf("M", rg[0]) : "div", rg);
    ctx.imageSmoothingEnabled = false; ctx.drawImage(off, 0, 0, w, hh);
    ctx.strokeStyle = P.line; ctx.lineWidth = 1; ctx.strokeRect(.5, .5, w - 1, hh - 1);
    layer.name.textContent = `layer ${a + 1}`; layer.subl.textContent = `column ${a + 1} × row ${a + 1}`;
  }
  function paintAll() { for (const b of Object.values(blocks)) paintBlock(b); paintLayer(); }
  // pointer, tap and keyboard selection
  const same = (p, q) => (p == null && q == null) || (p && q && p.factor === q.factor && p.sample === q.sample);
  const choose = (next, fire = true) => { if (same(next, sel)) return; sel = next; paintAll(); if (fire) st.onSelect?.(sel); };
  for (const b of Object.values(blocks)) {
    const pick = ev => {
      if (!b.geom) return null;
      const r = b.cv.getBoundingClientRect(), [R, C] = dims(b.k);
      const j = Math.floor((ev.clientX - r.left) / (r.width / C)), i = Math.floor((ev.clientY - r.top) / (r.height / R));
      return i >= 0 && j >= 0 && i < R && j < C ? [i, j] : null;
    };
    const selOf = ([i, j]) => (b.k === "M" ? { sample: j } : b.k === "L" ? { factor: j } : { factor: i });
    b.cv.addEventListener("pointermove", ev => {
      const p = pick(ev); if (!p) { hideTip(); return; }
      choose(selOf(p));
      const s = specOf(b.k), v = at(b.k)(p[0], p[1]);
      showTip(ev.clientX, ev.clientY, tipRows(String(s.label || b.k).replace(/<[^>]+>/g, ""), [{ name: "row", value: p[0] + 1 }, { name: "column", value: p[1] + 1 }, { name: "value", value: fmt(v) }]));
    });
    b.cv.addEventListener("pointerleave", hideTip);
    b.cv.addEventListener("click", ev => { const p = pick(ev); if (p) choose(selOf(p)); });
  }
  root.addEventListener("keydown", e => {
    const kF = dims(blocks.R ? "R" : "L")[blocks.R ? 0 : 1] || 0, kT = blocks.M ? dims("M")[1] : blocks.R ? dims("R")[1] : 0;
    let next = null;
    if (e.key === "ArrowRight" || e.key === "ArrowLeft") { const d = e.key === "ArrowRight" ? 1 : -1, t = sel?.sample ?? (d > 0 ? -1 : kT); next = { sample: Math.max(0, Math.min(kT - 1, t + d)) }; }
    else if (e.key === "ArrowDown" || e.key === "ArrowUp") { const d = e.key === "ArrowDown" ? 1 : -1, a = sel?.factor ?? (d > 0 ? -1 : kF); next = { factor: Math.max(0, Math.min(kF - 1, a + d)) }; }
    else if (e.key === "Escape") next = null;
    else return;
    e.preventDefault(); choose(next);
  });
  const sz = sized(el, layout, () => {});
  return {
    el,
    update(d = {}) { for (const k of ["M", "L", "R"]) if (d[k]) specs[k] = { ...specs[k], ...d[k] }; paintAll(); },
    select(s) { choose(s ?? null, false); },
    get selection() { return sel; },
    destroy() { sz.disconnect(); hideTip(); el.replaceChildren(); el.classList.remove("fp"); },
  };
}
