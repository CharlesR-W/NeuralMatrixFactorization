// Small helpers shared by sections "nonlin" and "similarity" (same author).
//   fiGlyph(psi)      a tiny inline SVG of the f-I curve of an activity penalty (linear, rectified, soft threshold,
//                     threshold-linear), drawn in currentColor
//   dotChart(el, o)   a dot strip / scatter in SVG with filled ("certified") and hollow ("measured elsewhere") points,
//                     optional range bars, optional log y, clickable points, tooltips, theme-aware
//   fetchJSON(path)   fetch with a readable error
import * as ui from "./ui.js";
import { svgEl, scale, niceTicks, logTicks, sized } from "./charts.js";
import { P, resolve } from "./palette.js";

export const fetchJSON = p => fetch(p).then(r => { if (!r.ok) throw new Error(`${p}: HTTP ${r.status}`); return r.json(); });
export const range = n => Array.from({ length: n }, (_, i) => i);
export const DEG = 180 / Math.PI;

const GLYPH = {
  signed: "M2 20 L30 4",
  nonneg: "M2 15 L14 15 L30 3",
  l1: "M2 23 L10 15 L20 15 L30 7",
  nonneg_l1: "M2 15 L19 15 L30 6",
};
export function fiGlyph(psi, title) {
  return `<svg class="fi-glyph" viewBox="0 0 32 26" width="32" height="26" role="img" aria-label="${title || "response curve"}">` +
    `<path d="M2 15 H30 M16 2 V24" stroke="currentColor" stroke-opacity=".28" stroke-width="1" fill="none"/>` +
    `<path d="${GLYPH[psi]}" stroke="currentColor" stroke-width="2" fill="none" stroke-linejoin="round" stroke-linecap="round"/></svg>`;
}

// dotChart(el, {groups?: [{label}] (categorical y rows) | numeric x, points: [{x, y, g?, filled?, color?, r?, tip?, id?}],
//               bars?: [{g | y, lo, hi, color?, label?}], xlabel, ylabel, xrange, yrange?, xlog?, ylog?, height?,
//               xfmt?, yfmt?, refs?: [{x|y, label}], onPick?(point), selected?: id})
// With `groups`, rows are categories (y = group index) and the x axis is numeric; otherwise both axes numeric.
export function dotChart(el, o) {
  el.classList.add("chart");
  const host = ui.h("div"); el.replaceChildren(host);
  let st = { height: 200, ...o };
  function draw(W) {
    host.replaceChildren();
    const Hh = st.height, cat = !!st.groups;
    const labW = cat ? Math.min(190, Math.max(...st.groups.map(g => ((W < 480 && g.short) ? g.short : g.label).length)) * 6.4 + 12) : (st.ylabel ? 56 : 44);
    const m = { l: cat ? labW : labW, r: 14, t: 10, b: st.xlabel ? 40 : 24 };
    const svg = svgEl("svg", { width: W, height: Hh, viewBox: `0 0 ${W} ${Hh}`, role: "img", "aria-label": st.ylabel || st.xlabel || "dot chart" }, host);
    const X = scale(st.xlog ? "log" : "linear", st.xrange[0], st.xrange[1], m.l, W - m.r);
    const Y = cat ? (v => m.t + (v + 0.5) * (Hh - m.t - m.b) / st.groups.length)
      : scale(st.ylog ? "log" : "linear", st.yrange[0], st.yrange[1], Hh - m.b, m.t);
    const xf = st.xfmt || (v => ui.fmt(v)), yf = st.yfmt || (v => ui.fmt(v));
    const grid = svgEl("g", { class: "grid" }, svg), ax = svgEl("g", { class: "axis" }, svg);
    let xt = st.xlog ? logTicks(st.xrange[0], st.xrange[1]) : niceTicks(st.xrange[0], st.xrange[1], Math.max(3, Math.round(W / 95)));
    while (xt.length > 2 && (W - m.l - m.r) / (xt.length - 1) < 46) xt = xt.filter((_, i) => i % 2 === 0);
    svgEl("line", { x1: m.l, x2: W - m.r, y1: Hh - m.b + .5, y2: Hh - m.b + .5 }, ax);
    xt.forEach(v => { svgEl("line", { x1: X(v), x2: X(v), y1: Hh - m.b, y2: Hh - m.b + 4 }, ax); text(svg, X(v), Hh - m.b + 15, xf(v), "middle"); if (cat) svgEl("line", { x1: X(v), x2: X(v), y1: m.t, y2: Hh - m.b }, grid); });
    if (cat) st.groups.forEach((g, i) => { svgEl("line", { x1: m.l, x2: W - m.r, y1: Y(i), y2: Y(i) }, grid); const lab = (W < 480 && g.short) ? g.short : g.label; text(svg, m.l - 8, Y(i) + 3.5, lab, "end", g.strong ? "ttl" : null); });
    else {
      const yt = st.ylog ? logTicks(st.yrange[0], st.yrange[1]) : niceTicks(st.yrange[0], st.yrange[1], Math.max(3, Math.round(Hh / 50)));
      yt.forEach(v => { svgEl("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v) }, grid); text(svg, m.l - 6, Y(v) + 3.5, yf(v), "end"); });
      if (st.ylabel) text(svg, 0, 0, st.ylabel, "middle", "ttl", `translate(12,${(m.t + Hh - m.b) / 2}) rotate(-90)`);
    }
    if (st.xlabel) text(svg, (m.l + W - m.r) / 2, Hh - 4, st.xlabel, "middle", "ttl");
    for (const r of st.refs || []) {
      if (r.x != null) { svgEl("line", { x1: X(r.x), x2: X(r.x), y1: m.t, y2: Hh - m.b, stroke: P.mute2, "stroke-dasharray": "3 3" }, svg); if (r.label) text(svg, X(r.x) + (r.anchor === "end" ? -4 : 4), m.t + 9, r.label, r.anchor || "start"); }
      if (r.y != null && !cat) { svgEl("line", { x1: m.l, x2: W - m.r, y1: Y(r.y), y2: Y(r.y), stroke: P.mute2, "stroke-dasharray": "3 3" }, svg); if (r.label) text(svg, W - m.r - 2, Y(r.y) - 4, r.label, "end"); }
    }
    for (const b of st.bars || []) {
      const yy = cat ? Y(b.g) : Y(b.y), col = resolve(b.color) || P.mute2;
      svgEl("line", { x1: X(b.lo), x2: X(b.hi), y1: yy, y2: yy, stroke: col, "stroke-width": 6, "stroke-linecap": "round", "stroke-opacity": .28 }, svg);
    }
    // connecting lines between points of one series (numeric charts)
    for (const s of st.lines || []) {
      const pts = s.points.map(p => `${X(p.x)},${Y(p.y)}`).join(" ");
      svgEl("polyline", { points: pts, fill: "none", stroke: resolve(s.color) || P.mute2, "stroke-width": 1.3, "stroke-dasharray": s.dash ? "4 3" : null }, svg);
    }
    const jit = {};
    for (const p of st.points) {
      let yy = cat ? Y(p.g) : Y(p.y);
      if (cat && p.jitter) { const k = `${p.g}`; jit[k] = (jit[k] || 0) + 1; yy += ((jit[k] % 5) - 2) * 2.6; }
      const col = resolve(p.color) || P.fg, r = p.r || 4.2, sel = st.selected != null && p.id === st.selected;
      const c = svgEl("circle", { cx: X(p.x), cy: yy, r: sel ? r + 1.6 : r, fill: p.filled === false ? P.surface : col, "fill-opacity": p.filled === false ? 1 : (p.alpha ?? 0.9),
        stroke: col, "stroke-width": p.filled === false ? 1.6 : sel ? 2.4 : 1, class: p.id && st.onPick ? "dc-pick" : null }, svg);
      if (sel) svgEl("circle", { cx: X(p.x), cy: yy, r: r + 4.5, fill: "none", stroke: P.fg, "stroke-width": 1.2 }, svg);
      if (p.ring) svgEl("circle", { cx: X(p.x), cy: yy, r: r + 3, fill: "none", stroke: col, "stroke-width": 1.6 }, svg);
      c.addEventListener("pointermove", ev => { if (p.tip) ui.showTip(ev.clientX, ev.clientY, p.tip); });
      c.addEventListener("pointerleave", () => ui.hideTip());
      if (p.id && st.onPick) { c.style.cursor = "pointer"; c.addEventListener("click", () => st.onPick(p)); }
    }
  }
  function text(svg, x, y, s, anchor, cls, transform) { const t = svgEl("text", { x, y, "text-anchor": anchor, class: cls || null, transform: transform || null }, svg); t.textContent = s; return t; }
  const sz = sized(el, draw);
  return { el, update(d) { st = { ...st, ...d }; sz.redraw(); }, destroy() { sz.disconnect(); el.replaceChildren(); } };
}
