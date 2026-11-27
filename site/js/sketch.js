// Network sketch: a small static schematic of the circuit (or pipeline) a figure is about, with the element the reader
// is asked about marked on it. Same grammar as circuit.js (inputs x = squares, bottom row; neurons y = circles above;
// W lines up from the inputs; M arcs above the neurons), but no data, no hover, no animation. Colours: CSS only
// (sketch rules in kit.css), so a theme switch needs no redraw.
//
// sketch(el, {kind: "net", nIn: 4 (<= 5), nOut: 3 (<= 4), lateral: true, bias: false,
//             glyph: null | "linear" | "rectified" | "sparse" | "rectified sparse", input: "x" | "x̃", tiers: true,
//             mark: null | "x" | "y" | "W" | "M" | "θ" | ["W", "M"], markLabel: "" (<= 3 words), size: "m" | "s"})
//   One <svg class="sk sk-net">, 200 x 150 ("m") or 150 x 110 ("s"); renders "s" whenever el is under 260 px wide.
//   tiers: "y · settles (inference)" and "W, M · change (learning)" at the left (the net sits to their right).
//   The mark is a dashed outline around the group; markLabel sits in a strip above (or below) the net, with an elbow
//   leader down the right margin to the outline.
// sketch(el, {kind: "pipe", stages: [{kind: "data", label} | {kind: "offline", label, note?} | {kind: "block", label, note?} |
//             {kind: "circuit", name, dials: {1: setting, 2: setting, 3: setting}}], edges?: [label], edgeSymbols?: false,
//             mark?: index})
//   A wrapping row div.sk-pipe: stage blocks, each later one grouped with the arrow into it (div.sk-link) so an arrow
//   never ends a line; a forced break after every three stages. edges[i] labels the arrow from stage i to i + 1;
//   bare symbols other than x, x̃, y (stage variables h, z, u) are not drawn unless edgeSymbols is true.
//   "offline" (dashed): not learned by a local rule (delay lines, a fixed code, centring). "block" (solid, no
//   mini-net): learned by a local rule but not the page's circuit (the associator).
// Returns {el (root, a getter), slots (pipe: per stage, an empty div.sk-slot at the foot of each circuit stage for a
//   one-line equation, else null; kept across update), update(opts) (merge, rebuild), destroy()}.
// fiGlyph(shape, title?) -> SVG string of the f-I curve ("linear" | "rectified" | "sparse" | "rectified sparse"),
//   drawn in currentColor.
import { h, dialBadgeHtml } from "./ui.js";
import { svgEl } from "./charts.js";

const GLYPH = { signed: "M4 25 L28 5", nonneg: "M2 15 L16 15 L28 5", l1: "M2 23 L10 15 L22 15 L30 7", nonneg_l1: "M2 15 L21 15 L30 6" };
const SHAPE = { linear: "signed", rectified: "nonneg", sparse: "l1", "rectified sparse": "nonneg_l1" };
const AXES = "M2 15 H30 M16 2 V24";
const glyphPath = s => GLYPH[SHAPE[s] || s];
export function fiGlyph(shape, title) {
  return `<svg class="fi-glyph" viewBox="0 0 32 26" width="32" height="26" role="img" aria-label="${title || `${shape} response curve`}">` +
    `<path d="${AXES}" stroke="currentColor" stroke-opacity=".28" stroke-width="1" fill="none"/>` +
    `<path d="${glyphPath(shape)}" stroke="currentColor" stroke-width="2" fill="none" stroke-linejoin="round" stroke-linecap="round"/></svg>`;
}

const SIZES = { m: [200, 150], s: [150, 110] };
const ROLE = { x: "x", "x̃": "x", y: "y", W: "W", M: "M", "θ": "th" };
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, Math.round(+v || lo)));
let ctx = null;
const tw = (s, font) => { ctx = ctx || document.createElement("canvas").getContext("2d"); ctx.font = font; return ctx.measureText(s).width; };
const fontVar = (v, dflt) => getComputedStyle(document.documentElement).getPropertyValue(v).trim() || dflt;
// text with tspans: parts = [[text, class?], ...]
function text(parent, x, y, parts, cls, anchor = "start") {
  const t = svgEl("text", { x, y, class: cls, "text-anchor": anchor }, parent);
  for (const [s, c] of parts) { const sp = svgEl("tspan", { class: c || null }, t); sp.textContent = s; }
  return t;
}
const sym = s => [s, `sk-sym r-${ROLE[s] || "x"}`];

function buildNet(o, size) {
  const [Wd, Hd] = SIZES[size], sm = size === "s", fs = sm ? 10 : 11, ss = fs + 1.5;
  const nIn = clamp(o.nIn, 1, 5), nOut = clamp(o.nOut, 1, 4), lat = o.lateral && nOut > 1;
  const marks = [].concat(o.mark ?? []).map(m => (m === "theta" ? "θ" : m)).filter(m => m in ROLE && m !== "x̃");
  const label = marks.length ? String(o.markLabel || "").trim() : "";
  const below = marks.length === 1 && (marks[0] === "x" || marks[0] === "W");
  const sans = fontVar("--sans", "Inter, sans-serif"), serif = fontVar("--serif", "Georgia, serif");
  const fSans = `${fs}px ${sans}`, fSym = `italic 600 ${ss}px ${serif}`;
  const tierY = [[sym("y"), [" · settles"]], [["(inference)", "sk-par"]]];
  const tierW = [[sym("W"), [", "], sym("M"), [" · change"]], [["(learning)", "sk-par"]]];
  const lineW = ps => ps.reduce((a, [s, c]) => a + tw(s, c ? fSym : fSans), 0);
  const L = o.tiers ? Math.ceil(Math.max(...[...tierY, ...tierW].map(lineW))) + (sm ? 6 : 9) : 20;
  const R = (o.tiers ? 4 : 20) + (label ? 8 : 0) + (o.bias ? 9 : 0);
  const topPad = label && !below ? fs + 6 : 4, botPad = label && below ? fs + 10 : 4;
  const span = Wd - L - R, xs = (n, k) => L + span * (k + 0.5) / n;
  const r = Math.min(sm ? 8 : 11, span / nOut / 2.7), sq = Math.min(sm ? 4.5 : 6, span / nIn / 3.2);
  const arcH = lat ? (sm ? 15 : 22) : 2, cy = topPad + arcH + r, barY = cy + r + ss * 0.55 + 1.5;
  const fanTop = o.bias ? barY : cy + r, yb = Hd - botPad - sq;
  const outX = Array.from({ length: nOut }, (_, a) => xs(nOut, a)), inX = Array.from({ length: nIn }, (_, j) => xs(nIn, j));
  // a schematic: the drawn counts are not the run's size, so the label does not state them
  const words = [`inputs ${o.input}`, "neurons y (schematic)", "feedforward weights W"];
  if (lat) words.push("lateral weights M");
  if (o.bias) words.push("thresholds θ");
  if (o.glyph) words.push(`${o.glyph} response`);
  const aria = `Network sketch: ${words.join(", ")}${marks.length ? `; marked: ${marks.join(" and ")}${label ? `, ${label}` : ""}` : ""}`;
  const svg = svgEl("svg", { class: `sk sk-net sk-${size}`, width: Wd, height: Hd, viewBox: `0 0 ${Wd} ${Hd}`, role: "img", "aria-label": aria });
  const g = svgEl("g", { "aria-hidden": "true" }, svg);
  for (const ox of outX) for (const ix of inX) svgEl("line", { class: "sk-W", x1: ix, y1: yb - sq, x2: ox, y2: fanTop }, g);
  const arcTop = topPad + 1;
  if (lat) for (let a = 0; a < nOut; a++) for (let b = a + 1; b < nOut; b++) {
    const x0 = outX[a], x1 = outX[b], y0 = cy - r, hg = (cy - r - arcTop) * (nOut === 2 ? 1 : 0.3 + 0.7 * (b - a - 1) / (nOut - 2)) * 1.33;
    svgEl("path", { class: "sk-M", d: `M${x0},${y0} C${x0},${y0 - hg} ${x1},${y0 - hg} ${x1},${y0}` }, g);
  }
  inX.forEach(x => svgEl("rect", { class: "sk-x", x: x - sq, y: yb - sq, width: 2 * sq, height: 2 * sq, rx: 1.5 }, g));
  const gp = o.glyph && glyphPath(o.glyph), k = (1.5 * r) / 32;
  outX.forEach(x => {
    svgEl("circle", { class: "sk-y", cx: x, cy, r }, g);
    if (gp) {
      const gg = svgEl("g", { class: "sk-glyph", transform: `translate(${(x - 16 * k).toFixed(2)},${(cy - 14 * k).toFixed(2)}) scale(${k.toFixed(3)})` }, g);
      svgEl("path", { class: "ax", d: AXES }, gg); svgEl("path", { d: gp }, gg);
    }
    if (o.bias) svgEl("line", { class: "sk-th", x1: x - 0.7 * r, x2: x + 0.7 * r, y1: barY, y2: barY }, g);
  });
  const thX = outX[nOut - 1] + 0.7 * r + 3;
  if (o.bias) text(g, thX, barY + 3, [sym("θ")]);
  // labels: the two tiers (with the input symbol at the input row), or the bare group symbols
  const block = (lines, y0) => { const lh = fs + 2.5, b1 = y0 - (lh - 0.72 * fs) / 2; lines.forEach((ps, i) => text(g, 1, b1 + i * lh, ps, "sk-tier")); };
  if (o.tiers) { block(tierY, cy); block(tierW, (fanTop + yb - sq) / 2); text(g, 1, yb + 4, [sym(o.input)]); }
  else {
    const gx = L - 12;
    text(g, gx, yb + 4, [sym(o.input)], null, "middle"); text(g, gx, cy + 4, [sym("y")], null, "middle");
    text(g, gx, (fanTop + yb - sq) / 2 + 4, [sym("W")], null, "middle");
    if (lat) text(g, gx, Math.min(cy - r - 4, (arcTop + cy - r) / 2 + 5), [sym("M")], null, "middle");
  }
  // the mark: dashed outline(s); the label in a strip above or below; an elbow leader down the right margin
  if (marks.length) {
    const gm = svgEl("g", { class: "sk-mark" }, g), x0 = outX[0], x1 = outX[nOut - 1], hits = [];
    const box = (a, b, c, d) => { svgEl("rect", { class: "sk-mbox", x: a, y: c, width: b - a, height: d - c, rx: 4 }, gm); hits.push([b, (c + d) / 2]); };
    for (const m of marks) {
      if (m === "x") box(inX[0] - sq - 4, inX[nIn - 1] + sq + 4, yb - sq - 4, yb + sq + 4);
      else if (m === "y") box(x0 - r - 3.5, x1 + r + 3.5, cy - r - 3.5, cy + r + 3);
      else if (m === "M") box(x0 - 4, x1 + 4, arcTop - 3, cy - r - 1.5);
      else if (m === "θ") box(x0 - 0.7 * r - 3.5, thX + tw("θ", fSym) + 3.5, barY - ss * 0.55, barY + 5);
      else if (m === "W") {
        const tY = fanTop + (o.bias ? 4.5 : 2.5), bY = yb - sq - 2.5, tL = x0 - 0.5 * r - 5, tR = x1 + 0.5 * r + 5, bL = inX[0] - sq - 5, bR = inX[nIn - 1] + sq + 5;
        svgEl("path", { class: "sk-mbox", d: `M${tL},${tY} H${tR} L${bR},${bY} H${bL} Z`, "stroke-linejoin": "round" }, gm);
        hits.push([(tR + bR) / 2, (tY + bY) / 2]);
      }
    }
    if (label) {
      const ly = below ? Hd - 4 : fs + 1, my = ly - 0.34 * fs, xr = Wd - 2.5;
      text(gm, Wd - 8, ly, [[label]], "sk-mlab", "end");
      svgEl("path", { class: "sk-lead", d: `M${Wd - 6},${my} H${xr} ` + hits.map(([hx, hy]) => `M${xr},${my} V${hy} H${hx + 1}`).join(" ") }, gm);
    }
  }
  return svg;
}

// Edge labels: words ("frames", "windows") and the page's defined symbols (x, x̃, y) are drawn; a stage variable
// (h, z, u, …: any other bare symbol) is left off the arrow unless the caller passes edgeSymbols: true because the
// figure defines it (decision E5).
const DEFINED = new Set(["x", "x̃", "y"]);
const edgeLabel = (lab, o) => (!lab ? "" : o.edgeSymbols || DEFINED.has(lab) || !/^\p{L}\p{M}*[\p{N}\u2080-\u2089]*$/u.test(lab) ? lab : "");
function buildPipe(o, old) {
  // stage kinds: "data"; "circuit" (the page's circuit, with its settings); "block" (a learned block that is not the
  // page's circuit, e.g. the associator: solid, it learns by a local rule); "offline" (not learned by a local rule:
  // wiring, fixed codes, centring; dashed)
  const stages = o.stages || [], names = stages.map(s => s.kind === "circuit" ? (/\bcircuit\b/i.test(s.name || "") ? s.name : `circuit ${s.name || ""}`.trim())
    : s.kind === "offline" ? `${s.label} (${s.note || "not learned"})` : s.kind === "block" ? `${s.label} (${s.note || "learned by a local rule"})` : s.label);
  const m = o.mark != null && stages[o.mark] ? `; marked: stage ${o.mark + 1}, ${names[o.mark]}` : "";
  const root = h("div", { class: "sk-pipe", role: "group", "aria-label": `Pipeline sketch: ${names.join(" → ")}${m}` }), slots = [];
  const mini = () => {
    const svg = svgEl("svg", { class: "sk", width: 104, height: 64, viewBox: "0 0 104 64", "aria-hidden": "true" });
    svgEl("rect", { class: "sk-blk", x: 0.75, y: 0.75, width: 102.5, height: 62.5, rx: 8 }, svg);
    for (const ox of [40, 64]) for (const ix of [30, 52, 74]) svgEl("line", { class: "sk-W", x1: ix, y1: 45.5, x2: ox, y2: 33 }, svg);
    svgEl("path", { class: "sk-M", d: "M40,18.5 C40,7 64,7 64,18.5" }, svg);
    for (const ix of [30, 52, 74]) svgEl("rect", { class: "sk-x", x: ix - 4.5, y: 45.5, width: 9, height: 9, rx: 1.5 }, svg);
    for (const ox of [40, 64]) svgEl("circle", { class: "sk-y", cx: ox, cy: 26, r: 7.5 }, svg);
    return svg;
  };
  const arrow = lab => h("div", { class: "sk-arrow" }, lab ? h("span", { class: lab in ROLE ? `sk-elab sk-sym r-${ROLE[lab]}` : "sk-elab", text: lab }) : null,
    h("div", { html: `<svg width="34" height="10" viewBox="0 0 34 10" aria-hidden="true"><path class="sk-arr" d="M1,5 H32 M27,1.5 L32.5,5 L27,8.5"/></svg>` }).firstChild);
  stages.forEach((st, i) => {
    const blk = h("div", { class: `sk-stage sk-${st.kind}${i === o.mark ? " sk-mark" : ""}` });
    if (st.kind === "circuit") {
      const dl = [1, 2, 3].filter(n => st.dials?.[n] != null).map(n => h("div", { class: "sk-dl" }, h("span", { html: dialBadgeHtml(n) }).firstChild, h("span", { text: st.dials[n] })));
      const slot = old?.[i] || h("div", { class: "sk-slot" });
      blk.append(mini(), h("div", { class: "sk-name", text: st.name || "" }), h("div", { class: "sk-dials" }, ...dl), slot);
      slots.push(slot);
    } else {
      blk.append(st.kind === "offline" || st.kind === "block"
        ? h("div", { class: st.kind === "block" ? "sk-off sk-blk-l" : "sk-off" }, h("div", { class: "sk-off-l", text: st.label || "" }), st.note ? h("div", { class: "sk-off-n", text: st.note }) : null)
        : h("div", { class: "sk-data-l", text: st.label || "" }));
      slots.push(null);
    }
    if (i === 0) root.append(blk);
    else { if (i % 3 === 0) root.append(h("div", { class: "sk-br", "aria-hidden": "true" })); root.append(h("div", { class: "sk-link" }, arrow(edgeLabel(o.edges?.[i - 1], o)), blk)); }
  });
  return { root, slots };
}

const DEFAULTS = { kind: "net", nIn: 4, nOut: 3, lateral: true, bias: false, glyph: null, input: "x", tiers: true, mark: null, markLabel: "", size: "m", edges: [] };
export function sketch(el, o = {}) {
  let st = { ...DEFAULTS, ...o }, key = "", root = null, slots = [], alive = true;
  const eff = () => (st.size === "s" || (el.clientWidth > 0 && el.clientWidth < 260) ? "s" : "m");
  function render(force) {
    const size = st.kind === "pipe" ? "" : eff(), k = JSON.stringify([st, size]);
    if (!force && k === key) return;
    key = k;
    if (st.kind === "pipe") { const p = buildPipe(st, slots); root = p.root; slots = p.slots; }
    else { root = buildNet(st, size); slots = []; }
    el.replaceChildren(root);
  }
  render();
  const ro = new ResizeObserver(() => { if (alive && st.kind !== "pipe") render(); });
  ro.observe(el);
  if (document.fonts && document.fonts.status !== "loaded") document.fonts.ready.then(() => alive && render(true));   // re-measure the labels in Inter
  return {
    get el() { return root; },
    get slots() { return slots; },
    update(d) { st = { ...st, ...d }; if (d.kind && d.kind !== "pipe") slots = []; render(); },
    destroy() { alive = false; ro.disconnect(); el.replaceChildren(); root = null; slots = []; },
  };
}
