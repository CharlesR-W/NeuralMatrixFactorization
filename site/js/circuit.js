// Circuit diagram: inputs x (squares, bottom row) -> W -> neurons y (circles, top row), lateral M between neurons
// (arcs above the neuron row). SVG, theme-aware; elements are built once per shape and only restyled on update,
// so it can follow a live simulation. API: DESIGN.md section 8 "circuit.js".
//
// circuit(el, {nIn, nOut, W, M, x?, y?, edgeColor?: "sign" | "role", wmax?, mmax?, xmax?, ymax?, minEdge?: 0.03,
//              inLabels?, outLabels?, nodeColors?, height?: 260, groupLabels?: true, tiers?: false,
//              mark?: null | "x" | "y" | "W" | "M" | ["W", "M"], markLabel?: "", tooltip?(hit), onHover?(hit | null),
//              onClick?(hit)})
//   W: nOut x nIn (row-major Float32Array or array of rows): W[a][j] is the synapse from input j to neuron a.
//   M: nOut x nOut, symmetric; the lateral term enters the activity as -M y. Diagonal entries are not drawn.
//   x, y: current input and activity values; node fill = value on the diverging map (sequential if all >= 0).
//   edgeColor "sign" (default): edge colour = the sign of the weight on the diverging map, i.e. the same colour the
//     entry has in a heatmap of W or M. "role": W edges in the W colour, M edges in the M colour, negative dashed.
//   Edge width and opacity grow with |w| / wmax (|m| / mmax). FIX wmax and mmax across frames of a run.
//   Edges below minEdge * max are hidden.
//   nodeColors: css[] (nOut) to give neurons an identity colour ring (e.g. the colour of their tile or field).
//   tiers: the two tier labels of the network sketch (js/sketch.js) at the left, "y · settles (inference)" level with
//     the neurons and "W, M · change (learning)" level with the weights, so the hero's drawing can be its sketch.
//   mark / markLabel: the sketch's mark, a dashed --fg outline around a group with a short label (<= 3 words), set
//     above the topmost outline (inside W's top right corner when W alone is marked), in any order of the marks.
// hit = {kind: "x" | "y", i}. Hovering a node highlights its synapses and dims the rest.
// Methods: update(partial), highlight(hit | null) (no callback), destroy().
import { P, cmap, rgbToCss, resolve } from "./palette.js";
import { h, fmt, sub, showTip, hideTip, tipRows } from "./ui.js";
import { sized, svgEl } from "./charts.js";

const at = (A, cols, i, j) => (A ? (ArrayBuffer.isView(A) ? A[i * cols + j] : A[i][j]) : 0);

export function circuit(el, o) {
  el.classList.add("chart", "circuit");
  const host = h("div"); el.replaceChildren(host);
  let st = { height: 260, minEdge: 0.03, edgeColor: "sign", groupLabels: true, ...o }, focus = null, ext = null, parts = null, key = "";

  function build(Wd) {
    host.replaceChildren();
    const { nIn, nOut } = st, Hh = st.height, tierW = st.tiers ? 92 : 0, padL = tierW + (st.groupLabels ? 34 : 12), padR = st.mark && st.markLabel ? 16 : 12;
    const svg = svgEl("svg", { width: Wd, height: Hh, viewBox: `0 0 ${Wd} ${Hh}`, role: "img", "aria-label": `circuit with ${nIn} inputs and ${nOut} neurons` }, host);
    const span = Wd - padL - padR;
    const r = Math.max(4, Math.min(13, span / nOut / 3.2)), s = Math.max(4, Math.min(11, span / nIn / 3.4));
    const yTop = Math.round(Hh * 0.44), yBot = Hh - s - 18;
    const xs = (n, k) => padL + span * (n === 1 ? 0.5 : (k + 0.5) / n);
    const outX = Array.from({ length: nOut }, (_, a) => xs(nOut, a)), inX = Array.from({ length: nIn }, (_, j) => xs(nIn, j));
    const gW = svgEl("g", { class: "c-w" }, svg), gM = svgEl("g", { class: "c-m" }, svg), gN = svgEl("g", {}, svg);
    const wEdges = [], mEdges = [];
    for (let a = 0; a < nOut; a++) for (let j = 0; j < nIn; j++)
      wEdges.push({ a, j, el: svgEl("line", { x1: inX[j], y1: yBot - s, x2: outX[a], y2: yTop + r, "stroke-linecap": "round" }, gW) });
    // with a mark label above the arcs (M marked), the arcs start lower so the label clears the outline
    const marks = [].concat(st.mark || []), labelTop = st.markLabel && marks.includes("M");
    const archTop = labelTop ? 20 : 10;
    for (let a = 0; a < nOut; a++) for (let b = a + 1; b < nOut; b++) {
      const x0 = outX[a], x1 = outX[b], hgt = Math.min(yTop - r - archTop, 10 + (yTop - r - archTop) * (b - a) / Math.max(1, nOut - 1));
      const d = `M${x0},${yTop - r} C${x0},${yTop - r - hgt * 1.33} ${x1},${yTop - r - hgt * 1.33} ${x1},${yTop - r}`;
      mEdges.push({ a, b, el: svgEl("path", { d, fill: "none", "stroke-linecap": "round" }, gM) });
    }
    const inNodes = inX.map((x, j) => svgEl("rect", { x: x - s, y: yBot - s, width: 2 * s, height: 2 * s, rx: 1.5, "stroke-width": 1.6, "data-k": "x", "data-i": j }, gN));
    const outRing = outX.map(x => svgEl("circle", { cx: x, cy: yTop, r: r + 3, fill: "none", "stroke-width": 2, opacity: 0 }, gN));
    const outNodes = outX.map((x, a) => svgEl("circle", { cx: x, cy: yTop, r, "stroke-width": 1.6, "data-k": "y", "data-i": a }, gN));
    // labels: node indices when they fit, and the group symbols at the left
    const fits = (n, w) => span / n >= w;
    const lab = (x, y, t, cls) => { const e = svgEl("text", { x, y, "text-anchor": "middle", class: cls }, svg); e.textContent = t; return e; };
    if (fits(nIn, 16)) inX.forEach((x, j) => lab(x, yBot + s + 13, st.inLabels?.[j] ?? `x${sub(j + 1)}`, "c-lab"));
    if (fits(nOut, 18)) outX.forEach((x, a) => lab(x, yTop + r + 14, st.outLabels?.[a] ?? `y${sub(a + 1)}`, "c-lab"));
    const groups = [];
    if (st.groupLabels) {
      const gx = tierW + 12;
      groups.push(["x", lab(gx, yBot + 4, "x", "c-grp")], ["y", lab(gx, yTop + 4, "y", "c-grp")],
        ["W", lab(gx, (yTop + yBot) / 2 + 4, "W", "c-grp")], ["M", lab(gx, Math.max(14, yTop - r - 22), "M", "c-grp")]);
    }
    if (st.tiers) {
      const tier = (y, a, b) => { const t = svgEl("text", { x: 0, y, class: "c-tier" }, svg); t.append(tspan(a, 0, 0), tspan(b, 0, 13, "c-tier-q")); };
      const tspan = (text, x, dy, cls) => { const e = svgEl("tspan", { x, dy, class: cls }); e.textContent = text; return e; };
      tier(yTop - 2, "y · settles", "(inference)");
      tier((yTop + yBot) / 2 + 4, "W, M · change", "(learning)");
    }
    // the sketch's mark: a dashed outline around the group the reader is asked about, and its label
    const boxes = [], wTop = yTop + r + (fits(nOut, 18) ? 19 : 6);   // W's outline starts below the neuron labels
    const box = k => k === "x" ? [padL - 4, yBot - 2 * s - 4, span + 8, 2 * s + 8] : k === "y" ? [padL - 4, yTop - r - 5, span + 8, 2 * r + 10]
      : k === "W" ? [padL - 4, wTop, span + 8, yBot - s - 6 - wTop] : k === "M" ? [padL - 4, archTop - 4, span + 8, yTop - r - archTop + 2] : null;
    for (const k of marks) { const b = box(k); if (!b) continue; boxes.push(b); svgEl("rect", { x: b[0], y: b[1], width: b[2], height: b[3], rx: 5, class: "c-mark" }, svg); }
    // the label sits above the topmost outline, right-aligned, whatever order the marks are given in. Only W's outline
    // has the neuron labels just above it: there the label goes inside the outline's top right corner instead.
    if (boxes.length && st.markLabel) {
      const b = boxes.reduce((a, c) => (c[1] < a[1] ? c : a)), inside = b[1] > yTop;
      const t = svgEl("text", { x: b[0] + b[2] - (inside ? 6 : 0), y: inside ? b[1] + 14 : Math.max(11, b[1] - 5), "text-anchor": "end", class: "c-mark-l" }, svg);
      t.textContent = st.markLabel;
    }
    parts = { svg, wEdges, mEdges, inNodes, outNodes, outRing, groups, r, s };
    // hover on nodes
    svg.addEventListener("pointermove", ev => {
      const t = ev.target.closest?.("[data-k]");
      const hit = t ? { kind: t.dataset.k, i: +t.dataset.i } : null;
      if (JSON.stringify(hit) !== JSON.stringify(focus)) { focus = hit; paint(); st.onHover?.(hit); }
      if (hit) showTip(ev.clientX, ev.clientY, st.tooltip ? st.tooltip(hit) : defaultTip(hit)); else hideTip();
    });
    svg.addEventListener("pointerleave", () => { if (focus) { focus = null; paint(); st.onHover?.(null); } hideTip(); });
    svg.addEventListener("click", ev => { const t = ev.target.closest?.("[data-k]"); st.onClick?.(t ? { kind: t.dataset.k, i: +t.dataset.i } : null); });
  }
  function defaultTip(hit) {
    if (hit.kind === "x") return tipRows(`input x${sub(hit.i + 1)}`, [{ name: "value", value: st.x ? fmt(st.x[hit.i]) : "–", color: P.role.x, shape: "square" }]);
    const rows = [{ name: "activity", value: st.y ? fmt(st.y[hit.i]) : "–", color: P.role.y, shape: "dot" }];
    if (st.W) { let bj = 0, bv = 0; for (let j = 0; j < st.nIn; j++) { const v = at(st.W, st.nIn, hit.i, j); if (Math.abs(v) > Math.abs(bv)) { bv = v; bj = j; } } rows.push({ name: `largest W from x${sub(bj + 1)}`, value: fmt(bv), color: P.role.W, shape: "line" }); }
    if (st.M) rows.push({ name: `M${sub(hit.i + 1)}${sub(hit.i + 1)} (self)`, value: fmt(at(st.M, st.nOut, hit.i, hit.i)), color: P.role.M, shape: "line" });
    return tipRows(`neuron y${sub(hit.i + 1)}`, rows);
  }
  const maxAbs = (A, R, C, skipDiag) => { let m = 0; for (let i = 0; i < R; i++) for (let j = 0; j < C; j++) if (!(skipDiag && i === j)) m = Math.max(m, Math.abs(at(A, C, i, j))); return m || 1; };
  // set an attribute only when its value changes (a live run restyles hundreds of edges per frame, most unchanged)
  const sa = (e, k, v) => { const c = e._a || (e._a = {}); if (c[k] !== v) { c[k] = v; e.setAttribute(k, v); } };
  function paint() {
    if (!parts) return;
    const { nIn, nOut } = st, div = cmap("div");
    const wmax = st.wmax || maxAbs(st.W, nOut, nIn), mmax = st.mmax || maxAbs(st.M, nOut, nOut, true);
    const f = focus || ext;
    const touches = (a, j, kind) => !f || (f.kind === "y" ? (kind === "W" ? a === f.i : a === f.i || j === f.i) : (kind === "W" && j === f.i));
    const pos = rgbToCss(div(0.92)), neg = rgbToCss(div(0.08));
    const edgeCol = (v, role) => st.edgeColor === "role" ? P.role[role] : v >= 0 ? pos : neg;
    for (const e of parts.wEdges) {
      const v = at(st.W, nIn, e.a, e.j), q = Math.abs(v) / wmax, on = touches(e.a, e.j, "W");
      const hide = q < st.minEdge;
      sa(e.el, "stroke", edgeCol(v, "W"));
      sa(e.el, "stroke-width", (0.4 + 3.2 * Math.min(1, q)).toFixed(2));
      sa(e.el, "stroke-opacity", hide ? "0" : ((on ? 0.18 + 0.8 * Math.min(1, q) : 0.05)).toFixed(3));
      sa(e.el, "stroke-dasharray", st.edgeColor === "role" && v < 0 ? "4 3" : "");
    }
    for (const e of parts.mEdges) {
      const v = at(st.M, nOut, e.a, e.b), q = Math.abs(v) / mmax, on = touches(e.a, e.b, "M");
      const hide = q < st.minEdge;
      sa(e.el, "stroke", edgeCol(v, "M"));
      sa(e.el, "stroke-width", (0.4 + 3 * Math.min(1, q)).toFixed(2));
      sa(e.el, "stroke-opacity", hide ? "0" : ((on ? 0.18 + 0.8 * Math.min(1, q) : 0.05)).toFixed(3));
      sa(e.el, "stroke-dasharray", st.edgeColor === "role" && v < 0 ? "4 3" : "");
    }
    const fill = (vals, n, max) => {
      if (!vals) return () => P.surface;
      const nonneg = Array.from({ length: n }, (_, i) => vals[i]).every(v => v >= 0);
      let m = max || 0; if (!m) for (let i = 0; i < n; i++) m = Math.max(m, Math.abs(vals[i])); m = m || 1;
      const f2 = cmap(nonneg ? "seq" : "div");
      return i => rgbToCss(f2(nonneg ? vals[i] / m : 0.5 + 0.5 * vals[i] / m));
    };
    const fx = fill(st.x, nIn, st.xmax), fy = fill(st.y, nOut, st.ymax);
    parts.inNodes.forEach((n, j) => { sa(n, "fill", fx(j)); sa(n, "stroke", P.role.x); sa(n, "opacity", f && f.kind === "x" && f.i !== j ? "0.55" : "1"); });
    parts.outNodes.forEach((n, a) => { sa(n, "fill", fy(a)); sa(n, "stroke", P.role.y); sa(n, "opacity", f && f.kind === "y" && f.i !== a ? "0.55" : "1"); });
    parts.outRing.forEach((n, a) => { const c = resolve(st.nodeColors?.[a]); sa(n, "stroke", c || P.fg); sa(n, "opacity", c ? "1" : (f && f.kind === "y" && f.i === a ? "0.9" : "0")); });
    parts.groups.forEach(([role, t]) => sa(t, "fill", P.roleText[role]));
  }
  function draw(Wd) {
    const k = `${Wd}|${st.nIn}|${st.nOut}|${st.height}|${st.groupLabels}|${st.tiers}|${[].concat(st.mark || []).join()}|${st.markLabel}|${(st.inLabels || []).join()}|${(st.outLabels || []).join()}`;
    if (k !== key) { key = k; build(Wd); }
    paint();
  }
  const sz = sized(el, draw);
  return {
    el,
    update(d) { const shape = d.nIn !== undefined && d.nIn !== st.nIn || d.nOut !== undefined && d.nOut !== st.nOut || d.height !== undefined || "tiers" in d || "mark" in d || "markLabel" in d; st = { ...st, ...d }; if (shape) { key = ""; sz.redraw(); } else paint(); },
    highlight(hit) { ext = hit; paint(); },
    destroy() { sz.disconnect(); el.replaceChildren(); },
  };
}
