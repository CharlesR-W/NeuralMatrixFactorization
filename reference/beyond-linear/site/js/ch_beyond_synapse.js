// #beyond, section "synapse" (What a synapse sees). Owned by this section's author, with content/beyond_synapse.html.
// Contract (ids, URL keys, slots, ctx): the comment at the top of ch_beyond.js.
//
// Four equally likely stimuli at radius sqrt2, 90 degrees apart, turned by phi. Two neurons read one input each,
// linear (u_i = g_i) or rectified (u_i = [g_i]_+). Everything is computed here by enumerating the four points:
// E[g g^T] (the identity for every phi), E[u1 u2] (0 linear, sin(2 phi)/4 rectified), E[u_i^2] (1/2 rectified),
// and the initial growth rate [E(u1 u2) - theta]_+ of a synapse that starts at zero. URL keys: syn-phi (degrees),
// syn-theta.
import * as ui from "./ui.js";
import { svgEl, scale, niceTicks } from "./charts.js";
import { P } from "./palette.js";

const R = Math.SQRT2, DEG = Math.PI / 180;
const PHI_MAX = 45, TH_MAX = 0.3;
const relu = x => (x > 0 ? x : 0);
const clean = x => (Math.abs(x) < 1e-12 ? 0 : x);          // no "−0.000" from rounding
const f3 = x => ui.fmtFixed(clean(x), 3), f2 = x => ui.fmtFixed(clean(x), 2);

// the four stimuli at angle phi (degrees)
const points = phi => [0, 1, 2, 3].map(k => { const a = (phi + 90 * k) * DEG; return [R * Math.cos(a), R * Math.sin(a)]; });

// moments by enumeration (each point has probability 1/4)
function moments(phi) {
  const pts = points(phi), m = { g11: 0, g12: 0, g22: 0, r11: 0, r12: 0, r22: 0, lin12: 0 };
  for (const [a, b] of pts) {
    const ra = relu(a), rb = relu(b);
    m.g11 += a * a / 4; m.g12 += a * b / 4; m.g22 += b * b / 4;
    m.r11 += ra * ra / 4; m.r12 += ra * rb / 4; m.r22 += rb * rb / 4;
  }
  m.lin12 = m.g12;                                            // linear neurons: u = g
  for (const k in m) m[k] = clean(m[k]);
  return m;
}
const growth = (e, th) => relu(e - th);

// precomputed curves over phi (by enumeration, not the closed form)
const PHIS = Array.from({ length: PHI_MAX * 4 + 1 }, (_, i) => i / 4);
const CURVE = PHIS.map(p => moments(p));

export async function init(root, ctx) {
  const slot = ctx.slot("fig");
  const clampPhi = x => Math.min(PHI_MAX, Math.max(0, Number.isFinite(x) ? x : 30));
  const clampTh = x => Math.min(TH_MAX, Math.max(0, Number.isFinite(x) ? x : 0.1));
  const st = { phi: clampPhi(ctx.param("syn-phi", 30)), theta: clampTh(ctx.param("syn-theta", 0.1)) };
  const COL_R = P.cat[0], COL_L = P.cat[1];

  // ---- layout: two panels side by side (stack on phones); controls and tiles under the chart
  const leftBox = ui.h("div", { class: "chart" }), rightBox = ui.h("div", { class: "chart" });
  const momBox = ui.h("div", { style: { font: "12.5px/1.45 var(--sans)", color: "var(--ink-2)", marginTop: "6px",
    display: "flex", flexWrap: "wrap", gap: "4px 18px", alignItems: "center", fontVariantNumeric: "tabular-nums" } });
  const left = ui.h("div", {},
    ui.panelHead("The four stimuli in the plane of the two inputs", "input"), leftBox, momBox);
  const legendEl = ui.legend({ items: [
    { label: "rectified neurons, $u_i = [g_i]_+$", color: COL_R, shape: "line" },
    { label: "linear neurons, $u_i = g_i$", color: COL_L, shape: "line" },
    { label: "threshold $\\theta$", color: P.mute, shape: "dash" }] }).el;
  legendEl.classList.add("chart-legend");
  const ctlBox = ui.h("div", { style: { display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(190px, 1fr))", gap: "10px 18px", marginTop: "12px" } });
  const right = ui.h("div", {},
    ui.panelHead("How often the two neurons are active together, $\\mathbb E[u_1 u_2]$"), rightBox, legendEl, ctlBox);
  slot.replaceChildren(ui.h("div", { class: "space-pair" }, left, right));

  // ---- controls
  const push = () => ctx.setParams({ "syn-phi": st.phi, "syn-theta": st.theta });
  const phiS = ui.slider({ label: "angle of the stimuli $\\varphi$", min: 0, max: PHI_MAX, step: 0.5, value: st.phi,
    fmt: x => ui.fmtFixed(x, x % 1 ? 1 : 0), unit: "°", parent: ctlBox,
    onInput: x => { st.phi = x; draw(); push(); } });
  const thS = ui.slider({ label: "threshold $\\theta$", min: 0, max: TH_MAX, step: 0.005, value: st.theta,
    fmt: x => ui.fmtFixed(x, 3), parent: ctlBox, marks: [{ value: 0.25, label: "1/4" }],
    onInput: x => { st.theta = x; draw(); push(); } });
  const tiles = ui.stats({ cols: 2, items: [
    { key: "lin", label: "synapse growth, linear pair", fmt: f3 },
    { key: "rect", label: "synapse growth, rectified pair", fmt: f3 }] });
  tiles.el.style.marginTop = "12px";
  right.append(tiles.el);

  // ---- left panel: the stimulus plane (own SVG, equal axes)
  const L = { lim: 1.85 };
  let drag = null;
  function drawLeft() {
    const W = Math.floor(leftBox.clientWidth); if (W <= 0) return;
    const S = Math.min(W, 400), pad = 26;
    const X = scale("linear", -L.lim, L.lim, pad, S - pad / 2), Y = scale("linear", -L.lim, L.lim, S - pad, pad / 2);
    const svg = L.svg; L.X = X; L.Y = Y;
    svg.replaceChildren();
    for (const [k, v] of Object.entries({ width: S, height: S, viewBox: `0 0 ${S} ${S}` })) svg.setAttribute(k, v);
    const g = svgEl("g", { class: "grid" }, svg);
    for (const v of [-1, 1]) { svgEl("line", { x1: X(v), x2: X(v), y1: Y(-L.lim), y2: Y(L.lim) }, g); svgEl("line", { y1: Y(v), y2: Y(v), x1: X(-L.lim), x2: X(L.lim) }, g); }
    // quadrant where both rectified neurons are active
    svgEl("rect", { x: X(0), y: Y(L.lim), width: X(L.lim) - X(0), height: Y(0) - Y(L.lim), fill: COL_R, opacity: 0.1 }, svg);
    const tq = svgEl("text", { x: X(L.lim) - 4, y: Y(L.lim) + 13, "text-anchor": "end", fill: COL_R }, svg);
    tq.textContent = "both active"; tq.style.fill = COL_R;
    // axes
    const ax = svgEl("g", { class: "axis" }, svg);
    svgEl("line", { x1: X(-L.lim), x2: X(L.lim), y1: Y(0), y2: Y(0) }, ax);
    svgEl("line", { x1: X(0), x2: X(0), y1: Y(-L.lim), y2: Y(L.lim) }, ax);
    for (const v of [-1, 1]) {
      const a = svgEl("text", { x: X(v), y: Y(0) + 14, "text-anchor": "middle" }, svg); a.textContent = ui.fmtFixed(v, 0);
      const b = svgEl("text", { x: X(0) - 5, y: Y(v) + 4, "text-anchor": "end" }, svg); b.textContent = ui.fmtFixed(v, 0);
    }
    const lx = svgEl("text", { x: X(L.lim), y: Y(0) + 14, "text-anchor": "end", class: "ttl" }, svg); lx.textContent = "input g₁";
    const ly = svgEl("text", { x: X(0) + 6, y: Y(L.lim) + 4, class: "ttl" }, svg); ly.textContent = "input g₂";
    // the circle the points turn on
    svgEl("circle", { cx: X(0), cy: Y(0), r: X(R) - X(0), fill: "none", stroke: P.mute2, "stroke-dasharray": "3 4" }, svg);
    // the points
    const pts = points(st.phi);
    pts.forEach(([a, b], k) => {
      const inside = a > 1e-9 && b > 1e-9;
      if (inside) {   // dashed drop lines: the two rectified activities
        svgEl("line", { x1: X(a), x2: X(a), y1: Y(b), y2: Y(0), stroke: COL_R, "stroke-dasharray": "2 3", opacity: 0.8 }, svg);
        svgEl("line", { x1: X(a), x2: X(0), y1: Y(b), y2: Y(b), stroke: COL_R, "stroke-dasharray": "2 3", opacity: 0.8 }, svg);
        const t = svgEl("text", { x: X(a), y: Y(b) - 12, "text-anchor": "middle" }, svg);
        t.textContent = `u₁u₂ = ${f2(a * b)}`; t.style.fill = P.fg;
      }
      const c = svgEl("circle", { cx: X(a), cy: Y(b), r: 7, fill: inside ? COL_R : P.surface, stroke: inside ? P.surface : P.fg,
        "stroke-width": inside ? 1.5 : 1.6, "data-k": k }, svg);
      c.style.cursor = "grab";
      c.addEventListener("pointerenter", ev => ui.showTip(ev.clientX, ev.clientY, ui.tipRows(`stimulus ${k + 1} (probability 1/4)`, [
        { name: "g₁, g₂", value: `${f2(a)}, ${f2(b)}` },
        { name: "rectified u₁u₂", value: f3(relu(a) * relu(b)), color: COL_R },
        { name: "linear u₁u₂", value: f3(a * b), color: COL_L }])));
      c.addEventListener("pointerleave", () => ui.hideTip());
    });
  }

  L.svg = svgEl("svg", { role: "img", "aria-label": "four stimuli on a circle; the quadrant where both inputs are positive is shaded" }, leftBox);
  { const svg = L.svg;
  svg.style.margin = "0 auto"; svg.style.touchAction = "none";
  // dragging any point turns the cloud (phi is only defined modulo 90 degrees; clamp to the slider's range)
  svg.addEventListener("pointerdown", ev => {
    const k = ev.target.getAttribute?.("data-k"); if (k == null) return;
    drag = { k: +k }; svg.setPointerCapture(ev.pointerId); ev.preventDefault(); ui.hideTip();
  });
  svg.addEventListener("pointermove", ev => {
    if (!drag) return;
    const r = svg.getBoundingClientRect(), gx = L.X.inv(ev.clientX - r.left), gy = L.Y.inv(ev.clientY - r.top);
    let a = Math.atan2(gy, gx) / DEG - 90 * drag.k;
    a = ((a % 90) + 90) % 90;                       // [0, 90)
    const phi = a <= 45 ? a : a < 67.5 ? 45 : 0;
    st.phi = Math.round(phi * 2) / 2; phiS.set(st.phi); draw(); push();
  });
  const end = () => { drag = null; };
  svg.addEventListener("pointerup", end); svg.addEventListener("pointercancel", end);
  }

  // ---- right panel: E[u1 u2] against phi, threshold, gap shaded
  function drawRight() {
    const W = Math.floor(rightBox.clientWidth); if (W <= 0) return;
    const Hh = 250, m = { l: 48, r: 14, t: 10, b: 38 };
    const X = scale("linear", 0, PHI_MAX, m.l, W - m.r), Y = scale("linear", -0.02, 0.3, Hh - m.b, m.t);
    rightBox.replaceChildren();
    const svg = svgEl("svg", { width: W, height: Hh, viewBox: `0 0 ${W} ${Hh}`, role: "img",
      "aria-label": "average product of the two activities against the angle" }, rightBox);
    const txt = (x, y, s, a = {}) => { const t = svgEl("text", { x, y, ...a }, svg); t.textContent = s; return t; };
    const g = svgEl("g", { class: "grid" }, svg), ax = svgEl("g", { class: "axis" }, svg);
    for (const v of niceTicks(0, 0.3, 6)) { svgEl("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v) }, g); txt(m.l - 6, Y(v) + 3.5, ui.fmtFixed(v, 2), { "text-anchor": "end" }); }
    svgEl("line", { x1: m.l, x2: W - m.r, y1: Hh - m.b + .5, y2: Hh - m.b + .5 }, ax);
    for (const v of [0, 15, 30, 45]) { svgEl("line", { x1: X(v), x2: X(v), y1: Hh - m.b, y2: Hh - m.b + 4 }, ax); txt(X(v), Hh - m.b + 15, `${v}°`, { "text-anchor": "middle" }); }
    txt((m.l + W - m.r) / 2, Hh - 4, "angle of the stimuli φ", { "text-anchor": "middle", class: "ttl" });
    txt(0, 0, "E[u₁u₂]", { "text-anchor": "middle", class: "ttl", transform: `translate(12,${(m.t + Hh - m.b) / 2}) rotate(-90)` });
    // shaded gap above the threshold: the rectified synapse's initial growth rate
    const th = st.theta;
    let d = "";
    const above = PHIS.map((p, i) => [p, CURVE[i].r12]).filter(([, e]) => e > th);
    if (above.length > 1) {
      d = above.map(([p, e], i) => `${i ? "L" : "M"}${X(p).toFixed(1)},${Y(e).toFixed(1)}`).join("");
      d += `L${X(above[above.length - 1][0]).toFixed(1)},${Y(th).toFixed(1)}L${X(above[0][0]).toFixed(1)},${Y(th).toFixed(1)}Z`;
      svgEl("path", { d, fill: COL_R, opacity: 0.14 }, svg);
    }
    // threshold
    svgEl("line", { x1: m.l, x2: W - m.r, y1: Y(th), y2: Y(th), stroke: P.mute, "stroke-dasharray": "4 3", "stroke-width": 1.2 }, svg);
    txt(m.l + 4, Y(th) - 5, `θ = ${ui.fmtFixed(th, 3)}`);
    // curves (from the enumeration)
    const path = key => PHIS.map((p, i) => `${i ? "L" : "M"}${X(p).toFixed(1)},${Y(CURVE[i][key]).toFixed(1)}`).join("");
    svgEl("path", { d: path("lin12"), fill: "none", stroke: COL_L, "stroke-width": 2.4 }, svg);
    svgEl("path", { d: path("r12"), fill: "none", stroke: COL_R, "stroke-width": 2.4 }, svg);
    // now: cursor, the current values, the growth gap as a bar
    const mo = moments(st.phi), x = X(st.phi);
    svgEl("line", { x1: x, x2: x, y1: m.t, y2: Hh - m.b, stroke: P.accent, "stroke-width": 1.25, opacity: 0.8 }, svg);
    if (mo.r12 > th) svgEl("line", { x1: x, x2: x, y1: Y(th), y2: Y(mo.r12), stroke: COL_R, "stroke-width": 4, opacity: 0.55 }, svg);
    svgEl("circle", { cx: x, cy: Y(mo.lin12), r: 4.5, fill: COL_L, stroke: P.surface, "stroke-width": 1.5 }, svg);
    svgEl("circle", { cx: x, cy: Y(mo.r12), r: 4.5, fill: COL_R, stroke: P.surface, "stroke-width": 1.5 }, svg);
    // hover
    const cross = svgEl("line", { y1: m.t, y2: Hh - m.b, stroke: P.fg, "stroke-width": 1, opacity: 0 }, svg);
    const hit = svgEl("rect", { x: m.l, y: 0, width: W - m.l - m.r, height: Hh, fill: "transparent" }, svg);
    hit.addEventListener("pointermove", ev => {
      const r = svg.getBoundingClientRect(), p = Math.min(PHI_MAX, Math.max(0, Math.round(X.inv(ev.clientX - r.left) * 4) / 4));
      const c = CURVE[Math.round(p * 4)];
      cross.setAttribute("x1", X(p)); cross.setAttribute("x2", X(p)); cross.setAttribute("opacity", 0.25);
      ui.showTip(ev.clientX, ev.clientY, ui.tipRows(`φ = ${ui.fmtFixed(p, 2)}°`, [
        { name: "rectified E[u₁u₂]", value: f3(c.r12), color: COL_R },
        { name: "linear E[u₁u₂]", value: f3(c.lin12), color: COL_L },
        { name: "rectified growth", value: f3(growth(c.r12, th)) }]));
    });
    hit.addEventListener("pointerleave", () => { cross.setAttribute("opacity", 0); ui.hideTip(); });
  }

  // ---- readouts
  const cell = () => ui.h("span", { style: { display: "inline-block", minWidth: "2.6em", textAlign: "right" } });
  const gm = [cell(), cell(), cell(), cell()];
  const mat = ui.h("span", { style: { display: "inline-grid", gridTemplateColumns: "auto auto", gap: "0 8px", padding: "1px 6px",
    borderLeft: "1.5px solid var(--ink-2)", borderRight: "1.5px solid var(--ink-2)", borderRadius: "3px", verticalAlign: "middle", color: "var(--fg)" } }, ...gm);
  const r2 = ui.h("span", { style: { color: "var(--fg)" } });
  const lab = html => { const s = ui.h("span", { html }); ui.renderMath(s); return s; };
  momBox.append(
    ui.h("span", { style: { display: "inline-flex", alignItems: "center", gap: "6px" } }, lab("second moments $\\mathbb E[g g^\\top] =$"), mat),
    ui.h("span", {}, lab("rectified $\\mathbb E[u_1^2] = \\mathbb E[u_2^2] =$ "), r2));
  function drawReadouts() {
    const mo = moments(st.phi);
    [mo.g11, mo.g12, mo.g12, mo.g22].forEach((v, i) => { gm[i].textContent = f2(v); });
    r2.textContent = f2(mo.r11) === f2(mo.r22) ? f2(mo.r11) : `${f2(mo.r11)}, ${f2(mo.r22)}`;
    tiles.set("lin", growth(mo.lin12, st.theta), `max(0, ${f3(mo.lin12)} − ${f3(st.theta)})`);
    tiles.set("rect", growth(mo.r12, st.theta), `max(0, ${f3(mo.r12)} − ${f3(st.theta)})`);
  }

  function draw() { drawLeft(); drawRight(); drawReadouts(); }
  let lastW = [0, 0];
  const ro = new ResizeObserver(() => {
    const w = [Math.floor(leftBox.clientWidth), Math.floor(rightBox.clientWidth)];
    if (w[0] !== lastW[0] || w[1] !== lastW[1]) { lastW = w; if (!drag) { drawLeft(); drawRight(); } }
  });
  ro.observe(leftBox); ro.observe(rightBox);
  draw();

  ctx.onParams(p => {
    const phi = p.has("syn-phi") ? clampPhi(+p.get("syn-phi")) : st.phi, th = p.has("syn-theta") ? clampTh(+p.get("syn-theta")) : st.theta;
    if (phi === st.phi && th === st.theta) return;
    st.phi = phi; st.theta = th; phiS.set(phi); thS.set(th); draw();
  });
}
