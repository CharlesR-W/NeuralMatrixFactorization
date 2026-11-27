// Ring plot: receptive fields of neurons over a dataset that lives on a circle (canvas, HiDPI, theme-aware).
// The data points sit on a base circle at their angle; neuron a's response f_a is drawn as a closed curve at radius
// base + scale * f_a(angle). For signed responses the base circle is zero and negative values go inward.
// API: DESIGN.md section 8 "ring.js".
//
// ringPlot(el, {angles, fields, colors?, signed?, range?, prefs?, showData?: true, dataColors?, size?: 340,
//               angleTicks?: true, labels?, tooltip?(a, k), onHover?(a | null), onClick?(a)})
//   angles: number[] or typed array (n): the data points' angles in radians (the stimuli on the ring), any order.
//   fields: number[][] (k arrays of length n): neuron a's response at each data point.
//   colors: css[] per neuron | "angle" (cyclic colour of each neuron's preferred angle) | default categorical.
//   signed: force the signed layout (default: true when any response is negative).
//   range:  max |response| mapped to the full amplitude (FIX it across frames of a run; default: the max).
//   prefs:  number[] (k) angles to mark with a tick outside the ring (e.g. the direction of W's row a).
//   dataColors: css[] (n) to colour the data points (default the input role colour, x).
// Methods: update(partial), highlight(a | null) (rings one field, dims the others; does not fire onHover).
import { P, catColor, angleColor, withAlpha, resolve } from "./palette.js";
import { h, fmt, showTip, hideTip, tipRows } from "./ui.js";
import { hidpi, sized } from "./charts.js";

export function ringPlot(el, o) {
  el.classList.add("chart", "ring");
  const cv = h("canvas"); el.replaceChildren(cv);
  let st = { size: 340, showData: true, angleTicks: true, ...o }, hl = null, hov = null, geom = null;

  const order = () => { const a = Array.from(st.angles, (t, i) => [((t % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI), i]); a.sort((p, q) => p[0] - q[0]); return a; };
  const prefOf = f => { let sx = 0, sy = 0; f.forEach((v, i) => { const w = Math.max(0, v); sx += w * Math.cos(st.angles[i]); sy += w * Math.sin(st.angles[i]); }); return Math.atan2(sy, sx); };
  const colorOfField = a => Array.isArray(st.colors) ? resolve(st.colors[a]) : st.colors === "angle" ? angleColor(prefOf(st.fields[a])) : catColor(a);

  function draw(W) {
    const S = Math.min(st.size, W), pad = st.angleTicks ? 20 : 8;
    if (S < 2 * pad + 8) return;   // a container caught mid-layout at a few pixels wide: nothing sensible to draw
    const ctx = hidpi(cv, S, S), cx = S / 2, cy = S / 2, R = S / 2 - pad;
    const F = st.fields || [], signed = st.signed ?? F.some(f => Array.prototype.some.call(f, v => v < 0));
    let m = st.range || 0; if (!m) for (const f of F) for (const v of f) m = Math.max(m, Math.abs(v)); m = m || 1;
    const base = signed ? R * 0.6 : R * 0.5, amp = signed ? R * 0.38 : R * 0.48;
    const rad = v => base + amp * Math.max(-1, Math.min(1, v / m));
    const ord = order();
    geom = { cx, cy, base, amp, rad, ord, m };
    // base circle and angle ticks
    ctx.strokeStyle = P.axis; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.arc(cx, cy, base, 0, 2 * Math.PI); ctx.stroke();
    if (signed) { ctx.setLineDash([2, 3]); ctx.strokeStyle = P.line; ctx.beginPath(); ctx.arc(cx, cy, base + amp, 0, 2 * Math.PI); ctx.stroke(); ctx.setLineDash([]); }
    if (st.angleTicks) {
      ctx.fillStyle = P.mute; ctx.font = "10.5px Inter, system-ui, sans-serif"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
      [["0", 0], ["π/2", Math.PI / 2], ["π", Math.PI], ["3π/2", 3 * Math.PI / 2]].forEach(([s, t]) => {
        const x = cx + Math.cos(t) * (R + 12), y = cy - Math.sin(t) * (R + 12); ctx.fillText(s, x, y);
      });
    }
    // fields: back to front, highlighted last
    const idx = F.map((_, a) => a).sort((a, b) => (a === (hov ?? hl)) - (b === (hov ?? hl)));
    const focus = hov ?? hl;
    for (const a of idx) {
      const f = F[a], col = colorOfField(a), on = focus === a, dim = focus != null && !on;
      ctx.beginPath();
      ord.forEach(([t, i], k) => { const r = rad(f[i]), x = cx + Math.cos(t) * r, y = cy - Math.sin(t) * r; k ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
      ctx.closePath();
      if (!signed) {   // fill only the band between the base circle and the curve
        ctx.moveTo(cx + base, cy); ctx.arc(cx, cy, base, 0, 2 * Math.PI, true); ctx.closePath();
        ctx.fillStyle = withAlpha(toHex(col), on ? 0.22 : dim ? 0.03 : 0.08); ctx.fill("evenodd");
        ctx.beginPath(); ord.forEach(([t, i], k) => { const r = rad(f[i]), x = cx + Math.cos(t) * r, y = cy - Math.sin(t) * r; k ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }); ctx.closePath();
      }
      ctx.strokeStyle = dim ? withAlpha(toHex(col), 0.22) : col; ctx.lineWidth = on ? 2.6 : 1.5; ctx.lineJoin = "round"; ctx.stroke();
    }
    // data points on the base circle
    if (st.showData) for (const [t, i] of ord) {
      ctx.beginPath(); ctx.arc(cx + Math.cos(t) * base, cy - Math.sin(t) * base, 2.2, 0, 2 * Math.PI);
      ctx.fillStyle = resolve(st.dataColors?.[i]) || P.role.x; ctx.fill();
    }
    // preferred-angle ticks outside the ring
    (st.prefs || []).forEach((t, a) => {
      if (!Number.isFinite(t)) return;
      const r0 = R - 2, r1 = R + 4, on = focus === a;
      ctx.beginPath(); ctx.moveTo(cx + Math.cos(t) * r0, cy - Math.sin(t) * r0); ctx.lineTo(cx + Math.cos(t) * r1, cy - Math.sin(t) * r1);
      ctx.strokeStyle = colorOfField(a); ctx.lineWidth = on ? 3 : 2; ctx.stroke();
    });
  }
  // nearest field to the pointer: at the pointer's angle, the field whose curve passes closest to the pointer
  const pick = ev => {
    if (!geom || !st.fields?.length) return null;
    const r = cv.getBoundingClientRect(), x = ev.clientX - r.left - geom.cx, y = geom.cy - (ev.clientY - r.top);
    const t = ((Math.atan2(y, x) % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI), rr = Math.hypot(x, y);
    let k = 0, bd = Infinity; geom.ord.forEach(([tt], j) => { const d = Math.abs(Math.atan2(Math.sin(tt - t), Math.cos(tt - t))); if (d < bd) { bd = d; k = j; } });
    const i = geom.ord[k][1];
    let best = null, bdist = 12;
    st.fields.forEach((f, a) => { const d = Math.abs(geom.rad(f[i]) - rr); if (d < bdist) { bdist = d; best = a; } });
    return best == null ? null : { a: best, i };
  };
  cv.addEventListener("pointermove", ev => {
    const p = pick(ev), a = p ? p.a : null;
    if (a !== hov) { hov = a; sz.redraw(); st.onHover?.(a); }
    if (!p) { hideTip(); return; }
    showTip(ev.clientX, ev.clientY, st.tooltip ? st.tooltip(p.a, p.i) : tipRows(st.labels?.[p.a] ?? `neuron ${p.a + 1}`,
      [{ name: "angle", value: fmt(st.angles[p.i]) }, { name: "response", value: fmt(st.fields[p.a][p.i]), color: colorOfField(p.a), shape: "line" }]));
  });
  cv.addEventListener("pointerleave", () => { if (hov != null) { hov = null; sz.redraw(); st.onHover?.(null); } hideTip(); });
  cv.addEventListener("click", ev => { const p = pick(ev); st.onClick?.(p ? p.a : null); });
  const sz = sized(el, draw);
  return {
    el,
    update(d) { st = { ...st, ...d }; sz.redraw(); },
    highlight(a) { if (a === hl) return; hl = a; sz.redraw(); },
    destroy() { sz.disconnect(); el.replaceChildren(); },
  };
}
// colours from the palette come as hex; angleColor gives rgb(); normalise for withAlpha
function toHex(c) {
  if (c.startsWith("#")) return c;
  const m = c.match(/\d+(\.\d+)?/g); if (!m) return "#888888";
  return "#" + m.slice(0, 3).map(v => Math.round(+v).toString(16).padStart(2, "0")).join("");
}
