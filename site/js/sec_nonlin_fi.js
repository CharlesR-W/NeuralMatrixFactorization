// Section "nonlin", figure 2: the activity penalty and the f-I curve it implies (MATH.md 2.2.1).
// Left: y_a against the net drive q_a, with draggable drive q, threshold λ (◆) and gain 1/M_aa (■). Right: the
// one-dimensional problem 1/2 M_aa v^2 - q v + psi(v) at the current q, with its minimiser. Optionally, a learned
// neuron's 120 (q_a, y_a) pairs from a certified fixture's final state.
import * as ui from "./ui.js";
import * as E from "./engine/index.js";
import { hidpi, sized } from "./charts.js";
import { P, catColor, withAlpha } from "./palette.js";
import { fiGlyph, range } from "./sec_nonlin_util.js";

const PSI = [
  { value: "signed", label: "none", curve: "linear", state: "ring.geometric.signed.decay", tex: "y_a = q_a / M_{aa}" },
  { value: "nonneg", label: "$y\\ge0$", curve: "rectified", state: "ring.geometric.nonneg.decay", tex: "y_a = [q_a]_+ / M_{aa}" },
  { value: "l1", label: "$\\lambda|y|$", curve: "soft threshold", state: "ring.geometric.l1.decay", tex: "y_a = \\operatorname{sign}(q_a)\\,[\\,|q_a|-\\lambda]_+ / M_{aa}" },
  { value: "nonneg_l1", label: "$y\\ge0$ and $\\lambda y$", curve: "threshold-linear", state: "ring.geometric.nonneg_l1.decay", tex: "y_a = [q_a-\\lambda]_+ / M_{aa}" },
];
const QMAX = 0.2, YMAX = 1.2;                    // axes, in the units of the learned ring circuits
const G_MIN = 1, G_MAX = 40, L_MAX = 0.1;
const hasL1 = psi => psi === "l1" || psi === "nonneg_l1";
const resp = (q, psi, lam, g) => E.circuit.proxScalar(q, psi, hasL1(psi) ? lam : 0) * g;

export async function fiFigure(ctx, m) {
  const slot = ctx.slot("fi");
  const ring = await m.dataset("ring");
  const learned = {};      // psi -> {M_aa[], q[a][t], y[a][t], lam}
  await Promise.all(PSI.map(async p => {
    const f = await m.fixture(p.state), { W, M, theta, Y } = f.batch.final, k = W.length, d = W[0].length, T = ring.T, X = ring.X;
    const q = range(k).map(a => Float64Array.from(range(T), t => {
      let u = -theta[a];
      for (let i = 0; i < d; i++) u += W[a][i] * X.a[i * T + t];
      for (let b = 0; b < k; b++) if (b !== a) u -= M[a][b] * Y[b][t];
      return u;
    }));
    learned[p.value] = { Maa: range(k).map(a => M[a][a]), q, y: Y, lam: m.state(p.state).spec.lam, k };
  }));

  const st = {
    psi: PSI.some(p => p.value === ctx.param("psi", "nonneg_l1")) ? ctx.param("psi", "nonneg_l1") : "nonneg_l1",
    g: 6, lam: 0.04, q: 0.12, show: ctx.param("neuron", 0) > 0, a: Math.max(0, Math.min(6, ctx.param("neuron", 1) - 1)),
  };

  // ---------------------------------------------------------------- layout
  slot.replaceChildren();
  const controls = ui.h("div", { class: "nonlin-ficontrols" });
  const psiSeg = ui.segmented({ parent: controls, label: "penalty $\\psi$", options: PSI.map(p => ({ value: p.value, label: p.label, title: p.curve })), value: st.psi,
    onChange: v => { st.psi = v; if (st.show) adoptLearned(); write(); draw(); } });
  const gSl = ui.slider({ parent: controls, label: "gain $1/M_{aa}$", min: G_MIN, max: G_MAX, log: true, sig: 3, value: st.g, onInput: v => { st.g = v; write(); draw(); } });
  const lSl = ui.slider({ parent: controls, label: "threshold $\\lambda$", min: 0, max: L_MAX, step: 0.001, value: st.lam, fmt: v => ui.fmtFixed(v, 3), onInput: v => { st.lam = v; write(); draw(); } });
  const showT = ui.toggle({ parent: controls, label: "a learned neuron", value: st.show, onChange: v => { st.show = v; if (v) adoptLearned(); write(); draw(); } });
  const nSeg = ui.segmented({ parent: controls, label: "neuron", options: range(7).map(a => ({ value: a, label: String(a + 1) })), value: st.a,
    onChange: v => { st.a = v; adoptLearned(); write(); draw(); } });

  if (st.show) adoptLearned();

  const left = ui.h("div", { class: "nonlin-fiplot" }), right = ui.h("div", { class: "nonlin-fiplot" });
  const cvL = ui.h("canvas", { class: "nonlin-ficv", "aria-label": "response against drive; drag to change the drive, threshold and gain" });
  const cvR = ui.h("canvas", { class: "nonlin-ficv" });
  left.append(ui.h("div", { class: "chart-title" }, ui.h("span", { class: "nonlin-glyphS" }), ui.h("span", { class: "nonlin-fihead" })), cvL);
  right.append(ui.h("div", { class: "chart-title", html: "<span>The neuron's problem at this drive</span><span class=\"mute\">$\\tfrac12 M_{aa}v^2 - q_a v + \\psi(v)$</span>" }), cvR);
  const eq = ui.h("div", { class: "nonlin-fieq" });
  const plots = ui.h("div", { class: "nonlin-fiplots" }, left, right);
  slot.append(controls, plots, eq);
  ctx.renderMath(slot);

  function adoptLearned() {
    const L = learned[st.psi];
    st.g = 1 / L.Maa[st.a]; st.lam = hasL1(st.psi) ? L.lam : st.lam;
    gSl.set(st.g); lSl.set(st.lam);
  }
  function write() {
    ctx.setParams({ psi: st.psi === "nonneg_l1" ? null : st.psi, neuron: st.show ? st.a + 1 : null });
  }

  // ---------------------------------------------------------------- left plot: the f-I curve
  let gL = null, drag = null;
  function drawLeft(W) {
    const H = Math.round(Math.min(320, Math.max(240, W * 0.72)));
    const c = hidpi(cvL, W, H), m0 = { l: 44, r: 12, t: 10, b: 34 };
    const X = q => m0.l + (q + QMAX) / (2 * QMAX) * (W - m0.l - m0.r), Y = y => m0.t + (YMAX - y) / (2 * YMAX) * (H - m0.t - m0.b);
    const Xi = px => (px - m0.l) / (W - m0.l - m0.r) * 2 * QMAX - QMAX, Yi = py => YMAX - (py - m0.t) / (H - m0.t - m0.b) * 2 * YMAX;
    gL = { X, Y, Xi, Yi, W, H, m0 };
    axes(c, X, Y, W, H, m0, [-0.2, -0.1, 0, 0.1, 0.2], [-1, -0.5, 0, 0.5, 1], "net drive qₐ", "response yₐ");
    const psi = st.psi, lamE = hasL1(psi) ? st.lam : 0;
    // learned dots
    if (st.show) {
      const L = learned[psi], col = catColor(st.a);
      c.fillStyle = withAlpha(col, 0.55);
      for (let t = 0; t < L.q[st.a].length; t++) {
        const q = L.q[st.a][t], y = L.y[st.a][t];
        if (Math.abs(q) > QMAX || Math.abs(y) > YMAX) continue;
        c.beginPath(); c.arc(X(q), Y(y), 3, 0, 2 * Math.PI); c.fill();
      }
    }
    // the curve
    c.save(); c.beginPath(); c.rect(m0.l, m0.t, W - m0.l - m0.r, H - m0.t - m0.b); c.clip();
    c.strokeStyle = P.fg; c.lineWidth = 2.4; c.lineJoin = "round"; c.beginPath();
    const N = 400;
    for (let i = 0; i <= N; i++) { const q = -QMAX + 2 * QMAX * i / N, y = resp(q, psi, st.lam, st.g); i ? c.lineTo(X(q), Y(y)) : c.moveTo(X(q), Y(y)); }
    c.stroke(); c.restore();
    // drive cursor
    const yq = resp(st.q, psi, st.lam, st.g);
    c.strokeStyle = P.mute2; c.setLineDash([4, 3]); c.lineWidth = 1;
    c.beginPath(); c.moveTo(X(st.q), m0.t); c.lineTo(X(st.q), H - m0.b); c.stroke(); c.setLineDash([]);
    if (Math.abs(yq) <= YMAX) { c.fillStyle = P.fg; c.beginPath(); c.arc(X(st.q), Y(yq), 5.5, 0, 2 * Math.PI); c.fill(); }
    else {   // off the plotted range: an arrow at the edge, with the value
      const ye = Y(Math.sign(yq) * YMAX), dir = Math.sign(yq);
      c.fillStyle = P.fg; c.beginPath(); c.moveTo(X(st.q), ye - dir * 2); c.lineTo(X(st.q) - 6, ye + dir * 9); c.lineTo(X(st.q) + 6, ye + dir * 9); c.closePath(); c.fill();
      c.font = "600 11px Inter, system-ui, sans-serif"; c.textAlign = st.q > 0 ? "right" : "left"; c.textBaseline = "middle";
      c.fillText(`yₐ = ${ui.fmt(yq, 3)}, off scale`, X(st.q) + (st.q > 0 ? -10 : 10), ye + dir * 8);
    }
    c.font = "600 11px Inter, system-ui, sans-serif"; c.textAlign = st.q > 0.1 ? "right" : "left"; c.textBaseline = "bottom";
    c.fillText(`q = ${ui.fmtFixed(st.q, 3)}`, X(st.q) + (st.q > 0.1 ? -6 : 6), H - m0.b - 4);
    // threshold handles
    if (hasL1(psi)) {
      for (const s of psi === "l1" ? [1, -1] : [1]) diamond(c, X(s * st.lam), Y(0), 6.5, P.surface, P.fg);
    }
    // gain handle on the active branch
    const qh = Math.min(0.75 * QMAX, lamE + 0.8 * YMAX / st.g);
    gL.qh = qh;
    const yh = resp(qh, psi, st.lam, st.g);
    c.fillStyle = P.surface; c.strokeStyle = P.fg; c.lineWidth = 2;
    c.beginPath(); c.rect(X(qh) - 5.5, Y(yh) - 5.5, 11, 11); c.fill(); c.stroke();
    gL.handles = { gain: [X(qh), Y(yh)], lam: hasL1(psi) ? [X(st.lam), Y(0)] : null, lamN: psi === "l1" ? [X(-st.lam), Y(0)] : null };
    // slope label
    c.fillStyle = P.mute; c.font = "11px Inter, system-ui, sans-serif"; c.textAlign = "left"; c.textBaseline = "top";
    c.fillText(`gain (slope) 1/Mₐₐ = ${ui.fmt(st.g, 3)}`, m0.l + 6, m0.t + 4);
    if (hasL1(psi)) c.fillText(`threshold λ = ${ui.fmtFixed(st.lam, 3)}`, m0.l + 6, m0.t + 20);
  }

  // ---------------------------------------------------------------- right plot: the 1-D problem
  function drawRight(W) {
    const H = Math.round(Math.min(320, Math.max(240, W * 0.72)));
    const c = hidpi(cvR, W, H), m0 = { l: 50, r: 12, t: 10, b: 34 };
    const Maa = 1 / st.g, psi = st.psi, lam = hasL1(psi) ? st.lam : 0, q = st.q;
    const pen = v => (psi === "signed" ? 0 : psi === "nonneg" ? (v < 0 ? Infinity : 0) : psi === "l1" ? lam * Math.abs(v) : (v < 0 ? Infinity : lam * v));
    const quad = v => 0.5 * Maa * v * v - q * v;
    const N = 300, vs = range(N + 1).map(i => -YMAX + 2 * YMAX * i / N);
    const tot = vs.map(v => quad(v) + pen(v)), qd = vs.map(quad);
    let lo = Infinity, hi = -Infinity; for (const a of [tot, qd]) for (const v of a) if (Number.isFinite(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
    const span = hi - lo || 1; lo -= 0.06 * span; hi += 0.04 * span;
    const X = v => m0.l + (v + YMAX) / (2 * YMAX) * (W - m0.l - m0.r), Y = f => m0.t + (hi - f) / (hi - lo) * (H - m0.t - m0.b);
    // forbidden half-line for the nonnegative penalties
    if (psi === "nonneg" || psi === "nonneg_l1") { c.fillStyle = P.wash; c.fillRect(m0.l, m0.t, X(0) - m0.l, H - m0.t - m0.b); c.fillStyle = P.mute; c.font = "11px Inter, system-ui, sans-serif"; c.textAlign = "center"; c.fillText("v < 0 not allowed (ψ = +∞)", (m0.l + X(0)) / 2, m0.t + 14); }
    const ticksF = niceTicksLocal(lo, hi, 4);
    axes(c, X, Y, W, H, m0, [-1, -0.5, 0, 0.5, 1], ticksF, "candidate response v", "", true);
    const line = (arr, col, w, dash) => {
      c.save(); c.beginPath(); c.rect(m0.l, m0.t, W - m0.l - m0.r, H - m0.t - m0.b); c.clip();
      c.strokeStyle = col; c.lineWidth = w; c.setLineDash(dash || []); c.beginPath(); let on = false;
      arr.forEach((f, i) => { if (!Number.isFinite(f)) { on = false; return; } on ? c.lineTo(X(vs[i]), Y(f)) : c.moveTo(X(vs[i]), Y(f)); on = true; });
      c.stroke(); c.restore();
    };
    line(qd, P.mute2, 1.4, [4, 3]);
    line(tot, P.fg, 2.4);
    const vstar = resp(q, psi, st.lam, st.g), fstar = quad(vstar) + pen(vstar);
    if (Math.abs(vstar) <= YMAX) {
      c.strokeStyle = P.mute2; c.setLineDash([2, 3]); c.lineWidth = 1; c.beginPath(); c.moveTo(X(vstar), Y(fstar)); c.lineTo(X(vstar), H - m0.b); c.stroke(); c.setLineDash([]);
      c.fillStyle = P.fg; c.beginPath(); c.arc(X(vstar), Y(fstar), 5.5, 0, 2 * Math.PI); c.fill();
      const rightSide = X(vstar) > (m0.l + W) / 2;
      c.font = "600 11px Inter, system-ui, sans-serif"; c.textAlign = rightSide ? "right" : "left"; c.textBaseline = "top";
      c.fillText(`minimiser v* = yₐ = ${ui.fmtFixed(vstar, 3)}`, X(vstar) + (rightSide ? -8 : 8), Math.min(Y(fstar) + 10, H - m0.b - 16));
    } else {
      c.fillStyle = P.fg; c.font = "600 11px Inter, system-ui, sans-serif"; c.textAlign = vstar > 0 ? "right" : "left"; c.textBaseline = "top";
      c.fillText(`minimiser at v = ${ui.fmt(vstar, 3)}, off scale ${vstar > 0 ? "→" : "←"}`, vstar > 0 ? W - m0.r - 4 : m0.l + 4, m0.t + 4);
    }
  }

  // ---------------------------------------------------------------- shared drawing helpers
  function axes(c, X, Y, W, H, m0, xt, yt, xlab, ylab, noYlab) {
    c.strokeStyle = P.line2; c.lineWidth = 1;
    for (const v of yt) { c.beginPath(); c.moveTo(m0.l, Math.round(Y(v)) + .5); c.lineTo(W - m0.r, Math.round(Y(v)) + .5); c.stroke(); }
    c.strokeStyle = P.axis;
    c.beginPath(); c.moveTo(Math.round(X(0)) + .5, m0.t); c.lineTo(Math.round(X(0)) + .5, H - m0.b); c.stroke();
    if (yt.includes(0) || (Y(0) > m0.t && Y(0) < H - m0.b)) { c.beginPath(); c.moveTo(m0.l, Math.round(Y(0)) + .5); c.lineTo(W - m0.r, Math.round(Y(0)) + .5); c.stroke(); }
    c.fillStyle = P.mute; c.font = "11px Inter, system-ui, sans-serif"; c.textAlign = "center"; c.textBaseline = "top";
    for (const v of xt) c.fillText(ui.fmt(v, 2), X(v), H - m0.b + 5);
    c.textAlign = "right"; c.textBaseline = "middle";
    for (const v of yt) c.fillText(ui.fmt(v, 2), m0.l - 6, Y(v));
    c.fillStyle = P.ink2; c.font = "560 11.5px Inter, system-ui, sans-serif"; c.textAlign = "center"; c.textBaseline = "bottom";
    c.fillText(xlab, (m0.l + W - m0.r) / 2, H - 2);
    if (ylab && !noYlab) { c.save(); c.translate(12, (m0.t + H - m0.b) / 2); c.rotate(-Math.PI / 2); c.textBaseline = "middle"; c.fillText(ylab, 0, 0); c.restore(); }
  }
  function diamond(c, x, y, r, fill, stroke) { c.beginPath(); c.moveTo(x, y - r); c.lineTo(x + r, y); c.lineTo(x, y + r); c.lineTo(x - r, y); c.closePath(); c.fillStyle = fill; c.fill(); c.strokeStyle = stroke; c.lineWidth = 2; c.stroke(); }

  // ---------------------------------------------------------------- dragging on the left plot
  const ptr = ev => { const r = cvL.getBoundingClientRect(); return [ev.clientX - r.left, ev.clientY - r.top]; };
  const near = (p, h) => h && Math.hypot(p[0] - h[0], p[1] - h[1]) < 14;
  cvL.addEventListener("pointerdown", ev => {
    if (!gL) return; const p = ptr(ev);
    drag = near(p, gL.handles.gain) ? "gain" : near(p, gL.handles.lam) || near(p, gL.handles.lamN) ? "lam" : "q";
    if (drag === "gain") drag = { kind: "gain", qh: gL.qh }; else drag = { kind: drag };
    cvL.setPointerCapture(ev.pointerId); move(p); ev.preventDefault();
  });
  cvL.addEventListener("pointermove", ev => {
    const p = ptr(ev);
    if (!drag) { cvL.style.cursor = gL && (near(p, gL.handles.gain) ? "ns-resize" : near(p, gL.handles.lam) || near(p, gL.handles.lamN) ? "ew-resize" : "col-resize"); return; }
    move(p);
  });
  const end = () => { drag = null; write(); };
  cvL.addEventListener("pointerup", end); cvL.addEventListener("pointercancel", end);
  function move(p) {
    const q = Math.max(-QMAX, Math.min(QMAX, gL.Xi(p[0]))), y = gL.Yi(p[1]);
    if (drag.kind === "q") st.q = Math.round(q * 1000) / 1000;
    else if (drag.kind === "lam") { if (hasL1(st.psi)) { st.lam = Math.max(0, Math.min(L_MAX, Math.round(Math.abs(q) * 1000) / 1000)); lSl.set(st.lam); } }
    else { const lamE = hasL1(st.psi) ? st.lam : 0, dq = drag.qh - lamE; if (dq > 1e-6 && y > 0) { st.g = Math.max(G_MIN, Math.min(G_MAX, y / dq)); gSl.set(st.g); } }
    draw();
  }

  // ---------------------------------------------------------------- everything
  const glyph = left.querySelector(".nonlin-glyphS"), headEl = left.querySelector(".nonlin-fihead");
  function draw() {
    const p = PSI.find(x => x.value === st.psi);
    psiSeg.set(st.psi); showT.set(st.show); nSeg.set(st.a);
    lSl.setDisabled(!hasL1(st.psi)); nSeg.el.classList.toggle("nonlin-off", !st.show);
    glyph.innerHTML = fiGlyph(st.psi, p.curve);
    headEl.textContent = `The f-I curve: ${p.curve}`;
    szL.redraw(); szR.redraw();
    const y = resp(st.q, st.psi, st.lam, st.g);
    const L = learned[st.psi];
    const lamTxt = hasL1(st.psi) ? `,\\ \\lambda=${st.lam.toFixed(3)}` : "";
    eq.innerHTML = `<span>$${p.tex}$</span><span class="mute">$q_a=${st.q.toFixed(3)}${lamTxt},\\ M_{aa}=${(1 / st.g).toFixed(4)}\\ \\Rightarrow\\ y_a=${y.toFixed(3)}$</span>` +
      (st.show ? `<span class="mute nonlin-fisrc">dots: neuron ${st.a + 1} of <code>${p.state}</code> (seed 0, final reference state), learned $M_{aa}=${L.Maa[st.a].toFixed(4)}$${hasL1(st.psi) ? `, $\\lambda=${L.lam}$` : ""}</span>` : "");
    ctx.renderMath(eq);
  }
  const szL = sized(left, w => drawLeft(w - 0)), szR = sized(right, w => drawRight(w - 0));
  ctx.onParams(qp => {
    const ps = qp.get("psi") ?? "nonneg_l1"; st.psi = PSI.some(p => p.value === ps) ? ps : "nonneg_l1";
    const nr = +(qp.get("neuron") ?? 0); st.show = nr > 0; if (st.show) { st.a = Math.max(0, Math.min(6, nr - 1)); adoptLearned(); }
    draw();
  });
  draw();
}

function niceTicksLocal(lo, hi, n) {
  const span = hi - lo || 1, step0 = span / n, mag = Math.pow(10, Math.floor(Math.log10(step0)));
  const step = [1, 2, 2.5, 5, 10].map(k => k * mag).find(s => span / s <= n + .5) || 10 * mag;
  const out = []; for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-12; v += step) out.push(+v.toFixed(10));
  return out;
}
