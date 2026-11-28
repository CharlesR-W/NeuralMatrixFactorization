// Component library: controls (dial, segmented, slider, select, toggle, chips), step chips, transport, stat tiles,
// legends, colour bars, role tags, figure frames, the sim layout and context rail, the scrolly driver, dial badges,
// a linked-selection helper, the tooltip, number formatting and maths rendering. API: DESIGN.md section 7.
// Every component factory takes one options object and returns `{el, ...}`; `parent` appends it for you.
// Callbacks: onInput (continuous, sliders only) and onChange (committed). set(v) never fires callbacks.
import { gradientCss, cssColor } from "./palette.js";

// ---------------------------------------------------------------- maths
// KaTeX macros shared by every section. \cx{..} \cy{..} \cW{..} \cM{..} \cK{..} colour a symbol with its role
// colour (text-safe variant; see tokens.css). Use them sparingly: once where a symbol is introduced, or in a
// legend-like equation under a figure. Notation macros belong in docs/MATH.md first; add them here when fixed.
export const MACROS = {
  "\\cx": "\\htmlClass{m-x}{#1}", "\\cy": "\\htmlClass{m-y}{#1}", "\\cW": "\\htmlClass{m-W}{#1}",
  "\\cM": "\\htmlClass{m-M}{#1}", "\\cK": "\\htmlClass{m-K}{#1}",
  "\\T": "^{\\top}", "\\R": "\\mathbb{R}", "\\tr": "\\operatorname{tr}", "\\diag": "\\operatorname{diag}",
};
export function renderMath(el) {
  if (!el || !window.renderMathInElement) return;
  window.renderMathInElement(el, {
    delimiters: [{ left: "$$", right: "$$", display: true }, { left: "\\[", right: "\\]", display: true },
      { left: "$", right: "$", display: false }, { left: "\\(", right: "\\)", display: false }],
    ignoredClasses: ["katex", "no-math", "tooltip"], ignoredTags: ["script", "noscript", "style", "textarea", "pre", "code", "option"],
    throwOnError: false, macros: { ...MACROS }, trust: c => c.command === "\\htmlClass", strict: false,
  });
}

// h("div", {class: "x", style: {"--sw": c}, onclick: fn, text: "hi", html: "<b>b</b>"}, child, "text", ...)
export function h(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === "style" && typeof v === "object") { for (const [p, x] of Object.entries(v)) { if (p.startsWith("--")) e.style.setProperty(p, x); else e.style[p] = x; } }
    else if (k.startsWith("on") && typeof v === "function") e.addEventListener(k.slice(2), v);
    else if (k === "text") e.textContent = v;
    else if (k === "html") e.innerHTML = v;
    else e.setAttribute(k, v === true ? "" : v);
  }
  for (const c of kids.flat()) if (c != null && c !== false) e.append(c.el instanceof Node ? c.el : c);
  return e;
}
// setKids(el, ...kids): el.replaceChildren, skipping null / false (which replaceChildren would print as text) and
// unwrapping components ({el}).
export function setKids(el, ...kids) {
  el.replaceChildren(...kids.flat().filter(c => c != null && c !== false).map(c => (c.el instanceof Node ? c.el : c)));
  return el;
}
const put = (comp, parent) => { if (parent) parent.append(comp.el); return comp; };
let uid = 0;
const nextId = p => `${p}-${++uid}`;

// ---------------------------------------------------------------- numbers
// 3 significant figures by default, true minus sign, scientific outside [1e-3, 1e5).
export function fmt(v, sig = 3) {
  if (v == null || Number.isNaN(v)) return "n/a";
  if (!Number.isFinite(v)) return v > 0 ? "∞" : "−∞";
  if (v === 0) return "0";
  const a = Math.abs(v);
  let s;
  if (a >= 1e5 || a < 1e-3) { const [m, e] = v.toExponential(sig - 1).split("e"); s = `${+m}×10${sup(+e)}`; }
  else s = String(+v.toPrecision(sig));
  return s.replace("-", "−");
}
const SUP = { "-": "⁻", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" };
const sup = n => String(n).split("").map(c => SUP[c]).join("");
export const fmtFixed = (v, d = 2) => (Number.isFinite(v) ? v.toFixed(d).replace("-", "−") : "n/a");
export const fmtPct = (v, d = 0) => (Number.isFinite(v) ? (100 * v).toFixed(d) + "%" : "n/a");
export const fmtInt = v => (Number.isFinite(v) ? Math.round(v).toLocaleString("en-GB") : "n/a");
export const sub = n => String(n).split("").map(c => "₀₁₂₃₄₅₆₇₈₉"[+c] ?? c).join("");   // 12 -> ₁₂

// ---------------------------------------------------------------- tooltip (one global #tooltip element)
const tipEl = () => document.getElementById("tooltip");
// content: an HTML string or a Node. Positioned beside the pointer, kept on screen.
export function showTip(x, y, content) {
  const t = tipEl(); if (!t) return;
  if (typeof content === "string") t.innerHTML = content; else t.replaceChildren(content);
  t.hidden = false;
  const r = t.getBoundingClientRect(), W = window.innerWidth, H = window.innerHeight;
  let lx = x + 14, ly = y + 14;
  if (lx + r.width > W - 8) lx = x - r.width - 14;
  if (ly + r.height > H - 8) ly = y - r.height - 14;
  t.style.left = Math.max(8, lx) + "px"; t.style.top = Math.max(8, ly) + "px";
}
export function hideTip() { const t = tipEl(); if (t) t.hidden = true; }
// tipRows("neuron 3", [{name: "W₃₁", value: "0.42", color: P.role.W, shape: "dot"|"square"|"line"}], "optional note")
export function tipRows(head, rows = [], note) {
  const d = h("div");
  if (head != null) d.append(h("div", { class: "tt-head" }, head));
  for (const r of rows) {
    const k = h("span", { class: "tt-k" });
    if (r.color) k.append(h("i", { class: "tt-sw" + (r.shape === "square" ? " sq" : r.shape === "line" ? " ln" : ""), style: { "--sw": cssColor(r.color) } }));
    k.append(r.name);
    d.append(h("div", { class: "tt-row" }, k, h("span", { class: "tt-v" }, r.value == null ? "" : String(r.value))));
  }
  if (note) d.append(h("div", { class: "tt-note", html: note }));
  return d;
}

export const reducedMotion = () => window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;

// ---------------------------------------------------------------- visibility-aware animation loop
// Runs fn(dtSeconds) on every animation frame while `el` is on screen and the browser tab is visible. {stop()}.
// While a live transport of another figure is the one advancing (see `transport`), fn is held (not called; the
// loop keeps its time base), so a decorative loop never competes with the figure the reader is using.
export function animate(el, fn) {
  let on = false, raf = 0, last = 0, stopped = false, vis = false;
  const frame = ts => {
    if (!on || stopped) return;
    const dt = last ? Math.min(0.1, (ts - last) / 1000) : 1 / 60; last = ts;
    const act = TR.active;
    if (!act || act.watch.contains(el) || el.contains(act.watch)) fn(dt);
    raf = requestAnimationFrame(frame);
  };
  const sync = () => {
    const want = vis && document.visibilityState === "visible" && !stopped;
    if (want && !on) { on = true; last = 0; raf = requestAnimationFrame(frame); }
    if (!want && on) { on = false; cancelAnimationFrame(raf); }
  };
  const io = new IntersectionObserver(es => { vis = es[es.length - 1].isIntersecting; sync(); });
  io.observe(el);
  document.addEventListener("visibilitychange", sync);
  return { stop() { stopped = true; sync(); io.disconnect(); document.removeEventListener("visibilitychange", sync); }, get running() { return on; } };
}

// ---------------------------------------------------------------- frame-aligned rate limit for redraws
// const due = every(100); ... if (due() || final) redrawStats();  due() is true at most once per `ms`, on the first
// animation frame of each period of the page's frame clock (document.timeline), so the throttled DOM and SVG updates
// of every figure and of the transport readout land in the same frames ("DOM frames"). Why: any DOM change makes the
// browser lay out and repaint the page (25 ms or more a frame on a throttled phone here), while a canvas redraw does
// not, so a frame with no DOM change is cheap. A new DOM frame also waits until 1.5 times the measured length of
// the last one has passed after it, so on a slow device DOM frames take at most about 40% of the time and the
// canvases keep moving in between. Call due() once per frame (every tick), and test a slower one only when a
// faster one is due (`const dom = domDue(), heavy = dom && heavyDue()`), with periods that are multiples of each
// other (100, 200, 300 ms). DESIGN.md section 9.
const frameNow = () => document.timeline?.currentTime ?? performance.now();
const FR = { t: NaN, dom: NaN, cost: 0 };   // the current frame's time, the last DOM frame's time, its measured length
export function every(ms) {
  let slot = -1;
  return (force = false) => {
    const now = frameNow();
    if (now !== FR.t) {   // a new frame: if the last one was a DOM frame, measure how long it took
      if (FR.t === FR.dom && now - FR.t < 400) FR.cost = 0.6 * FR.cost + 0.4 * (now - FR.t);
      FR.t = now;
    }
    const s = Math.floor(now / ms);
    if (force || (s !== slot && (now === FR.dom || !(now - FR.dom < 2.5 * FR.cost)))) { slot = s; FR.dom = now; return true; }
    return false;
  };
}

// ---------------------------------------------------------------- linked selection
// A tiny observable shared by linked views: hover neuron 3 in the circuit, ring it in the heatmap and the ring plot.
// const sel = linked(); sel.on((v, src) => view.highlight(v)); view.onHover = a => sel.set(a, view);
// Listeners receive the source so a view can ignore its own echo. set() with the current value does nothing.
export function linked(initial = null) {
  let v = initial; const fns = new Set();
  return {
    get: () => v,
    set(x, src = null) { if (x === v) return; v = x; fns.forEach(f => f(v, src)); },
    on(fn) { fns.add(fn); return () => fns.delete(fn); },
  };
}

// ---------------------------------------------------------------- role tags
// The recurring objects as small inline tags in their role colour: roleTag("W") -> <span class="role" data-role="W">W</span>.
// roles: x (input), y (activity), W (feedforward, Hebbian), M (lateral, anti-Hebbian), K (input similarity), G (Y'Y).
// text defaults to the symbol; may contain $TeX$. In HTML write <span class="role" data-role="M">M</span>.
export function roleTag(role, text) {
  const el = h("span", { class: "role", "data-role": role, html: text ?? ROLE_SYM[role] ?? role });
  renderMath(el); return el;
}
const ROLE_SYM = { x: "x", y: "y", W: "W", M: "M", K: "K", G: "YᵀY" };
export const ROLE_NAME = { x: "input", y: "activity", W: "feedforward weights (Hebbian)", M: "lateral weights (anti-Hebbian)", K: "input similarity", G: "output Gram" };

// ---------------------------------------------------------------- dial badges
// The one identity of each dial (js/sections.js DIALS): its number in an outlined circle in the role colour of the
// object it acts on (1 normalization: M, 2 factor shape: y, 3 the similarity table: x). Used only where a reader
// cross-references a dial: the `dials` figures' questions, the equation box's highlighted term, the hero's dial
// controls, the cookbook's wiring chips and the parameter table's group rows. Never as decoration; not in the
// navigation, kickers or part dividers.
// dialBadgeHtml(n) -> HTML string (for ui.dial's `symbol`, template literals); dialBadge(n) -> element.
export const dialBadgeHtml = n => `<span class="dial-badge" data-dial="${+n}" role="img" aria-label="dial ${+n}">${+n}</span>`;
export function dialBadge(n) { const t = document.createElement("template"); t.innerHTML = dialBadgeHtml(n); return t.content.firstChild; }

// ---------------------------------------------------------------- slider
// slider({label, min, max, value, step?, log?, sig?, fmt?, unit?, help?, marks?: [{value, label}], onInput, onChange, parent})
// label/help may contain $TeX$. log: logarithmic track between min > 0 and max (values snap to `sig` significant
// digits, default 2). Double-click the readout to return to the initial value.
export function slider(o) {
  const id = nextId("sl"), log = !!o.log, N = 1000;
  const f = o.fmt || (v => fmt(v, o.sig || 3));
  const init = o.value;
  const toPos = v => log ? Math.log(v / o.min) / Math.log(o.max / o.min) * N : v;
  const fromPos = p => {
    if (!log) return +p;
    const v = o.min * Math.pow(o.max / o.min, p / N);
    return +v.toPrecision(o.sig || 2);
  };
  const input = h("input", { type: "range", id, min: log ? 0 : o.min, max: log ? N : o.max, step: log ? 1 : (o.step ?? (o.max - o.min) / 100) });
  const out = h("output", { for: id, title: "double-click to reset" });
  const el = h("div", { class: "u-slider" + (o.marks ? " has-marks" : "") },
    h("div", { class: "u-row" }, h("label", { for: id, class: "u-name", html: o.label }), out),
    h("div", { class: "u-track" }, input));
  if (o.marks) {
    const mk = h("div", { class: "u-marks", "aria-hidden": "true" });
    const lo = log ? 0 : o.min, hi = log ? N : o.max;
    for (const m of o.marks) {
      const pct = (toPos(m.value) - lo) / (hi - lo) * 100;
      mk.append(h("span", { class: "u-mark", style: { left: `calc(${pct}% + ${(0.5 - pct / 100) * 16}px)` }, title: m.title || "" }, h("i"), m.label ? h("b", { html: m.label }) : null));
    }
    el.querySelector(".u-track").append(mk);
  }
  if (o.help) el.append(h("div", { class: "u-help", html: o.help }));
  let val = o.value;
  const show = () => { out.innerHTML = f(val) + (o.unit ? `<span class="u-unit">${o.unit}</span>` : ""); };
  const set = (v, { silent = true } = {}) => {
    val = log ? Math.min(o.max, Math.max(o.min, v)) : v; input.value = toPos(val); show();
    if (!silent) { o.onInput?.(val); o.onChange?.(val); }
  };
  input.addEventListener("input", () => { val = fromPos(input.value); show(); o.onInput?.(val); });
  input.addEventListener("change", () => o.onChange?.(val));
  out.addEventListener("dblclick", () => set(init, { silent: false }));
  set(o.value);
  renderMath(el);
  return put({ el, get: () => val, set, input, setDisabled(d) { input.disabled = d; el.classList.toggle("disabled", d); } }, o.parent);
}

// ---------------------------------------------------------------- segmented control, select, toggle
// options: [{value, label, title?}] or plain values. label may contain $TeX$.
const normOpts = opts => opts.map(x => (typeof x === "object" ? x : { value: x, label: String(x) }));

export function segmented(o) {
  const opts = normOpts(o.options);
  const seg = h("div", { class: "seg", role: "radiogroup", "aria-label": (o.label || "").replace(/<[^>]+>|\$/g, "") });
  let val = o.value ?? opts[0].value;
  const btns = opts.map(op => {
    const b = h("button", { type: "button", role: "radio", title: op.title, html: op.label });
    b.addEventListener("click", () => { if (val !== op.value) { set(op.value); o.onChange?.(val); } });
    seg.append(b); return b;
  });
  const set = v => { val = v; btns.forEach((b, i) => b.setAttribute("aria-checked", String(opts[i].value === v))); };
  set(val);
  const el = h("div", { class: "u-field" + (o.stack ? " stack" : "") }, o.label ? h("span", { class: "u-name", html: o.label }) : null, seg);
  if (o.help) el.append(h("div", { class: "u-help", html: o.help }));
  renderMath(el);
  return put({ el, get: () => val, set, setDisabled(v, d) { const i = opts.findIndex(x => x.value === v); if (i >= 0) btns[i].disabled = d; } }, o.parent);
}

export function select(o) {
  const opts = normOpts(o.options), id = nextId("sel");
  const sel = h("select", { id });
  for (const op of opts) sel.append(h("option", { value: String(op.value), text: op.label.replace(/<[^>]+>/g, "") }));
  const byStr = s => opts.find(op => String(op.value) === s)?.value;
  const set = v => { sel.value = String(v); };
  sel.addEventListener("change", () => o.onChange?.(byStr(sel.value)));
  set(o.value ?? opts[0].value);
  const el = h("div", { class: "u-field" + (o.stack ? " stack" : "") }, o.label ? h("label", { for: id, class: "u-name", html: o.label }) : null, sel);
  if (o.help) el.append(h("div", { class: "u-help", html: o.help }));
  renderMath(el);
  return put({ el, get: () => byStr(sel.value), set, select: sel }, o.parent);
}

export function toggle(o) {
  const input = h("input", { type: "checkbox", role: "switch" });
  input.checked = !!o.value;
  input.addEventListener("change", () => o.onChange?.(input.checked));
  const el = h("label", { class: "u-toggle" }, input, h("span", { class: "u-switch", "aria-hidden": "true" }), h("span", { class: "u-toggle-label", html: o.label }));
  const wrap = o.help ? h("div", { class: "u-toggle-wrap" }, el, h("div", { class: "u-help", html: o.help })) : el;
  renderMath(wrap);
  return put({ el: wrap, get: () => input.checked, set: v => { input.checked = !!v; }, input }, o.parent);
}

// ---------------------------------------------------------------- dial
// The hero's three dials (1 normalization, 2 factor shape, 3 the similarity table), and any "pick one of a few settings"
// control whose unavailable settings must stay visible with a reason.
// dial({label, symbol?, options: [{value, label, note?, disabled?, reason?}], value, onChange, parent})
// - symbol: HTML shown before the label: a dial badge (dialBadgeHtml(n)) for the three dials, else short TeX ("$p$").
// - note: one line shown under the dial while that option is selected (what the setting is).
// - disabled + reason: the option is greyed; clicking or focusing it shows the reason instead of selecting it.
// Methods: get(), set(v), setDisabled(value, reason | false), setOptions(options, value?).
export function dial(o) {
  const seg = h("div", { class: "seg dial-seg", role: "radiogroup", "aria-label": (o.label || "").replace(/<[^>]+>|\$/g, "") });
  const note = h("div", { class: "dial-note", "aria-live": "polite" });
  const head = h("div", { class: "dial-head" }, o.symbol ? h("span", { class: "dial-sym", html: o.symbol }) : null, h("span", { class: "u-name", html: o.label || "" }));
  const el = h("div", { class: "dial" }, head, seg, note);
  let opts = [], val = null, btns = [];
  const showNote = (op, reason) => {
    note.classList.toggle("why", !!reason);
    note.innerHTML = reason ? `<b>Unavailable:</b> ${op.reason || "not certified for this combination"}` : (op?.note || "");
    renderMath(note);
  };
  const sync = () => btns.forEach((b, i) => {
    const op = opts[i];
    b.setAttribute("aria-checked", String(op.value === val));
    b.setAttribute("aria-disabled", String(!!op.disabled));
    b.title = op.disabled ? (op.reason || "unavailable") : (op.title || "");
  });
  const build = () => {
    seg.replaceChildren();
    btns = opts.map(op => {
      const b = h("button", { type: "button", role: "radio", html: op.label });
      b.addEventListener("click", () => {
        if (op.disabled) { showNote(op, true); return; }
        if (val !== op.value) { val = op.value; sync(); showNote(op); o.onChange?.(val); }
      });
      b.addEventListener("focus", () => { if (op.disabled) showNote(op, true); });
      b.addEventListener("pointerenter", () => { if (op.disabled) showNote(op, true); });
      b.addEventListener("pointerleave", () => showNote(opts.find(x => x.value === val)));
      b.addEventListener("blur", () => showNote(opts.find(x => x.value === val)));
      seg.append(b); return b;
    });
    sync(); showNote(opts.find(x => x.value === val)); renderMath(seg);
  };
  const api = {
    el, get: () => val,
    set(v) { val = v; sync(); showNote(opts.find(x => x.value === val)); },
    setDisabled(v, reason) { const op = opts.find(x => x.value === v); if (!op) return; op.disabled = !!reason; op.reason = reason || op.reason; sync(); },
    setOptions(options, v = val) { opts = normOpts(options).map(x => ({ ...x })); val = v ?? opts[0]?.value; build(); },
  };
  api.setOptions(o.options, o.value);
  renderMath(head);
  return put(api, o.parent);
}

// ---------------------------------------------------------------- preset / tour chips
// chips({label: "Tours", items: [{id, label, note}], active?: id, onPick(item), parent})
// Picking a chip marks it active and shows its note. Call .moved() when the reader then changes any control: the
// chip unmarks, the note dims and offers "back to this view" (which re-fires onPick).
export function chips(o) {
  const row = h("div", { class: "u-chip-row", role: "group" });
  const note = h("div", { class: "u-chip-note", hidden: true });
  const el = h("div", { class: "u-chips" }, o.label ? h("span", { class: "u-name", html: o.label }) : null, row, note);
  let active = null, last = null;
  const btns = new Map();
  for (const it of o.items) {
    const b = h("button", { type: "button", class: "u-chip", "aria-pressed": "false", html: it.label, title: it.title || "" });
    b.addEventListener("click", () => { set(it.id); o.onPick?.(it); });
    btns.set(it.id, b); row.append(b);
  }
  const set = id => {
    active = id; if (id) last = id;
    btns.forEach((b, k) => b.setAttribute("aria-pressed", String(k === id)));
    const it = o.items.find(x => x.id === (id || last));
    note.hidden = !it || !it.note; note.classList.remove("moved");
    if (it && it.note) { note.innerHTML = it.note; renderMath(note); }
  };
  const moved = () => {
    if (!active) return;
    const it = o.items.find(x => x.id === active); active = null;
    btns.forEach(b => b.setAttribute("aria-pressed", "false"));
    if (!it || !it.note) return;
    note.classList.add("moved");
    const back = h("button", { type: "button", class: "u-link", text: "back to this view" });
    back.addEventListener("click", () => { set(it.id); o.onPick?.(it); });
    note.append(" ", back);
  };
  if (o.active) set(o.active);
  renderMath(el);
  return put({ el, set, moved, get: () => active, clear: () => { active = null; last = null; set(null); } }, o.parent);
}

// ---------------------------------------------------------------- transport
// transport({onTick(speed, {manual}) -> frame|null, onSeek(frame, i), onReset() -> frame|null, onRestore?(frame),
//            speeds: [1, 4, 16], speed, timeFmt(t), autoplay, maxHistory: 400, watch: Element, replay?: bool, parent})
// Methods: play pause toggle step reset record seek setSpeed destroy; clearHistory({all?}) drops the recorded frames
// (all but the latest, or all); setStatus(text) shows a note beside the time (it wraps when long).
// A frame is {t, ...anything you need to redraw that moment}. While playing and on screen, each animation frame
// calls onTick(speed); returned frames are recorded (thinned by halves past maxHistory). Return {..., done: true,
// doneLabel?} to pause. Scrubbing calls onSeek only. replay: true marks the whole figure as a precomputed replay
// (a "replay" tag next to the time), for traces that are not computed live in the browser.
// One at a time: all transports share one animation-frame loop, and per frame at most one of them advances. Of
// those that are playing, on screen (`watch`) and in a visible tab, it is the one the reader last interacted with
// (pointerdown, keydown, focus or a click inside its `watch` element or its controls) if that one is among them,
// otherwise the one with the most visible pixels. The others are held, not paused: they keep their play state
// (`playing` stays true, the element gets the class "held") and resume when they become the one that advances.
// `ui.animate` loops of other figures are held while a transport advances.
const TR = { all: new Set(), active: null, last: null, raf: 0 };
function trSchedule() { if (!TR.raf) TR.raf = requestAnimationFrame(trFrame); }
function trFrame() {
  TR.raf = 0;
  let pick = null, best = -1;
  for (const t of TR.all) if (t.live()) {
    if (t === TR.last) { pick = t; break; }
    if (t.px > best) { best = t.px; pick = t; }
  }
  if (TR.active !== pick) { TR.active?.setHeld(false); TR.active = pick; }
  for (const t of TR.all) t.setHeld(t !== pick && t.live());
  if (!pick) return;
  pick.tick();
  for (const t of TR.all) if (t.live()) { trSchedule(); return; }
  if (TR.active) { TR.active = null; }
}
const TR_THRESHOLDS = Array.from({ length: 96 }, (_, i) => +(0.05 + i * 0.01).toFixed(2));
export function transport(o) {
  const speeds = normOpts((o.speeds || [1, 4, 16]).map(s => (typeof s === "object" ? s : { value: s, label: `×${s}` })));
  const maxH = o.maxHistory || 400;
  const fmtT = o.timeFmt || (t => `t = ${fmt(t, 3)}`);
  const play = h("button", { type: "button", class: "u-play", "aria-label": "Play" });
  const step = h("button", { type: "button", class: "u-tbtn", title: "Advance one step", "aria-label": "Step", html: ICON.step });
  const reset = h("button", { type: "button", class: "u-tbtn", title: "Reset to the initial condition", "aria-label": "Reset", html: ICON.reset });
  const scrub = h("input", { type: "range", class: "u-scrub", min: 0, max: 0, step: 1, value: 0, "aria-label": "Scrub through the recorded run" });
  const time = h("span", { class: "u-time" }, "t = 0");
  const status = h("span", { class: "u-tstatus" });
  const spd = segmented({ options: speeds, value: o.speed ?? speeds[0].value, onChange: v => { speed = v; } });
  spd.el.classList.add("u-speed"); spd.el.title = "Steps per animation frame";
  const tag = o.replay ? h("span", { class: "u-replay-tag", title: "A precomputed trace, not computed live in your browser" }, "replay") : null;
  const el = h("div", { class: "u-transport" }, play, step, reset, h("div", { class: "u-scrub-wrap" }, scrub, h("div", { class: "u-tline" }, h("span", {}, time, tag), status)), speeds.length > 1 ? spd : null);
  let speed = spd.get(), playing = false, frames = [], pos = -1, onScreen = false, wantAuto = !!o.autoplay && !reducedMotion();

  const setPlayIcon = () => { play.innerHTML = playing ? ICON.pause : ICON.play; play.setAttribute("aria-label", playing ? "Pause" : "Play"); el.classList.toggle("playing", playing); };
  const showTime = f => { time.textContent = f ? fmtT(f.t) : ""; };
  const syncScrub = () => { scrub.max = Math.max(0, frames.length - 1); scrub.value = pos < 0 ? frames.length - 1 : pos; el.classList.toggle("scrubbed", pos >= 0); };
  const readoutDue = every(100);
  // lazy: while playing, the time and the scrubber follow at most every 100 ms (in the frames where the sections'
  // throttled views redraw too); always at once when the run stops or is recorded from outside the loop
  const record = (f, lazy = false) => {
    if (!f) return;
    frames.push(f);
    let thinned = false;
    if (frames.length > maxH) { frames = frames.filter((_, i) => i % 2 === 0 || i === frames.length - 1); thinned = true; }
    if (!lazy || thinned || readoutDue()) { stale = false; showTime(f); syncScrub(); } else stale = true;
  };
  let stale = false, dirty = false;
  const flush = () => { if (stale) { stale = false; showTime(frames[frames.length - 1]); syncScrub(); } };
  // a run that stops between frames (pause, step, held) redraws in full from its latest frame through onSeek, so
  // sections may throttle their views while playing; a run that ends with done draws its own final frame
  const settle = () => { flush(); if (dirty && pos < 0 && frames.length) { dirty = false; o.onSeek?.(frames[frames.length - 1], frames.length - 1); } };
  // manual: true when the step button asked for exactly one move (so a slow figure, e.g. Lloyd's algorithm, can
  // advance one move per click while it advances on its own clock when playing)
  const tick = (lazy = false, manual = false) => {
    const f = o.onTick(speed, { manual });
    if (f) { dirty = !f.done; record(f, lazy && !f.done); if (f.done) { pause(); status.textContent = f.doneLabel || "converged"; } }
  };
  const live = () => playing && onScreen && document.visibilityState === "visible";
  let held = false;
  const me = {
    live, tick: () => tick(true), px: 0, watch: null,
    setHeld(b) { if (b !== held) { held = b; el.classList.toggle("held", b); if (b) settle(); } },
  };
  const kick = () => { if (live()) trSchedule(); };
  const resumeFromScrub = () => {
    if (pos < 0) return;
    if (o.onRestore) { frames = frames.slice(0, pos + 1); o.onRestore(frames[pos]); }
    else if (frames.length) o.onSeek?.(frames[frames.length - 1], frames.length - 1);
    pos = -1; syncScrub();
  };
  function startPlay() { resumeFromScrub(); status.textContent = ""; playing = true; setPlayIcon(); kick(); }
  function pause() { playing = false; setPlayIcon(); me.setHeld(false); settle(); }
  play.addEventListener("click", () => (playing ? pause() : startPlay()));
  step.addEventListener("click", () => { pause(); resumeFromScrub(); status.textContent = ""; tick(false, true); settle(); });
  reset.addEventListener("click", () => api.reset());
  scrub.addEventListener("input", () => {
    // the slider may lag the history by up to 100 ms while playing: its end means the latest frame
    const i0 = +scrub.value, atEnd = i0 >= +scrub.max; dirty = false; pause();
    const i = atEnd ? frames.length - 1 : Math.min(i0, frames.length - 1); scrub.value = i;
    pos = i >= frames.length - 1 ? -1 : i;
    const f = frames[i]; if (f) { showTime(f); o.onSeek?.(f, i); }
    el.classList.toggle("scrubbed", pos >= 0);
  });
  const watch = o.watch || el;
  me.watch = watch;
  watch.addEventListener("keydown", e => {
    if (e.key === " " && !e.target.closest("input[type=text], input[type=number], select, textarea, button")) { e.preventDefault(); playing ? pause() : startPlay(); }
  });
  // the reader's last interaction picks which playing transport advances (see the comment above `transport`)
  const touched = () => { if (TR.last !== me) { TR.last = me; kick(); } };
  for (const t of new Set([watch, el])) for (const ev of ["pointerdown", "keydown", "focusin", "click"]) t.addEventListener(ev, touched, { capture: true, passive: true });
  const io = new IntersectionObserver(es => {
    const e = es[es.length - 1];
    onScreen = e.isIntersecting;
    me.px = onScreen ? e.intersectionRect.width * e.intersectionRect.height : 0;
    if (!onScreen) { me.setHeld(false); settle(); }   // leaves the screen mid-run: redraw in full from its latest frame
    if (onScreen && wantAuto) { wantAuto = false; startPlay(); }
    if (onScreen) kick();
  }, { threshold: TR_THRESHOLDS });
  io.observe(watch);
  TR.all.add(me);
  const onVis = () => { if (document.visibilityState !== "visible") settle(); kick(); };
  document.addEventListener("visibilitychange", onVis);

  const api = {
    el,
    play: startPlay, pause, toggle: () => (playing ? pause() : startPlay()), step: () => step.click(),
    get playing() { return playing; }, get frames() { return frames; }, get speed() { return speed; },
    setSpeed(v) { speed = v; spd.set(v); },
    // reset(): calls onReset() and starts a fresh history from the frame it returns. Keeps the play state.
    reset() { frames = []; pos = -1; dirty = false; stale = false; status.textContent = ""; const f = o.onReset?.(); if (f) { record(f); o.onSeek?.(f, 0); } else syncScrub(); },
    record, seek(i) { flush(); scrub.value = Math.max(0, Math.min(frames.length - 1, i)); scrub.dispatchEvent(new Event("input")); },
    // clearHistory(): keep only the latest frame (a new run continues from it); clearHistory({all: true}): empty it.
    clearHistory({ all = false } = {}) { frames = frames.length && !all ? [frames[frames.length - 1]] : []; pos = -1; if (all) showTime(null); syncScrub(); },
    setStatus(s) { status.textContent = s || ""; },
    destroy() {
      dirty = false; pause(); io.disconnect(); document.removeEventListener("visibilitychange", onVis);
      TR.all.delete(me); if (TR.last === me) TR.last = null; if (TR.active === me) TR.active = null;
    },
  };
  setPlayIcon();
  return put(api, o.parent);
}
const ICON = {
  play: '<svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><path d="M4.5 2.6v10.8L13 8z" fill="currentColor"/></svg>',
  pause: '<svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><rect x="3.5" y="2.8" width="3.2" height="10.4" rx=".8" fill="currentColor"/><rect x="9.3" y="2.8" width="3.2" height="10.4" rx=".8" fill="currentColor"/></svg>',
  step: '<svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><path d="M3 3.2v9.6L10 8z" fill="currentColor"/><rect x="11" y="3.2" width="2.2" height="9.6" rx=".6" fill="currentColor"/></svg>',
  reset: '<svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><path d="M3.2 8a4.8 4.8 0 1 0 1.5-3.5" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/><path d="M2.6 2.2v3.6h3.6" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>',
};

// ---------------------------------------------------------------- control panel (primary + "more" disclosure)
// controls({title?, primary: [comp|Node], advanced?: [comp|Node], advancedLabel?, open?, parent})
export function controls(o) {
  const body = h("div", { class: "u-ctl-body" });
  const el = h("div", { class: "u-controls" }, o.title ? h("div", { class: "u-ctl-title", html: o.title }) : null, body);
  const add = c => { body.append(c.el || c); return c; };
  (o.primary || []).forEach(add);
  let adv = null, advBody = null;
  const ensureAdv = () => {
    if (adv) return;
    advBody = h("div", { class: "u-ctl-body" });
    adv = h("details", { class: "u-adv" }, h("summary", { html: o.advancedLabel || "More controls" }), advBody);
    if (o.open) adv.open = true;
    el.append(adv);
  };
  const addAdvanced = c => { ensureAdv(); advBody.append(c.el || c); return c; };
  (o.advanced || []).forEach(addAdvanced);
  renderMath(el);
  return put({ el, add, addAdvanced }, o.parent);
}

// ---------------------------------------------------------------- stat tiles
// stats({items: [{key, label, unit?, fmt?, help?, role?}], cols?, parent}) -> {set(key, value, sub?), update({key: value})}
// role (optional) puts a role-coloured bar on the tile ("W", "M", ...), for a readout that belongs to that object.
export function stats(o) {
  const el = h("div", { class: "u-stats", style: o.cols ? { "--cols": o.cols } : null });
  const tiles = {};
  for (const it of o.items) {
    const v = h("span", { class: "u-stat-v" }, "–");
    const s = h("span", { class: "u-stat-sub" });
    const t = h("div", { class: "u-stat", title: it.help || "", "data-role": it.role || null },
      h("span", { class: "u-stat-k", html: it.label }), h("span", { class: "u-stat-row" }, v, it.unit ? h("span", { class: "u-unit", html: it.unit }) : null), s);
    tiles[it.key] = { v, sub: s, f: it.fmt || (x => (typeof x === "number" ? fmt(x) : String(x))) };
    el.append(t);
  }
  renderMath(el);
  const set = (key, value, subText) => { const t = tiles[key]; if (!t) return; t.v.textContent = value == null ? "–" : t.f(value); if (subText !== undefined) { t.sub.innerHTML = subText || ""; renderMath(t.sub); } };
  return put({ el, set, update(obj) { for (const k in obj) set(k, obj[k]); } }, o.parent);
}

// ---------------------------------------------------------------- legend and colour bar
// legend({items: [{label, color, shape: "dot"|"square"|"line"|"dash"|"band"|"ring"|"input"|"tile"|"cross", onHover?(on)}], title?, parent})
// Shapes follow the object grammar: "input" (outlined square) = an input x node, "ring" (outlined circle) = a neuron
// y node, "line" = an edge or a curve, "tile" = a rank-one tile; "dot" / "square" = filled marks (points, bars);
// "cross" = a measured failure or an excluded point.
export function legend(o) {
  const el = h("div", { class: "u-legend" }, o.title ? h("span", { class: "u-legend-title", html: o.title }) : null);
  const set = items => {
    el.querySelectorAll(".u-key").forEach(k => k.remove());
    for (const it of items) {
      const k = h("span", { class: "u-key" }, h("i", { class: `u-mk ${it.shape || "dot"}`, style: { "--sw": cssColor(it.color) } }), h("span", { html: it.label }));
      if (it.onHover) { k.addEventListener("pointerenter", () => it.onHover(true)); k.addEventListener("pointerleave", () => it.onHover(false)); k.classList.add("hov"); }
      el.append(k);
    }
    renderMath(el);
  };
  set(o.items || []);
  return put({ el, set }, o.parent);
}

// colorbar({map: "seq"|"ink"|"div"|"cyc", range: [lo, hi], label, ticks?: [values], fmt?, width?, parent}) -> {set({...})}
export function colorbar(o) {
  const bar = h("div", { class: "u-cbar-bar" });
  const ticks = h("div", { class: "u-cbar-ticks" });
  const lab = h("span", { class: "u-cbar-label" });
  const el = h("div", { class: "u-cbar", style: o.width ? { width: typeof o.width === "number" ? o.width + "px" : o.width } : null }, lab, bar, ticks);
  let st = { ...o };
  const set = (p = {}) => {
    st = { ...st, ...p };
    bar.style.background = gradientCss(st.map || "seq");
    lab.innerHTML = st.label || ""; renderMath(lab);
    const [lo, hi] = st.range || [0, 1], f = st.fmt || (x => fmt(x, 2));
    const tv = st.ticks || (st.map === "div" ? [lo, 0, hi] : [lo, hi]);
    ticks.replaceChildren(...tv.map(v => h("span", { style: { left: `${(v - lo) / ((hi - lo) || 1) * 100}%` } }, f(v))));
  };
  set();
  window.addEventListener("palettechange", () => set());
  return put({ el, set }, o.parent);
}

// ---------------------------------------------------------------- figure frame
// figure({title?, sub?, caption?, size: ""|"wide"|"bleed", card?: true, id?, parent}) -> {el, body, caption, setCaption(html)}
// Builds the same markup as the HTML pattern in DESIGN.md section 4, for figures whose caption depends on state.
export function figure(o) {
  const body = h("div", { class: "fig-body" });
  const cap = h("figcaption");
  const el = h("figure", { class: ["fig", o.size, o.card === false ? null : "card"].filter(Boolean).join(" "), id: o.id },
    o.title ? h("div", { class: "fig-title", html: o.title }) : null, o.sub ? h("div", { class: "fig-sub", html: o.sub }) : null, body, cap);
  const setCaption = html => { cap.innerHTML = html || ""; cap.hidden = !cap.innerHTML.trim(); renderMath(cap); };
  setCaption(o.caption);
  renderMath(el);
  return put({ el, body, caption: cap, setCaption }, o.parent);
}

// simLayout({parent, side?: px, sideFirst?: false}) -> {el, view, side, below, lead}
// Default: the big view left, controls and readouts right (side column default 300 px); stacks (view first)
// below 900 px of viewport. For interactive figures inside figure.fig.card.
// sideFirst: true is the figure's context rail (blueprint 3.3): the side column (sketch on top, then the equation
// box, then any controls) on the LEFT, `side` px wide (260 for the rail), while the figure's interior is at least
// 760 px wide (a container query on the layout, not the viewport); narrower, the rail becomes a block above the
// view. `lead` is an optional slot that sits at the top of the main column when wide and comes FIRST of all when
// narrow, before the rail: the hero puts its circuit drawing (its sketch) there so a phone reader meets the network
// before its equations. Empty slots take no space. The view's own tracks stay fluid.
export function simLayout(o = {}) {
  const view = h("div", { class: "sim-view" }), side = h("div", { class: "sim-side" }), below = h("div", { class: "sim-below" });
  if (!o.sideFirst) {
    const el = h("div", { class: "sim", style: o.side ? { "--side-w": o.side + "px" } : null }, view, side, below);
    return put({ el, view, side, below, lead: null }, o.parent);
  }
  const lead = h("div", { class: "sim-lead" });
  const grid = h("div", { class: "sim sim-rail" }, lead, side, view, below);
  const el = h("div", { class: "sim-wrap", style: { "--side-w": (o.side || 260) + "px" } }, grid);
  return put({ el, view, side, below, lead }, o.parent);
}

// ---------------------------------------------------------------- step chips (blueprint 3.5)
// steps({parent, items: [{id, label, text?}], value, onChange(id), onInvalid?(badId, fallbackId), next?: "next →"})
//   -> {el, set(id, {silent = true}), get(), ghost(slotEl, stepId, {reserve = false}), destroy()}
// A tablist of chips ("1 Network · 2 Inference · … · All"; the item with id "all" is unnumbered), arrow keys move,
// and under it p.step-line: the current step's sentence (items[i].text, may contain $TeX$) and a "next →" button.
// Clicking a chip, an arrow key or "next" calls onChange(id); the caller writes the URL (ctx.setParams) and shows
// the step. set(id) (default silent) updates chips and sentence without onChange: use it from ctx.onParams. An
// unknown id falls back to the first step and calls onInvalid(bad, first), so the caller can correct its key with
// {keepAnchor: true}. ghost(el, stepId): in a cumulative figure, el belongs to step stepId; while an earlier step is
// shown it takes no space and shows nothing, so the figure grows as steps are reached. Only with {reserve: true}
// does it keep its final size and show a one-line ghost label ("step 3 · learning", or the label alone for an
// unnumbered step such as "All") at figure widths >= 900 px (and no space below that). Steps never advance on scroll
// or a timer. At most five chips.
export function steps(o) {
  const items = o.items.slice(0, 5);
  const numOf = it => (it.id === "all" ? "" : String(items.filter(x => x.id !== "all").indexOf(it) + 1));
  const row = h("div", { class: "steps", role: "tablist", "aria-label": o.label || "Steps" });
  const text = h("span", { class: "step-text" });
  const nextBtn = h("button", { type: "button", class: "step-next", html: o.next || "next →" });
  const line = h("p", { class: "step-line", "aria-live": "polite" }, text, nextBtn);
  const el = h("div", { class: "u-steps" }, row, line);
  const ghosts = [];
  let cur = null;
  const btns = items.map((it, i) => {
    const n = numOf(it);
    const b = h("button", { type: "button", role: "tab", class: "step-chip", "data-step": it.id, "aria-selected": "false", tabindex: "-1" },
      n ? h("span", { class: "step-n", text: n }) : null, h("span", { class: "step-l", html: it.label }));
    b.addEventListener("click", () => go(i));
    b.addEventListener("keydown", e => {
      const k = e.key, j = k === "ArrowRight" || k === "ArrowDown" ? i + 1 : k === "ArrowLeft" || k === "ArrowUp" ? i - 1 : k === "Home" ? 0 : k === "End" ? items.length - 1 : null;
      if (j == null) return;
      e.preventDefault(); const t = Math.max(0, Math.min(items.length - 1, j)); go(t); btns[t].focus();
    });
    row.append(b); return b;
  });
  nextBtn.addEventListener("click", () => { const i = items.findIndex(x => x.id === cur); if (i < items.length - 1) go(i + 1); });
  function show(id) {
    cur = id;
    const i = items.findIndex(x => x.id === id), it = items[i];
    btns.forEach((b, k) => { const on = k === i; b.setAttribute("aria-selected", String(on)); b.tabIndex = on ? 0 : -1; });
    text.innerHTML = it.text || ""; renderMath(text);
    nextBtn.hidden = i >= items.length - 1;
    for (const g of ghosts) {
      const gi = items.findIndex(x => x.id === g.step), all = id === "all";
      const before = !all && gi > i;
      g.el.classList.toggle("step-ghost", before);
      g.el.classList.toggle("step-reserve", before && g.reserve);
      const n = numOf(items[gi]), lab = String(items[gi].label).replace(/<[^>]+>/g, "");
      if (before) g.el.dataset.ghost = n ? `step ${n} · ${lab.toLowerCase()}` : lab; else delete g.el.dataset.ghost;
    }
  }
  function go(i) { const it = items[i]; if (!it || it.id === cur) return; show(it.id); o.onChange?.(it.id); }
  function set(id, { silent = true } = {}) {
    let to = id;
    if (!items.some(x => x.id === id)) { to = items[0].id; o.onInvalid?.(id, to); }
    if (to === cur) return;
    show(to); if (!silent) o.onChange?.(to);
  }
  set(o.value ?? items[0].id);
  return put({ el, set, get: () => cur, line, ghost(slot, step, { reserve = false } = {}) { ghosts.push({ el: slot, step, reserve }); show(cur); }, destroy() { el.remove(); } }, o.parent);
}

// ---------------------------------------------------------------- scrolly: sticky figure + scrolling captions
// HTML (DESIGN.md section 4):  <div class="scrolly" id="..."><div class="scrolly-fig">…figure…</div>
//                                <div class="scrolly-steps"><div class="step">…</div>…</div></div>
// scrolly(el, {onStep(i, stepEl)}) marks the step crossing the middle of the viewport as .active and calls onStep
// when it changes (also once at start with step 0). Returns {get index, go(i) (scrolls to step i), destroy()}.
export function scrolly(el, o = {}) {
  const steps = [...el.querySelectorAll(".scrolly-steps > .step")];
  let idx = -1;
  const activate = i => {
    if (i === idx || i < 0) return; idx = i;
    steps.forEach((s, k) => s.classList.toggle("active", k === i));
    o.onStep?.(i, steps[i]);
  };
  const io = new IntersectionObserver(es => {
    for (const e of es) if (e.isIntersecting) activate(steps.indexOf(e.target));
  }, { rootMargin: "-48% 0px -48% 0px" });
  steps.forEach(s => io.observe(s));
  activate(0);
  return {
    get index() { return idx; },
    go(i) { steps[i]?.scrollIntoView({ block: "center", behavior: reducedMotion() ? "auto" : "smooth" }); },
    destroy() { io.disconnect(); },
  };
}

// ---------------------------------------------------------------- tabs
// tabs({ items: [{ id, label (html), panel (Element), thumb? (Element) }], value, onChange, label, parent }):
// a tab strip that shows one panel at a time, to keep a figure of several parallel examples short. Panels stay in
// the DOM (hidden), so anything inside them keeps its state. Arrow keys move between tabs (ARIA tabs pattern).
// Returns { el (the strip), get, set(id) }; set does not call onChange.
export function tabs(o) {
  const strip = h("div", { class: "u-tabs", role: "tablist", "aria-label": o.label || "" });
  let val = o.value ?? o.items[0].id;
  // a link that lands inside a panel (location.hash names it or an element in it) opens that panel
  const anchor = decodeURIComponent(location.hash.slice(1).split("?")[0] || "");
  const landed = anchor && o.items.find(it => it.panel.id === anchor || it.panel.querySelector(`[id="${anchor.replace(/"/g, "")}"]`));
  if (landed) val = landed.id;
  const btns = o.items.map((it, i) => {
    const pid = it.panel.id || (it.panel.id = nextId("tabpanel"));
    const b = h("button", { type: "button", role: "tab", class: "u-tab", id: nextId("tab"), "aria-controls": pid },
      it.thumb ? h("span", { class: "u-tab-th", "aria-hidden": "true" }, it.thumb) : null, h("span", { class: "u-tab-l", html: it.label }));
    it.panel.setAttribute("role", "tabpanel"); it.panel.setAttribute("aria-labelledby", b.id);
    it.panel._reveal = () => { if (val !== it.id) { set(it.id); o.onChange?.(val); } };   // main.js, on a link into it
    b.addEventListener("click", () => { if (val !== it.id) { set(it.id); o.onChange?.(val); } });
    b.addEventListener("keydown", e => {
      const d = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
      if (!d) return;
      e.preventDefault();
      const n = o.items[(i + d + o.items.length) % o.items.length];
      set(n.id); o.onChange?.(val); btns[o.items.indexOf(n)].focus();
    });
    strip.append(b); return b;
  });
  const set = id => {
    if (!o.items.some(it => it.id === id)) return;
    val = id;
    o.items.forEach((it, i) => { const on = it.id === id; btns[i].setAttribute("aria-selected", String(on)); btns[i].tabIndex = on ? 0 : -1; it.panel.hidden = !on; });
  };
  set(val);
  renderMath(strip);
  return put({ el: strip, get: () => val, set }, o.parent);
}
