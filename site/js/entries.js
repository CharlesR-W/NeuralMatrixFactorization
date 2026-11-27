// The gallery row and the cookbook card (blueprint 3, section 3.6; lead's notes 11-12), owned by WP1 and used by
// `intro` (rows: each application solved by its textbook algorithm) and `cookbook` (cards: the circuit's answer
// beside the textbook one). Both draw the lab's files in site/data/cookbook/ (schema: that folder's README.md).
//
//   import * as entries from "./entries.js";
//   const e = await entries.load("parts");          // one file through the adapter toEntry(); cached, shared;
//                                                    // a failed load is not cached
//   entries.attempt(el, id, render, what)            // loading line, render(e) on arrival, Retry on failure
//   entries.row(parent, e, { name, algorithm, sentence, id });       // a gallery row (five columns)
//   entries.card(parent, e, recipe);                                 // a cookbook card (recipe: sec_cookbook.js)
//   entries.details(e) -> HTML string: dataset, preprocessing, algorithm, from the file
//
// The adapter may rename and reshape but never invents: a required field the file lacks shows "not provided".
// Every picture is drawn from the file's arrays. What a factor looks like is drawn in the data's own terms: points
// (compression, grouping), images (parts), traces (unmixing), a movie and a loop (dynamics). Colours come from
// tokens at draw time; every canvas redraws on a theme change (through `sized`).
import * as ui from "./ui.js";
import { sized, hidpi } from "./charts.js";
import { P, lut, catColor, angleColor, withAlpha } from "./palette.js";
import { sketch } from "./sketch.js";
import { eqbox } from "./eqbox.js";

export const ORDER = ["compression", "grouping", "parts", "unmixing", "dynamics"];
const FILE = { compression: "pca", grouping: "clustering", parts: "nmf", unmixing: "ica", dynamics: "dynamics" };
const NP = "not provided";

// ---------------------------------------------------------------- loading and the adapter
// Each file loads on its own: a failure affects only its row or card, and is not cached (a retry fetches again).
// load(id, { retry: true }) drops the page's copy and bypasses the browser's HTTP cache, so a retry reaches the
// server even after a cacheable error response.
const cache = new Map();
const STRUCT = ["data", "reference", "scores", "circuit"];   // without these nothing can be drawn: a schema failure
export function load(id, { retry = false } = {}) {
  if (retry) cache.delete(id);
  if (!cache.has(id)) {
    const p = fetch(`data/cookbook/${FILE[id]}.json`, retry ? { cache: "reload" } : {}).then(r => {
      if (!r.ok) throw new Error(`data/cookbook/${FILE[id]}.json: HTTP ${r.status}`);
      return r.json();
    }).then(j => {
      const e = toEntry(j, id), bad = e.missing.filter(k => STRUCT.includes(k));
      if (bad.length) throw new Error(`data/cookbook/${FILE[id]}.json lacks ${bad.join(", ")}`);
      return e;
    });
    cache.set(id, p);
    p.catch(() => { if (cache.get(id) === p) cache.delete(id); });
  }
  return cache.get(id);
}
// attempt(el, id, render, what): a loading line in `el`, then render(entry) once the file arrives (render fills
// `el`); on failure to load, to validate or to render, a one-line message with a Retry button in `el` (a file that
// loaded but could not be drawn is evicted, so Retry fetches it again). Resolves to the entry, or null on failure.
export function attempt(el, id, render, what = "this example") {
  const go = (retry = false) => {
    el.classList.remove("en-failed");
    el.replaceChildren(ui.h("p", { class: "mute en-wait", text: `Loading ${what}…` }));
    const p = load(id, { retry });
    return p.then(e => { el.replaceChildren(); render(e); return e; }).catch(err => {
      console.warn(err);
      if (cache.get(id) === p) cache.delete(id);
      el.classList.add("en-failed");
      const btn = ui.h("button", { type: "button", class: "en-retry", text: "Retry" });
      btn.addEventListener("click", () => { go(true).then(e => { if (e) el.dispatchEvent(new CustomEvent("entryload", { detail: e })); }); });
      el.replaceChildren(ui.h("p", { class: "en-err", role: "alert" }, `Could not load ${what} (${FILE[id]}.json). `, btn));
      return null;
    });
  };
  return go();
}

// toEntry(json): the file as the page reads it. Renames only; `missing` lists required keys the file lacks.
const STATUS = { reproduced: "reproduced", one_extra_block: "extra", partly: "partly", not_reproduced: "not" };
export function toEntry(j, id = j.application) {
  const need = ["application", "algorithm", "status", "status_text", "caveat", "data", "reference", "scores"];
  const missing = need.filter(k => j[k] == null);
  if (!(j.circuit || j.stage2)) missing.push("circuit");
  if (missing.length) console.error(`cookbook/${FILE[id]}.json lacks: ${missing.join(", ")}`);
  return {
    id, file: `data/cookbook/${FILE[id]}.json`, task: j.application ?? NP, algorithm: j.algorithm ?? NP,
    status: STATUS[j.status] ?? NP, statusRaw: j.status, statusText: j.status_text ?? NP, caveat: j.caveat ?? NP,
    data: j.data ?? {}, reference: j.reference ?? {}, circuit: j.circuit ?? null, circuitRaw: j.circuit_raw ?? null,
    stage1: j.stage1 ?? null, stage2: j.stage2 ?? null, scores: j.scores ?? {}, generated: j.generated ?? {}, missing,
  };
}

// ---------------------------------------------------------------- small numeric helpers
const col = (M, j) => M.map(r => r[j]);
const absMax = (...arrs) => { let m = 0; for (const a of arrs) for (const v of a.flat ? a.flat() : a) if (Number.isFinite(v)) m = Math.max(m, Math.abs(v)); return m || 1; };
const transpose = M => M[0].map((_, j) => M.map(r => r[j]));
function permutations(n) { if (n <= 1) return [[0]]; const out = []; for (const p of permutations(n - 1)) for (let i = 0; i <= p.length; i++) out.push([...p.slice(0, i), n - 1, ...p.slice(i)]); return out; }
// relabel `lab` so that its groups overlap `ref`'s groups as much as possible (labels are arbitrary integers)
export function matchLabels(ref, lab, k) {
  const C = Array.from({ length: k }, () => new Array(k).fill(0));
  lab.forEach((l, i) => { if (l >= 0 && l < k && ref[i] >= 0 && ref[i] < k) C[l][ref[i]]++; });
  let best = null, bs = -1;
  for (const p of permutations(k)) { let s = 0; for (let l = 0; l < k; l++) s += C[l][p[l]]; if (s > bs) { bs = s; best = p; } }
  return lab.map(l => best[l]);
}
const standardise = y => { const n = y.length, m = y.reduce((a, b) => a + b, 0) / n, s = Math.sqrt(y.reduce((a, b) => a + (b - m) ** 2, 0) / n) || 1; return y.map(v => (v - m) / s); };

// ---------------------------------------------------------------- a canvas that fills its box and redraws itself
// viz(el, {height | height(W), draw(ctx, W, H, state), tip?: [head, rows] | fn}) -> {redraw(), destroy()}
function viz(el, o) {
  const c = ui.h("canvas", { class: "en-cv" }), box = ui.h("div", { class: "en-box" }, c);
  el.append(box);   // its own box, so two pictures side by side each measure their own width
  let ctx = null, W = 0, H = 0;
  const run = w => { W = Math.floor(o.maxW ? Math.min(o.maxW, w) : w); H = Math.round(typeof o.height === "function" ? o.height(W) : o.height); ctx = hidpi(c, W, H); paint(); };
  const paint = () => { if (!ctx) return; ctx.clearRect(0, 0, W, H); o.draw(ctx, W, H); };
  const s = sized(box, run);
  if (o.tip) {
    c.addEventListener("pointermove", ev => { const t = typeof o.tip === "function" ? o.tip() : o.tip; ui.showTip(ev.clientX, ev.clientY, ui.tipRows(t[0], t[1] || [])); });
    c.addEventListener("pointerleave", ui.hideTip);
  }
  return { redraw: paint, destroy() { s.disconnect(); box.remove(); }, get size() { return [W, H]; } };
}
// one matrix as pixels (no smoothing), on a map from tokens
function paintMatrix(ctx, x, y, w, hgt, R, C, get, map = "seq", range = null) {
  if (!R || !C) return;
  let lo = range?.[0], hi = range?.[1];
  if (lo == null) { lo = Infinity; hi = -Infinity; for (let i = 0; i < R; i++) for (let j = 0; j < C; j++) { const v = get(i, j); if (v < lo) lo = v; if (v > hi) hi = v; } if (map === "div") { const m = Math.max(Math.abs(lo), Math.abs(hi)) || 1; lo = -m; hi = m; } }
  const off = document.createElement("canvas"); off.width = C; off.height = R;
  const oc = off.getContext("2d"), img = oc.createImageData(C, R), d = img.data, t = lut(map), k = 255 / ((hi - lo) || 1);
  for (let i = 0, p = 0; i < R; i++) for (let j = 0; j < C; j++, p += 4) { const q = Math.max(0, Math.min(255, Math.round((get(i, j) - lo) * k))) * 4; d[p] = t[q]; d[p + 1] = t[q + 1]; d[p + 2] = t[q + 2]; d[p + 3] = 255; }
  oc.putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = false; ctx.drawImage(off, x, y, w, hgt);
  ctx.strokeStyle = P.line; ctx.lineWidth = 1; ctx.strokeRect(x + .5, y + .5, w - 1, hgt - 1);
}
// a g x g image given as a flat list (pixel = g row + column), scaled to its own largest value
function paintImage(ctx, x, y, size, vals, g, map = "seq", range = null) {
  const m = range || [0, Math.max(...vals) || 1];
  paintMatrix(ctx, x, y, size, size, g, g, (i, j) => vals[g * i + j], map, m);
}
const dot = (ctx, x, y, r, fill) => { ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI); ctx.fillStyle = fill; ctx.fill(); };
// a square plot box with equal units on both axes, centred on 0 with half-width m
const square = (W, H, m, pad = 6) => { const s = Math.min(W, H) - 2 * pad, ox = (W - s) / 2, oy = (H - s) / 2; return { X: v => ox + s / 2 + v / m * s / 2, Y: v => oy + s / 2 - v / m * s / 2, s, ox, oy }; };
function frame(ctx, W, H) { ctx.strokeStyle = P.line2; ctx.lineWidth = 1; ctx.strokeRect(.5, .5, W - 1, H - 1); }
function cross(ctx, x, y, r, color, w = 2.2) { ctx.strokeStyle = P.surface; ctx.lineWidth = w + 2.5; ctx.beginPath(); ctx.moveTo(x - r, y - r); ctx.lineTo(x + r, y + r); ctx.moveTo(x - r, y + r); ctx.lineTo(x + r, y - r); ctx.stroke(); ctx.strokeStyle = color; ctx.lineWidth = w; ctx.stroke(); }
// stacked traces: series = [{y: [...], color, band?, width?}], rows = how many lanes; each lane its own [lo, hi]
function paintTraces(ctx, W, H, lanes) {
  const n = lanes.length, gap = 4, lh = (H - gap * (n - 1)) / n;
  lanes.forEach((lane, r) => {
    const y0 = r * (lh + gap), all = lane.flatMap(s => s.y), lo = Math.min(...all), hi = Math.max(...all), sc = v => y0 + lh - 1 - (v - lo) / ((hi - lo) || 1) * (lh - 2);
    ctx.strokeStyle = P.line2; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(0, y0 + lh - .5); ctx.lineTo(W, y0 + lh - .5); ctx.stroke();
    for (const s of lane) {
      const N = s.y.length; ctx.beginPath();
      s.y.forEach((v, i) => { const x = i / (N - 1) * (W - 1); i ? ctx.lineTo(x, sc(v)) : ctx.moveTo(x, sc(v)); });
      // band: a wide pale line drawn under the others (the true source), visible where a thin line lies on it
      ctx.lineJoin = "round"; ctx.lineCap = "round";
      ctx.strokeStyle = s.band ? withAlpha(s.color, .38) : s.color; ctx.lineWidth = s.band ? 4.5 : (s.width ?? 1.2); ctx.stroke();
    }
  });
}

// ---------------------------------------------------------------- the movie player (dynamics)
// A small canvas playing the frames, paused by default (never autoplays, so reduced motion is respected), with
// play/pause and a frame slider. onFrame(j) lets linked panels mark the current frame's point.
const MOVIE_FPS = 8;   // playback speed only (the file gives no frame rate)
// The noisy frame (what the circuit sees) with the same frame without noise, small, beside it, so the ball is visible.
function movie(el, e, { size = 96, onFrame } = {}) {
  const F = e.data.frames, Cl = e.data.clean, g = e.data.g, T = F[0].length;
  const range = [-0.7, 1.2];
  const box = ui.h("div", { class: "en-movie" });
  const cvHost = ui.h("div", { class: "en-movie-cv" });
  const clHost = Cl ? ui.h("div", { class: "en-movie-cl" }) : null;
  let j = 0, playing = false, acc = 0, loop = null;
  const btn = ui.h("button", { type: "button", class: "en-play", "aria-label": "play the movie", text: "▶" });
  const sl = ui.h("input", { type: "range", min: 0, max: T - 1, step: 1, value: 0, "aria-label": "movie frame", class: "en-slider" });
  const lab = ui.h("span", { class: "en-fr", text: `frame 1 of ${T}` });
  box.append(ui.h("div", { class: "en-movie-pair", style: { maxWidth: `${Math.round(size * 1.5) + 8}px` } },
    ui.h("div", { class: "en-movie-f" }, cvHost, ui.h("span", { class: "en-fr", text: "as seen" })),
    clHost ? ui.h("div", { class: "en-movie-f" }, clHost, ui.h("span", { class: "en-fr", text: "no noise" })) : null),
  ui.h("div", { class: "en-movie-ctl" }, btn, sl), lab);
  el.append(box);
  const v = viz(cvHost, { height: W => W, maxW: size, draw: (ctx, W) => paintImage(ctx, 0, 0, W, col(F, j), g, "seq", range),
    tip: () => ["the movie, with its pixel noise", [{ name: "frame", value: `${j + 1} of ${T}` }, { name: "pixels", value: `${g} × ${g}` }]] });
  const vc = clHost ? viz(clHost, { height: W => W, maxW: Math.round(size / 2), draw: (ctx, W) => paintImage(ctx, 0, 0, W, col(Cl, j), g, "seq", [0, 1]),
    tip: () => ["the same frame without noise", [{ name: "frame", value: `${j + 1} of ${T}` }]] }) : null;
  const show = k => { j = (k + T) % T; v.redraw(); vc?.redraw(); sl.value = j; lab.textContent = `frame ${j + 1} of ${T}`; onFrame?.(j); };
  const set = on => {
    playing = on; btn.textContent = on ? "❚❚" : "▶"; btn.setAttribute("aria-label", on ? "pause the movie" : "play the movie");
    if (on && !loop) loop = ui.animate(box, dt => { acc += dt; if (acc >= 1 / MOVIE_FPS) { acc = 0; show(j + 1); } });
    if (!on && loop) { loop.stop(); loop = null; }
  };
  btn.addEventListener("click", () => set(!playing));
  sl.addEventListener("input", () => { set(false); show(+sl.value); });
  return { get frame() { return j; }, pause: () => set(false), destroy() { set(false); v.destroy(); vc?.destroy(); } };
}
// the phase index of movie frame j (data.phase[i] belongs to frame first_past_frame + i), or -1
const phaseIndex = (e, j) => { const i = j - (e.data.first_past_frame ?? 0); return i >= 0 && i < (e.data.phase?.length ?? 0) ? i : -1; };

// ---------------------------------------------------------------- what each application draws
// Each returns drawing functions on a host element; `opts` carries a shared state where panels are linked.
function cloud3(ctx, W, H, X, { arrows = null, faint = false } = {}) {
  const az = -0.65, el = 0.42, ca = Math.cos(az), sa = Math.sin(az), ce = Math.cos(el), se = Math.sin(el);
  const pr = (x, y, z) => [ca * x - sa * y, se * (sa * x + ca * y) + ce * z];
  const pts = X[0].map((_, t) => pr(X[0][t], X[1][t], X[2][t]));
  const m = Math.max(...pts.map(p => Math.max(Math.abs(p[0]), Math.abs(p[1])))) * 1.05, b = square(W, H, m);
  frame(ctx, W, H);
  const pc = withAlpha(P.mute, faint ? .35 : .7);
  for (const [u, w] of pts) dot(ctx, b.X(u), b.Y(w), 1.5, pc);
  if (arrows) for (const a of arrows) {
    const [u, w] = pr(...a), x0 = b.X(0), y0 = b.Y(0), x1 = b.X(u), y1 = b.Y(w), ang = Math.atan2(y1 - y0, x1 - x0);
    ctx.strokeStyle = P.role.W; ctx.fillStyle = P.role.W; ctx.lineWidth = 2.2; ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x1 - 7 * Math.cos(ang - .45), y1 - 7 * Math.sin(ang - .45)); ctx.lineTo(x1 - 7 * Math.cos(ang + .45), y1 - 7 * Math.sin(ang + .45)); ctx.closePath(); ctx.fill();
  }
}
function scatter2(ctx, W, H, xs, ys, color, { m = null, r = 1.7, marks = null, hi = -1 } = {}) {
  const mm = m ?? absMax(xs, ys) * 1.08, b = square(W, H, mm);
  frame(ctx, W, H);
  for (let i = 0; i < xs.length; i++) dot(ctx, b.X(xs[i]), b.Y(ys[i]), r, color(i));
  if (marks) marks.forEach(([x, y, c]) => cross(ctx, b.X(x), b.Y(y), 4.5, c));
  if (hi >= 0) { ctx.strokeStyle = P.fg; ctx.lineWidth = 1.8; ctx.beginPath(); ctx.arc(b.X(xs[hi]), b.Y(ys[hi]), 5, 0, 2 * Math.PI); ctx.stroke(); }
}
const pcaAngleColors = e => { const S = e.reference.scores; return S[0].map((_, t) => angleColor(Math.atan2(S[1][t], S[0][t]) + Math.PI)); };
const phaseColors = e => e.data.phase.map(p => angleColor(((p % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI)));

// The gallery row's four cells per application: [data, table, factors, meaning], each {label, sub, role, mount(host)}
const CELLS = {
  compression(e) {
    const X = e.data.X, [d, T] = [X.length, X[0].length], comp = e.reference.components, va = e.reference.variances || [];
    const lams = e.data.lams || [], tot = lams.reduce((a, b) => a + b, 0), kept = lams.slice(0, comp.length).reduce((a, b) => a + b, 0);
    const S = e.reference.scores, cols = pcaAngleColors(e);
    return [
      { label: `${T} points in ${d}-d`, role: "x", mount: h => viz(h, { height: 100, maxW: 140, draw: (c, W, H) => cloud3(c, W, H, X), tip: ["data", [{ name: "points", value: T }, { name: "coordinates", value: d }]] }) },
      { label: "coordinates × points", role: "x", mount: h => viz(h, { height: 3 * 11, maxW: 140, draw: (c, W, H) => paintMatrix(c, 0, 0, W, H, d, T, (i, j) => X[i][j], "div"), tip: ["the table X", [{ name: "rows", value: `${d} coordinates` }, { name: "columns", value: `${T} points` }]] }) },
      { label: "2 directions; 2 coordinates each", role: "W", pair: true,
        mount: h => [viz(h, { height: 100, maxW: 100, draw: (c, W, H) => cloud3(c, W, H, X, { arrows: comp.map((v, a) => v.map(x => x * Math.sqrt(va[a] || 1) * 2)), faint: true }), tip: ["patterns: PCA's two directions", [{ name: "drawn", value: "arrows, length 2 sd" }]] }),
          viz(h, { height: 100, maxW: 100, draw: (c, W, H) => scatter2(c, W, H, S[0], S[1], i => cols[i]), tip: ["codes: 2 coordinates per point", [{ name: "colour", value: "angle in the plane" }]] })] },
      { label: `2 numbers keep ${Math.round(100 * kept / (tot || 1))}% of the spread`, role: "y", mount: h => viz(h, { height: 90, maxW: 130, draw: (c, W, H) => {
        const bw = (W - 20) / lams.length, mx = Math.max(...lams);
        lams.forEach((v, i) => { const bh = (H - 22) * v / mx; c.fillStyle = i < comp.length ? P.ink2 : P.mute2; c.fillRect(10 + i * bw + 4, H - 16 - bh, bw - 8, Math.max(1, bh)); c.fillStyle = P.mute; c.font = "10.5px Inter, sans-serif"; c.textAlign = "center"; c.fillText(String(v), 10 + (i + .5) * bw, H - 4); });
      }, tip: ["variance along each direction", lams.map((v, i) => ({ name: `direction ${i + 1}`, value: v }))] }) },
    ];
  },
  grouping(e) {
    const Pt = e.data.P, T = Pt[0].length, lab = e.reference.labels, k = e.reference.centres[0].length, C = e.reference.centres;
    const order = [...lab.keys()].sort((a, b) => lab[a] - lab[b] || a - b);
    const grey = () => withAlpha(P.mute, .6), m = absMax(Pt[0], Pt[1]) * 1.08;
    return [
      { label: `${T} points`, role: "x", mount: h => viz(h, { height: 100, maxW: 140, draw: (c, W, H) => scatter2(c, W, H, Pt[0], Pt[1], grey, { m }), tip: ["data", [{ name: "points", value: T }]] }) },
      { label: "coordinates × points", role: "x", mount: h => viz(h, { height: 2 * 12, maxW: 140, draw: (c, W, H) => paintMatrix(c, 0, 0, W, H, 2, T, (i, j) => Pt[i][order[j]], "div"), tip: ["the table X", [{ name: "columns", value: "points, sorted by group" }]] }) },
      { label: `${k} centres; one-hot codes`, role: "W", pair: true,
        mount: h => [viz(h, { height: 100, maxW: 100, draw: (c, W, H) => scatter2(c, W, H, Pt[0], Pt[1], () => withAlpha(P.mute, .3), { m, marks: C[0].map((x, a) => [x, C[1][a], catColor(a)]) }), tip: ["patterns: the group centres", []] }),
          viz(h, { height: k * 8, maxW: 112, draw: (c, W, H) => paintMatrix(c, 0, 0, W, H, k, T, (a, j) => (lab[order[j]] === a ? 1 : 0), "seq", [0, 1]), tip: ["codes Y", [{ name: "rows", value: `${k} groups` }, { name: "columns", value: "points, sorted by group" }]] })] },
      { label: "groups", role: "y", mount: h => viz(h, { height: 100, maxW: 130, draw: (c, W, H) => scatter2(c, W, H, Pt[0], Pt[1], i => catColor(lab[i]), { m }), tip: ["k-means' groups", []] }) },
    ];
  },
  parts(e) {
    const I = e.data.images, g = e.data.size, Hr = e.reference.H, comp = e.reference.components, K = comp.length, T = I.length;
    // an image built from one horizontal and one vertical part, by the support of NMF's codes
    const supp = t => Hr.map((r, a) => (r[t] > 1e-6 ? a : -1)).filter(a => a >= 0);
    const t0 = [...Array(T).keys()].find(t => { const s = supp(t); return s.length === 2 && s[0] < K / 2 && s[1] >= K / 2; }) ?? 0;
    return [
      { label: `${T} images`, role: "x", mount: h => viz(h, { height: W => (W - 3 * 4) / 4 * 2 + 4, maxW: 132, draw: (c, W) => { const s = (W - 12) / 4; for (let t = 0; t < 8; t++) paintImage(c, (t % 4) * (s + 4), Math.floor(t / 4) * (s + 4), s, I[t], g); }, tip: ["data: the first 8 images", []] }) },
      { label: "pixels × images", role: "x", mount: h => viz(h, { height: 58, maxW: 140, draw: (c, W, H) => paintMatrix(c, 0, 0, W, H, g * g, T, (i, j) => I[j][i], "seq"), tip: ["the table X", [{ name: "rows", value: `${g * g} pixels` }, { name: "columns", value: `${T} images` }]] }) },
      { label: `${K} parts; their amounts`, role: "W", pair: true,
        mount: h => [viz(h, { height: W => (W - 16) / 5 * 2 + 4, maxW: 120, draw: (c, W) => { const s = (W - 16) / 5; comp.forEach((v, a) => paintImage(c, (a % 5) * (s + 4), Math.floor(a / 5) * (s + 4), s, v, g)); }, tip: ["patterns: NMF's parts", [{ name: "scale", value: "each to its largest pixel" }]] }),
          viz(h, { height: 34, maxW: 120, draw: (c, W, H) => paintMatrix(c, 0, 0, W, H, K, T, (a, t) => Hr[a][t], "seq"), tip: ["codes: how much of each part", [{ name: "rows", value: `${K} parts` }, { name: "columns", value: `${T} images` }]] })] },
      { label: "bars used", role: "y", mount: h => viz(h, { height: 40, maxW: 140, draw: (c, W, H) => {
        const s = 30, ps = supp(t0), y = 5; paintImage(c, 0, y, s, I[t0], g);
        c.fillStyle = P.ink2; c.font = "15px Inter, sans-serif"; c.textAlign = "center"; c.textBaseline = "middle";
        let x = s + 4; c.fillText("→", x + 7, y + s / 2); x += 16;   // the parts its codes use, not a weighted sum
        ps.forEach((a, i) => { if (i) x += 4; paintImage(c, x, y, s, comp[a], g); x += s + 2; });
      }, tip: [`image ${t0 + 1}`, [{ name: "parts used (NMF)", value: supp(t0).map(a => a + 1).join(" and ") }]] }) },
    ];
  },
  unmixing(e) {
    const X = e.data.X, S = e.data.S, Y = e.reference.Y, n = 150, cut = a => a.slice(0, n), names = e.data.names || [];
    const ink = () => P.ink2;
    return [
      { label: `${X.length} recordings`, role: "x", mount: h => viz(h, { height: 100, maxW: 150, draw: (c, W, H) => paintTraces(c, W, H, X.map(r => [{ y: cut(r), color: ink() }])), tip: ["data: the mixtures", [{ name: "shown", value: `first ${n} samples` }]] }) },
      { label: "recordings × times", role: "x", mount: h => viz(h, { height: 3 * 11, maxW: 140, draw: (c, W, H) => paintMatrix(c, 0, 0, W, H, X.length, X[0].length, (i, j) => X[i][j], "seq"), tip: ["the table X", []] }) },
      { label: `${Y.length} codes over time`, role: "y", mount: h => viz(h, { height: 100, maxW: 230, draw: (c, W, H) => paintTraces(c, W, H, Y.map(r => [{ y: cut(standardise(r)), color: ink() }])), tip: ["codes: FastICA's outputs", [{ name: "shown", value: `first ${n} samples, unit variance` }]] }) },
      { label: "codes on the true sources (pale)", role: "y", mount: h => viz(h, { height: 100, maxW: 140, draw: (c, W, H) => paintTraces(c, W, H, S.map((r, i) => [{ y: cut(standardise(r)), color: P.role.y, band: true }, { y: cut(standardise(Y[i])), color: P.ink2, width: .9 }])), tip: ["the true sources (pale, wide) under the codes", (e.reference.corr || []).map((r, i) => ({ name: names[i] || `source ${i + 1}`, value: `r = ${(+r).toFixed(4)}` }))] }) },
    ];
  },
  dynamics(e, shared) {
    const V = e.reference.past_variates, cols = phaseColors(e), rho = e.reference.canonical_corrs || [], r2 = e.reference.r2 || [];
    const loops = [];
    const redrawLoops = () => loops.forEach(l => l.redraw());
    return [
      { label: "a ball circling, noisy", role: "x", mount: h => movie(h, e, { size: 72, onFrame: j => { shared.frame = j; redrawLoops(); } }) },
      { label: "past × future, whitened", sub: "its singular values", role: "x", mount: h => viz(h, { height: 64, maxW: 120, draw: (c, W, H) => {
        const bw = (W - 4) / rho.length; rho.forEach((v, i) => { const bh = (H - 6) * v; c.fillStyle = i < 2 ? P.ink2 : P.mute2; c.fillRect(2 + i * bw + 2, H - bh, bw - 4, bh); });
        c.strokeStyle = P.line; c.beginPath(); c.moveTo(0, H - .5); c.lineTo(W, H - .5); c.stroke();
      }, tip: ["canonical correlations", rho.map((v, i) => ({ name: `pair ${i + 1}`, value: v }))] }) },
      { label: "2 codes over time", role: "y", mount: h => { const l = viz(h, { height: 100, maxW: 100, draw: (c, W, H) => scatter2(c, W, H, V[0], V[1], i => cols[i], { r: 1.5, hi: phaseIndex(e, shared.frame ?? -1) }), tip: ["codes: the two past canonical variates", [{ name: "colour", value: "the ball's angle" }]] }); loops.push(l); return l; } },
      { label: "the ball's angle", sub: `R² ${r2.map(v => v.toFixed(2)).join(", ")}`, role: "y", mount: h => { const l = viz(h, { height: 76, maxW: 130, draw: (c, W, H) => {
        const cx = H / 2 + 6, cy = H / 2, R = H / 2 - 8;
        for (let a = 0; a < 48; a++) { const t0 = a / 48 * 2 * Math.PI, t1 = (a + 1.15) / 48 * 2 * Math.PI; c.strokeStyle = angleColor(t0); c.lineWidth = 6; c.beginPath(); c.arc(cx, cy, R, -t0, -t1, true); c.stroke(); }
        const i = phaseIndex(e, shared.frame ?? -1);
        if (i >= 0) { const p = e.data.phase[i]; dot(c, cx + R * Math.cos(p), cy - R * Math.sin(p), 4.5, P.fg); }
      }, tip: ["colour key: the ball's angle on its circle", []] }); loops.push(l); return l; } },
    ];
  },
};

// ---------------------------------------------------------------- the gallery row
export function row(parent, e, t) {
  const el = ui.h("div", { class: "en-row", id: t.id || null, "data-entry": e.id });
  const name = ui.h("div", { class: "en-name" },
    ui.h("div", { class: "en-task", text: t.name || e.task }),
    ui.h("div", { class: "en-alg", html: t.algorithm || e.algorithm }),
    ui.h("p", { class: "en-sent", html: t.sentence || "" }));
  el.append(name);
  const shared = {};
  const cells = CELLS[e.id](e, shared), comps = [];
  const kinds = ["data", "table", "factors", "meaning"];
  cells.forEach((c, i) => {
    const host = ui.h("div", { class: "en-viz" + (c.pair ? " en-pair" : "") });
    const cell = ui.h("div", { class: `en-cell en-${kinds[i]}`, "data-role": c.role || null },
      ui.h("i", { class: "en-rule", "data-role": c.role || null }), host,
      ui.h("div", { class: "en-lab", html: c.label }), c.sub ? ui.h("div", { class: "en-sub", html: c.sub }) : null);
    el.append(ui.h("span", { class: "en-arrow", "aria-hidden": "true", text: "→" }), cell);
    comps.push(c.mount(host));
  });
  parent.append(el);
  return { el, destroy() { comps.flat().forEach(c => c?.destroy?.()); el.remove(); } };
}

// ---------------------------------------------------------------- the cookbook card's two (or three) panels
// One renderer for the textbook and circuit panels of each card; points share one scale per card, images and traces
// are each scaled on their own.
const PANELS = {
  compression(e) {
    const A = e.reference.scores, B = e.circuit.Y, cols = pcaAngleColors(e), m = absMax(A[0], A[1], B[0], B[1]) * 1.06;
    const p = (M, tip) => h => viz(h, { height: W => W, maxW: 150, draw: (c, W, H) => scatter2(c, W, H, M[0], M[1], i => cols[i], { m }), tip });
    return [{ label: "PCA coordinates", mount: p(A, ["textbook: PCA's two coordinates", [{ name: "colour", value: "each point's angle in PCA's plane" }]]) },
      { label: "the circuit's two outputs", mount: p(B, ["circuit: its two outputs y", [{ name: "colour", value: "the same point's colour as in PCA" }]]) }];
  },
  grouping(e) {
    const Pt = e.data.P, ref = e.reference.labels, k = e.reference.centres[0].length, m = absMax(Pt[0], Pt[1]) * 1.08;
    const a1 = matchLabels(ref, e.circuit.assign, k), a0 = matchLabels(ref, e.circuitRaw.assign, k);
    const p = (lab, tip) => h => viz(h, { height: W => W, maxW: 150, draw: (c, W, H) => scatter2(c, W, H, Pt[0], Pt[1], i => catColor(lab[i]), { m, r: 1.5 }), tip });
    return [{ label: "k-means", mount: p(ref, ["textbook: k-means' groups", []]) },
      { label: "circuit, place code", mount: p(a1, ["circuit fed the place code", [{ name: "group", value: "most active neuron" }]]) },
      { label: "circuit, raw coordinates", mount: p(a0, ["circuit fed the raw coordinates", [{ name: "group", value: "most active neuron" }]]) }];
  },
  parts(e) {
    const g = e.data.size, A = e.reference.components, W0 = e.circuit.W;
    const p = (M, tip) => h => viz(h, { height: W => (W - 16) / 5 * 2 + 4, maxW: 150, draw: (c, W) => { const s = (W - 16) / 5; M.forEach((v, a) => paintImage(c, (a % 5) * (s + 4), Math.floor(a / 5) * (s + 4), s, v, g)); }, tip });
    return [{ label: "NMF's parts", mount: p(A, ["textbook: NMF's 10 parts", [{ name: "scale", value: "each to its largest pixel" }]]) },
      { label: "the circuit's weights", mount: p(W0, ["circuit: each neuron's weights W", [{ name: "order", value: "neuron matched to bar" }, { name: "scale", value: "each to its largest weight" }]]) }];
  },
  unmixing(e) {
    const S = e.data.S, n = 150, cut = a => a.slice(0, n);
    const p = (Y, tip) => h => viz(h, { height: 96, draw: (c, W, H) => paintTraces(c, W, H, Y.map((r, i) => [{ y: cut(standardise(S[i])), color: P.role.y, band: true }, { y: cut(standardise(r)), color: P.ink2, width: 1.1 }])), tip });
    return [{ label: "FastICA", mount: p(e.reference.Y, ["textbook: FastICA's outputs on the true sources (pale)", []]) },
      { label: "circuit, stage 2", mount: p(e.stage2.Y, ["circuit: stage 2's outputs on the true sources (pale)", []]) }];
  },
  dynamics(e) {
    const shared = { frame: -1 }, A = e.reference.past_variates, B = e.circuit.Y_in_reference_basis, cols = phaseColors(e), m = absMax(A[0], A[1], B[0], B[1]) * 1.06, loops = [];
    const p = (M, tip) => h => { const l = viz(h, { height: W => W, maxW: 140, draw: (c, W, H) => scatter2(c, W, H, M[0], M[1], i => cols[i], { m, r: 1.3, hi: phaseIndex(e, shared.frame) }), tip }); loops.push(l); return l; };
    return [{ label: "the movie", mount: h => movie(h, e, { size: 96, onFrame: j => { shared.frame = j; loops.forEach(l => l.redraw()); } }) },
      { label: "CCA, 2 past variates", mount: p(A, ["textbook: CCA's two past variates", [{ name: "colour", value: "the ball's angle" }]]) },
      { label: "circuit's 2 outputs", mount: p(B, ["circuit: the PCA block's outputs", [{ name: "basis", value: "mapped to CCA's by a 2 × 2 least-squares map" }, { name: "colour", value: "the ball's angle" }]]) }];
  },
};

// ---------------------------------------------------------------- the cookbook card
// recipe: {name, badge, stages, edges?, eq: [per stage: null | {settings} | {tex}], learn, compute, key?, result,
//          details (HTML: criterion, counts, controls, caveat), wide?}
// The card is the verdict, the wiring, the two lines, the answers side by side and one result line; the criterion
// and every count are one click away in its own Details.
export function card(parent, e, rc, { id } = {}) {
  const el = parent.querySelector?.(`#${id}`) || ui.h("article", { id: id || null });
  el.className = `en-card${rc.wide ? " en-wide" : ""}`;
  el.replaceChildren();
  const comps = [];
  el.append(ui.h("div", { class: "en-head" },
    ui.h("div", { class: "en-cname", html: rc.name }), ui.h("div", { class: "en-ctask", text: e.task }),
    ui.h("div", { class: "en-status", html: rc.badge })));
  // the wiring: one block per stage, the circuit stages with their settings and one compact equation line
  const wire = ui.h("div", { class: "en-wire sk-host" });
  el.append(wire);
  const sk = sketch(wire, { kind: "pipe", stages: rc.stages, edges: rc.edges || [] });
  sk.slots.forEach((slot, i) => {
    const q = rc.eq?.[i];
    if (!slot || !q) return;
    if (q.settings) comps.push(eqbox(slot, { mode: "compact", state: { settings: q.settings } }));
    else if (q.tex) { slot.append(ui.h("div", { class: "eqbox en-eq-own", html: q.tex })); ui.renderMath(slot); }
  });
  comps.push(sk);
  el.append(ui.h("dl", { class: "en-lines" },
    ui.h("dt", { text: "synapses learn" }), ui.h("dd", { html: rc.learn }),
    ui.h("dt", { text: "activity computes" }), ui.h("dd", { html: rc.compute })));
  // the answers, side by side
  const panels = ui.h("div", { class: "en-panels" });
  for (const pn of PANELS[e.id](e)) {
    const host = ui.h("div", { class: "en-viz" });
    panels.append(ui.h("div", { class: "en-panel" }, ui.h("div", { class: "en-plab", text: pn.label }), host));
    comps.push(pn.mount(host));
  }
  el.append(panels);
  if (rc.key) el.append(ui.h("p", { class: "en-key", html: rc.key }));
  el.append(ui.h("p", { class: "en-result", html: rc.result }));
  el.append(ui.h("details", { class: "en-det" }, ui.h("summary", { text: "Details" }), ui.h("div", { class: "en-det-b", html: rc.details })));
  ui.renderMath(el);
  if (!el.isConnected) parent.append(el);
  return { el, destroy() { comps.flat().forEach(c => c?.destroy?.()); } };
}

// ---------------------------------------------------------------- Details text, from the file
export function details(e) {
  const alg = e.reference.algorithm ? `<code>${e.reference.algorithm}</code>` : NP;
  return `<b>${e.task}</b>: ${e.data.note || NP}. Textbook: ${alg}. File <code>${e.file}</code>.`;
}
