// Section "intro" (WP1, blueprint 3 section 4 `intro`): what a matrix factorization is for, before any neuron.
// Figure 1 (intro-fig-template): a toy whose factors are exact. 16 images of 6 x 6 pixels, each the sum of two or
// three of six bars (three horizontal, three vertical) in amounts 0.5-1.0 (steps of 0.1, so the sums are exact as
// written), generated here from a fixed seed (no lab data). The factorization picture X = A Y on top; under it the
// images, the patterns and the sentence "this image = 0.8 × ▮ + 1.0 × ▬". One selection is shared by all of them;
// it opens on image 1. No layer panel (fixes round 3, C1): the layers are named in Details and the dropdown.
// Figure 2 (intro-fig-gallery): five gallery rows (js/entries.js) drawn from the lab's files, each solved by its
// textbook algorithm. Each row loads its own file; a failed one shows a Retry in its place.
import * as ui from "./ui.js";
import { factorPic, hidpi, sized } from "./charts.js";
import { P, lut } from "./palette.js";
import * as entries from "./entries.js";

// ---------------------------------------------------------------- the toy (figure 1)
const G = 6, NIMG = 16, SEED = 11;
// bars: 2 pixels thick. 0-2 horizontal (rows 0-1, 2-3, 4-5), 3-5 vertical (columns likewise)
const BARS = [0, 1, 2, 3, 4, 5].map(b => { const v = new Array(G * G).fill(0); for (let i = 0; i < G; i++) for (let j = 0; j < G; j++) if ((b < 3 ? i : j) >> 1 === b % 3) v[G * i + j] = 1; return v; });
function mulberry32(s) { return () => { s |= 0; s = s + 0x6D2B79F5 | 0; let t = Math.imul(s ^ s >>> 15, 1 | s); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
function makeToy() {
  const r = mulberry32(SEED), Y = BARS.map(() => new Array(NIMG).fill(0));
  for (let t = 0; t < NIMG; t++) {
    const n = r() < 0.5 ? 2 : 3, pick = new Set();
    pick.add(t % 6);                                   // every bar is used
    while (pick.size < n) pick.add(Math.floor(r() * 6));
    for (const b of pick) Y[b][t] = (5 + Math.floor(r() * 6)) / 10;   // 0.5 ... 1.0
  }
  const X = BARS[0].map((_, p) => Array.from({ length: NIMG }, (_, t) => +BARS.reduce((s, bar, b) => s + bar[p] * Y[b][t], 0).toFixed(1)));
  const A = BARS[0].map((_, p) => BARS.map(bar => bar[p]));
  return { X, A, Y };
}

// a small canvas thumbnail of a 6 x 6 image (seq map, one fixed range for all images and patterns)
function thumb(vals, size, range, cls) {
  const c = ui.h("canvas", { class: cls || "intro-th", "aria-hidden": "true" });
  const draw = () => {
    const ctx = hidpi(c, size, size), t = lut("seq"), off = document.createElement("canvas"); off.width = G; off.height = G;
    const oc = off.getContext("2d"), img = oc.createImageData(G, G);
    vals.forEach((v, p) => { const q = Math.max(0, Math.min(255, Math.round((v - range[0]) / (range[1] - range[0]) * 255))) * 4; img.data.set([t[q], t[q + 1], t[q + 2], 255], 4 * p); });
    oc.putImageData(img, 0, 0); ctx.imageSmoothingEnabled = false; ctx.drawImage(off, 0, 0, size, size);
    ctx.strokeStyle = P.line; ctx.strokeRect(.5, .5, size - 1, size - 1);
  };
  draw();
  return { el: c, draw };
}

function templateFigure(slot) {
  const { X, A, Y } = makeToy();
  const xmax = Math.max(...X.flat()), range = [0, xmax];
  const img = t => X.map(r => r[t]);
  const wrap = ui.h("div", { class: "intro-tpl-in" });
  const fpHost = ui.h("div", { class: "intro-fp" });
  const imgs = ui.h("div", { class: "intro-imgs", role: "group", "aria-label": "the 16 images" });
  const pats = ui.h("div", { class: "intro-pats", role: "group", "aria-label": "the 6 patterns" });
  const say = ui.h("p", { class: "intro-say", "aria-live": "polite" });
  const draws = [];
  const buttons = { sample: [], factor: [] };
  for (let t = 0; t < NIMG; t++) {
    const th = thumb(img(t), 34, range); draws.push(th.draw);
    const b = ui.h("button", { type: "button", class: "intro-pick", "aria-label": `image ${t + 1}`, onclick: () => choose({ sample: t }) }, th.el);
    b.addEventListener("pointerenter", () => choose({ sample: t })); b.addEventListener("focus", () => choose({ sample: t }));
    buttons.sample.push(b); imgs.append(b);
  }
  for (let a = 0; a < 6; a++) {
    const th = thumb(BARS[a], 34, range); draws.push(th.draw);
    const b = ui.h("button", { type: "button", class: "intro-pick", "aria-label": `pattern ${a + 1}`, onclick: () => choose({ factor: a }) }, th.el);
    b.addEventListener("pointerenter", () => choose({ factor: a })); b.addEventListener("focus", () => choose({ factor: a }));
    buttons.factor.push(b); pats.append(b);
  }
  const col = (title, role, body) => ui.h("div", { class: "intro-col" }, ui.h("div", { class: "intro-ct", "data-role": role, text: title }), body);
  wrap.append(fpHost, ui.h("div", { class: "intro-side" }, ui.h("div", { class: "intro-cols" }, col("16 images", "x", imgs), col("6 patterns", "W", pats)), say));
  slot.replaceChildren(wrap);

  const fp = factorPic(fpHost, {
    M: { values: X, label: "data X", sub: `${G * G} pixels × ${NIMG} images`, role: "x", map: "seq", range },
    L: { values: A, label: "patterns A", sub: `${G * G} × 6`, role: "W", map: "seq", range },
    R: { values: Y, label: "codes Y", sub: `6 × ${NIMG}`, role: "y", map: "seq", range: [0, 1] },
    op: "=", maxPx: 190, layer: false, onSelect: s => choose(s, false),
  });
  const mini = a => { const th = thumb(BARS[a], 16, range, "intro-inl"); return th.el; };
  function choose(s, push = true) {
    if (push) fp.select(s);
    buttons.sample.forEach((b, t) => b.classList.toggle("on", s?.sample === t));
    buttons.factor.forEach((b, a) => b.classList.toggle("on", s?.factor === a));
    if (s?.sample != null) {
      const t = s.sample, used = Y.map((r, a) => [a, r[t]]).filter(([, v]) => v > 0);
      const parts = [];
      used.forEach(([a, v], i) => { if (i) parts.push(" + "); parts.push(`${v.toFixed(1)} × `, mini(a)); });
      say.replaceChildren(`image ${t + 1} = `, ...parts);
    } else if (s?.factor != null) {
      const a = s.factor, n = Y[a].filter(v => v > 0).length;
      say.replaceChildren(`pattern ${a + 1} `, mini(a), ` is used by ${n} of the ${NIMG} images`);
    } else say.replaceChildren("");
  }
  window.addEventListener("palettechange", () => { draws.forEach(d => d()); choose(fp.selection, false); });
  fp.select({ sample: 0 }); choose({ sample: 0 }, false);
}

// ---------------------------------------------------------------- the gallery (figure 2)
// Row texts: the blueprint's sentences. FastICA is general ICA, run here on nonnegative sources (MATH.md 0.7).
const ROWS = {
  compression: { algorithm: "PCA", sentence: "Keep the few patterns that explain most of the variation; each sample becomes a short list of coordinates." },
  grouping: { algorithm: "k-means", sentence: "Each code is a single 1 among zeros, naming the sample's group; the patterns are the group centres." },
  parts: { algorithm: "NMF", sentence: "Nothing may be negative, so samples are built by adding patterns; on data like these the patterns come out as parts." },
  unmixing: { algorithm: "ICA (FastICA), on nonnegative sources", sentence: "Each recording mixes independent nonnegative sources; in these runs the codes recover them, up to order and scale." },
  dynamics: { algorithm: "CCA of past and future", sentence: "Pair each stretch of the movie's past with its future; the factors are the directions in which past and future are most correlated." },
};

async function gallery(slot, detailsEl, ctx) {
  const head = ui.h("div", { class: "en-head-row", "aria-hidden": "true" },
    ui.h("span", {}), ...["data", "the table", "what comes out", "what it means"].flatMap((s, i) => [ui.h("span", { class: "en-arrow", text: i ? "→" : "" }), ui.h("span", { class: "en-hcol", text: s })]));
  const list = ui.h("div", { class: "en-rows" }, head);
  slot.replaceChildren(list);
  const got = {};
  const writeDetails = () => {
    if (!detailsEl) return;
    const open = detailsEl.open;
    detailsEl.innerHTML = "<summary>Details</summary>" + entries.ORDER.filter(id => got[id]).map(id => `<p>${entries.details(got[id])}</p>`).join("") +
      "<p>Not drawn, for lack of data in the files: the mixing weights FastICA estimates (unmixing), the past and future directions of CCA, and the whitened past–future table itself (only its singular values, the canonical correlations, are stored). R² is for the cosine and sine of the ball's angle, in sample.</p><p>Drawing: each image or part on its own scale from 0 to its largest pixel; traces centred and scaled to unit variance (correlation ignores both); the first 150 samples of each signal and the first 60 images are shown, and scores use all the data. The movie plays at 8 frames a second, each noisy frame beside the same frame without noise. No circuit is used in this figure.</p>";
    detailsEl.open = open;
    ctx.renderMath(detailsEl);
  };
  const jobs = entries.ORDER.map(id => {
    const host = ui.h("div", { class: "en-slot" });
    list.append(host);
    host.addEventListener("entryload", writeDetails);
    return entries.attempt(host, id, e => { entries.row(host, e, { ...ROWS[id], name: NAME[id], id: ctx.idOf(`row-${id}`) }); got[id] = e; }, `the ${id} example`);
  });
  const hosts = [...list.querySelectorAll(":scope > .en-slot")];
  await Promise.all(jobs);
  writeDetails();
  // One application at a time (tabs), to keep the figure short; the field guide's links pick one ("gallery:show").
  const items = entries.ORDER.map((id, i) => ({ id, label: TAB[id] || id, panel: hosts[i] }));
  const t = ui.tabs({ items, label: "the five applications", value: ctx.param("g", "compression"), onChange: v => ctx.setParams({ g: v }, { keepAnchor: true }) });
  list.before(t.el);
  ctx.on("gallery:show", id => { t.set(id); ctx.setParams({ g: id }, { keepAnchor: true }); });
  ctx.onParams(p => t.set(p.g || "compression"));
}
const NAME = { compression: "Compressing", grouping: "Grouping", parts: "Finding parts", unmixing: "Unmixing", dynamics: "Predicting" };
const TAB = { compression: "Compressing · PCA", grouping: "Grouping · k-means", parts: "Finding parts · NMF", unmixing: "Unmixing · ICA", dynamics: "Predicting · CCA" };

export async function init(root, ctx) {
  templateFigure(ctx.slot("template"));
  await gallery(ctx.slot("gallery"), ctx.$("#intro-fig-gallery .fig-details"), ctx);
}
