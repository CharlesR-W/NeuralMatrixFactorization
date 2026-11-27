// Section "intro" (Introduction). Contract: DESIGN.md section 2.
// The schematic: one circuit with three dials. Each dial row reads  brain meaning — dial — circuit part — factorization
// meaning; hovering a row lights its parts, clicking a dial turns it. Underneath, the three outputs (f-I curve,
// learning rules, receptive fields) follow the settings; the receptive-field line names what the validated state of
// the preset grid (data/presets.json) learns, or gives the grid's reason when the combination is not offered.
import * as ui from "./ui.js";
import { svgEl, sized } from "./charts.js";
import { P } from "./palette.js";
import { DIALS } from "./sections.js";

// Rows top to bottom follow the circuit: lateral weights (top), neurons, inputs (bottom).
//   level: the row's height in the circuit (3 = M on top, 1 = x at the bottom), for the drawing only
//   n:     the dial's number from sections.js DIALS (1, 2, 3 top to bottom), for the badge, labels and grid areas
// The row's hover group is its URL key (data-row="p|c|m"); data-dial is the shell's badge attribute.
const ROWS = [
  {
    id: "p", key: "penalty", level: 3, role: "M", part: "M",
    brain: "Homeostatic terms of the plasticity rule", fact: "The regularizer or normalization",
    settings: [
      { id: "decay", label: "decay", brain: "Lateral weights decay towards zero as they learn.", fact: "A quadratic penalty on $M$: fit $Y^\\top Y$ to the matrix.", grid: "decay", g: "M" },
      { id: "whiten", label: "whitening", brain: "The lateral rule compares output co-activity with a fixed target.", fact: "The saddle imposes $\\langle yy^\\top\\rangle \\preceq I$; for linear neurons on an unshifted matrix the positive retained modes saturate it at the optimum.", grid: "whiten", g: "I" },
      { id: "power", label: "p = 1.5", brain: "Decay through a matrix power of $M$ (not a local rule).", fact: "Penalty $\\propto\\operatorname{tr}M^p$; for linear neurons on an unshifted matrix, at unit gains, the principal output spectrum is $\\sigma^{p-1}$.", grid: "p=1.5", g: "M^{p-1}" },
    ],
  },
  {
    id: "c", key: "constraint", level: 2, role: "y", part: "y",
    brain: "The neuron's nonlinearity and activity cost", fact: "Factor constraints or activity costs",
    settings: [
      { id: "signed", label: "linear", brain: "Linear neurons: responses of either sign.", fact: "Factors of either sign: $Y$ unconstrained.", grid: "signed", fi: "$y_a = q_a/M_{aa}$" },
      { id: "nonneg", label: "rectified", brain: "Rectifying neurons: no negative responses.", fact: "Nonnegative factors, $Y \\ge 0$.", grid: "nonneg", fi: "$y_a = [q_a]_+/M_{aa}$" },
      { id: "l1", label: "sparse", brain: "A threshold on either sign: activity costs.", fact: "Factors of either sign, with the cost $\\lambda\\lVert y\\rVert_1$.", grid: "l1", fi: "$y_a = \\operatorname{sign}(q_a)\\,[|q_a|-\\lambda]_+/M_{aa}$" },
      { id: "nonneg_l1", label: "rectified sparse", brain: "Rectified, with a firing threshold.", fact: "Nonnegative factors with the cost $\\lambda\\mathbf 1^\\top y$.", grid: "nonneg_l1", fi: "$y_a = [q_a-\\lambda]_+/M_{aa}$" },
    ],
  },
  {
    id: "m", key: "matrix", level: 1, role: "x", part: "x",
    brain: "Input statistics", fact: "The matrix being factorized",
    settings: [
      { id: "geometric", label: "geometric", brain: "Stimuli count as similar when they look alike.", fact: "$K = X^\\top X$", grid: "geometric" },
      { id: "shifted", label: "shifted", brain: "The same, less a baseline held by an adaptive threshold.", fact: "$K_\\alpha = K - \\alpha\\mathbf 1\\mathbf 1^\\top$", grid: "shifted" },
      { id: "predictive", label: "predictive", brain: "Stimuli count as similar when they predict alike.", fact: "$cGG^\\top$: two pasts are similar when they predict alike (features and scale fixed offline).", grid: "predictive" },
    ],
  },
].map(r => { const d = DIALS.find(q => q.key === r.key); return { ...r, n: d.n, name: d.name }; });
const DEFAULT = { m: "geometric", c: "nonneg", p: "decay" };

// What the validated states learn, in words (MATH.md 4.1-4.7; measured items carry their qualifier).
const RESULT = {
  "ring.geometric.signed.decay": "The principal subspace, fixed up to a rotation of the neurons; in these ring runs every field spreads over the whole ring.",
  "ring.geometric.signed.whiten": "Whitening: the same principal subspace with a flat output spectrum.",
  "ring.geometric.signed.p1_5": "The $p$-family: the same subspace with output spectrum $\\sigma^{p-1}$ (here $p = 1.5$; the rule is not local).",
  "ring.shifted.signed.decay": "Factors of either sign of the shifted similarity.",
  "ring.geometric.nonneg.decay": "In these runs, seven evenly spaced bumps that tile the ring.",
  "ring.shifted.nonneg.decay": "In these ring runs, narrower bumps that tile the ring.",
  "ring.geometric.l1.decay": "In these ring runs, live units have single bumps of either sign; one run of five lost a unit.",
  "ring.geometric.nonneg_l1.decay": "In these ring runs, narrower bumps, started from the rectified tiling.",
  "ring.shifted.nonneg_l1.decay": "In these ring runs, narrower bumps, started from the rectified shifted tiling.",
  "rotation.predictive.nonneg.decay": "On this toy, responses phase-locked to a hidden rotation; our reading is that each unit covers an arc of its phase.",
  "rotation.predictive.signed.decay": "Two linear units; on this toy their responses fit the cosine and sine of a hidden rotation's phase with $R^2 = 0.96$.",
};

export async function init(root, ctx) {
  const slot = ctx.slot("schematic");
  let grid = [];
  try { grid = (await fetch("data/presets.json").then(r => r.json())).hero_grid || []; } catch (e) { console.warn("intro: presets.json not loaded", e); }

  const st = {};
  const read = q => ROWS.forEach(d => { const v = q.get(d.id); st[d.id] = d.settings.some(s => s.id === v) ? v : DEFAULT[d.id]; });
  read(ctx.params);
  const setting = d => d.settings.find(s => s.id === st[d.id]);
  const write = () => ctx.setParams(Object.fromEntries(ROWS.map(d => [d.id, st[d.id] === DEFAULT[d.id] ? null : st[d.id]])));

  // ---------------------------------------------------------------- layout
  slot.replaceChildren();
  const box = ui.h("div", { class: "is-grid" });
  box.append(ui.h("div", { class: "is-head is-hb", text: "In the brain" }), ui.h("div", { class: "is-head is-hk", text: "Dial" }),
    ui.h("div", { class: "is-head is-hc", text: "One circuit" }), ui.h("div", { class: "is-head is-hf", text: "In the factorization" }));
  const circBox = ui.h("div", { class: "is-circuit", "aria-hidden": "true" });
  box.append(circBox);
  const rows = {};
  for (const d of ROWS) {
    const knob = ui.h("button", { type: "button", class: "is-knob-btn" });
    const bText = ui.h("span", { class: "is-cur" }), fText = ui.h("span", { class: "is-cur" });
    const rc = { "--rc": `var(--c-${d.role})` };
    const brain = ui.h("div", { class: `is-brain is-b${d.n}`, "data-row": d.id, style: rc }, ui.h("div", { class: "is-txt" }, ui.h("span", { class: "is-k", text: d.brain }), bText));
    const kcell = ui.h("div", { class: `is-knob is-k${d.n}`, "data-row": d.id, style: rc }, knob, ui.h("span", { class: "is-dname" }));
    const fact = ui.h("div", { class: `is-fact is-f${d.n}`, "data-row": d.id, style: rc }, ui.h("div", { class: "is-txt" }, ui.h("span", { class: "is-k", text: d.fact }), fText));
    box.append(brain, kcell, fact);
    rows[d.id] = { brain, kcell, fact, knob, bText, fText };
    knob.addEventListener("click", () => { const i = d.settings.findIndex(s => s.id === st[d.id]); st[d.id] = d.settings[(i + 1) % d.settings.length].id; write(); draw(); focusRow(d.id); });
    for (const el of [brain, kcell, fact]) {
      el.addEventListener("pointerenter", () => focusRow(d.id));
      el.addEventListener("pointerleave", () => focusRow(null));
    }
    knob.addEventListener("focus", () => focusRow(d.id));
    knob.addEventListener("blur", () => focusRow(null));
  }
  // outputs
  const oFi = ui.h("div", { class: "is-oval" }), oRule = ui.h("div", { class: "is-oval" }), oField = ui.h("div", { class: "is-oval" });
  const fiBox = ui.h("div", { class: "is-fi" });
  const out = ui.h("div", { class: "is-out" },
    ui.h("div", { class: "is-obox", "data-row": "c" }, ui.h("div", { class: "is-ohead" }, ui.h("span", { text: "Inference dynamics" }), ui.h("span", { class: "mute", text: "fast: the response curve" })), ui.h("div", { class: "is-orow" }, fiBox, oFi)),
    ui.h("div", { class: "is-obox", "data-row": "p" }, ui.h("div", { class: "is-ohead" }, ui.h("span", { text: "Plasticity rule" }), ui.h("span", { class: "mute", text: "slow: Hebbian W, anti-Hebbian M" })), oRule),
    ui.h("div", { class: "is-obox is-ofield" }, ui.h("div", { class: "is-ohead" }, ui.h("span", { text: "Receptive fields" }), ui.h("span", { class: "mute", text: "what the circuit learns here" })), oField));
  box.append(out);
  slot.append(box);

  // ---------------------------------------------------------------- the circuit (SVG, drawn to the rows' heights)
  const svg = svgEl("svg", { class: "is-svg" }); circBox.append(svg);
  const NI = 5, NO = 3;
  function drawCircuit() {
    const H = circBox.clientHeight, W = circBox.clientWidth; if (!H || !W) return;
    svg.setAttribute("width", W); svg.setAttribute("height", H); svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.replaceChildren();
    // row centres from the layout: in the wide layout the three dial rows; else fixed thirds
    const wide = getComputedStyle(box).getPropertyValue("--is-wide").trim() === "1";
    const top = circBox.getBoundingClientRect().top;
    const yOf = lv => { if (!wide) return H * [0.82, 0.5, 0.2][lv - 1]; const r = rows[ROWS.find(d => d.level === lv).id].kcell.getBoundingClientRect(); return r.top + r.height / 2 - top; };
    const yX = yOf(1), yY = yOf(2), yM = yOf(3);
    const xs = Array.from({ length: NI }, (_, i) => W * (0.24 + 0.64 * i / (NI - 1))), ys = Array.from({ length: NO }, (_, a) => W * (0.32 + 0.48 * a / (NO - 1)));
    const g = (part) => svgEl("g", { class: "is-part", "data-part": part }, svg);
    // W edges
    const gW = g("W");
    for (const x of xs) for (const y of ys) svgEl("line", { x1: x, y1: yX - 9, x2: y, y2: yY + 15, stroke: P.role.W, "stroke-width": 1.1, "stroke-opacity": 0.55 }, gW);
    svgEl("text", { x: W * 0.14, "text-anchor": "middle", y: (yX + yY) / 2 + 4, class: "is-sym", fill: P.roleText.W }, gW).textContent = "W";
    // M arcs: from each neuron up to the M row and over to the others
    const gM = g("M");
    for (let a = 0; a < NO; a++) for (let b = a + 1; b < NO; b++) {
      const x1 = ys[a], x2 = ys[b], h = (yY - 15 - yM) * (b - a === 1 ? 0.7 : 1);
      svgEl("path", { d: `M${x1},${yY - 15} C${x1},${yY - 15 - h * 1.3} ${x2},${yY - 15 - h * 1.3} ${x2},${yY - 15}`, fill: "none", stroke: P.role.M, "stroke-width": 1.6, "stroke-dasharray": "4 3" }, gM);
    }
    svgEl("text", { x: W * 0.14, "text-anchor": "middle", y: yM + 4, class: "is-sym", fill: P.roleText.M }, gM).textContent = "−M";
    // neurons with their response curve inside
    const gY = g("y");
    const c = st.c;
    for (const y of ys) {
      svgEl("circle", { cx: y, cy: yY, r: 15, fill: P.surface, stroke: P.role.y, "stroke-width": 2 }, gY);
      svgEl("path", { d: fiPath(c, y, yY, 9), fill: "none", stroke: P.fg, "stroke-width": 1.4, "stroke-linejoin": "round" }, gY);
    }
    svgEl("text", { x: W * 0.14, "text-anchor": "middle", y: yY + 4, class: "is-sym", fill: P.roleText.y }, gY).textContent = "y";
    // inputs, with the data arriving from below
    const gX = g("x");
    for (const x of xs) svgEl("rect", { x: x - 8, y: yX - 8, width: 16, height: 16, rx: 2, fill: P.surface, stroke: P.role.x, "stroke-width": 2 }, gX);
    svgEl("text", { x: W * 0.14, "text-anchor": "middle", y: yX + 4, class: "is-sym", fill: P.roleText.x }, gX).textContent = "x";
    if (wide) {   // connectors from the circuit's edges to its parts, one per row
      for (const [lv, y] of [[1, yX], [2, yY], [3, yM]]) {
        const d = ROWS.find(q => q.level === lv);
        const gl = svgEl("g", { class: "is-part is-conn", "data-part": d.part }, svg);
        svgEl("line", { x1: 0, y1: y, x2: W * 0.07, y2: y, stroke: P.role[d.role], "stroke-width": 1.2 }, gl);
        svgEl("line", { x1: W * 0.92, y1: y, x2: W, y2: y, stroke: P.role[d.role], "stroke-width": 1.2 }, gl);
      }
    }
    applyFocus();
  }
  let focus = null;
  function focusRow(id) { focus = id; applyFocus(); }
  function applyFocus() {
    box.classList.toggle("has-focus", focus != null);
    box.querySelectorAll("[data-row]").forEach(el => el.classList.toggle("is-on", el.dataset.row === focus));
    const part = focus ? ROWS.find(d => d.id === focus).part : null;
    svg.querySelectorAll(".is-part").forEach(el => el.classList.toggle("is-on", el.dataset.part === part || (part === "M" && el.dataset.part === "M")));
  }

  // ---------------------------------------------------------------- state -> text
  function draw() {
    for (const d of ROWS) {
      const s = setting(d), r = rows[d.id], i = d.settings.indexOf(s);
      r.bText.innerHTML = s.brain; r.fText.innerHTML = s.fact;
      r.knob.replaceChildren(knobSvg(d, i));
      r.knob.setAttribute("aria-label", `Dial ${d.n}, ${d.name}: ${s.label}. Click to turn it to ${d.settings[(i + 1) % d.settings.length].label}.`);
      r.kcell.querySelector(".is-dname").innerHTML = `${ui.dialBadgeHtml(d.n)} ${d.name}<span class="is-set">${s.label}</span>`;
    }
    const row = id => ROWS.find(d => d.id === id), c = setting(row("c")), p = setting(row("p")), m = setting(row("m"));
    oFi.innerHTML = `${c.fi}<div class="is-small">$q_a=(Wx)_a-\\theta_a-\\sum_{b\\ne a}M_{ab}y_b$: feedforward drive minus bias, plus the other neurons' signed lateral input; slope $1/M_{aa}$ where active.</div>`;
    fiBox.replaceChildren(fiIcon(c.id));
    const xin = m.id === "predictive" ? "\\tilde x" : "x";
    oRule.innerHTML = `$\\Delta W \\propto y${xin}^\\top - W$<br>$\\Delta M \\propto yy^\\top - ${p.g}$` + (m.id === "shifted" ? `<br>$\\Delta\\theta \\propto \\alpha\\, y - \\theta$` : "")
      + `<div class="is-small">${p.id === "power" ? "$M^{p-1}$ needs the eigenvectors of $M$: not local." : m.id === "predictive" ? "$\\tilde x$: predictive features computed offline, where the nonlocal statistics live." : "Each term is local to its synapse."}</div>`;
    const cell = grid.find(g => g.matrix === m.grid && g.constraint === c.grid && g.penalty === p.grid);
    if (cell && cell.state) oField.innerHTML = `${RESULT[cell.state] || ""}<div class="is-small"><a href="#hero?hero.preset=${encodeURIComponent(cell.state)}">Open this setting in the circuit below</a> to run it.</div>`;
    else if (cell) { oField.innerHTML = `<span class="is-nc">Not offered.</span> `; oField.append(reasonText(cell.reason)); }
    else oField.innerHTML = `<span class="is-nc">Not available.</span>`;
    ctx.renderMath(box);
    drawCircuit();
  }

  sized(circBox, drawCircuit);
  new ResizeObserver(() => drawCircuit()).observe(box);
  ctx.onParams(q => { read(q); draw(); });
  draw();
}

// The grid's reasons for a missing setting (data/presets.json), reworded in the page's names and without its internal
// vocabulary; an unknown reason is shown as written.
const REASONS = [
  ["certified for signed outputs only", "Whitening and the $p=1.5$, $p=3$ settings are offered here only for linear neurons."],
  ["16 of 16", "Rectified neurons with whitening diverged in every run tried: below-target power decreases $M_{aa}$, and in these runs $M$ lost positive definiteness."],
  ["seed-dependent", "In these runs the outcome depended on the seed: no single answer to show."],
  ["not run", "Not run."], ["Not studied", "Not run."],
];
function reasonText(r) {
  const hit = REASONS.find(([k]) => (r || "").includes(k));
  const span = ui.h("span");
  if (hit) span.innerHTML = hit[1]; else span.textContent = r || "";
  return span;
}

// ---------------------------------------------------------------- glyphs
// A small response curve y(q) inside a neuron: linear, rectified, soft threshold, threshold-linear.
function fiPath(c, cx, cy, r, lift = true) {
  const pts = [];
  for (let i = 0; i <= 20; i++) {
    const q = -1 + 2 * i / 20, l = 0.35;
    const y = c === "signed" ? q : c === "nonneg" ? Math.max(0, q) : c === "l1" ? Math.sign(q) * Math.max(0, Math.abs(q) - l) : Math.max(0, q - l);
    pts.push([cx + q * r, cy - y * r * (c === "signed" || c === "nonneg" ? 0.9 : 1.3) + (lift && (c === "nonneg" || c === "nonneg_l1") ? r * 0.45 : 0)]);
  }
  return "M" + pts.map(p => p.map(v => v.toFixed(1)).join(",")).join("L");
}
function fiIcon(c) {
  const S = 56, svg = svgEl("svg", { width: S, height: S, viewBox: `0 0 ${S} ${S}`, class: "is-fisvg", "aria-hidden": "true" });
  svgEl("line", { x1: 4, y1: S / 2, x2: S - 4, y2: S / 2, stroke: P.axis }, svg);
  svgEl("line", { x1: S / 2, y1: 4, x2: S / 2, y2: S - 4, stroke: P.axis }, svg);
  svgEl("path", { d: fiPath(c, S / 2, S / 2, S / 2 - 6, false), fill: "none", stroke: P.role.y, "stroke-width": 2, "stroke-linejoin": "round" }, svg);
  return svg;
}
// A knob: a disc with one tick per setting on an arc and a pointer at the current one.
function knobSvg(d, i) {
  const S = 52, c = S / 2, R = 17, n = d.settings.length, span = 240;
  const ang = j => (-90 - span / 2 + span * (n === 1 ? 0.5 : j / (n - 1))) * Math.PI / 180;
  const svg = svgEl("svg", { width: S, height: S, viewBox: `0 0 ${S} ${S}`, "aria-hidden": "true" });
  for (let j = 0; j < n; j++) { const a = ang(j); svgEl("line", { x1: c + Math.cos(a) * (R + 3), y1: c + Math.sin(a) * (R + 3), x2: c + Math.cos(a) * (R + 7), y2: c + Math.sin(a) * (R + 7), class: j === i ? "is-tick on" : "is-tick", "stroke-width": j === i ? 2.4 : 1.4, "stroke-linecap": "round" }, svg); }
  svgEl("circle", { cx: c, cy: c, r: R, class: "is-disc" }, svg);
  const a = ang(i);
  svgEl("line", { x1: c, y1: c, x2: c + Math.cos(a) * (R - 4), y2: c + Math.sin(a) * (R - 4), class: "is-ptr", "stroke-width": 2.6, "stroke-linecap": "round" }, svg);
  svgEl("circle", { cx: c, cy: c, r: 2.6, class: "is-hub" }, svg);
  return svg;
}
