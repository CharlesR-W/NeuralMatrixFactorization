// Section "versus", figure 2: the parameter correspondence as a designed two-group figure.
// Upper group: analytic identities (MATH.md 3.1-3.2, table 2.4). Lower group: trajectory matches fitted on seed 0 and
// scored on held-out seeds and rates (MATH.md 3.3-3.4, sources lab/results/correspondence.json and identity_memory.json),
// drawn as a forest plot of the fitted multiplier and of the misfit on log axes. Numbers are quoted from MATH.md.
import * as ui from "./ui.js";
import { svgEl, sized, scale } from "./charts.js";
import { P } from "./palette.js";

// circuit parameter | algorithm counterpart | kind of counterpart | status | MATH.md item | live link (versus params)
const IDENT = [
  { c: "learning rate $\\eta$, with matched decays $\\eta_W\\beta=\\eta_M\\gamma=\\eta$ and $\\eta_\\theta=\\eta_W$",
    a: "step size $s=\\eta$ of the preconditioned iterate", k: "step size", tag: "proved", ref: "3.2", live: "" },
  { c: "lateral weights $\\cM{M}_n$ and their decay rate $\\eta_M\\gamma$",
    a: "the preconditioner $P_n$, a running average of $\\langle yy^\\top\\rangle/\\gamma$ with averaging rate $\\eta_M\\gamma$", k: "preconditioner memory", tag: "proved", ref: "3.2", live: "" },
  { c: "feedforward weights $\\cW{W}$",
    a: "no separate counterpart: on the fixed training set the iterate's state is $(Y,P)$ for signed codes and $(Y,P,H)$ for constrained ones", k: "(none)", tag: "proved", ref: "3.2.2" },
  { c: "activity memory $h_n$ (rectified or sparse codes)",
    a: "hysteresis term $(1-\\eta)\\big(\\psi(y)-h_n^\\top y\\big)$; absent from plain proximal gradient", k: "extra term", tag: "proved", ref: "3.2.3", live: "code=nonneg&versus.brk=hyst" },
  { c: "feedforward decay $\\beta$",
    a: "regularizer $R(W)=\\tfrac\\beta2\\lVert W\\rVert_F^2$, so the fit term $-\\tfrac1{2\\beta}\\lVert C_{yx}\\rVert_F^2$ has weight $1/\\beta$", k: "regularizer weight", tag: "proved", ref: "2.1.1, 2.4" },
  { c: "lateral gain $\\gamma$ (decay, $p=2$)",
    a: "penalty $S(M)=\\tfrac\\gamma4\\lVert M\\rVert_F^2$, conjugate $\\tfrac1{4\\gamma}\\lVert C_{yy}\\rVert_F^2$; with $\\beta$ it sets the target $(\\gamma/\\beta)K_\\alpha$", k: "regularizer weight", tag: "proved", ref: "2.1.2, 2.4" },
  { c: "lateral target $\\gamma I$ (whitening, $p=1$); $M$ itself",
    a: "the bound of the constraint $C_{yy}\\preceq\\gamma I$, with $M$ its multiplier (saddle term $\\tfrac12\\operatorname{tr}[M(C_{yy}-\\gamma I)]$); the signed iterate projects onto $C_{yy}=\\gamma I$", k: "constraint, multiplier", tag: "proved", ref: "2.1.3, 3.1" },
  { c: "lateral exponent $p$",
    a: "penalty $S_p=\\tfrac{\\gamma}{2p}\\operatorname{tr}M^p$, conjugate $\\propto\\operatorname{tr}(C_{yy}/\\gamma)^{p/(p-1)}$ for $p&gt;1$ ($p=1$: the row above); a matrix power, not local for $p\\ne1,2$", k: "regularizer shape", tag: "proved", ref: "2.1.1, 2.3" },
  { c: "similarity shift $\\alpha$ and adaptive threshold $\\theta$",
    a: "term $\\tfrac{\\alpha}{2\\beta}\\lVert\\bar y\\rVert^2$ (target $K\\to K_\\alpha$); $\\theta$ is its dual variable and tracks $(\\alpha/\\beta)\\bar y$", k: "regularizer, multiplier", tag: "proved", ref: "2.1.4" },
  { c: "fixed threshold $\\lambda$",
    a: "$\\ell_1$ weight: $\\lambda\\langle\\lVert y\\rVert_1\\rangle$ (signed) or $\\lambda\\langle\\mathbf 1^\\top y\\rangle$ with $Y\\ge0$. The circuit thresholds its drive at $\\lambda$; a plain prox step of size $s$ thresholds at $s\\lambda$", k: "regularizer weight", tag: "proved", ref: "2.2.1, 2.4" },
  { c: "rectification $y=[\\,\\cdot\\,]_+$",
    a: "constraint $Y\\ge0$; the projection in the prox step", k: "constraint", tag: "proved", ref: "2.2.1, 2.4" },
  { c: "gain $1/M_{aa}$ (the f-I slope)",
    a: "the reciprocal of the preconditioner's diagonal entry $P_{aa}$ (as $P=M$); equals $\\gamma/\\langle y_a^2\\rangle$ at a $p=2$ fixed point", k: "preconditioner", tag: "proved", ref: "2.2.1" },
];

// MATH.md 3.4: configuration (circuit eta) | c | 1/mu range | designated mean, max | held-out seeds mean range | eta/2, 2eta mean
const FITS = [
  { name: "Gaussian, signed, $p=2$", eta: 0.05, c: 2.19, mu: [0.33, 1.25], des: [0.024, 0.42], ho: [0.009, 0.018], half: 0.048, dbl: 0.009, note: "fitted at $\\rho=1$, not the shipped $\\rho=2$ preset" },
  { name: "ring, signed", eta: 0.05, c: 4.18, mu: [3.3, 38], des: [0.09, 0.30], ho: [0.092, 0.106], half: 0.115, dbl: 0.067, live: "code=signed&versus.brk=plain" },
  { name: "ring, signed, shifted", eta: 0.05, c: 4.79, mu: [4.5, 38], des: [0.10, 0.30], ho: [0.099, 0.12], half: 0.126, dbl: 0.074, live: "code=shsigned&versus.brk=plain" },
  { name: "ring, rectified", eta: 0.3, c: 12.5, mu: [3.3, 43], des: [0.006, 0.035], ho: [0.006, 0.045], half: 0.013, dbl: 0.93, dblNote: "the iterate collapses to $Y=0$ at step 102", live: "code=nonneg&versus.brk=plain" },
  { name: "ring, rectified, shifted", eta: 0.3, c: 14.0, mu: [5.1, 26], des: [0.006, 0.061], ho: [0.008, 0.013], half: 0.022, dbl: 0.39, live: "code=shnonneg&versus.brk=plain" },
  { name: "ring, sparse ℓ₁", eta: 0.2, c: 9.5, mu: [3.4, 43], des: [0.043, 0.053], ho: [0.021, 0.067], half: 0.046, dbl: 0.047, live: "code=l1&versus.brk=plain" },
  { name: "predictive, rectified", eta: 0.3, c: 8.2, mu: [3.5, 28], des: [0.002, 0.042], ho: [0.001, 0.006], half: 0.004, dbl: 0.34 },
];
const BAD = 0.3;   // misfits above this are called out

export function buildTable(slot, ctx) {
  slot.replaceChildren();
  const h = ui.h;
  const live = (q, text = "see it run") => h("a", { class: "explore-link versus-live", href: `#versus-fig-pair?versus.${q}`, text });
  const tag = t => h("span", { class: `versus-tag versus-tag-${t.split(/[ ;]/)[0]}`, text: t });

  // ---------------------------------------------------------------- group A
  const gA = h("div", { class: "versus-group versus-gA" },
    h("div", { class: "versus-ghead" }, h("span", { class: "versus-gk", text: "Identities" }), h("span", { class: "versus-gt", text: "exact: a circuit parameter is an algorithm parameter" })),
    h("div", { class: "versus-colhead" }, h("span", { text: "in the circuit" }), h("span"), h("span", { text: "in the factorization algorithm" }), h("span", { text: "kind" })));
  for (const r of IDENT) {
    gA.append(h("div", { class: "versus-row" },
      h("div", { class: "versus-c", html: r.c }),
      h("div", { class: "versus-link", "aria-hidden": "true" }, h("span", { text: "=" })),
      h("div", { class: "versus-a" }, h("span", { html: r.a }), r.live ? live(r.live) : null, r.live === "" ? live("code=signed") : null),
      h("div", { class: "versus-meta" }, h("span", { class: "versus-kind", text: r.k }), tag(r.tag), h("span", { class: "versus-ref", text: `MATH ${r.ref}` }))));
  }
  gA.append(h("p", { class: "versus-gnote", html: "Learning rates in general have no objective term: they set speed and stability, not the fixed point (MATH.md 2.4, 4.2.3-4.2.4). The stability threshold on $\\rho=\\eta_M/\\eta_W$ is in the normalization section." }));

  // ---------------------------------------------------------------- group B
  const gB = h("div", { class: "versus-group versus-gB" },
    h("div", { class: "versus-ghead" }, h("span", { class: "versus-gk", text: "Trajectory comparisons" }), h("span", { class: "versus-gt", text: "measured on these runs: fitted where marked, scored on held-out seeds and rates" })));

  // B1: plain step s = c eta, forest plot
  const b1 = h("div", { class: "versus-fit" },
    h("div", { class: "versus-row versus-row-fit" },
      h("div", { class: "versus-c", html: "learning rate $\\eta$, with the preconditioner dropped; fitted" }),
      h("div", { class: "versus-link versus-link-fit", "aria-hidden": "true" }, h("span", { text: "≈" })),
      h("div", { class: "versus-a" }, h("span", { html: "plain proximal-gradient step $s=c\\,\\eta$, with $c$ fitted per configuration" })),
      h("div", { class: "versus-meta" }, h("span", { class: "versus-kind", text: "step size" }), tag("measured"), h("span", { class: "versus-ref", text: "MATH 3.4" }))));
  const forest = h("div", { class: "versus-forest" });
  b1.append(forest);
  const legend = h("div", { class: "versus-flegend" },
    key("dot", "designated seed, mean"), key("bar", "held-out seeds 1-4, range of means"), key("tri", "rate $\\eta/2$"), key("dia", "rate $2\\eta$"), key("band", "range of $1/\\mu$, the preconditioner it replaces"));
  b1.append(legend);

  // B2: online
  const b2 = h("div", { class: "versus-row versus-row-fit" },
    h("div", { class: "versus-c", html: "online rate $\\eta_o$ (one sample per update); fitted" }),
    h("div", { class: "versus-link versus-link-fit", "aria-hidden": "true" }, h("span", { text: "≈" })),
    h("div", { class: "versus-a" }, h("span", { html: "batch step $\\eta_b=c\\,\\big(1-(1-\\eta_o)^T\\big)$ per epoch. At $\\eta_o=0.002$: $c=1.02$, held-out mean misfit 0.7-0.9% (max 3-4%). At $\\eta_o=0.005$-$0.01$: $c=0.86$-$1.07$, held-out mean 1.1-7.9%, max up to 87% on one seed." }), live("code=signed&versus.brk=online", "see an unfitted run")),
    h("div", { class: "versus-meta" }, h("span", { class: "versus-kind", text: "step size" }), tag("heuristic; measured"), h("span", { class: "versus-ref", text: "MATH 3.3" })));
  // B3: hysteresis dropped (no parameter to fit)
  const b3 = h("div", { class: "versus-row versus-row-fit" },
    h("div", { class: "versus-c", html: "activity memory $h_n$, dropped" }),
    h("div", { class: "versus-link versus-link-fit", "aria-hidden": "true" }, h("span", { text: "≈" })),
    h("div", { class: "versus-a" }, h("span", { html: "memoryless preconditioned iterate, nothing fitted: mean Gram misfit below 2.23% over the correspondence runs; on three constrained ring configurations (seed 3, 300 steps, $\\eta=0.2$) the largest entrywise code difference is about 15-34% of the largest response, and final objectives agree to $1.1\\times10^{-3}$ relative" }), live("code=nonneg&versus.brk=hyst")),
    h("div", { class: "versus-meta" }, h("span", { class: "versus-kind", text: "(no fit)" }), tag("measured"), h("span", { class: "versus-ref", text: "MATH 3.2.3" })));
  gB.append(b1, b2, b3,
    h("p", { class: "versus-gnote", html: "No plain-step fit was measured for the sparse nonnegative states, the $p$-family or whitening." }));

  slot.append(gA, gB);
  ctx.renderMath(slot);
  drawForest(forest);
}

function key(shape, label) {
  const sw = ui.h("span", { class: `versus-key versus-key-${shape}`, "aria-hidden": "true" });
  return ui.h("span", { class: "versus-keyitem" }, sw, ui.h("span", { html: label }));
}

// One row per configuration: name and c | log axis of c with the 1/mu band | log axis of the misfit.
function drawForest(el) {
  const rows = FITS.map((f, i) => {
    const name = ui.h("div", { class: "versus-fname" }, ui.h("span", { html: f.name }), ui.h("span", { class: "mute", html: ` $\\eta=${f.eta}$` }),
      f.note ? ui.h("div", { class: "versus-fnote", html: f.note }) : null,
      f.live ? ui.h("a", { class: "explore-link versus-live", href: `#versus-fig-pair?versus.${f.live}`, text: "see it run" }) : null);
    const cBox = ui.h("div", { class: "versus-fc" }), mBox = ui.h("div", { class: "versus-fm" });
    return { f, i, name, cBox, mBox };
  });
  const head = ui.h("div", { class: "versus-frow versus-fhead" }, ui.h("div", { text: "configuration" }),
    ui.h("div", { html: "fitted multiplier $c$" }), ui.h("div", { text: "misfit (mean Gram distance / final Gram norm)" }));
  el.append(head);
  for (const r of rows) el.append(ui.h("div", { class: "versus-frow" }, r.name, r.cBox, r.mBox));
  const axC = ui.h("div", { class: "versus-fc versus-axis" }), axM = ui.h("div", { class: "versus-fm versus-axis" });
  el.append(ui.h("div", { class: "versus-frow versus-faxis" }, ui.h("div"), axC, axM));
  ui.renderMath(el);

  const H = 30;
  const cS = w => scale("log", 0.2, 60, 16, w - 16), mS = w => scale("log", 0.001, 1.2, 18, w - 18);
  for (const r of rows) {
    sized(r.cBox, w => {
      r.cBox.replaceChildren(); const X = cS(w), f = r.f;
      const svg = svgEl("svg", { width: w, height: H, viewBox: `0 0 ${w} ${H}` }, r.cBox);
      svgEl("line", { x1: 8, x2: w - 8, y1: H / 2, y2: H / 2, stroke: P.line2 }, svg);
      svgEl("rect", { x: X(f.mu[0]), y: H / 2 - 6, width: X(f.mu[1]) - X(f.mu[0]), height: 12, rx: 3, fill: P.role.M, opacity: 0.18 }, svg);
      const dot = svgEl("circle", { cx: X(f.c), cy: H / 2, r: 5, fill: P.fg, stroke: P.surface, "stroke-width": 1.5 }, svg);
      svgEl("text", { x: X(f.c) + 9, y: H / 2 + 4, class: "versus-flab", fill: P.ink2 }, svg).textContent = f.c.toFixed(f.c < 10 ? 2 : 1);
      tipOn(svg, () => ui.tipRows(f.name.replace(/\$/g, ""), [{ name: "fitted c", value: String(f.c) }, { name: "1/μ range at the fixed point", value: `${f.mu[0]}–${f.mu[1]}` }, { name: "step s = cη", value: ui.fmt(f.c * f.eta) }]));
      void dot;
    });
    sized(r.mBox, w => {
      r.mBox.replaceChildren(); const X = mS(w), f = r.f, y = H / 2;
      const svg = svgEl("svg", { width: w, height: H, viewBox: `0 0 ${w} ${H}` }, r.mBox);
      svgEl("line", { x1: 8, x2: w - 8, y1: y, y2: y, stroke: P.line2 }, svg);
      svgEl("line", { x1: X(BAD), x2: X(BAD), y1: 2, y2: H - 2, stroke: P.mute2, "stroke-dasharray": "2 2" }, svg);
      svgEl("line", { x1: X(f.ho[0]), x2: X(f.ho[1]), y1: y, y2: y, stroke: P.fg, "stroke-width": 5, "stroke-linecap": "round", opacity: 0.35 }, svg);
      const tri = (x, up) => svgEl("path", { d: `M${x - 5},${up ? y + 4 : y - 4} L${x + 5},${up ? y + 4 : y - 4} L${x},${up ? y - 5 : y + 5} Z`, fill: P.surface, stroke: P.fg, "stroke-width": 1.4 }, svg);
      tri(X(f.half), true);
      const xd = X(f.dbl), bad = f.dbl > BAD;
      svgEl("path", { d: `M${xd},${y - 6} L${xd + 6},${y} L${xd},${y + 6} L${xd - 6},${y} Z`, fill: bad ? P.fg : P.surface, stroke: P.fg, "stroke-width": 1.4 }, svg);
      svgEl("circle", { cx: X(f.des[0]), cy: y, r: 4.5, fill: P.fg, stroke: P.surface, "stroke-width": 1.5 }, svg);
      if (bad) svgEl("text", { x: xd - 9, y: y - 7, "text-anchor": "end", class: "versus-flab versus-flab-bad", fill: P.fg }, svg).textContent = `2η: ${Math.round(f.dbl * 100)}%`;
      tipOn(svg, () => ui.tipRows(f.name.replace(/\$/g, ""), [
        { name: "designated seed 0, mean / max", value: `${pct(f.des[0])} / ${pct(f.des[1])}` },
        { name: "held-out seeds 1-4, mean", value: `${pct(f.ho[0])}–${pct(f.ho[1])}` },
        { name: "rate η/2, mean", value: pct(f.half) }, { name: "rate 2η, mean", value: pct(f.dbl) }], f.dblNote ? f.dblNote.replace(/\$/g, "") : null));
    });
  }
  sized(axC, w => { axC.replaceChildren(); const X = cS(w); axis(axC, w, X, [0.3, 1, 3, 10, 30], v => String(v)); });
  sized(axM, w => { axM.replaceChildren(); const X = mS(w); axis(axM, w, X, [0.001, 0.01, 0.1, 1], v => pct(v)); });
}
function axis(box, w, X, ticks, f) {
  const svg = svgEl("svg", { width: w, height: 22, viewBox: `0 0 ${w} 22` }, box);
  svgEl("line", { x1: 8, x2: w - 8, y1: 2, y2: 2, stroke: P.axis }, svg);
  for (const t of ticks) { svgEl("line", { x1: X(t), x2: X(t), y1: 2, y2: 6, stroke: P.axis }, svg); svgEl("text", { x: X(t), y: 17, "text-anchor": "middle", class: "versus-flab", fill: P.mute }, svg).textContent = f(t); }
}
function tipOn(svg, content) {
  svg.addEventListener("pointermove", ev => ui.showTip(ev.clientX, ev.clientY, content()));
  svg.addEventListener("pointerleave", () => ui.hideTip());
}
function pct(v) { return v < 0.01 ? (100 * v).toFixed(1) + "%" : v < 0.1 ? (100 * v).toFixed(1) + "%" : Math.round(100 * v) + "%"; }
