// The equation box: one component, the same everywhere from `alternate` to `readout` (blueprint 3, section 3.3).
// A header naming what the state computes, then two labelled tiers, INFERENCE (fast: the activity settles) and
// LEARNING (slow: the synapses change), then the fit, muted. It never explains itself beyond its labels.
//
//   import { eqbox, resolve } from "./eqbox.js";
//   const box = eqbox(el, {
//     state: "ring.geometric.nonneg.decay" | { settings: {norm, shape, matrix}, dataset? } | { blank: n, base: "<id>" }
//            | "kmeans" | "blank",
//     mode: "circuit" | "kmeans" | "compare" | "rest" | "compact",
//     mark: [] | [1] | [1, 3] | ["inference"] | ["learning"] | ["fit"] | "changed",   // "changed": every dial whose
//                                                                  // setting differs from the plain circuit ("All")
//     blank: null | 1 | 2 | 3,          // dial n's term shown as an empty box holding its badge
//     reveal: ["tiers", "inference", "learning", "fit", "name"],    // progressive display; default all. A part not
//                                                                  // revealed takes no space: the box is as tall as
//                                                                  // what it shows
//     online: false,                    // true: one sample's yxᵀ, yyᵀ, y instead of the batch averages
//     name: null,                       // override the header
//     exact: false,                     // true: the exact forms (the fit's coefficient ¼T⁻², the cost's λ term, the
//                                       // shifted and predictive tables as formulas, the dormant-unit convention),
//                                       // for dropdowns. Default: no constants or prefactors, variants in words
//     compare: false,                   // mode "compare" shows the "least squares, for comparison" rows only with
//                                       // compare: true; without it, "compare" draws like "circuit"
//   });
//   box.set({ state, mode, mark, blank, reveal, online, name, exact, compare });   // any subset; maths is re-typeset
//                                                                  // only when the formulas change (mark and reveal never re-typeset)
//   box.info          // the current resolve() result;   box.el;   box.destroy()
//
//   resolve(state, {online, status, exact}) -> {kind, id, name, nameHtml, qualifier, qualifierIn, inference: [tex],
//     learning: [tex], fit: tex, fitLines: [tex], compact: tex, compactParts: [tex], nonlocal, replay,
//     settings: {1, 2, 3}, changed: [n], p, dataset, text: {inference, learning, fit, compact}}
//     (text: the same formulas as plain TeX, without the mark-up). Each array entry is one displayed line: one rule
//     per line (ΔW, then ΔM, then Δθ); an expression too long for a 260 px rail continues on a line that starts with
//     "\quad " (shown indented). fit is fitLines on one line.
//   STATES: the resolver's table, keyed by the manifest's preset ids (site/data/presets.json `states`), holding each
//     state's dials and spec exactly as the manifest writes them; the kit checks it against the manifest.
//
// Notation (blueprint 3.3, MATH.md 0 and 4; decision E5): unit gains beta = gamma = 1 and no learning rates in the
// box; batch averages <.>; constraints under the argmin, costs added; the fit is ‖K − YᵀY‖² with its variants in
// words ("subject to Y ≥ 0", "with the shifted table", "with an activity cost"), exact forms behind `exact`. The terms each dial sets
// are wrapped so that marking a dial only toggles classes (eq-hl, with a 0.8 em badge just before the term).
import { h, renderMath, MACROS, dialBadgeHtml } from "./ui.js";
import { DIALS } from "./sections.js";

// ---------------------------------------------------------------- the table (from data/presets.json `states`)
// id: [dataset, dials.matrix, dials.constraint, dials.penalty, spec.p, spec.alpha, spec.lam, status]
const ROWS = {
  "ring.geometric.signed.decay": ["ring", "geometric", "signed", "decay", 2.0, 0.0, 0.0, "live"],
  "ring.geometric.signed.whiten": ["ring", "geometric", "signed", "whiten", 1.0, 0.0, 0.0, "live"],
  "ring.geometric.signed.p1_5": ["ring", "geometric", "signed", "p=1.5", 1.5, 0.0, 0.0, "live"],
  "ring.geometric.signed.p3": ["ring", "geometric", "signed", "p=3", 3.0, 0.0, 0.0, "live"],
  "ring.geometric.nonneg.decay": ["ring", "geometric", "nonneg", "decay", 2.0, 0.0, 0.0, "live"],
  "ring.geometric.l1.decay": ["ring", "geometric", "l1", "decay", 2.0, 0.0, 0.002, "live"],
  "ring.geometric.nonneg_l1.decay": ["ring", "geometric", "nonneg_l1", "decay", 2.0, 0.0, 0.005, "live"],
  "ring.shifted.signed.decay": ["ring", "shifted", "signed", "decay", 2.0, 0.2, 0.0, "live"],
  "ring.shifted.nonneg.decay": ["ring", "shifted", "nonneg", "decay", 2.0, 0.2, 0.0, "live"],
  "ring.shifted.nonneg_l1.decay": ["ring", "shifted", "nonneg_l1", "decay", 2.0, 0.2, 0.01, "live"],
  "rotation.predictive.nonneg.decay": ["rotation_pred", "predictive", "nonneg", "decay", 2.0, 0.0, 0.0, "live"],
  "rotation.predictive.signed.decay": ["rotation_pred", "predictive", "signed", "decay", 2.0, 0.0, 0.0, "live"],
  "rotation.shuffled.nonneg.decay": ["rotation_shuf", "predictive_shuffled", "nonneg", "decay", 2.0, 0.0, 0.0, "live"],
  "rotation.increments.nonneg.decay": ["rotation_geom", "increments_geometric", "nonneg", "decay", 2.0, 0.0, 0.0, "live"],
  "gauss.signed.p1_0": ["gauss", "gauss", "signed", "whiten", 1.0, 0.0, 0.0, "live"],
  "gauss.signed.p1_25": ["gauss", "gauss", "signed", "p=1.25", 1.25, 0.0, 0.0, "live"],
  "gauss.signed.p1_5": ["gauss", "gauss", "signed", "p=1.5", 1.5, 0.0, 0.0, "live"],
  "gauss.signed.p1_75": ["gauss", "gauss", "signed", "p=1.75", 1.75, 0.0, 0.0, "live"],
  "gauss.signed.p2_0": ["gauss", "gauss", "signed", "decay", 2.0, 0.0, 0.0, "live"],
  "gauss.signed.p2_25": ["gauss", "gauss", "signed", "p=2.25", 2.25, 0.0, 0.0, "live"],
  "gauss.signed.p2_5": ["gauss", "gauss", "signed", "p=2.5", 2.5, 0.0, 0.0, "live"],
  "gauss.signed.p2_75": ["gauss", "gauss", "signed", "p=2.75", 2.75, 0.0, 0.0, "live"],
  "gauss.signed.p3_0": ["gauss", "gauss", "signed", "p=3.0", 3.0, 0.0, 0.0, "live"],
  "gauss.signed.whiten_rho1": ["gauss", "gauss", "signed", "whiten", 1.0, 0.0, 0.0, "replay"],
};
export const STATES = Object.fromEntries(Object.entries(ROWS).map(([id, [dataset, matrix, constraint, penalty, p, alpha, lam, status]]) =>
  [id, { id, dataset, dials: { matrix, constraint, penalty }, spec: { p, alpha, lam }, status }]));
export const PLAIN = "ring.geometric.signed.decay";   // the plain circuit: linear, decay, geometric

// ---------------------------------------------------------------- setting names
// The page's names (DESIGN.md "one name per dial setting") for the manifest's values, and back.
const PEN = { decay: "decay", whiten: "whitening" };
const SHAPE = { signed: "linear", nonneg: "rectified", l1: "sparse", nonneg_l1: "rectified sparse" };
const MATRIX = { geometric: "geometric", gauss: "geometric", shifted: "shifted", predictive: "predictive",
  predictive_shuffled: "predictive (shuffled control)", increments_geometric: "geometric (raw increments, control)" };
const fmtP = p => String(+(+p).toPrecision(6));
// settingName(n, value, p?) -> the page's name of a dial setting given as the manifest writes it
export function settingName(n, v, p) {
  if (n === 1) return PEN[v] ?? `p = ${fmtP(p ?? String(v).replace(/^p=/, ""))}`;
  if (n === 2) return SHAPE[v] ?? v;
  return MATRIX[v] ?? v;
}
// a settings object in page names or manifest values -> manifest values
const PEN_IN = { decay: "decay", whitening: "whiten", whiten: "whiten" };
const SHAPE_IN = { linear: "signed", signed: "signed", rectified: "nonneg", nonneg: "nonneg", sparse: "l1", l1: "l1", "rectified sparse": "nonneg_l1", nonneg_l1: "nonneg_l1" };
const MATRIX_IN = { geometric: "geometric", gauss: "gauss", shifted: "shifted", predictive: "predictive", predictive_shuffled: "predictive_shuffled", increments_geometric: "increments_geometric" };
function fromSettings(s = {}) {
  const norm = String(s.norm ?? "decay").replace(/\$/g, "").replace(/\s+/g, "");
  let penalty = PEN_IN[norm], p = penalty === "whiten" ? 1 : 2;
  if (!penalty) { const m = /^p=([0-9.]+)$/.exec(norm); p = m ? +m[1] : NaN; penalty = p === 2 ? "decay" : p === 1 ? "whiten" : `p=${m ? m[1] : "?"}`; }
  return { penalty, p, constraint: SHAPE_IN[s.shape ?? "linear"] ?? s.shape, matrix: MATRIX_IN[s.matrix ?? "geometric"] ?? s.matrix };
}
const matrixKind = m => (m === "shifted" ? "shifted" : m === "predictive" || m === "predictive_shuffled" ? "predictive" : "geometric");
// the dials whose setting differs from the plain circuit (linear, decay, geometric)
export function changedDials(state) {
  const r = typeof state === "object" && state && state.changed ? state : resolve(state);
  return r.changed || [];
}

// ---------------------------------------------------------------- TeX mark-up
const B = n => `\\htmlClass{eq-badge eq-b${n}}{\\textsf{${n}}}`;                    // shown only while dial n is marked
const T = (n, tex) => `${B(n)}\\htmlClass{eq-t eq-d${n}}{${tex}}`;                   // a term dial n sets
const BLANK = n => `\\htmlClass{eq-blank eq-d${n}}{\\htmlClass{eq-badge eq-b${n} eq-on}{\\textsf{${n}}}}`;
const AVG = tex => `\\htmlClass{eq-avg}{${tex}}`;                                     // an average (compare mode)
const TAG = s => `\\;\\htmlClass{eq-tag}{\\text{${s}}}`;
// plain TeX for tests: drop the badges, unwrap every \htmlClass{..}{body}
export function stripTex(tex) {
  let out = "", i = 0;
  const group = j => { let d = 0, k = j; for (; k < tex.length; k++) { if (tex[k] === "{") d++; else if (tex[k] === "}") { d--; if (!d) return k; } } return k; };
  while (i < tex.length) {
    if (tex.startsWith("\\htmlClass{", i)) {
      const c1 = group(i + 10), cls = tex.slice(i + 11, c1), b0 = c1 + 1, b1 = group(b0);
      if (!/\beq-badge\b/.test(cls) || /\beq-blank\b/.test(cls)) out += stripTex(tex.slice(b0 + 1, b1));
      else if (/\beq-on\b/.test(cls)) out += `[${stripTex(tex.slice(b0 + 1, b1)).replace(/\\textsf\{(\d)\}/, "$1")}]`;
      i = b1 + 1;
    } else out += tex[i++];
  }
  return out;
}

// ---------------------------------------------------------------- the resolver
// resolve(state, {online, status}): what a state computes, as the box shows it. Unknown ids resolve to the generic
// `unavailable` entry; status: "unavailable" forces it (e.g. a greyed dial combination), "replay" marks a recording.
export function resolve(state, { online = false, status = null, exact = false } = {}) {
  if (state === "kmeans" || state?.kind === "kmeans") return kmeans();
  if (state && typeof state === "object" && state.blank) return blankOf(state.blank, state.base ?? PLAIN, { online, exact });
  if (state === "blank") return blankOf(1, PLAIN, { online, exact });
  let row;
  if (typeof state === "string") {
    const s = STATES[state];
    if (!s) return unavailable(state, "not a shipped state");
    row = { id: s.id, dataset: s.dataset, ...s.dials, p: s.spec.p, alpha: s.spec.alpha, lam: s.spec.lam, status: s.status };
  } else if (state && typeof state === "object" && state.settings) {
    const d = fromSettings(state.settings);
    const hit = Object.values(STATES).find(s => s.dials.penalty === d.penalty && s.dials.constraint === d.constraint && s.dials.matrix === d.matrix && (!state.dataset || s.dataset === state.dataset));
    row = hit ? { id: hit.id, dataset: hit.dataset, ...hit.dials, p: hit.spec.p, alpha: hit.spec.alpha, lam: hit.spec.lam, status: hit.status }
      : { id: null, dataset: state.dataset ?? null, ...d, alpha: d.matrix === "shifted" ? 0.2 : 0, lam: 0, status: "unshipped" };
  } else return unavailable(String(state), "no state given");
  if (status === "unavailable") return unavailable(row.id, "not offered");
  const r = circuitOf(row, { online, exact });
  if (status === "replay") r.replay = true;
  return r;
}

function base(kind, extra) {
  return { kind, id: null, name: "", nameHtml: "", qualifier: "", qualifierIn: "box", inference: [], learning: [], fit: "", fitLines: null, compact: "",
    nonlocal: false, replay: false, settings: {}, changed: [], p: null, dataset: null, ...extra };
}
function finish(r) {
  r.nameHtml = r.nameHtml || esc(r.name);
  if (!r.fitLines) r.fitLines = [r.fit];
  r.text = { inference: r.inference.map(stripTex).join(" ; "), learning: r.learning.map(stripTex).join(" ; "), fit: stripTex(r.fit), compact: stripTex(r.compact) };
  return r;
}
const esc = s => String(s).replace(/[&<>]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));

function unavailable(id, why) {
  return finish(base("unavailable", { id, name: "Not available", qualifier: why, inference: ["\\text{—}"], learning: ["\\text{—}"], fit: "\\text{—}", compact: "\\text{—}" }));
}

function kmeans() {
  return finish(base("kmeans", {
    id: "kmeans", name: "k-means (Lloyd's algorithm)",
    // the constraint under the argmin (an unconstrained least-squares argmin is not the nearest centre), then what
    // the symbol means
    inference: ["y=\\arg\\min_{y\\in\\{e_1,\\dots,e_k\\}}\\lVert x-Ay\\rVert^2", CONT + "e_j:\\ \\text{one 1, the rest 0}"],
    learning: ["\\text{each centre}\\leftarrow\\text{the mean of its points}", "\\text{(an empty group keeps its centre)}"],
    fit: "\\lVert X-AY\\rVert^2",
  }));
}

// the circuit's formulas for one setting of the three dials (MATH.md 2.1-2.3, 4; unit gains)
function circuitOf(row, { online, exact = false }) {
  const { penalty, constraint, matrix } = row, p = penalty === "decay" ? 2 : penalty === "whiten" ? 1 : +row.p;
  const kind = matrixKind(matrix), nn = constraint === "nonneg" || constraint === "nonneg_l1", l1 = constraint === "l1" || constraint === "nonneg_l1";
  const r = base("circuit", { id: row.id, dataset: row.dataset, p, replay: row.status === "replay", nonlocal: p !== 1 && p !== 2 });
  r.settings = { 1: settingName(1, penalty, p), 2: settingName(2, constraint), 3: settingName(3, matrix) };
  r.changed = [penalty !== "decay" && 1, constraint !== "signed" && 2, kind !== "geometric" && 3].filter(Boolean);
  r.parts = { p, nn, l1, kind, penalty, constraint, matrix, online, exact };
  // names (blueprint 3.3 table; MATH.md 0.4, 4). The signed PCA family analyses the second moment about zero, not
  // the covariance (MATH.md 0.7, section 1: the ring's top uncentred mode is the constant one), and says so.
  const pTxt = fmtP(p), UNC = "of the second moment (uncentred)", OUTSIDE = "features computed outside the circuit";
  if (row.status === "replay" && penalty === "whiten") { r.name = "PCA whitening with equal rates"; r.qualifier = "this run fails: a recording"; }
  else if (matrix === "predictive_shuffled") { r.name = "Symmetric NMF of a shuffled predictive similarity (control)"; r.qualifier = OUTSIDE; }
  else if (matrix === "increments_geometric") { r.name = "Symmetric NMF of the increments' similarities (control)"; }
  else if (kind === "predictive") {
    r.name = nn ? "Symmetric NMF of the predictive similarity" + (l1 ? ", with an activity cost" : "") : "Canonical-correlation (CCA) subspace of past scores";
    r.qualifier = OUTSIDE;
  } else if (kind === "shifted") {
    if (constraint === "signed") r.name = "Principal subspace of the shifted similarity";
    else if (constraint === "l1") r.name = "Similarity fit to the shifted similarity, with an activity cost";
    else { r.name = "Symmetric NMF of the shifted similarity" + (l1 ? ", with an activity cost" : ""); r.qualifier = "a nonnegative fit; negative targets cannot be met"; }
  } else if (constraint === "signed") {
    if (p === 2) { r.name = "Principal subspace (PCA)"; r.qualifier = UNC; }
    else if (p === 1) { r.name = "PCA whitening"; r.qualifier = UNC; }
    else { r.name = p < 2 ? `Between PCA and whitening (p = ${pTxt})` : `Sharpened PCA (p = ${pTxt})`; r.qualifier = `${UNC}; not a local rule`; }
  } else if (constraint === "nonneg") { r.name = "Symmetric NMF of the input similarities"; r.qualifier = "not NMF of the data"; r.qualifierIn = "first"; }
  else if (constraint === "nonneg_l1") r.name = "Symmetric NMF of the input similarities, with an activity cost";
  else if (constraint === "l1") r.name = "Similarity fit with an activity cost";
  if (p !== 2 && constraint !== "signed") { r.qualifier = r.qualifier || "not certified for this activity constraint"; }
  if (r.nonlocal && !/not a local rule/.test(r.qualifier)) r.qualifier = r.qualifier ? r.qualifier + "; not a local rule" : "not a local rule";
  Object.assign(r, formulas(r.parts, { online, exact }));
  return finish(r);
}

// the formulas, with each dial's terms wrapped (T) so that marking toggles classes only. Every rule is its own line;
// an expression too long for a 260 px rail breaks at a fixed point onto a continuation line (CONT, indented 1 em).
const CONT = "\\quad ";
const unCont = s => s.replace(/^\\quad /, "");
// Two forms (decision E5): the default, shown in every mode, has no constants or prefactors beyond what the rules
// need (unit gains; the fit is ‖K − YᵀY‖² with its variants named in words); `exact: true` gives the exact forms
// (the fit's coefficient ¼T⁻², the cost's λ, the predictive table cGGᵀ, the dormant-unit convention), for dropdowns.
function formulas({ p, nn, l1, kind, penalty, constraint }, { online, exact = false, blank = null }) {
  const avg = s => (online ? s : `\\langle ${s}\\rangle`);
  const xin = kind === "predictive" ? T(3, "\\tilde x") : "x";
  // inference: y = argmin_{constraint} 1/2 y'My - y'(drive) + cost. The constraint's badge stands before the argmin,
  // at full size, not inside the subscript.
  const head = blank !== 2 && nn ? `y=${B(2)}\\arg\\min_{\\htmlClass{eq-t eq-d2}{y\\ge0}}` : "y=\\arg\\min_{y}";
  const cost = blank === 2 ? `+${BLANK(2)}` : !l1 ? "" : constraint === "nonneg_l1" ? `+${T(2, "\\lambda\\mathbf 1^\\top y")}` : `+${T(2, "\\lambda\\lVert y\\rVert_1")}`;
  const drive = kind === "shifted" ? `(\\cW{W}${xin}${T(3, "-\\theta")})` : `\\cW{W}${xin}`;
  const body = `\\tfrac12\\,y^\\top \\cM{M}y-y^\\top ${drive}${cost}`;
  const inference = kind === "shifted" || l1 ? [head, CONT + body] : [`${head}\\ ${body}`];
  // MATH.md 2.5: with a constrained or penalised response, a unit silent on every sample is frozen (dormant) and the
  // problem is solved over the live units only
  if (exact && constraint !== "signed") inference.push(CONT + "\\htmlClass{eq-cond}{\\text{over live units; dormant ones fixed at 0}}");
  // learning: one line per rule
  const mTerm = blank === 1 ? BLANK(1) : penalty === "decay" ? T(1, "M") : penalty === "whiten" ? T(1, "I") : T(1, "M^{p-1}");
  const learning = [`\\Delta \\cW{W}\\propto ${AVG(avg(`y${xin}^\\top`))}-W`,
    `\\Delta \\cM{M}\\propto ${AVG(avg("yy^\\top"))}-${mTerm}` + (penalty !== "decay" && penalty !== "whiten" && blank !== 1 ? TAG("not local") : "")];
  if (kind === "shifted") learning.push(T(3, `\\Delta\\theta\\propto\\alpha\\,${avg("y")}-\\theta`));
  // what the two steps fit together. Default: the main term, then the constraint ("subject to"), the table's variant
  // and the cost in words, each a continuation line when the line would be long. Exact: the coefficients, the
  // cost's λ term and the table as a formula.
  const xf = kind === "predictive" ? "\\tilde x" : "x";
  let fitLines;
  if (blank === 1) fitLines = [BLANK(1)];
  else if (exact) {
    const cons = blank === 2 ? "" : nn ? T(2, "Y\\ge0") : "";
    const fcost = blank === 2 ? `+${BLANK(2)}` : !l1 ? "" : constraint === "nonneg_l1" ? `+${T(2, "\\lambda\\langle\\mathbf 1^\\top y\\rangle")}` : `+${T(2, "\\lambda\\langle\\lVert y\\rVert_1\\rangle")}`;
    const table = blank === 3 ? BLANK(3) : kind === "shifted" ? T(3, "K-\\alpha\\mathbf 1\\mathbf 1^\\top") : kind === "predictive" ? T(3, "cGG^\\top") : "K";
    const withTail = (main, long) => {
      if (!fcost && !cons) return [main];
      if (!long) return [`${main}${fcost}${cons ? `,\\ ${cons}` : ""}`];
      return fcost ? [main, CONT + fcost + (cons ? `,\\ ${cons}` : "")] : [`${main},`, CONT + cons];
    };
    if (penalty === "decay") fitLines = withTail(`\\tfrac14T^{-2}\\lVert ${table}-Y^\\top Y\\rVert^2`, l1 || kind === "shifted");
    else if (penalty === "whiten") fitLines = withTail(`\\max\\ \\lVert\\langle y${xf}^\\top\\rangle\\rVert^2\\ \\text{with}\\ ${T(1, "\\langle yy^\\top\\rangle\\preceq I")}`, true);
    else fitLines = [`-\\tfrac12\\lVert\\langle y${xf}^\\top\\rangle\\rVert^2+${T(1, "\\tfrac{p-1}{2p}\\operatorname{tr}\\langle yy^\\top\\rangle^{p/(p-1)}")}`];
  } else {
    const W_ = s => `\\text{${s}}`;
    const consTerm = blank === 2 ? BLANK(2) : nn ? T(2, "Y\\ge0") : "";
    const tails = [];
    if (blank !== 2 && l1) tails.push(T(2, W_("with an activity cost")));
    if (blank !== 3 && kind === "shifted") tails.push(T(3, W_("with the shifted table")));
    if (blank !== 3 && kind === "predictive") tails.push(T(3, `${W_("with")}\\ K\\ ${W_("of")}\\ \\tilde x`));
    const table = blank === 3 ? BLANK(3) : "K";
    let main;
    if (penalty === "decay") main = `\\lVert ${table}-Y^\\top Y\\rVert^2`;
    else if (penalty === "whiten") main = `\\max\\ \\lVert\\langle y${xf}^\\top\\rangle\\rVert^2`;
    else main = `-\\tfrac12\\lVert\\langle y${xf}^\\top\\rangle\\rVert^2+${T(1, "\\tfrac{p-1}{2p}\\operatorname{tr}\\langle yy^\\top\\rangle^{p/(p-1)}")}`;
    // the constraint joins the main line when nothing else follows it; every further piece is its own continuation
    // line (whitening: the covariance bound and the constraint share one "subject to")
    const subj = s => `${W_("subject to")}\\ ${s}`;
    let first;
    if (penalty === "whiten") first = [main, CONT + subj(T(1, "\\langle yy^\\top\\rangle\\preceq I") + (consTerm ? `,\\ ${consTerm}` : ""))];
    else if (!consTerm) first = [main];
    else if (penalty === "decay" && !tails.length) first = [`${main}\\ ${blank === 2 ? consTerm : subj(consTerm)}`];
    else first = [main, CONT + (blank === 2 ? consTerm : subj(consTerm))];
    fitLines = [...first, ...tails.map(t => CONT + t)];
  }
  const fit = fitLines.map(unCont).join(" ");
  // compact: only the terms that differ from the plain circuit, each after its badge (one sample's moments when
  // online; the matrix power keeps its "not local" tag, since compact shows no header)
  const ch = [];
  if (penalty !== "decay") ch.push(`${B(1)}\\Delta M\\propto${avg("yy^\\top")}-${penalty === "whiten" ? "I" : "M^{p-1}"}` + (penalty !== "whiten" ? TAG("not local") : ""));
  if (constraint !== "signed") ch.push(`${B(2)}${nn ? "y\\ge0" : ""}${nn && l1 ? ",\\ " : ""}${l1 ? (constraint === "nonneg_l1" ? "+\\lambda\\mathbf 1^\\top y" : "+\\lambda\\lVert y\\rVert_1") : ""}`);
  if (kind === "shifted") ch.push(`${B(3)}Wx-\\theta`);
  if (kind === "predictive") ch.push(`${B(3)}\\tilde x`);
  const compactParts = ch.length ? ch : ["\\text{the plain circuit}"], compact = compactParts.join("\\qquad ");
  // end of learning (rest): what the synapses hold at an exact batch fixed point (MATH.md 0.3: with lateral decay
  // they track the averages while learning and equal them only there; a stopped run need not be one)
  const restM = penalty === "decay" ? `\\cM{M}=${AVG("\\langle yy^\\top\\rangle")}` : penalty === "whiten" ? `\\langle yy^\\top\\rangle=I` : `\\cM{M}^{p-1}=\\langle yy^\\top\\rangle`;
  const rest = [`\\cW{W}=${AVG(`\\langle y${kind === "predictive" ? "\\tilde x" : "x"}^\\top\\rangle`)}`, restM];
  if (kind === "shifted") rest.push("\\theta=\\alpha\\langle y\\rangle");
  // compare (hero steps 2 and 3): least squares, for comparison, above the circuit's lines
  const cmpInference = "y=\\arg\\min_y\\ \\tfrac12\\,y^\\top(\\cM{A^\\top A})y-y^\\top(\\cW{A^\\top}x)";
  const cmpLearning = `A=${AVG("\\langle xy^\\top\\rangle")}${AVG("\\langle yy^\\top\\rangle")}^{-1}\\ \\htmlClass{eq-cond}{\\text{when invertible}}`;
  return { inference, learning, fit, fitLines, compact, compactParts, rest, cmpInference, cmpLearning };
}

function blankOf(n, baseId, { online, exact }) {
  const b = resolve(baseId, { online, exact });
  if (b.kind !== "circuit") return b;
  const r = { ...b, kind: "blank", blank: n, base: b.id }, D = DIALS[n - 1];
  r.name = `The term set by ${D ? D.name : `dial ${n}`}`; r.nameHtml = `The term set by ${dialBadgeHtml(n)} ${esc(D ? D.name : `dial ${n}`)}`; r.qualifier = ""; r.qualifierIn = "box";
  Object.assign(r, formulas(b.parts, { online, exact, blank: n }));
  return finish(r);
}

// ---------------------------------------------------------------- the component
const TIER = {
  circuit: { inference: "fast · the activity settles", learning: "slow · the synapses change" },
  rest: { inference: "fast · the activity settles", learning: "at an exact batch fixed point" },
  kmeans: { inference: "patterns fixed", learning: "codes fixed" },
};
const ALL = ["tiers", "inference", "learning", "fit", "name"];
export function eqbox(el, o = {}) {
  let st = { state: PLAIN, mode: "circuit", mark: [], blank: null, reveal: ALL, online: false, name: null, exact: false, compare: false, ...o };
  const head = h("div", { class: "eq-head" }), nameEl = h("div", { class: "eq-name" }), qual = h("div", { class: "eq-qual" });
  head.append(nameEl, qual);
  const tier = id => {
    const lab = h("div", { class: "eq-tl" }, h("b", { text: id === "inference" ? "Inference" : "Learning" }), h("span", { class: "eq-gl" }));
    const lines = h("div", { class: "eq-lines" });
    return { el: h("div", { class: "eq-tier", "data-tier": id }, lab, lines), gl: lab.lastChild, lines };
  };
  const inf = tier("inference"), lrn = tier("learning");
  const fitLines = h("div", { class: "eq-lines" });
  const fit = h("div", { class: "eq-fit", "data-tier": "fit" }, h("span", { class: "eq-fl", text: "together they fit" }), fitLines);
  const compactLine = h("div", { class: "eq-lines eq-compact-line" });
  const infoEl = h("div", { class: "eq-info", "aria-live": "polite" });
  const root = h("div", { class: "eqbox" }, head, inf.el, lrn.el, fit, compactLine, infoEl);
  el.replaceChildren(root);
  let info = null, texKey = "", headKey = "";

  // one line of maths; a line starting with CONT continues the one above (indented)
  const tex = (s, cls) => {
    const cont = s.startsWith(CONT);
    const d = h("div", { class: "eq-line" + (cont ? " eq-cont" : "") + (cls ? " " + cls : "") });
    if (cont) s = unCont(s);
    if (window.katex) {
      try { window.katex.render(s, d, { throwOnError: false, macros: { ...MACROS }, trust: c => c.command === "\\htmlClass", strict: false }); }
      catch { d.textContent = s; }
    } else d.textContent = s;
    return d;
  };
  const labelled = (label, lines, cls) => h("div", { class: "eq-pair " + (cls || "") }, h("span", { class: "eq-pl", text: label }), ...[].concat(lines).map(s => tex(s)));

  function render() {
    const r = info, mode = r.kind === "kmeans" ? "kmeans" : st.mode;
    root.dataset.mode = mode;
    // header and qualifier (HTML, no TeX)
    const nm = st.name ?? r.nameHtml, q = r.qualifierIn === "details" ? "" : r.qualifier;
    const hk = `${mode}|${nm}|${q}|${r.replay}`;
    if (hk !== headKey) {
      headKey = hk;
      nameEl.innerHTML = nm || ""; qual.textContent = q || ""; qual.hidden = !q;
      head.hidden = mode === "compact";
      if (r.replay) nameEl.append(h("span", { class: "eq-replay", text: "replay" }));
    }
    const cmp = mode === "compare" && st.compare === true && !!r.cmpInference;   // the least-squares rows only on request
    const tk = JSON.stringify([mode, cmp, r.id, r.kind, r.blank, st.online, r.inference, r.learning, r.fitLines, r.compact]);
    if (tk === texKey) return;
    texKey = tk;
    const g = TIER[mode === "kmeans" || mode === "rest" ? mode : "circuit"];
    inf.gl.textContent = g.inference; lrn.gl.textContent = g.learning + (st.online && mode !== "kmeans" && mode !== "rest" ? " · one sample" : "");
    inf.lines.replaceChildren(); lrn.lines.replaceChildren(); fitLines.replaceChildren(); compactLine.replaceChildren();
    // compact: the changed terms in a row that wraps between dials, never inside one
    if (mode === "compact") { (r.compactParts || [r.compact]).forEach(s => compactLine.append(tex(s))); return; }
    if (cmp) {
      inf.lines.append(labelled("least squares, for comparison", r.cmpInference, "eq-cmp"), labelled("circuit", r.inference));
      lrn.lines.append(labelled("least squares, for comparison", r.cmpLearning, "eq-cmp"), labelled("circuit", r.learning));
    } else {
      const L = mode === "rest" && r.rest ? r.rest : r.learning;
      r.inference.forEach(s => inf.lines.append(tex(s)));
      L.forEach(s => lrn.lines.append(tex(s)));
    }
    r.fitLines.forEach(s => fitLines.append(tex(s)));
    // a highlighted term says which dial and setting it is (pointer, tap or focus; persists until the next one)
    root.querySelectorAll(".eq-t").forEach(t => {
      const n = +(/eq-d(\d)/.exec(t.className) || [])[1];
      t.dataset.dial = n;
    });
  }
  function syncMarks() {
    const mk = st.mark === "changed" ? info.changed || [] : (st.mark || []);
    root.dataset.mark = mk.map(m => (typeof m === "number" ? "d" + m : m)).join(" ");
    root.dataset.reveal = (st.reveal || ALL).join(" ");
    root.querySelectorAll(".eq-t").forEach(t => {
      const on = mk.includes(+t.dataset.dial);
      t.classList.toggle("eq-hl", on);
      if (on) { t.tabIndex = 0; t.setAttribute("role", "button"); t.setAttribute("aria-label", say(+t.dataset.dial)); }
      else { t.removeAttribute("tabindex"); t.removeAttribute("role"); t.removeAttribute("aria-label"); }
    });
    root.classList.toggle("has-marks", mk.some(m => typeof m === "number"));
    fitWidth();
  }
  // Every line is designed to fit a 260 px rail at the box's size. A host narrower than that shrinks an overflowing
  // line (never below 80 %) instead of wrapping it; checked on each change and when the box's width changes.
  let fitW = -1;
  function fitWidth() {
    fitW = root.clientWidth;
    if (!fitW) return;
    for (const l of root.querySelectorAll(".eq-line")) {
      l.style.fontSize = "";
      const w = l.parentElement.clientWidth, need = l.scrollWidth;   // the room the line has, not its own box
      if (w && need > w + 0.5) l.style.fontSize = `${Math.max(0.8, w / need) * parseFloat(getComputedStyle(l).fontSize)}px`;
    }
  }
  const ro = typeof ResizeObserver === "function" ? new ResizeObserver(() => { if (root.clientWidth !== fitW) fitWidth(); }) : null;
  ro?.observe(root);
  const say = n => { const D = DIALS[n - 1]; return D ? `dial ${n}, ${D.name}: ${info.settings?.[n] ?? ""}` : ""; };
  const showInfo = n => { const D = DIALS[n - 1]; if (!D) return; infoEl.innerHTML = `${dialBadgeHtml(n)} ${D.name}: ${esc(info.settings?.[n] ?? "")}`; renderMath(infoEl); };
  const pick = e => { const t = e.target.closest?.(".eq-t.eq-hl"); if (t && root.contains(t)) showInfo(+t.dataset.dial); };
  root.addEventListener("pointerover", pick); root.addEventListener("click", pick); root.addEventListener("focusin", pick);

  function set(d = {}) {
    const prev = st; st = { ...st, ...d };
    const needResolve = !info || d.state !== undefined && d.state !== prev.state || d.online !== undefined && d.online !== prev.online || d.blank !== undefined && d.blank !== prev.blank
      || d.exact !== undefined && !!d.exact !== !!prev.exact;
    if (needResolve) {
      info = st.blank && !(typeof st.state === "object" && st.state?.blank) && st.state !== "kmeans"
        ? resolve({ blank: st.blank, base: typeof st.state === "string" && st.state !== "blank" ? st.state : PLAIN }, { online: st.online, exact: !!st.exact })
        : resolve(st.state, { online: st.online, exact: !!st.exact });
      if (st.mode === "kmeans" && info.kind !== "kmeans") info = resolve("kmeans");
      infoEl.textContent = "";
    }
    render();
    syncMarks();
  }
  set({});
  return { el: root, set, get info() { return info; }, destroy() { ro?.disconnect(); el.replaceChildren(); } };
}
