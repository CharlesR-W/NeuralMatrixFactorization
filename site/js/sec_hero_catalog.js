// The hero's dial vocabulary, the extended dial grid (the manifest's 48 hero cells plus the controls and the Gaussian
// set), one description per certified state (title, short name and the reference runs' gist; the objective and rule
// fields were the retired zoo's), the short reasons beside a struck-through setting, and the "which preset is in the
// hero" channel.
// Every statement here is from docs/MATH.md (section numbers in the comments). beta = gamma = 1 in every preset.

// ---------------------------------------------------------------- the hero's current state, for the zoo
const listeners = new Set();
let current = null;
export const heroState = {
  get: () => current,
  set(id) { if (id === current) return; current = id; listeners.forEach(f => f(id)); },
  on(fn) { listeners.add(fn); return () => listeners.delete(fn); },
};

export const BASELINE = "ring.geometric.signed.decay";

// TeX helpers: \htmlClass is the one command main.js trusts; hz-chg marks the term that differs from the baseline.
export const hl = s => `\\htmlClass{hz-chg}{${s}}`;

// small glyphs of the f-I curves (MATH.md 2.2.1), for the constraint dial
const glyph = d => `<svg class="hz-glyph" viewBox="0 0 14 14" width="14" height="14" aria-hidden="true"><path d="M1 8h12M7 1v12" stroke="currentColor" stroke-opacity=".28" stroke-width="1"/><path d="${d}" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/></svg>`;

// ---------------------------------------------------------------- dials
export const MATRIX = [
  { value: "geometric", label: "geometric", short: "geometric", hero: true,
    note: "$\\cK{K}=X^\\top X$: how alike two stimuli of the ring code are." },
  { value: "shifted", label: "shifted", short: "shifted", hero: true,
    note: "$K_\\alpha=K-\\alpha\\mathbf 1\\mathbf 1^\\top$ with $\\alpha=0.2$, implemented by an adaptive threshold $\\theta$." },
  { value: "predictive", label: "predictive", short: "predictive", hero: true,
    note: "$cGG^\\top$ of a noisy rotation, from predictive features $\\tilde x\\propto Bp$ computed offline from uncentred moments (that step is nonlocal)." },
  { value: "predictive_shuffled", label: "shuffled", short: "control: shuffled pairing", hero: false,
    note: "Control: the same past increments with the future pairing shuffled before the features are built." },
  { value: "increments_geometric", label: "increments", short: "control: raw increments", hero: false,
    note: "Control: plain geometric similarity of the raw increments $p_t$ (rescaled to unit mean squared norm), no prediction." },
  { value: "gauss", label: "Gaussian", short: "Gaussian cloud", hero: false,
    note: "8 dimensions, 400 samples with an exact sample spectrum (3, 2, 1.3, 0.8, …): the cloud of <a href=\"#dials-fig-norm\">the normalization dial</a>." },
];
export const CONSTRAINT = [
  { value: "signed", label: `${glyph("M1.5 12.5L12.5 1.5")}linear`, short: "linear",
    note: "Linear: $y_a=q_a/M_{aa}$, from the net drive $q_a$." },
  { value: "nonneg", label: `${glyph("M1.5 8H7L12.5 1.5")}rectified`, short: "rectified",
    note: "Rectified: $y_a=[q_a]_+/M_{aa}$, so $y\\ge0$." },
  { value: "l1", label: `${glyph("M1.5 13L4.6 8H9.4L12.5 3")}sparse`, short: "sparse",
    note: "Sparse: $y_a=\\operatorname{sign}(q_a)\\,[|q_a|-\\lambda]_+/M_{aa}$, from the cost $\\lambda\\lVert y\\rVert_1$." },
  { value: "nonneg_l1", label: `${glyph("M1.5 8H9L12.5 3")}rectified sparse`, short: "rectified sparse",
    note: "Rectified sparse: $y_a=[q_a-\\lambda]_+/M_{aa}$, from the cost $\\lambda\\mathbf 1^\\top y$ with $y\\ge0$." },
];
export const PENALTY = [
  { value: "decay", label: "decay", short: "decay ($p=2$)", p: 2, main: true,
    note: "$\\Delta \\cM{M}\\propto yy^\\top-\\gamma M$ ($p=2$). Every term is local to its synapse." },
  { value: "whiten", label: "whitening", short: "whitening ($p=1$)", p: 1, main: true,
    note: "$\\Delta \\cM{M}\\propto yy^\\top-\\gamma I$ ($p=1$): the rule subtracts a fixed $\\gamma I$. Local." },
  { value: "p=1.5", label: "$p=1.5$", short: "$p=1.5$", p: 1.5,
    note: "$\\Delta \\cM{M}\\propto yy^\\top-\\gamma M^{1/2}$: a matrix power, so <b>not a local rule</b>." },
  { value: "p=3", label: "$p=3$", short: "$p=3$", p: 3,
    note: "$\\Delta \\cM{M}\\propto yy^\\top-\\gamma M^{2}$: a matrix power, so <b>not a local rule</b>. With linear neurons its principal fixed point is linearly stable only for $\\rho=\\eta_M/\\eta_W>\\rho^*$." },
];
export const MATRIX_BY = Object.fromEntries(MATRIX.map(o => [o.value, o]));
export const CONSTRAINT_BY = Object.fromEntries(CONSTRAINT.map(o => [o.value, o]));
export const PENALTY_BY = Object.fromEntries(PENALTY.map(o => [o.value, o]));

// The Gaussian set's states as penalty settings (the dial offers four of the nine p values; dial 1's section has all).
const GAUSS = { whiten: "gauss.signed.p1_0", "p=1.5": "gauss.signed.p1_5", decay: "gauss.signed.p2_0", "p=3": "gauss.signed.p3_0" };
const RHO1 = "gauss.signed.whiten_rho1";
const CONTROL = { predictive_shuffled: "rotation.shuffled.nonneg.decay", increments_geometric: "rotation.increments.nonneg.decay" };

// The hero's dial 1 offers the two local settings (main: true); p = 1.5 and p = 3 sit under "More controls".

// The state for three dial settings over the extended grid: {state, status} or {state: null, reason}.
export function cellOf(m, { matrix, constraint, penalty }) {
  if (MATRIX_BY[matrix]?.hero) {
    const c = m.heroCell({ matrix, constraint, penalty });
    return c.state ? { state: c.state, status: c.status } : { state: null, reason: c.reason };
  }
  if (matrix === "gauss") {
    if (constraint !== "signed") return { state: null, reason: "Not run: the Gaussian cloud was run with linear neurons only." };
    return { state: GAUSS[penalty], status: "live" };
  }
  if (constraint === "nonneg" && penalty === "decay") return { state: CONTROL[matrix], status: "live" };
  if (constraint !== "signed" && penalty !== "decay") return { state: null, reason: PFAM };
  return { state: null, reason: "Not run: the controls were run with rectified neurons and decay only." };
}

// Dial settings of a state over the extended grid. The failing replay sits on the Gaussian whitening cell; the other
// five Gaussian states (p = 1.25, 1.75, 2.25, 2.5, 2.75) are no penalty setting, so their penalty is null.
export function dialsOf(m, id) {
  const hd = m.heroDialsOf(id);
  if (hd) return hd;
  if (!m.has(id)) return null;
  if (m.state(id).dataset === "gauss") {
    const pen = id === RHO1 ? "whiten" : Object.keys(GAUSS).find(k => GAUSS[k] === id) ?? null;
    return { matrix: "gauss", constraint: "signed", penalty: pen };
  }
  for (const [mat, sid] of Object.entries(CONTROL)) if (sid === id) return { matrix: mat, constraint: "nonneg", penalty: "decay" };
  return null;
}

// ---------------------------------------------------------------- one description per state
// title and short: names in the hero. gist: what the reference runs found at their end (the hero shows it after "At
// the end of the reference runs:"; no constants, FIXES3 E5). objective and rule, for the retired zoo's eight cards: the reduced objective J(Y) (MATH.md 4 table; unit
// gains) and the activity map and plasticity rules with the changed term(s) marked.
const RULE = ({ act = "y_a=q_a/M_{aa}", u = "", x = "x", dM = "yy^\\top-M", th = "" } = {}) =>
  `$\\begin{aligned}&${act}${u ? `\\\\&${u}` : ""}\\\\&\\Delta W\\propto y${x}^\\top-W\\\\&\\Delta M\\propto ${dM}${th ? `\\\\&${th}` : ""}\\end{aligned}$`;
const SHIFT = { u: `u=Wx-${hl("\\theta")}`, th: hl("\\Delta\\theta\\propto\\alpha y-\\theta") };
const SM = (K, extra = "") => `$\\tfrac{1}{4T^2}\\lVert ${K}-Y^\\top Y\\rVert_F^2${extra}$`;
const gaussP = p => ({ title: `Gaussian cloud, $p=${p}$`, short: `Gaussian, $p=${p}$`, gist: "" });

export const INFO = {
  "ring.geometric.signed.decay": {
    title: "PCA subspace", short: "PCA subspace",
    objective: SM("K"), rule: RULE(),
    gist: "Linear neurons with decay span the top 7 eigendirections of the input, in a seed-dependent rotation.",
  },
  "ring.geometric.signed.whiten": {
    title: "Whitening", short: "whitening",
    objective: `$\\min\\,-\\tfrac12\\lVert C_{yx}\\rVert_F^2$ s.t. $${hl("C_{yy}\\preceq I")}$`, rule: RULE({ dM: `yy^\\top-${hl("I")}` }),
    gist: "The same subspace, with a flat output spectrum.",
  },
  "ring.geometric.signed.p1_5": {
    title: "Between PCA and whitening", short: "$p=1.5$",
    gist: "Output variances are the square roots of the top input variances: a partly flattened spectrum. The rule is a matrix power, not local.",
  },
  "ring.geometric.signed.p3": {
    title: "Sharpening, $p=3$", short: "$p=3$",
    objective: `$-\\tfrac12\\lVert C_{yx}\\rVert_F^2+${hl("\\tfrac13\\operatorname{tr}C_{yy}^{3/2}")}$`, rule: RULE({ dM: `yy^\\top-${hl("M^{2}")}` }),
    gist: "Output variances are the squares of the top input variances, with the lateral rate 8 times the feedforward one. The rule is a matrix power, not local.",
  },
  "ring.shifted.signed.decay": {
    title: "Shifted, linear", short: "shifted linear",
    gist: "The table is shifted: a constant, 0.2, is subtracted from every entry of $K$, through an adaptive threshold.",
  },
  "ring.geometric.nonneg.decay": {
    title: "Rectified tiling", short: "rectified tiling",
    objective: SM("K", `,\\ ${hl("Y\\ge0")}`), rule: RULE({ act: `y_a=${hl("[q_a]_+")}/M_{aa}` }),
    gist: "Seven evenly spaced single bumps, each active over about 255°.",
  },
  "ring.shifted.nonneg.decay": {
    title: "Shifted tiling", short: "shifted tiling",
    objective: SM(hl("K_\\alpha"), `,\\ ${hl("Y\\ge0")}`), rule: RULE({ act: `y_a=${hl("[q_a]_+")}/M_{aa}`, ...SHIFT }),
    gist: "With the shift the seven fields narrow from about 255° to 120°.",
  },
  "ring.geometric.l1.decay": {
    title: "Sparse", short: "sparse",
    objective: SM("K", `+${hl("\\lambda\\langle\\lVert y\\rVert_1\\rangle")}`), rule: RULE({ act: `y_a=${hl("\\operatorname{sign}(q_a)[|q_a|-\\lambda]_+")}/M_{aa}` }),
    gist: "Single bumps of either sign: support 213° in the four seeds with seven live units, 258° in the seed that kept six.",
  },
  "ring.geometric.nonneg_l1.decay": {
    title: "Rectified sparse", short: "rectified sparse",
    objective: SM("K", `+${hl("\\lambda\\langle\\mathbf 1^\\top y\\rangle")},\\ ${hl("Y\\ge0")}`), rule: RULE({ act: `y_a=${hl("[q_a-\\lambda]_+")}/M_{aa}` }),
    gist: "Narrower bumps, support about 156°.",
  },
  "ring.shifted.nonneg_l1.decay": {
    title: "Shifted, rectified sparse", short: "shifted rectified sparse",
    gist: "Fields of about 111°.",
  },
  "rotation.predictive.nonneg.decay": {
    title: "Predictive tiling", short: "predictive tiling",
    objective: SM(hl("cGG^\\top"), `,\\ ${hl("Y\\ge0")}`), rule: RULE({ act: `y_a=${hl("[q_a]_+")}/M_{aa}`, x: hl("\\tilde x") }),
    gist: "Phase-locked responses (mean lock 0.88); an in-sample decode on active samples errs by 2.9° (90° for independent uniform angles).",
  },
  "rotation.predictive.signed.decay": {
    title: "Predictive subspace", short: "predictive linear",
    gist: "Two linear units span the top two past-score directions and are well fit by cos/sin of the phase (mean $R^2$ 0.96).",
  },
  "rotation.shuffled.nonneg.decay": {
    title: "Control: shuffled pairing", short: "shuffled control",
    gist: "Most of the phase lock is lost (0.57 for this shuffle; 0.27-0.59 over 8 shuffles × 2 data seeds), but not all.",
  },
  "rotation.increments.nonneg.decay": {
    title: "Control: raw increments", short: "increments control",
    gist: "Raw increments $p_{\\rm n}=p/\\sqrt{\\langle\\lVert p\\rVert^2\\rangle}$: phase lock 0.04-0.06; in-sample decode error on active samples 84-86° (90° for independent uniform angles).",
  },
  "gauss.signed.p1_0": {
    title: "Whitening a Gaussian cloud", short: "Gaussian, whitening",
    gist: `Flat output spectrum, with the lateral rate twice the feedforward one; with equal rates it fails (<a href="#hero?hero.step=all&hero.preset=${RHO1}">the replay</a>).`,
  },
  "gauss.signed.p1_25": gaussP("1.25"),
  "gauss.signed.p1_5": gaussP("1.5"),
  "gauss.signed.p1_75": gaussP("1.75"),
  "gauss.signed.p2_0": { title: "Gaussian cloud, PCA", short: "Gaussian, $p=2$", gist: "" },
  "gauss.signed.p2_25": gaussP("2.25"),
  "gauss.signed.p2_5": gaussP("2.5"),
  "gauss.signed.p2_75": gaussP("2.75"),
  "gauss.signed.p3_0": gaussP("3"),
  [RHO1]: {
    title: "Whitening with equal rates", short: "whitening, $\\rho=1$ (fails)",
    gist: "With equal rates the principal fixed point of the flow is linearly unstable (it needs a rate ratio above 1.27), and the run failed.",
  },
};

export const describe = id => INFO[id] || { title: id, short: id, gist: "" };

// Which dials differ from the baseline (geometric / signed / decay); the extra matrices count as the matrix dial.
export function movedDials(d) {
  const out = [];
  if (d.matrix !== "geometric") out.push("matrix");
  if (d.constraint !== "signed") out.push("constraint");
  if (d.penalty !== "decay") out.push("penalty");
  return out;
}

// The manifest's reasons and notes are written for the lab; the reader sees these plain versions (tex: for
// KaTeX-rendered places). Unknown text passes through with its code names made readable.
const PFAM = "Whitening and the $p=1.5$, $p=3$ settings are offered here only for linear neurons.";
const PLAIN = [
  [/^Nonnegative outputs with a whitening target/, "In the reference runs with rectified neurons and whitening (16 of 16 at k = 9, over two lateral gains, two shifts and two rate ratios; 2 of 2 at k = 7) the lateral weights lost positive definiteness. An exact whitening fixed point would need nonnegative rows with disjoint supports."],
  [/^Converges, but to seed-dependent/, "In these runs the outcome depended on the seed: 5 seeds gave 3-4 distinct final objective values (λ = 0.002-0.01), so there is no single answer to show."],
  [/^Not certified \(not run\)\.|^Not studied\./, "Not run."],
  [/^The p-family and the whitening target are certified/, PFAM],
  [/^A unit can fall silent/, ""],   // the gist already says one seed kept six units
  [/^Needs rho = eta_M\/eta_W above rho\*/, "Needs ρ = η_M/η_W above ρ* = 5.42 for this spectrum: at ρ = 1 or 2 the principal fixed point is linearly unstable, and 40 of 40 runs failed."],
  [/^Deliberately unstable/, ""],
  [/^Signed factors of G G'/, ""],
];
// A few words for why a setting is struck through, said beside its dial (the full reason shows on pointing at it).
// dial: the dial whose option is struck ("penalty", "constraint", "matrix"); now: the current dial settings.
const SHORT = [
  [/lost positive definiteness/, d => (d === "penalty" ? "fails with rectified neurons" : "fails with whitening")],
  [/only for linear neurons/, (d, now) => (d === "penalty" ? "with linear neurons only" : `not with ${now?.penalty === "whiten" ? "whitening" : "this normalization"}`)],
  [/depended on the seed/, () => "the answer depends on the seed"],
  [/Gaussian cloud was run with linear/, () => "linear neurons only"],
  [/controls were run with rectified/, () => "rectified neurons with decay only"],
  [/^Not run/, () => "not run"],
];
export const shortReason = (r, dial, now) => { const hit = SHORT.find(([re]) => re.test(r || "")); return hit ? hit[1](dial, now) : "not offered"; };
export const prettyReason = (r, tex = false) => {
  r = r || "";
  const hit = PLAIN.find(([re]) => re.test(r));
  if (hit) r = hit[1];
  if (!tex) r = r.replace(/\$(p(?:=[\d.]+)?)\$/g, "$1");
  return r.replace(/M_aa/g, tex ? "$M_{aa}$" : "Mₐₐ").replace(/\blam\b/g, tex ? "$\\lambda$" : "λ").replace(/\brho\*/g, "ρ*").replace(/\brho\b/g, "ρ")
    .replace(/eta_W/g, "η_W").replace(/eta_M/g, "η_M").replace(/G G'/g, "GGᵀ").replace(/\s*\(MATH\.md [\d.]+\)/g, "");
};
