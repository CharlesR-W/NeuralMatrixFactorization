// Shared by the hero (section 2) and the zoo (section 8): the dial vocabulary, the extended dial grid (the
// manifest's 48 hero cells plus the controls and the Gaussian set), one description per certified state
// (objective, rule with the changed term marked, readout), and the "which preset is in the hero" channel.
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
    note: "$cGG^\\top$ of a noisy rotation, from predictive features $\\tilde x=Bp$ computed offline (that step is nonlocal)." },
  { value: "predictive_shuffled", label: "shuffled", short: "control: shuffled pairing", hero: false,
    note: "Control: the same past increments with the future pairing shuffled before the features are built." },
  { value: "increments_geometric", label: "increments", short: "control: raw increments", hero: false,
    note: "Control: plain geometric similarity of the raw increments $p_t$ (rescaled to unit mean squared norm), no prediction." },
  { value: "gauss", label: "Gaussian", short: "Gaussian cloud", hero: false,
    note: "8 dimensions, 400 samples with an exact sample spectrum (3, 2, 1.3, 0.8, …): the setting of section 4." },
];
export const CONSTRAINT = [
  { value: "signed", label: `${glyph("M1.5 12.5L12.5 1.5")}signed`, short: "signed",
    note: "Linear neurons: $y_a=q_a/M_{aa}$." },
  { value: "nonneg", label: `${glyph("M1.5 8H7L12.5 1.5")}≥ 0`, short: "nonnegative",
    note: "Rectified neurons: $y_a=[q_a]_+/M_{aa}$, so $y\\ge0$." },
  { value: "l1", label: `${glyph("M1.5 13L4.6 8H9.4L12.5 3")}sparse`, short: "signed sparse",
    note: "Soft threshold: $y_a=\\operatorname{sign}(q_a)\\,[|q_a|-\\lambda]_+/M_{aa}$, the cost $\\lambda\\lVert y\\rVert_1$." },
  { value: "nonneg_l1", label: `${glyph("M1.5 8H9L12.5 3")}≥ 0 sparse`, short: "nonnegative sparse",
    note: "Threshold-linear: $y_a=[q_a-\\lambda]_+/M_{aa}$, the cost $\\lambda\\mathbf 1^\\top y$ with $y\\ge0$." },
];
export const PENALTY = [
  { value: "decay", label: "decay", short: "decay ($p=2$)", p: 2,
    note: "$\\Delta \\cM{M}\\propto yy^\\top-\\gamma M$ ($p=2$). Every term is local to its synapse." },
  { value: "whiten", label: "whiten", short: "whitening target ($p=1$)", p: 1,
    note: "$\\Delta \\cM{M}\\propto yy^\\top-\\gamma I$ ($p=1$): a covariance target. Local." },
  { value: "p=1.5", label: "$p=1.5$", short: "$p=1.5$", p: 1.5,
    note: "$\\Delta \\cM{M}\\propto yy^\\top-\\gamma M^{1/2}$: a matrix power, so <b>not a local rule</b>." },
  { value: "p=3", label: "$p=3$", short: "$p=3$", p: 3,
    note: "$\\Delta \\cM{M}\\propto yy^\\top-\\gamma M^{2}$: a matrix power, so <b>not a local rule</b>. Its signed fixed point is linearly stable only for $\\rho=\\eta_M/\\eta_W>\\rho^*$." },
];
export const MATRIX_BY = Object.fromEntries(MATRIX.map(o => [o.value, o]));
export const CONSTRAINT_BY = Object.fromEntries(CONSTRAINT.map(o => [o.value, o]));
export const PENALTY_BY = Object.fromEntries(PENALTY.map(o => [o.value, o]));

// The Gaussian set's states as penalty settings (the hero shows four of the nine p values; section 4 has all).
const GAUSS = { whiten: "gauss.signed.p1_0", "p=1.5": "gauss.signed.p1_5", decay: "gauss.signed.p2_0", "p=3": "gauss.signed.p3_0" };
const CONTROL = { predictive_shuffled: "rotation.shuffled.nonneg.decay", increments_geometric: "rotation.increments.nonneg.decay" };

// The state for three dial settings over the extended grid: {state, status} or {state: null, reason}.
export function cellOf(m, { matrix, constraint, penalty }) {
  if (MATRIX_BY[matrix]?.hero) {
    const c = m.heroCell({ matrix, constraint, penalty });
    return c.state ? { state: c.state, status: c.status } : { state: null, reason: c.reason };
  }
  if (matrix === "gauss") {
    if (constraint !== "signed") return { state: null, reason: "Not certified (not run): the Gaussian set was run with signed outputs only." };
    return { state: GAUSS[penalty], status: "live" };
  }
  if (constraint === "nonneg" && penalty === "decay") return { state: CONTROL[matrix], status: "live" };
  if (constraint !== "signed" && penalty !== "decay") return { state: null, reason: "The p-family and the whitening target are certified for signed outputs only." };
  return { state: null, reason: "Not certified (not run): the controls were run with nonnegative outputs and lateral decay only." };
}

// Dial settings of a state over the extended grid (the failing replay sits on the Gaussian whitening cell).
export function dialsOf(m, id) {
  const hd = m.heroDialsOf(id);
  if (hd) return hd;
  for (const [pen, sid] of Object.entries(GAUSS)) if (sid === id) return { matrix: "gauss", constraint: "signed", penalty: pen };
  if (id === "gauss.signed.whiten_rho1") return { matrix: "gauss", constraint: "signed", penalty: "whiten" };
  for (const [mat, sid] of Object.entries(CONTROL)) if (sid === id) return { matrix: mat, constraint: "nonneg", penalty: "decay" };
  return null;
}

// ---------------------------------------------------------------- one description per state
// objective: the reduced objective J(Y) (MATH.md 4 table; unit gains); rule: activity map and plasticity with the
// changed term(s) marked; readout: one line from MATH.md 7, in its stated domain.
const RULE = ({ act = "y_a=q_a/M_{aa}", u = "", x = "x", dM = "yy^\\top-M", th = "" } = {}) =>
  `$\\begin{aligned}&${act}${u ? `\\\\&${u}` : ""}\\\\&\\Delta W\\propto y${x}^\\top-W\\\\&\\Delta M\\propto ${dM}${th ? `\\\\&${th}` : ""}\\end{aligned}$`;
const SHIFT = { u: `u=Wx-${hl("\\theta")}`, th: hl("\\Delta\\theta\\propto\\alpha y-\\theta") };
const SM = (K, extra = "") => `$\\tfrac{1}{4T^2}\\lVert ${K}-Y^\\top Y\\rVert_F^2${extra}$`;

export const INFO = {
  "ring.geometric.signed.decay": {
    title: "PCA subspace", short: "PCA subspace",
    objective: SM("K"), rule: RULE(),
    readout: "$\\operatorname{eig}M$ = the 7 retained input variances; $C_{yy}=WW^\\top M^{-1}$",
    gist: "Signed neurons with lateral decay span the top 7 eigendirections of the input, in a seed-dependent rotation.",
  },
  "ring.geometric.signed.whiten": {
    title: "Whitening", short: "whitening",
    objective: `$\\min\\,-\\tfrac12\\lVert C_{yx}\\rVert_F^2$ s.t. $${hl("C_{yy}\\preceq I")}$`, rule: RULE({ dM: `yy^\\top-${hl("I")}` }),
    readout: "$\\operatorname{eig}M$ = retained input variances still; $WW^\\top=M$",
    gist: "Same subspace, flat output spectrum. Stiff on this code: the preset uses a step of 0.005; from random starts 4 of 5 runs converged at 0.01 and none at 0.02.",
  },
  "ring.geometric.signed.p1_5": {
    title: "Between PCA and whitening", short: "$p=1.5$",
    objective: `$-\\tfrac12\\lVert C_{yx}\\rVert_F^2+${hl("\\tfrac16\\operatorname{tr}C_{yy}^{3}")}$`, rule: RULE({ dM: `yy^\\top-${hl("M^{1/2}")}` }),
    readout: "$WW^\\top=M^{p}$: with the gains known it gives $p$, if some eigenvalue of $M$ is not 1",
    gist: "Output variances $\\sigma_i^{1/2}$: a partly flattened spectrum. The rule is a matrix power, not local.",
  },
  "ring.geometric.signed.p3": {
    title: "Sharpening ($p=3$)", short: "$p=3$",
    objective: `$-\\tfrac12\\lVert C_{yx}\\rVert_F^2+${hl("\\tfrac13\\operatorname{tr}C_{yy}^{3/2}")}$`, rule: RULE({ dM: `yy^\\top-${hl("M^{2}")}` }),
    readout: "$WW^\\top=M^{p}$: with the gains known it gives $p$, if some eigenvalue of $M$ is not 1",
    gist: "Output variances $\\sigma_i^{2}$. The preset runs at $\\rho=8$, above $\\rho^*=5.42$; all 40 runs at $\\rho=1$ or 2 failed.",
  },
  "ring.shifted.signed.decay": {
    title: "Shifted, signed", short: "shifted signed",
    objective: SM(hl("K_\\alpha")), rule: RULE(SHIFT),
    readout: "$\\alpha=\\theta_a/(Wv)_a$ for units with $(Wv)_a\\ne0$ ($v$: the code's constant-sum vector); 7.1's covariance readouts need $\\alpha=0$",
    gist: "The target becomes $K-\\alpha\\mathbf 1\\mathbf 1^\\top$ with $\\alpha=0.2$; an adaptive threshold implements the shift.",
  },
  "ring.geometric.nonneg.decay": {
    title: "Tiling by positivity", short: "nonnegative tiling",
    objective: SM("K", `,\\ ${hl("Y\\ge0")}`), rule: RULE({ act: `y_a=${hl("[q_a]_+")}/M_{aa}` }),
    readout: "circular mean of $W_{a\\cdot}$ over the inputs' angles = the field's circular mean (not its peak), at a fixed point",
    gist: "Seven evenly spaced single bumps, support about 255° (k = 7; at k = 9 the spacing was uneven).",
  },
  "ring.shifted.nonneg.decay": {
    title: "Narrower tiling", short: "shifted tiling",
    objective: SM(hl("K_\\alpha"), `,\\ ${hl("Y\\ge0")}`), rule: RULE({ act: `y_a=${hl("[q_a]_+")}/M_{aa}`, ...SHIFT }),
    readout: "$\\alpha=\\theta_a/(Wv)_a$ where $(Wv)_a\\ne0$; on these tilings the two largest $M_{ab}/\\sqrt{M_{aa}M_{bb}}$ of each row are its two nearest fields",
    gist: "With the shift the seven fields narrow from about 255° to 120°.",
  },
  "ring.geometric.l1.decay": {
    title: "Signed sparse", short: "signed sparse",
    objective: SM("K", `+${hl("\\lambda\\langle\\lVert y\\rVert_1\\rangle")}`), rule: RULE({ act: `y_a=${hl("\\operatorname{sign}(q_a)[|q_a|-\\lambda]_+")}/M_{aa}` }),
    readout: "single-sign fields: flip each unit by $\\operatorname{sign}\\bar y_a$ ($\\bar y=Wv$), then the circular mean of $W_{a\\cdot}$ as for the tiling",
    gist: "Single bumps of either sign: support 213° in the four seeds with seven live units, 258° in the seed that kept six.",
  },
  "ring.geometric.nonneg_l1.decay": {
    title: "Nonnegative sparse", short: "nonnegative sparse",
    objective: SM("K", `+${hl("\\lambda\\langle\\mathbf 1^\\top y\\rangle")},\\ ${hl("Y\\ge0")}`), rule: RULE({ act: `y_a=${hl("[q_a-\\lambda]_+")}/M_{aa}` }),
    readout: "$\\lambda=D_{aa}/\\bar y_a$ with $D=WW^\\top-M^2$, $\\bar y=Wv$, for a unit with $\\bar y_a>0$",
    gist: "Narrower bumps (156°). Started from the dense tiling: a chosen solution, see the caveats.",
  },
  "ring.shifted.nonneg_l1.decay": {
    title: "Shifted nonnegative sparse", short: "shifted, nonneg sparse",
    objective: SM(hl("K_\\alpha"), `+${hl("\\lambda\\langle\\mathbf 1^\\top y\\rangle")},\\ ${hl("Y\\ge0")}`), rule: RULE({ act: `y_a=${hl("[q_a-\\lambda]_+")}/M_{aa}`, ...SHIFT }),
    readout: "$\\lambda=D_{aa}/\\bar y_a-\\theta_a$ with $D=WW^\\top-M^2$, $\\bar y=Wv$, for a unit with $\\bar y_a>0$",
    gist: "Fields of 111°, warm-started from the shifted tiling (a chosen solution).",
  },
  "rotation.predictive.nonneg.decay": {
    title: "Predictive tiling", short: "predictive tiling",
    objective: SM(hl("cGG^\\top"), `,\\ ${hl("Y\\ge0")}`), rule: RULE({ act: `y_a=${hl("[q_a]_+")}/M_{aa}`, x: hl("\\tilde x") }),
    readout: "$M_{ab}$ = uncentred co-activation; $1/M_{aa}$ = active-branch gain",
    gist: "Phase-localised responses: mean phase lock 0.88; an in-sample decode on active samples errs by 2.9° (90° for independent angles).",
  },
  "rotation.predictive.signed.decay": {
    title: "Predictive subspace", short: "predictive signed",
    objective: SM(hl("cGG^\\top")), rule: RULE({ x: hl("\\tilde x") }),
    readout: "$\\operatorname{eig}M\\propto$ the two squared canonical correlations",
    gist: "Two signed units span the canonical (CCA) subspace and are well fit by cos/sin of the phase (mean $R^2$ 0.96).",
  },
  "rotation.shuffled.nonneg.decay": {
    title: "Control: shuffled pairing", short: "shuffled control",
    objective: SM(hl("cG_{\\rm shuf}G_{\\rm shuf}^\\top"), `,\\ ${hl("Y\\ge0")}`), rule: RULE({ act: `y_a=${hl("[q_a]_+")}/M_{aa}`, x: hl("\\tilde x_{\\rm shuf}") }),
    readout: "as for the predictive tiling",
    gist: "Most of the phase lock is lost (0.57 for this shuffle; 0.27-0.59 over 8 shuffles × 2 data seeds), but not all.",
  },
  "rotation.increments.nonneg.decay": {
    title: "Control: raw increments", short: "increments control",
    objective: SM(hl("P_{\\rm n}^\\top P_{\\rm n}"), `,\\ ${hl("Y\\ge0")}`), rule: RULE({ act: `y_a=${hl("[q_a]_+")}/M_{aa}`, x: hl("p_{\\rm n}") }),
    readout: "as for the predictive tiling",
    gist: "Raw increments $p_{\\rm n}=p/\\sqrt{\\langle\\lVert p\\rVert^2\\rangle}$: phase lock 0.04-0.06 and decode error 84-86° (90° for independent angles).",
  },
  "gauss.signed.p1_0": {
    title: "Whitening a Gaussian cloud", short: "Gaussian, whitening",
    objective: `$\\min\\,-\\tfrac12\\lVert C_{yx}\\rVert_F^2$ s.t. $${hl("C_{yy}\\preceq I")}$`, rule: RULE({ dM: `yy^\\top-${hl("I")}` }),
    readout: "$\\operatorname{eig}M$ = top four input variances; $WW^\\top=M$",
    gist: "Flat output spectrum with $\\rho=2>\\rho^*=1.27$. Compare the replay with equal rates below.",
  },
  "gauss.signed.p1_5": { title: "Gaussian cloud, $p=1.5$", short: "Gaussian, $p=1.5$", objective: "$-\\tfrac12\\lVert C_{yx}\\rVert_F^2+\\tfrac16\\operatorname{tr}C_{yy}^{3}$", rule: RULE({ dM: `yy^\\top-${hl("M^{1/2}")}` }), readout: "$WW^\\top=M^{p}$", gist: "" },
  "gauss.signed.p2_0": { title: "Gaussian cloud, PCA", short: "Gaussian, $p=2$", objective: "$-\\tfrac12\\lVert C_{yx}\\rVert_F^2+\\tfrac14\\lVert C_{yy}\\rVert_F^2$", rule: RULE(), readout: "$\\operatorname{eig}M$ = top four input variances", gist: "" },
  "gauss.signed.p3_0": { title: "Gaussian cloud, $p=3$", short: "Gaussian, $p=3$", objective: "$-\\tfrac12\\lVert C_{yx}\\rVert_F^2+\\tfrac13\\operatorname{tr}C_{yy}^{3/2}$", rule: RULE({ dM: `yy^\\top-${hl("M^{2}")}` }), readout: "$WW^\\top=M^{p}$", gist: "" },
  "gauss.signed.whiten_rho1": {
    title: "Whitening with equal rates", short: "whitening, $\\rho=1$ (fails)",
    objective: "$\\min\\,-\\tfrac12\\lVert C_{yx}\\rVert_F^2$ s.t. $C_{yy}\\preceq I$", rule: RULE({ dM: `yy^\\top-${hl("I")}` }),
    readout: "no fixed point reached, so no readout",
    gist: "$\\rho=1<\\rho^*=1.27$: the principal fixed point of the flow is linearly unstable. A seed-0 replay of the failed run.",
  },
};

export const describe = id => INFO[id] || { title: id, short: id, objective: "", rule: "", readout: "", gist: "" };

// Which dials differ from the baseline (geometric / signed / decay); the extra matrices count as the matrix dial.
export function movedDials(d) {
  const out = [];
  if (d.matrix !== "geometric") out.push("matrix");
  if (d.constraint !== "signed") out.push("constraint");
  if (d.penalty !== "decay") out.push("penalty");
  return out;
}

// The manifest's reasons are plain text with code names; make them readable (tex: for KaTeX-rendered places).
const NNWHITE = "Nonnegative outputs with a whitening target";
export const prettyReason = (r, tex = false) => ((r || "").startsWith(NNWHITE)
  ? `In the lab's runs with nonnegative outputs and the whitening target (16 of 16 at k = 9, over two lateral gains, two shifts and two rate ratios; 2 of 2 at k = 7) the lateral weights lost positive definiteness. An exact whitening fixed point would need nonnegative rows with disjoint supports.`
  : (r || ""))
  .replace(/M_aa/g, tex ? "$M_{aa}$" : "Mₐₐ").replace(/\blam\b/g, tex ? "$\\lambda$" : "λ").replace(/\brho\*/g, "ρ*").replace(/\brho\b/g, "ρ")
  .replace(/eta_W/g, "η_W").replace(/eta_M/g, "η_M").replace(/G G'/g, "GGᵀ").replace(/\bk = /g, "k = ");
