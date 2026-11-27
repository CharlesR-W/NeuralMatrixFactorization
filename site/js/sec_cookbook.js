// Section "cookbook" (WP1, blueprint 3 section 4 `cookbook`, lead's notes 11-12): for five known factorizations,
// the wiring, what the synapses learn and what the activity computes, and the circuit's answer beside the textbook
// one, with the criterion and the result as measured. Cards are drawn by js/entries.js from the lab's files in
// data/cookbook/. Every number shown is read from a file; the fixed text here (badges, the two lines, the
// thresholds, the caveats' wording) follows docs/MATH.md section 12 and items 8.12-8.17, cited per card in Details.
import * as ui from "./ui.js";
import * as entries from "./entries.js";

const f2 = v => (+v).toFixed(2), f3 = v => (+v).toFixed(3);
const sci = v => { const [m, x] = (+v).toExponential(0).split("e"); return `${m} × 10${String(+x).split("").map(c => "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"["-0123456789".indexOf(c)]).join("")}`; };
const range = (a, b, f = f2) => (f(a) === f(b) ? f(a) : `${f(a)}–${f(b)}`);
const PLAIN = { norm: "decay", shape: "linear", matrix: "geometric" };
const RECT = { norm: "decay", shape: "rectified", matrix: "geometric" };
const WHITE = { norm: "whitening", shape: "linear", matrix: "geometric" };
const dials = s => ({ 1: s.norm, 2: s.shape, 3: s.matrix });

// Short names for the lede and the card headers (the files' `algorithm` strings are longer)
const SHORT = { compression: "PCA", grouping: "k-means", parts: "NMF", unmixing: "nonnegative ICA", dynamics: "CCA of a movie's past and future" };
const MATH = { compression: "12.1", grouping: "12.2", parts: "12.3", unmixing: "12.4", dynamics: "12.5" };

const RECIPES = {
  compression: e => ({
    name: "PCA", badge: "● reproduced",
    stages: [{ kind: "data", label: "points" }, { kind: "circuit", name: "PCA", dials: dials(PLAIN) }],
    edges: ["x"], eq: [null, { settings: PLAIN }],
    key: "Colour: each point's angle in PCA's plane.",
    learn: "$W$ and $M$, so that the filters $M^{-1}W$ span PCA's top two directions",
    compute: "a point's two PCA coordinates, turned by a fixed rotation or reflection",
    match: `match: learned plane within sine ${sci(e.scores.max_sine_all_runs)} of PCA's (pass: under 10⁻⁴); ${e.scores.n_pass} of ${e.scores.n_runs} runs`,
    caveat: `A neuron is not a principal component: the outputs are PCA's, rotated${e.circuit.Q_det < 0 ? " (here also reflected)" : ""} as the initial weights decide.`,
  }),
  grouping: e => {
    const s = e.scores, w = s.place_wide;
    return {
      name: "k-means", badge: "◐ reproduced with an extra stage: a fixed place code",
      stages: [{ kind: "offline", label: "points → place code", note: "fixed, not learned" }, { kind: "circuit", name: "rectified fit", dials: dials(RECT) }],
      edges: ["x"], eq: [null, { settings: RECT }],
      key: "Colour: group, matched to k-means' by overlap.",
      learn: "weights over the place code; one neuron per group in these runs",
      compute: "a point's group: whichever neuron responds most",
      match: `match: adjusted Rand index with the true groups ≥ 0.95: place code ${range(s.place.ari_truth.min, s.place.ari_truth.max, f3)}, ${s.place.n_pass} of ${s.place.n_runs} runs; raw coordinates ${range(s.raw.ari_truth.min, s.raw.ari_truth.max)}, ${s.raw.n_pass} of ${s.raw.n_runs} (k-means ${f3(e.reference.ari_truth)})`,
      caveat: `Fed raw coordinates, it groups points by direction from the centre, not distance; a place code 1.5 times wider passed ${w.n_pass} of ${w.n_runs} runs.`,
    };
  },
  parts: e => {
    const d = e.scores.dense;
    return {
      name: "NMF", badge: "◑ partly: the responses find the bars; the weights are not the parts",
      stages: [{ kind: "data", label: "images" }, { kind: "circuit", name: "rectified fit", dials: dials(RECT) }],
      edges: ["x"], eq: [null, { settings: RECT }],
      learn: "each neuron's weights: the mean image when it fires, its bar plus co-occurring bars",
      compute: "how much of each bar an image holds, one neuron per bar",
      match: `match: each bar's presence against one neuron's response, r ≥ ${f2(d.min_corr.min)} (pass: 0.9; NMF ${f3(e.scores.nmf_min_corr)}); ${d.n_pass} of ${d.n_runs} runs`,
      caveat: "It fits the images' similarities, not the images: only 34–39% of each neuron's weight lies on its bar.",
    };
  },
  unmixing: e => {
    const c = e.scores.composition, ok = c.min_corr.all.filter(v => v >= 0.95), sg = e.scores.signed_sources.all.filter(v => v >= 0.95).length;
    return {
      name: "nonnegative ICA", badge: "◐ reproduced with one changed rule: stage 1 learns from mean-subtracted activity", wide: true,
      stages: [{ kind: "data", label: "mixtures" }, { kind: "circuit", name: "whitening", dials: dials(WHITE) }, { kind: "circuit", name: "rectified fit", dials: dials(RECT) }],
      edges: ["x", "h"],
      eq: [null, { tex: `<div class="eq-compact-line">${ui.dialBadgeHtml(1)}&nbsp;$\\Delta M\\propto\\langle(y-\\bar y)(y-\\bar y)^\\top\\rangle-I$</div>` }, { settings: RECT }],
      learn: "stage 1 a filter that whitens the mixtures; stage 2 weights that unmix them",
      compute: "from each mixture sample, the three sources' values, in some order",
      key: "Dashed: the true sources.",
      note: `Each stage alone fails: whitening only, r ${range(e.scores.stage1_alone.min, e.scores.stage1_alone.max)}; the rectified fit only, ${range(e.scores.stage2_alone.min, e.scores.stage2_alone.max)}.`,
      match: `match: each output's correlation with its source ≥ 0.95: ${range(Math.min(...ok), Math.max(...ok), f3)} in ${c.n_pass} of ${c.n_runs} runs; the ${c.n_runs - c.n_pass} others, whose stage 1 diverged, passed at half the rate (${c.n_retry_pass} of ${c.n_runs - c.n_pass}). FastICA: ${range(e.scores.fastica.min, e.scores.fastica.max, f3)}`,
      caveat: `Nonnegative sources only: with signed ones the pipeline passed ${sg} of ${e.scores.signed_sources.all.length} runs, where FastICA succeeds.`,
    };
  },
  dynamics: e => {
    const s = e.scores;
    return {
      name: "CCA of past and future", badge: "◐ reproduced with extra stages: delay lines, centring and an associator", wide: true,
      stages: [{ kind: "data", label: "movie" }, { kind: "offline", label: "delay lines, centring", note: "wiring, not learned" }, { kind: "circuit", name: "whitening ×2", dials: dials(WHITE) },
        { kind: "offline", label: "associator", note: "Hebbian; needs the future" }, { kind: "circuit", name: "PCA", dials: dials(PLAIN) }],
      edges: ["frames", "windows", "z", "u"], eq: [null, null, { settings: WHITE }, null, { settings: PLAIN }],
      key: "Colour: the ball's angle on its circle; play the movie to follow it.",
      learn: "a whitening filter per window, a past-to-future associator, a PCA plane",
      compute: "from two frames, two numbers that track the ball's angle",
      match: `match: canonical correlation with CCA's two past variates ≥ 0.99 and R² for the angle ≥ 0.9: ${s.n_pass} of ${s.n_runs} runs (R² ${range(s.r2_circuit_min.min, s.r2_circuit_min.max)})${s.n_block_failed ? `; in the other${s.n_block_failed > 1 ? ` ${s.n_block_failed}` : ""}, a whitening block diverged` : ""}`,
      caveat: "The associator needs the future and the delayed past at one synapse; R² is in-sample, and some pixel noise remains.",
    };
  },
};

// The lede's second sentence, from the five files' statuses (blueprint 3, cookbook lede)
function outcome(all) {
  const by = k => all.filter(e => e.status === k).map(e => SHORT[e.id]);
  const list = a => (a.length < 2 ? a.join("") : `${a.slice(0, -1).join(", ")} and ${a[a.length - 1]}`);
  const parts = [];
  const rep = by("reproduced"), ext = by("extra"), par = by("partly"), not = by("not");
  if (rep.length) parts.push(`the circuit matched the textbook result for ${list(rep)}`);
  if (ext.length) parts.push(`${parts.length ? "" : "the circuit matched it "}with extra stages or a changed rule, for ${list(ext)}`);
  if (par.length) parts.push(`partly, for ${list(par)}`);
  if (not.length) parts.push(`not, for ${list(not)}`);
  if (parts.length > 1) parts[parts.length - 1] = "and " + parts[parts.length - 1];
  return `Against stated criteria, ${parts.join("; ")}.`;
}

export async function init(root, ctx) {
  const grid = ctx.slot("grid");
  const wait = ui.h("p", { class: "mute ck-loading", text: "Loading the five recipes…" });
  grid.prepend(wait);
  const all = await entries.loadAll();
  wait.remove();
  const lede = ctx.$(".lede [data-slot='cookbook-outcome']");
  if (lede) lede.textContent = outcome(all);
  for (const e of all) entries.card(grid, e, RECIPES[e.id](e), { id: ctx.idOf(e.id) });
  const det = ctx.$("#cookbook-grid .fig-details");
  if (det) {
    det.innerHTML = "<summary>Details</summary>" + all.map(e => `<p>${entries.details(e)} Criterion, protocol and every number: MATH.md ${MATH[e.id]}.</p>`).join("") +
      "<p>Every equation line uses unit gains $\\beta=\\gamma=1$ and shows only the terms that differ from the plain circuit (linear, decay, geometric). Batch learning, exact inference; seeds: initial weights 0-4 on one dataset plus two more datasets, unless the card's count says otherwise. Criteria and thresholds were fixed before the final runs; a run whose block lost positive definiteness counts as a failure. Panels: points share one scale per card; each image is scaled to its own largest value; traces are centred and scaled to unit variance, with the true sources dashed; the circuit's movie outputs are mapped to CCA's basis by the file's 2 × 2 least-squares map. Group colours are matched to k-means' by overlap. The movie plays at 8 frames a second.</p>";
    ctx.renderMath(det);
  }
}
