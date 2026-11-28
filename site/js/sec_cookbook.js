// Section "cookbook" (WP1, blueprint 3 section 4 `cookbook`, lead's notes 11-12; fixes round 3, items C2-C6): for
// five known factorizations, the wiring, what the synapses learn and what the activity computes, the circuit's answer
// beside the textbook one, and one plain result line; the criterion, the counts, the controls and the caveat are in
// each card's Details. Cards are drawn by js/entries.js from the lab's files in data/cookbook/, each file on its own
// (a failed one shows a Retry on its card only). Counts and bounds are read from the files, bounds rounded outward;
// the fixed text follows docs/MATH.md section 12 and items 8.12-8.17.
import * as ui from "./ui.js";
import * as entries from "./entries.js";

const MATH_URL = "https://github.com/CharlesR-W/NeuralMatrixFactorization/blob/main/docs/MATH.md";
const mathLink = sec => `<a href="${MATH_URL}" target="_blank" rel="noopener">MATH.md</a> ${sec}`;
// bounds rounded outward: a lower end down, an upper end up, to d decimals
const dn = (v, d) => (Math.floor(+v * 10 ** d + 1e-9) / 10 ** d).toFixed(d);
const up = (v, d) => (Math.ceil(+v * 10 ** d - 1e-9) / 10 ** d).toFixed(d);
const span = (a, b, d) => (dn(a, d) === up(b, d) ? dn(a, d) : `${dn(a, d)}–${up(b, d)}`);
const SUP = c => "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"["-0123456789".indexOf(c)];
// an upper bound in scientific notation, two significant digits, rounded up: 2.107e-8 -> "2.2 × 10⁻⁸"
const sciUp = v => { const x = Math.floor(Math.log10(v)), m = Math.ceil(v / 10 ** x * 10 - 1e-9) / 10; return `${m.toFixed(1)} × 10${String(x).split("").map(SUP).join("")}`; };

const PLAIN = { norm: "decay", shape: "linear", matrix: "geometric" };
const RECT = { norm: "decay", shape: "rectified", matrix: "geometric" };
const WHITE = { norm: "whitening", shape: "linear", matrix: "geometric" };
const dials = s => ({ 1: s.norm, 2: s.shape, 3: s.matrix });
const SHORT = { compression: "PCA", grouping: "k-means", parts: "NMF", unmixing: "nonnegative ICA", dynamics: "CCA of a movie" };
const SEC = { compression: "12.1", grouping: "12.2", parts: "12.3", unmixing: "12.4", dynamics: "12.5" };

const RECIPES = {
  compression: e => {
    const s = e.scores, refl = e.circuit.Q_det < 0;
    return {
      name: "PCA", badge: "● reproduced by one circuit",
      stages: [{ kind: "data", label: "points" }, { kind: "circuit", name: "one circuit", dials: dials(PLAIN) }],
      eq: [null, { settings: PLAIN }],
      learn: "$W$ and $M$, until the filters $M^{-1}W$ span PCA's top two directions",
      compute: `a point's two PCA coordinates, ${refl ? "rotated and reflected" : "rotated"} by a fixed map the initial weights decide`,
      key: "Colour: each point's angle in PCA's plane.",
      result: `${s.n_pass} of ${s.n_runs} runs found PCA's plane.`,
      details: `<p><b>Criterion:</b> the largest principal-angle sine between the rows of the filters $M^{-1}W$ and PCA's two components is under $10^{-4}$, and the learning residual under $10^{-8}$. <b>Result:</b> ${s.n_pass} of ${s.n_runs} runs, every sine under ${sciUp(s.max_sine_all_runs)}.</p>` +
        `<p>A neuron is not a principal component: the outputs are PCA's coordinates mixed by an orthogonal map${refl ? " (here a rotation with a reflection)" : ""}, which depends on the initial weights.</p>`,
    };
  },
  grouping: e => {
    const s = e.scores, w = s.place_wide;
    return {
      name: "k-means", badge: "◐ reproduced, given a place code of the points",
      stages: [{ kind: "offline", label: "points → place code", note: "fixed, not learned" }, { kind: "circuit", name: "rectified circuit", dials: dials(RECT) }],
      eq: [null, { settings: RECT }],
      learn: "weights over the place code; in these runs, one neuron per group",
      compute: "a point's group: whichever neuron responds most",
      key: "Colour: group, matched to k-means' by overlap.",
      result: `With the place code, ${s.place.n_pass} of ${s.place.n_runs} runs matched k-means' groups; on raw coordinates, ${s.raw.n_pass} of ${s.raw.n_runs}.`,
      details: `<p><b>Criterion:</b> adjusted Rand index (ARI) at least 0.95 against the true groups and against k-means (k-means' own ARI with the truth is ${dn(e.reference.ari_truth, 3)}, so the two agree). <b>Place code</b> (36 Gaussian bumps on a $6\\times6$ grid, width one grid spacing): ARI ${span(s.place.ari_truth.min, s.place.ari_truth.max, 3)}, ${s.place.n_pass} of ${s.place.n_runs} runs. <b>Raw coordinates:</b> ${span(s.raw.ari_truth.min, s.raw.ari_truth.max, 3)}, ${s.raw.n_pass} of ${s.raw.n_runs}. <b>A code 1.5 spacings wide:</b> ${span(w.ari_truth.min, w.ari_truth.max, 3)}, ${w.n_pass} of ${w.n_runs}; no width condition is established.</p>` +
        `<p>Why raw coordinates fail: with no threshold the response is positively homogeneous, $y(cx)=c\\,y(x)$ for $c>0$, so the most active neuron depends only on a point's direction from the centre of the data, not its distance. A place code makes the table $K$ (how alike each pair of inputs is) depend on distance instead (our reading).</p>`,
    };
  },
  parts: e => {
    const d = e.scores.dense, sp = e.scores.sparse;
    return {
      name: "NMF", badge: "◑ partly: one neuron per bar, but the weights are not the parts",
      stages: [{ kind: "data", label: "images" }, { kind: "circuit", name: "rectified circuit", dials: dials(RECT) }],
      eq: [null, { settings: RECT }],
      learn: "each neuron's weights: the images averaged by its response, its bar plus the bars that co-occur with it",
      compute: "one response per bar, tracking its presence",
      result: `${d.n_pass} of ${d.n_runs} runs gave one neuron per bar; the weights are not NMF's parts.`,
      details: `<p><b>Criterion:</b> each bar matched to one neuron whose response correlates with the bar's presence at $r\\ge0.9$. <b>Result:</b> ${d.n_pass} of ${d.n_runs} runs; the smallest matched $r$ per run, ${span(d.min_corr.min, d.min_corr.max, 3)}. NMF (scikit-learn): smallest $r$ at least ${dn(e.scores.nmf_min_corr, 3)}.</p>` +
        `<p>Why the weights differ: the circuit fits the images' similarities, $X^\\top X\\approx Y^\\top Y$, not the images. A weight row is $\\langle y_a x^\\top\\rangle$, proportional to the response-weighted mean image, so in these runs only 34–39% of a neuron's weight lies on its bar. With a small activity cost (rectified sparse, $\\lambda=${sp.lam}$): ${sp.n_pass} of ${sp.n_runs} runs; one ended with a bar unmatched.</p>`,
    };
  },
  unmixing: e => {
    const s = e.scores, c = s.composition, ok = c.min_corr.all.filter(v => v >= 0.95), u = s.uncentred_whitening_then_stage2;
    const own = "$\\Delta W\\propto\\langle(y-\\bar y)(x-\\bar x)^\\top\\rangle-W$";
    return {
      name: "nonnegative ICA", badge: "◐ reproduced by two blocks in series (stage 1's rule modified)", wide: true,
      stages: [{ kind: "data", label: "mixtures" }, { kind: "circuit", name: "whitening circuit", dials: dials(WHITE) }, { kind: "circuit", name: "rectified circuit", dials: dials(RECT) }],
      eq: [null, { tex: `<div class="eq-compact-line">${own}</div><div class="eq-compact-line">$\\Delta M\\propto\\langle(y-\\bar y)(y-\\bar y)^\\top\\rangle-I$</div>` }, { settings: RECT }],
      learn: "stage 1, a filter that whitens the mixtures; stage 2, weights that unmix them",
      compute: "from each mixture sample, estimates of the three sources, in some order",
      key: "Wide, pale: the true sources; thin: the outputs.",
      result: `${c.n_pass} of ${c.n_runs} runs recovered all three sources (the other ${c.n_runs - c.n_pass} on a retry at a lower rate).`,
      details: `<p><b>Wiring:</b> stage 1 is the whitening circuit with both rules on mean-subtracted activity (the covariance rule; the two lines in its box), so it whitens the mixtures' covariance; its filter is applied to the uncentred mixtures, and stage 2, the rectified circuit with decay, takes the result.</p>` +
        `<p><b>Criterion:</b> after matching outputs to sources, the smallest correlation is at least 0.95. <b>Result:</b> ${c.n_pass} of ${c.n_runs} runs (5 datasets × 5 initial weights), smallest matched $r$ ${span(Math.min(...ok), Math.max(...ok), 4)}; in the other ${c.n_runs - c.n_pass}, stage 1 lost positive definiteness, and at half the learning rate ${c.n_retry_pass} of ${c.n_runs - c.n_pass} passed. FastICA: ${s.fastica.all.filter(v => v >= 0.95).length} of ${s.fastica.all.length}, ${span(s.fastica.min, s.fastica.max, 4)}.</p>` +
        `<p><b>Controls:</b> stage 1 alone leaves the sources mixed (smallest matched $|r|$ ${span(s.stage1_alone.min, s.stage1_alone.max, 2)}, none pass); stage 2 alone on the raw mixtures, ${span(s.stage2_alone.min, s.stage2_alone.max, 2)} (0 of ${s.stage2_alone.all.length}); whitening the uncentred second moment, as the plain circuit does, ${span(u.min, u.max, 3)} (${u.all.filter(v => v >= 0.95).length} of ${u.all.length}).</p>` +
        `<p><b>Conditions:</b> the sources must be nonnegative and well grounded (each often near zero); with signed sources the pipeline passed ${s.signed_sources.all.filter(v => v >= 0.95).length} of ${s.signed_sources.all.length} runs. For independent, nonnegative, well-grounded sources of unit variance, covariance whitening makes the sources, up to order, a zero-misfit fit (Plumbley 2002; Pehlevan, Mohan and Chklovskii 2017); on samples its uniqueness is not established, and nothing guarantees a run reaches it.</p>`,
    };
  },
  dynamics: e => {
    const s = e.scores, nf = s.n_runs - s.n_pass;
    // runs whose scores met both criteria (a) and (b), whether or not every block converged (MATH.md 12.5)
    const met = (s.agreement?.all || []).filter((v, i) => v >= 0.99 && s.r2_circuit_min?.all?.[i] >= 0.9).length;
    return {
      name: "CCA of past and future", badge: "◐ reproduced with a learned associator, given centred delay windows", wide: true,
      stages: [{ kind: "data", label: "movie" }, { kind: "offline", label: "delay lines, centring", note: "wiring, not learned" }, { kind: "circuit", name: "whitening circuit ×2", dials: dials(WHITE) },
        { kind: "block", label: "associator", note: "Hebbian, local" }, { kind: "circuit", name: "PCA circuit", dials: dials(PLAIN) }],
      eq: [null, null, { settings: WHITE }, null, { settings: PLAIN }],
      learn: "a whitening filter per window, a past-to-future associator, a PCA plane",
      compute: "from two frames, two numbers that track the ball's angle",
      key: "Colour: the ball's angle on its circle; play the movie to follow it.",
      result: met === s.n_runs
        ? `All ${s.n_runs} runs matched the span of CCA's two past variates and tracked the ball's angle; in ${s.n_pass}, every block also converged.`
        : `${s.n_pass} of ${s.n_runs} runs matched the span of CCA's two past variates and tracked the ball's angle.`,
      details: `<p><b>Wiring:</b> delay lines give past windows (frames $t$, $t-1$) and future windows ($t+1$, $t+2$), centred with their exact means; a whitening circuit on each; an associator from the whitened past to the whitened future, $\\Delta V\\propto\\langle z_fz_p^\\top\\rangle-V$, a Hebbian rule that needs the future and the delayed past at one synapse (the delay line supplies them); a PCA circuit on its output. Learned by local rules: the two whitening blocks, the associator and the PCA block. Not learned: the delay lines and the centring.</p>` +
        `<p><b>Criteria:</b> (a) the smallest canonical correlation between the circuit's two outputs and CCA's two past variates is at least 0.99; (b) the in-sample $R^2$ for the cosine and for the sine of the ball's angle are each at least 0.9. <b>Result:</b> ${s.n_pass} of ${s.n_runs} movies; the smallest canonical correlation with CCA's variates at least ${dn(s.agreement.min, 5)} in every run; the smaller $R^2$ per run ${span(s.r2_circuit_min.min, s.r2_circuit_min.max, 2)}, matching CCA's own.${nf ? ` In the other run a whitening block lost positive definiteness (again at half the rate); its scores met both criteria, but it counts as a failure.` : ""}</p>` +
        `<p>The outputs still carry noise: pixel noise accounted for 6–8% of each reference past variate's energy. A ball on a spring, seen through a strip of pixels, failed: its velocity was not recovered.</p>`,
    };
  },
};

export async function init(root, ctx) {
  const grid = ctx.slot("grid");
  const fixed = `<p>Every equation line uses unit gains $\\beta=\\gamma=1$ and shows only the terms that differ from the plain circuit (linear, decay, geometric). Batch learning, exact inference. Seeds: initial weights 0–4 on one dataset plus two more datasets (7 runs), unless a card says otherwise. Criteria and thresholds were fixed before the final runs; datasets and rates were chosen in exploratory runs, listed in ${mathLink("12")}. A run whose block lost positive definiteness counts as a failure even if its score passes. Points share one scale per card; each image is scaled to its own largest value; traces are centred and scaled to unit variance. The circuit's movie outputs are mapped to CCA's basis by a $2\\times2$ least-squares map.</p>`;
  const det = ctx.$("#cookbook-grid .fig-details");
  const got = {};
  const writeDetails = () => {
    if (!det) return;
    const open = det.open;
    det.innerHTML = "<summary>Details</summary>" + fixed + entries.ORDER.filter(id => got[id]).map(id => `<p>${entries.details(got[id])}</p>`).join("");
    det.open = open;
    ctx.renderMath(det);
  };
  const jobs = entries.ORDER.map(id => {
    const el = grid.querySelector(`#${ctx.idOf(id)}`) || grid.appendChild(ui.h("article", { id: ctx.idOf(id), class: "en-card" }));
    const render = e => {
      const rc = RECIPES[id](e);
      rc.details += `<p>${entries.details(e)} Protocol and every number: ${mathLink(SEC[id])}.</p>`;
      entries.card(grid, e, rc, { id: ctx.idOf(id) });
      got[id] = e;
    };
    el.addEventListener("entryload", writeDetails);
    return entries.attempt(el, id, render, `the ${SHORT[id]} recipe`);
  });
  await Promise.all(jobs);
  writeDetails();
  // One recipe at a time (tabs), to keep the section short; every card takes the full width.
  const items = entries.ORDER.map(id => ({ id, label: TAB[id], panel: grid.querySelector(`#${ctx.idOf(id)}`) })).filter(it => it.panel);
  items.forEach(it => it.panel.classList.add("en-wide"));
  grid.classList.add("tabbed");
  const t = ui.tabs({ items, label: "the five recipes", value: ctx.param("r", "compression"), onChange: v => ctx.setParams({ r: v }, { keepAnchor: true }) });
  grid.before(t.el);
  ctx.onParams(p => t.set(p.r || "compression"));
}
const TAB = { compression: "PCA", grouping: "k-means", parts: "NMF", unmixing: "Nonnegative ICA", dynamics: "CCA of a movie" };
