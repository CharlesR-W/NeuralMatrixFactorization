# Plan: "Neurons as Matrix Factorization Machines" companion site

Forked from HebbianHarmonics (2026-11-26). This site accompanies an essay of the same name (author still
revising). Audience: LessWrong readers. Model: a Goodfire/Distill-style single-scroll essay, but with even
more weight on figures and interactives; minimal prose; maths in derivation dropdowns.

## Decisions the author has fixed

- Thesis: neural populations learn constrained factorizations of data-derived matrices. The activity
  nonlinearity selects the admissible factors; the plasticity/homeostatic terms select the objective and
  normalization; the input statistics select which matrix. GLRM is the language for the objectives;
  similarity matching + duality gives the neural circuit. Anti-Hebbian lateral connections are in from the start.
- Spine: **one circuit, three dials** (matrix / activity constraint psi / synaptic penalties R,S). A hero
  interactive, then one section per dial, then reading the weights, then a zoo of presets.
- Zoo core (all four): PCA subspace by similarity matching; whitening and the p-family
  (dM ~ yy' - M^(p-1), output spectrum s = lambda^(p-1)); nonnegative similarity matching -> manifold
  tiling; sparse / soft-threshold factors (signed and nonnegative), completing a 2x2 with the above.
- Extras (my choice, author delegated): **predictive tiling** (Zenari et al. 2026) as the showcase for the
  "matrix" dial, stated plainly as having nonlocal learning. Explicit E/I populations, reconstruction with
  error populations, CCA/SFA non-Hebbian rules: at most a short "what else fits" strip with one static
  diagram each, no interactive, no detailed derivation.
- Weight-space interpretability = things read off from W and M alone (author's stated preference), plus a
  side-by-side **neural rule vs matrix-factorization iterate** figure with a fitted parameter correspondence
  (learning-rule / homeostatic parameters <-> factorization-algorithm parameters).
- Old HebbianHarmonics Part I (resistor-network rule, no anti-Hebbian) is dropped from the site. Old pages,
  data and engines are deleted from this repo's `site/`; useful components (charts, KaTeX, fonts) are reused.
- New visual design, figure-first. Text: a longer intro on the mishmash (similarity matching, GLRM,
  nonlinear eigenproblems), otherwise captions, one-paragraph leads, and derivation dropdowns.
- Hosting: public GitHub repo CharlesR-W/NeuralMatrixFactorization, GitHub Pages from `site/` on push to main.

## Page outline (one scroll, sticky section nav)

0. **Intro.** The mishmash and the thesis: (data relationship) + (factor constraints) + (normalization)
   -> (inference, plasticity, receptive-field geometry). ~400 words. One schematic.
1. **A neuron is a rank-one factor.** Dataset on a ring; K = X'X heatmap; Y'Y = sum_a f_a f_a' as a stack
   of rank-one tiles; hover/click a neuron to see its response function f_a and its tile; residual.
2. **One circuit, three dials (hero).** Circuit diagram (x -W-> y, lateral -M). Fast activity, slow
   Hebbian W, anti-Hebbian M. Three dials with a few settings each. Only combinations the lab has certified
   are selectable (the preset manifest, below); the rest are greyed with a one-line reason. Changing a dial
   resets or warm-starts as the manifest says. Live in-browser learning where certified live, otherwise a
   precomputed trace labelled as a replay; linked views
   of W, M, receptive fields, K vs Y'Y, objective. Dropdown: objective -> saddle -> rules.
3. **Neuron vs algorithm, side by side.** Left: the circuit. Right: the factorization iterate
   (alternating / projected-gradient on the same objective). The lab defines, per preset: how the iterate is
   initialised from the circuit's state, what data each side sees per step (batch moments vs one sample;
   the earlier pilot was batch only, so an online arm must be run and certified before the word "online" is
   used), and what the horizontal axis counts. Shared readouts (objective, Gram error, inference residual).
   Parameter-correspondence table in two columns kept apart: *analytic identities* (e.g. decay <-> penalty
   gradient, threshold <-> l1 weight) and *fitted trajectory matches* (e.g. step size <-> learning rates),
   the latter fitted on designated runs and scored on held-out seeds and rates, with the misfit shown.
4. **Dial: homeostasis picks the normalization.** dM ~ yy' - M vs yy' - I; slider p; output spectrum against
   the s = lambda^(p-1) line. Note on locality (M^(p-1) is a matrix power).
   "Parameter <-> objective term" lookup table: each decay/target/threshold/bias next to the penalty it is
   the gradient of.
5. **Dial: the nonlinearity picks the factor shape.** 2x2 (signed/nonnegative x dense/sparse) on the ring:
   eigenmodes vs localized fields. Activity penalty <-> f-I curve widget (coordinate response table).
   Tiling: field width, overlap, the similarity shift alpha. Honest about when positivity does not tile.
6. **Dial: the matrix picks what is similar.** Geometric similarity -> shifted similarity -> predictive
   similarity. Predictive case follows Zenari et al. Eqs. 5-8: temporal-increment features, covariance
   normalisation, a generally nonsymmetric past-future score matrix G, and the nonnegative Gram Z'Z fitted
   to GG' (not to G). The site's version is a **demonstration with fixed predictive features**: G is computed
   offline (that is where the nonlocal statistics live, and the page says so) and the ordinary nonnegative
   circuit factorises GG'. It is not presented as a reproduction of the paper's learning rule. Control:
   same state geometry with the temporal pairing shuffled, so the figure tests prediction and not spatial
   clustering.
7. **Reading the weights.** From W and M alone (no data, and no bias term supplied silently; if a readout
   needs the bias b it is listed as an input). Two tiers, kept visibly apart:
   - *Exact readouts* (identities at a fixed point): linear case, the retained part of the input covariance
     in closed form; nonnegative case, whatever the lab can state precisely (e.g. the W-row direction is the
     response-weighted mean stimulus, a circular mean and not necessarily the peak; M is uncentred
     co-activation, which orders neighbours only under stated conditions).
   - *Conditional estimates*: given an assumed rule family, estimate p / the M target / the threshold from
     W and M. State the family and the identifiability condition, and show a worked case where the weights
     do not identify the rule (e.g. one linear neuron on an eigenvector is stationary for every p and for
     the whitening target). No "guess the rule" panel built only from distinguishable presets.
8. **Zoo.** Card grid of presets (the settings of the three dials), each with a thumbnail of its learned
   fields, objective, rule, readout formula; clicking loads the preset into the hero.
9. **What else fits** (short strip): E/I populations, error populations for reconstruction losses,
   generalized eigenproblems (CCA/SFA). References.

## Build order

A. **Lab (maths + reference numerics), first and blocking.** Python package `nmf/` + `tests/` +
   `docs/MATH.md`. For every claim the site will make, a derivation and a numerical check: objective <->
   saddle <-> rules for each zoo entry; convergence of the actual coupled dynamics at the parameters the site
   will ship (with stability conditions and timescales); the p-family spectrum; the 2x2 on the ring; the
   predictive-tiling toy; every readout formula in section 7 with its error; the neuron <-> iterate parameter
   correspondence in section 3 (analytic where it exists, and what is fitted otherwise). Each claim tagged
   proved / verified numerically / heuristic. Anything that fails is reported and cut or reworded, not
   papered over. Reuses `reference/beyond-linear/` (earlier tiling pilot) only where it re-verifies.
   Also fixes the shipped parameter sets and notation used by all sections, and hands off a **preset
   manifest** (`site/data/presets.json` + reference fixtures): every reachable hero state (allowed dial
   combinations, endpoint handling such as p -> 1 and the whitening target, reset vs warm start on each
   transition, live vs replay, expected final values with tolerances). Every reachable state is validated,
   not only the zoo defaults. The earlier pilot's kappa = 1 result (slow, 4/10 seeds inside the original
   iteration cap) is treated as a known risk: such presets ship as replays or with weaker competition.
B. **Shell + design system**, in parallel with A: new single-scroll shell, tokens, figure components,
   derivation dropdown, KaTeX. Old pages, engines and data are removed in the same change as their tests
   (`tests/engine_runner.mjs`, `tests/onsite_runner.mjs`, the parity tests and benches), and the full suite
   is run with Node present.
B2. **JS engine**, after A's manifest: fast activity solve, W/M updates, the matching factorization iterate;
   parity tests against `nmf/` fixtures for every manifest state; the actual browser update schedule gated
   on inference residual, stability and a time budget under 4x CPU throttling (phone stand-in).
C. **Sections**, after A and B: parallel authors, each owning its files, working from MATH.md and the
   design contract. Hero + zoo by one author since they share state.
D. **Review**: independent maths check of the finished page against MATH.md; code review; visual check at
   desktop and phone widths by screenshot; then deploy.

## Deployment

New repo, no existing readers: drafts are pushed to `main` and replace the public page directly, under a
visible "Draft" banner until the author removes it. Preflight before the first push: `origin` points at
CharlesR-W/NeuralMatrixFactorization, Pages source is GitHub Actions, and the deployed URL loads without
console errors.

## Compute

Everything is small (k <= ~24 neurons, T <= ~400 samples); runs locally in seconds. Interactives run live
in the browser; anything slow to converge ships as precomputed JSON under `site/data/`.
