# Plan: an Experiments page "Beyond linear neurons" (2026-11-26)

Repo `/data/code/HebbianHarmonics`: a static site (`site/`, no build step, GitHub Pages from `main`) that
accompanies the author's essay "How Hebbian Learning Learns Without a Loss Function". Essay Part I: a linear
resistor network (neuron voltages `u_i`, inputs clamped to `g_b`, conductances `w >= 0`), Hebb's rule
`dw_ij/dt = [E_g(u_i u_j) - theta]_+ - lambda w_ij`; each neuron is a vector `h_i` (`u_i = h_i . g`), and at
fixed points groups of identical neurons sit on non-negative top eigenvectors of principal submatrices of
`A = E[g g^T] - theta 1 1^T` ("Perron parts"). Essay Part II cites Sengupta, Pehlevan, Tepper, Genkin,
Chklovskii (NeurIPS 2018): non-negative similarity matching (NSM) has the optimality condition
`[(D - alpha E) y]_+ = Lambda y` (D the Gram matrix of stimuli) and gives localized receptive fields that tile
the stimulus manifold.

## What the author asked for (verbatim)

"work out whatever you think is the best model case for 'look I did all that stuff above in the linear case
because it's simplest and illustrative, but in general here's what we add to add complexity and the kinds of
things we get from that' in a way that isn't too fixated on the model particulars and shows how the ideas
extend. Make its own 'experiments tab' page but treat it more like a pedagogical essay section with viewers
etc. It can be long and a bit potpourri as I'll decide later what points to keep."

Background the author already has from me: in the earlier on-site-potential experiments, response curves were
"trivial overlapping curves". I told them this is partly weak parameters and partly structural (cooperative
couplings give monotone responses and copies), and that the literature gets non-trivial fields from
competition + rectification + structured inputs.

A different session is, right now, rebuilding the site shell and Part I on branch `onsite-rebuild` in the main
checkout (new tabs, the essay's rule in the engines, a short section on the on-site potential). I must not
touch its files.

## The model case I propose

Describe a neuron by its response over stimuli. For a finite stimulus set `g_1..g_T` (rows of `G`, T x B),
neuron `a` is a vector `y_a in R^T` (`y_a = G h_a` for a linear neuron). Stimulus similarity
`A = (G G^T - alpha 1 1^T)/T`. One family of objectives over the T x N matrix `Y >= 0`, inner products as
means over stimuli (`<y,z> = y.z/T`):

    f_kappa(Y) = sum_a [ -2 <y_a, A y_a> + <y_a,y_a>^2 ] + kappa sum_{a != c} <y_a, y_c>^2

- `kappa = 1`: `f = ||A - Y Y^T/T||_F^2 + const`, the NSM objective with threshold (the paper's Eq. 2).
- `kappa = 0`: N independent copies of the one-neuron problem (non-negative rank-one fit of `A`).
- `kappa < 0` (small): neurons attract each other.

Claims (to be verified before they are stated on the page):

C1 (derived). Stationarity + KKT for neuron a: with the residual similarity
`R_a = A - kappa sum_{c != a} y_c y_c^T / T`, `(R_a y_a)_t = <y_a,y_a> y_a(t)` on the support of `y_a` and
`<= 0` off it, i.e. `[R_a y_a]_+ = <y_a,y_a> y_a`. Second-order necessary condition at a local minimum (other
neurons fixed, variations inside the support): `<y_a,y_a>` is the largest eigenvalue of `R_a` restricted to
the support. So each neuron is a non-negative top eigenvector of a principal submatrix of the similarity the
others leave unexplained. For fields that do not overlap, or for kappa = 0, `R_a = A` on the support: the
essay's equation with stimuli in place of input channels. Prototype: holds to 1e-16 on a ring.

C2 (derived). The same Gram duality as PCA: Part I's matrix is `G^T G/T` (channels x channels) with the
non-negativity on `h` (which inputs a neuron listens to); here it is `G G^T/T` (stimuli x stimuli) with the
non-negativity on `y` (which stimuli a neuron responds to). Without thresholds and non-negativity both are
the same eigenproblem (`y = G h`).

C3 (derived, known). Ring, `G_t = (cos t, sin t)`, continuum: an isolated field is a truncated cosine
`[cos(t - t0) - cos psi]_+` with `alpha = cos psi (psi - sin psi cos psi) / (2 (sin psi - psi cos psi))`.
Prototype at kappa = 0: predicted half-width 56.6 deg vs 56 measured (alpha = 0.5), 34.0 vs 34 (alpha = 0.8).

C4 (empirical, prototype). kappa = 0: fields stay near where they started (clumped, gaps in coverage).
kappa >= 0.3: evenly spaced fields, full coverage, narrower with crowding. To be measured over seeds,
N, alpha, with counts.

C5 (derived). A circuit whose fixed point is the minimiser. With `W = <y g^T>`, `M = <y y^T>`,
`t_a = alpha <y_a>` (all Hebbian averages), the response to stimulus g minimises, over `u >= 0`,

    E(u; g) = 1/2 sum_a M_aa u_a^2 + kappa sum_{a<c} M_ac u_a u_c - sum_a u_a (W_a . g) + sum_a t_a u_a

and this is exactly the KKT condition of `f_kappa` in the variable `y_t`. Reading: the fast dynamics still
descend an energy; the on-site potential is the wall at zero plus a threshold tilt `t_a u_a` plus a leak;
the lateral term has the opposite sign to a conductance (`w (u_i-u_j)^2` contributes `- w u_i u_j`).
Learning with local Hebbian rules (`dW ~ u g^T - W`, `dM ~ u u^T - M`, `dt ~ alpha u - t`) is not descent
on one function (it is a min-max, Pehlevan-Sengupta-Chklovskii 2018); whether the batch two-timescale
iteration converges to the minimiser on the page's examples is empirical and gated.

C6 (derived). Cooperative couplings give monotone responses: for
`E = 1/2 u^T L u - u^T W g + sum V_i(u_i)` with `L` a non-singular M-matrix (off-diagonals <= 0), `W >= 0`
and convex `V_i`, `du/dg = (L + diag V'')^{-1} W >= 0` entrywise wherever it exists. So with excitatory
laterals no parameter choice gives a tuning curve that rises and falls along a direction of increasing
input. With inhibition the matrix is no longer an M-matrix.

C7 (derived, trivial). A linear network's Hebb rule depends on the stimulus ensemble only through
`E[g g^T]`; with a nonlinearity `E[F_i F_j]` is an inner product in `L^2(p)` and distinguishes ensembles with
equal second moments.

Open, empirical only: allocation under non-uniform stimulus density (the paper leaves uneven sampling to
future work); what kappa < 0 does (do neurons collapse to copies, as in Part I?); non-negative source
separation as an example of breaking the rotation degeneracy.

## Page (tab id `beyond`, an Experiments sub-page; working title "Beyond linear neurons")

Essay-like: each section is "what we add, what we get, what stays the same", a figure first, a short text,
and a collapsed derivation. Site rules apply (`docs/PLAN_redesign.md`: figure title is a sentence stating the
result, two-sentence captions, at most three controls, details collapsed, no project history).

1. The linear story in one picture, restated so it generalises: a neuron is its response over stimuli.
   Figure: ring stimulus read through B local "bump" input channels; Part I's Perron parts drawn as
   receptive fields over the stimulus angle (threshold slider changes their width). Text: with a different
   encoding (two Cartesian channels) the same network cannot localise, and all neurons in a cluster are
   copies.
2. Add a nonlinearity: the rule sees the distribution, not just second moments. Figure: three 2-D stimulus
   ensembles with identical second moments; the neuron-neuron similarity matrix is identical for linear
   neurons and different for rectified ones.
3. A nonlinearity alone still gives copies and ramps. Figure: tuning curves of an excitatory (conductance)
   network with rectifying on-site potentials along a 1-D stimulus: ramps with different knees; sliders for
   rectifier hardness/threshold and coupling. Derivation: C6.
4. Add competition. Figure (the main one): N fields on the ring with one slider "how neurons interact":
   attract / ignore / compete (kappa), plus alpha and N. Coverage strip underneath. Derivation: C1, C3.
5. The same equation again. Figure: click a neuron: the residual similarity on its field, its top
   eigenvector overlaid on the learned field, the off-field drive. Small schematic of C2.
6. A circuit with local rules, and reading its weights. Figure: the network learning online-in-batch
   (fields forming); the feedforward weight vectors drawn in input space on top of the stimulus cloud,
   joined by the lateral weights: the weights trace the manifold. Derivation: C5 and what is and is not a
   single energy.
7. Who gets the neurons now? Figure: non-uniform stimulus density on the ring; field density and width
   against stimulus density. Titled by what the experiment finds.
8. (If the gate passes) Sources instead of a subspace: a 2-D mixture of non-negative sparse sources; linear
   similarity matching returns an arbitrary rotation, the non-negative version the sources.
9. What else one could add (text and one table): depth, directed synapses, noise, time. And a summary table:
   ingredient / what it buys / what it costs (unique equilibrium? single energy? monotone?) / what survives.

## Process

Stage 0. Git worktree on a new branch from `origin/main` (same commit as `onsite-rebuild` HEAD); only new
files plus three registration lines (`index.html` section, `ui.js` tab row, `experiments.html` card), added
last.

Stage 1 (lab, one agent). Python reference `hebb/beyond/` (solver for `f_kappa`, the batch network, the
excitatory on-site network), scripts for every claim C1-C7 and the open questions, JSON under
`site/data/beyond/`, findings in `docs/findings_beyond.md` with exactness labels (derived / identity /
empirical with seeds). CPU, minutes. Gates decide sections 4 (kappa < 0 end), 6 (does the network converge),
7, 8: a section is titled by what was found or dropped.

Stage 2 (build, up to three agents with disjoint files). A shared JS model module (projected-gradient solver,
network) with a node-vs-numpy parity test; one module per section; live simulation in the browser at
T <= 180, N <= 24; anything heavier precomputed. Then one writer (Opus) for all prose from the findings.

Stage 3. Screenshots desktop + phone, zero console errors; independent GPT review of maths, code and page
claims against the data; fixes until no material objection. Merge to `main` and push (deploys). Tell the
other session which registration lines to carry over.

## Out of scope

Changing Part I, the shell, the engines, or the essay. Parts II and III proper. Real data.

---

# Revision 2 (after review round 1). Where this differs from the text above, this wins.

**V1. One ring, one encoding, interventions marked.** The visible sequence is: what a synapse sees -> what
one field looks like -> what a population does -> what the weights predict. The stimulus is the ring with
Cartesian encoding `g = (cos t, sin t)` from section 2 onward; the same threshold, neuron count and initial
state are used on both sides of every comparison. The page says in one sentence where the learning model
changes from Part I's conductance network to a response-fit model (section 3), and never calls the fit model
"Part I with a knob turned". Bump-coded inputs are dropped from the main line (at most one remark: a neuron
listening to a localized channel inherits its field without learning anything).

**V2. Sections (five visible figures; the rest in disclosures).**

1. *What a synapse sees.* Four equiprobable points at radius sqrt 2, 90 degrees apart, rotated by phi
   (phi = 0: on the axes; phi = 45: the corners). Second moment is `I` for every phi. Two neurons read
   `g_1` and `g_2`. Linear: `E[u_1 u_2] = 0` for every phi. Hard-rectified: `E[u_1 u_2]` runs from 0 (phi = 0)
   to 1/4 (phi = 45) with `E[u_i^2] = 1/2` at both ends. Under the essay's rule a silent lateral synapse
   between them has initial growth `[E[u_1 u_2] - theta]_+`: zero vs positive for `0 < theta < 1/4`. Stated
   as an exact initial-drift result (not different long-run fixed points), and as "can distinguish".
   One slider (phi), one for theta.
2. *What one field looks like.* One neuron on the ring. Linear readout: a cosine over the whole ring.
   Rectifier with a threshold: `[cos(t - t0) - c]_+`, a localized field, with no competition involved.
   Second panel, same neuron, stimulus that raises every input together: a ramp, and C6 says it must be
   (statement scoped as in V5). The learned one-neuron field of the fit model: width against alpha with the
   C3 curve (isolated field, uniform continuum ring, `0 <= alpha < 1`, proportional to the truncated cosine).
3. *What a population does.* Fit model, N neurons, identical encoding, alpha and initial state on both
   sides: kappa = 0 (each neuron fits alone) against kappa > 0. Title of the kind "When fields overlap,
   competition spreads them around the ring". Shown with one crowded and one sparse preset; in the sparse
   one the gaps persist and the caption says so (disjoint fields feel no force; these are strict local
   minima). Readouts: angular gaps between neighbouring centres, number of active neurons, covered fraction
   at a stated activity threshold. kappa in [0, 1] only. Disclosure: C1 with its scope (non-zero column at a
   local minimum; KKT alone does not give "top"; one-column test is not joint optimality; tied top eigenvalue
   -> eigenspace), and the attraction remark as a derived statement about the global optimum for
   `-1/(N-1) < kappa < 0` (identical copies, equal powers), not put on the slider.
4. *Selection on a support.* Click a neuron: the similarity left by the others restricted to its field, its
   top eigenvector over the learned field, the off-field drive; labelled a numerical check of a necessary
   condition. Next to it a three-row table: isolated conductance group (variable `h` over inputs, operator
   `E[g g^T] - theta 1 1^T` on a subset of inputs, multiplier `lambda * sum_b w_ib`) / quartic response fit
   (variable `y_a` over stimuli, residual similarity on the field, multiplier the neuron's power) / the
   paper's power-constrained NSM-1 (variable `y_a`, operator `D - alpha E`, a diagonal multiplier over
   stimuli, scalar only for symmetry-respecting solutions). The shared idea is named "selection on a
   support". C2 is stated narrowly: before thresholds and constraints the two Gram matrices share non-zero
   spectrum and `h -> G h` maps eigenspaces; nothing more.
5. *What the weights predict.* Title of the kind "Local rules reproduce the stationarity equations". Three
   separate statements: (i) algebraic identity `(T/4) grad_Y f = Y M_kappa - A Y`, so with
   `W = Y^T G/T`, `M = Y^T Y/T`, `b = alpha mean(y)` each row of a stationary Y is a KKT point of the
   frozen-weight convex energy (convex for `-1/(N-1) <= kappa <= 1`); self-consistency is not minimality
   (`Y = 0`, identical units); (ii) frozen inference: from W, M, b alone, predict each cell's preferred angle
   and its tuning on held-out angles, against measurement; (iii) whether a specified local-rule learning
   algorithm from an independent initial state reaches comparable solutions: gated (V4). The bias update is
   called homeostatic; the umbrella word is "local". `W_a / mean(y_a)` is described as the response-weighted
   centroid (inside the circle), `M_ac` as co-activation.

Disclosures / optional, each gated: uneven stimulus density (centres per unit angle, width in degrees,
covered probability mass and covered arc; training measure weighted consistently; one family is not a law;
the paper's Fig. 4 already simulates uneven density, cite it). The summary table and "what else one could
add" close the page. The source-separation section is cut.

**V3. Pilot before production.** Stage 1 is a decision pilot with predeclared records for every run:
objective, scaled projected-gradient residual `max_t,a |Y - [Y - (T/4) grad]_+|` in drive units, whether the
iteration cap was hit (cap exits are not reported as converged), support threshold and margin, number of
live units, sorted centre gaps, covered fraction, initializer. Initializers: (a) noisy truncated cosines at
random centres, (b) unstructured (dense random with a positive Rayleigh direction ensured, e.g. sparse random
or small random + one step of the one-neuron flow), paired across kappa. Two angular resolutions (T = 120,
240). Reference solutions: the explicit one-field solution and prepared disjoint multi-field solutions, not
only a second implementation. Predeclared words: "covered" = every stimulus has some neuron above 1% of the
population's peak response; "evenly spaced" = coefficient of variation of centre gaps below 0.05; "narrower"
= half-width below the isolated C3 width by more than one grid step. Section 3's title and presets are
chosen from the pilot table, including the informative failure. Figures are frozen and JS/prose assigned
only after the pilot.

**V4. Gate for learning with local rules (section 5 iii).** Algorithm fixed in advance: full-batch
alternation (solve the frozen convex inference for all stimuli; relax `W, M, b` toward the batch moments
with rates `eta_W < eta_M`), from random small `W`, `M = I`, `b = 0`; plus an online variant (one stimulus
per update) only if the batch one passes. Pass = fast residual below 1e-8, weight self-consistency below
1e-6, objective within 1% of the best of 20 multistart offline fits, in at least 8 of 10 seeds, with dead
units counted. If it fails, the page shows frozen inference only and says learning by these rules was not
found to converge here; offline descent is never animated as circuit learning.

**V5. C6 scope.** Frozen, grounded, symmetric conductance network, non-negative feedforward couplings, convex
on-site potentials: the equilibrium is non-decreasing along any stimulus path on which every input
coordinate is non-decreasing (derivative formula in smooth regions; comparison argument across kinks and
walls). It does not say copies, weak diversity, or a particular ramp shape, and it says nothing on the
Cartesian ring. Inhibition removes the guarantee; it does not guarantee non-monotone responses.

**V6. Display.** Section 3 runs live (the flow of fields spreading is the point): similarity applied as
`G (G^T Y)/T - alpha 1 mean(Y)^T` (no T x T product), in cancellable slices off the frame budget, a visible
"still moving / settled (residual)" indicator, a static first frame, slider changes restart from the paired
initial state. Presets ship with precomputed converged states for comparison in the parity test.

**V7. Release.** The author's standing instruction for this project's agents is: finished experiments go in
the live site's Experiments tab and are deployed without asking. The other session keeps the live root
unchanged and stages its redesign under `/next/` (its R11). So: this page is released additively to the
current live root (tab id `beyond`, a card on the existing Experiments landing page), from a branch rebased
on `origin/main` at release time so that any workflow change the other session has put on `main` (the
`/next/` publication) is preserved; I do not edit the workflow. All my files are new and namespaced
(`content/beyond.html`, `js/ch_beyond*.js`, `css/beyond.css` loaded by the chapter module, `data/beyond/`,
`hebb/beyond/`, `tests/test_beyond_*`, `docs/findings_beyond.md`); registration is three lines in
`index.html`, `js/ui.js`, `content/experiments.html`. Before building I send the other session one message
reserving the id and file names and asking its shell owner to carry the registration into the new shell
where it sees fit. After the push: load the deployed URL cold, follow the card from the Experiments landing
page, navigate away and back, check the console, and check that `/next/` (if it exists by then) still serves.

---

# Revision 3 (after review round 2). Wins over everything above.

**W1. Section 5 (weights) is restated.** Visible claim: the frozen weights `W, M, b` reproduce the training
responses of a non-degenerate fit, and extend the circuit to angles it was not fitted on; the latter is
labelled model-generated tuning. A prediction-against-reference panel is allowed only with an independent
target: the continuum C3 field for the one-cell case, or a fit made independently on a finer grid, with
phases and cell labels aligned using the training angles only, scored on the withheld angles. Per-cell
statements only for live units with a unique, adequately conditioned inference problem (`M_kappa` positive
definite; its condition number is reported). The identical-columns case at kappa = 1 (energy depends only on
the sum; individual tuning not identified by the weights) is stated in the disclosure. No tie-breaker is
allowed to manufacture cell identities.

**W2. Initial states.** (a) *Preference start* (movement and reshaping arm): each neuron starts as a noisy
truncated cosine at a seeded random centre. (b) *Dense start* (de-novo arm): unconditional i.i.d. positive
activity, no adjustment, no resampling; record the initial Rayleigh quotient of each unit and count dead and
unresolved outcomes. (c) optional sparse start as a third control. All paired across kappa. If dense starts
die, that is the reported result (a unit needs an initial preference), not a reason to change the start.

**W3. Sparse preset wording.** "Strict local minimum" is claimed only for the prepared finite-grid example
(each field with a simple top restricted eigenvalue and strictly negative outside drive, supports disjoint).
For seed runs the caption says gaps persisted.

**W4. Conventions fixed before the pilot.** Settled: projected residual (drive units) below 1e-9; otherwise
"cap exit". Mathematical support (for C1): `y > 1e-9 * max(y)` of that unit. Display coverage: a sampled
angle is covered if some unit exceeds 1% of the population's peak response there; reported as coverage of
the sampled angles at the stated resolution. A unit is live if its power exceeds 1e-6 of the largest unit
power; its centre is resolved if it is live and single-lobed (support is one circular interval). "Evenly
spaced" additionally requires all N units live and resolved. Half-width: half the angular extent of the
mathematical support of a resolved unit; reported as the median over resolved units with the range;
multi-lobed units are counted and flagged, not measured.

**W5. Learning gate (replaces V4's pass rule).** Per seed two separate outcomes: *self-consistent* (fast
residual below 1e-8 and the weights equal to the moments of the final inferred responses to 1e-6 in max-abs
relative to the largest moment; tested on the final responses, not on update size) and *competitive*
(`f_circuit <= f_best + 0.01 |f_best|`, one-sided, `f_best` the best of 20 multistart offline fits from the
preference start; `f(0) = 0`). Also the geometry readouts of W4. The page's sentence is chosen by which
outcome holds in at least 8 of 10 scored seeds: both -> "local rules reach comparable tilings"; only
self-consistent -> "local rules converge, to a worse fit by X%"; neither -> "not found to converge here".
Algorithm fixed before the scored seeds, in a block at the top of the script: relaxation
`X <- (1-eta) X + eta * moment` with `eta_W = 0.1, eta_M = eta_b = 0.3`; start `W_a = 0.5 (cos phi_a,
sin phi_a)` with seeded uniform `phi_a`, `M = I`, `b = 0`; inference by projected Gauss-Seidel from zero to
the fast tolerance; at most 5000 outer iterations; settings: the crowded preset at kappa = 0.3 and 1. Up to
two documented variations of the rates may be tried on tuning seeds disjoint from the 10 scored seeds and
are reported as variations. An online arm, if shown, gets its own protocol.

**W6. Small corrections.** "Second moment", not "variance", for rectified activity; the cross moment in the
four-point example is `sin(2 phi)/4` for `0 <= phi <= 45 deg`. C6 gives non-decreasing, the one-knee ramp is
this transfer function's. The learned-width panel is headed "Now switch to the response fit" (alpha sets a
learned width; `c` in the previous panel is a prescribed cutoff); the conductance illustration uses
`t0 = 0` so its input weights are non-negative. Table wording: "generally diagonal; the paper obtains a
scalar for a symmetry-respecting optimum under its theorem's hypotheses". The live trajectory in section 3 is
labelled offline optimisation iterations. The Experiments landing page's "Five closer looks at how learning
changes a resistor network" is reworded when the sixth card is added.

**W7. Release preflight.** If `/next/` is live at release time, verify before pushing that the workflow on
`main` builds an artifact containing both trees; if it does not, hand the additive commit to whoever owns the
composite publisher instead of pushing. After release, check a recognisable page or asset under `/next/`,
not only HTTP 200.

---

# Revision 4 (after review round 3; the reviewer has no remaining material objection given these). Wins over everything above.

**X1. Coverage and liveness (amends W4).** A sampled angle t is covered iff
`max_a Y[t,a] > 0.01 * max_{s,a} Y[s,a]` (one peak over all angles and units). A unit is live iff its power
exceeds both 1e-6 of the largest unit power and 1e-3 of the isolated-field power for that alpha (the C3
solution's `<y,y>`). If no unit is live the population is reported as inactive, with no spacing statistic.
A unit's circular centre is unresolved if the circular resultant of its field is below 1e-3 of its mean
activity; "single-lobed" means its support is one circular interval and it has a single local maximum (to
the grid).

**X2. Learning gate reporting (amends W5).** For each kappa separately, report the per-seed
cross-tabulation of self-consistent x competitive (all four cells). "Local rules reach comparable tilings"
only if at least 8 of the same 10 scored seeds are self-consistent and competitive and meet the geometry
criterion of the crowded preset (all N units live and resolved, covered fraction within 0.02 of the offline
reference's, gap CV within 0.05 of the offline reference's). Otherwise the page states the narrower observed
result in those terms.

**X3. Wording (amends W2).** If dense starts die: "these dense starts died under this protocol", not a
claim of necessity.
