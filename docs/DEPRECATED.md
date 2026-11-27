# What the short page removed

This file lists what was cut from the site on 2026-11-27, when the page was shortened, and where each item can
still be found. The long page is the git tag `v1-long`. To see it again, run
`git worktree add /var/tmp/nmf-long v1-long` and serve that worktree's `site/` directory (for example
`python3 -m http.server 8766 --bind 127.0.0.1 -d /var/tmp/nmf-long/site`); to recover a single file, use
`git show v1-long:site/js/<file>` (and the same for `site/content/` and `site/css/`). The claim behind each removed
item is still in `docs/MATH.md`, in the section given, unless the entry says otherwise.

## What the page is now

The page has three parts and a reference shelf, and no section numbers. Part I, the idea: `intro`, `rankone`,
`hero`. Part II, the three dials: `homeo` (dial 1, normalization), `nonlin` (dial 2, factor shape), `similarity`
(dial 3, the matrix). Part III, reading it back: `versus` (moved here from just after `hero`) and `readout`.
Reference: `zoo` and `more`. Each argued section makes one point with one figure (two in `versus` and `readout`)
and has at most one maths dropdown.

| | `v1-long` | now |
|---|---|---|
| height at 1440 px wide | 37,273 px | 16,638 px |
| height at 390 px wide | not measured | 30,621 px |
| words in the ten section fragments (`wc -w`, markup and dropdowns included) | about 14,650 | about 7,950 |
| figures | 22 | 13: 10 argued figures and the three small static diagrams in `more` |
| maths dropdowns | 20 | 7: eleven were merged into their section's one dropdown, and two were removed |
| zoo cards | 22: 15 presets and 7 failure cards | 8 |

Heights of removed figures below are measured on `v1-long` at 1440 px wide.

## Removed, section by section

"Now" says what took the item's place. Where a dropdown was merged, its old id is on the paragraph that carries its
content, so old links still open it.

### Introduction (`intro`)

| Item | What it showed | MATH.md | Removed | Now |
|---|---|---|---|---|
| Literature paragraphs | Pehlevan, Sengupta and Chklovskii's similarity matching, its nonnegative version, Sengupta's manifold tiling; Lipshutz's generalized eigenproblems; Udell's GLRM vocabulary | 2.1.2, 4.3, 11 | two paragraphs of `intro.html` | moved to `more`, condensed, under "Where this comes from" (`more-sources`) |
| Roadmap and certification paragraph | a section-by-section roadmap, the list of claim statuses, what "the lab" and "certified" mean | 9, and the tags at the top of MATH.md | one paragraph | one sentence linking to the trust note (`more-trust`) |
| Brain-reading paragraph | what each of the three choices means in the brain | 2.4 | one paragraph | the schematic's brain labels |
| "The claim of this page" paragraph | the Hebbian and anti-Hebbian models are settings of one circuit, and the rest are close relatives | 2 | one paragraph | rewritten as the new heading, lead and circuit paragraph |
| Schematic text | the full inference formula $q_a=(Wx)_a-\theta_a-\sum_{b\ne a}M_{ab}y_b$; "(positivity alone does not guarantee even tiling)"; "Not certified." | 2.2, 4.3 | strings in `sec_intro.js` | shorter text; "Not offered." |

### Rank-one tiles (`rankone`)

| Item | What it showed | MATH.md | Removed | Now |
|---|---|---|---|---|
| Large-matrix row (`rowC`) | $K$, $Y^\top Y$ and the residual $K-Y^\top Y$ as three linked heatmaps, with each cell's top three neuron contributions, a "residual colours × 10" toggle (`magT`), and the Gram error against the number of tiles for every code (`curve`) | 2.1.2, 4.3 | `rowC`, `kBox`/`gBox`/`rBox`/`cBox`, `magT`, `curve`; `.rankone-maps`, `.rankone-mag`, `.rankone-curve` | the tile strip ends "$=Y^\top Y\approx K$"; one "Gram error" tile |
| Code switch (`codeSeg`, `CODES`) | the same $K$ tiled three ways: the nonnegative code, the signed code as learned (a seed-dependent mixture), and the signed code rotated to principal axes (a constant mode and cos/sin pairs) | 4.1 | `CODES`, `CODE_NOTE`, `principalAxes`, `jacobi`, the signed fixture fetch | the nonnegative code only |
| "First $n$" slider (`nSl`) and the "tiles in the sum" tile | put the first $n$ tiles into the sum | 2.1.2 | `nSl`, `isPrefix` | click tiles in and out |
| Rotation paragraph of `rankone-deriv-identity` | $(QY)^\top(QY)=Y^\top Y$: signed neurons are fixed only up to a rotation; with $Y\ge0$ the only orthogonal maps that keep every code nonnegative are permutations | 4.1, 4.3 | — | moved into `nonlin-deriv-shape` |

### One circuit, three dials (`hero`)

| Item | What it showed | MATH.md | Removed | Now |
|---|---|---|---|---|
| Synapse inspector (`synBox`, `drawSyn`) | for a hovered or pinned entry of $W$ or $M$: its Hebbian term against its decay or target term, the net update, their history over training, and notes on the fixed point and the gain $1/M_{aa}$ | 2.3, 2.2.1 | `synBox`, `synHead`, `synRows`, `synChart`, `synTerms`, `drawSyn`, `defaultSyn`, `synPin`, click-to-pin on the heatmaps; `.hero-syn*`, `.hs-*` | nothing |
| Map of the 48 dial settings (`mapBox`, `drawMap`) | 3 matrices × 4 constraints × 4 penalties as buttons, each offered, not offered (with its reason) or loaded; click to load | 9, 8 | `MAP_*`, `mapGrid`, `drawMap`, `showReason`; `.hero-map*`, `.hm-*` | the reasons stay on the greyed dial options |
| Output-spectrum panel (`pS`, `specBox`) | learned eigenvalues of $\langle yy^\top\rangle$ against the prediction $s_i=\gamma(\sigma_i/\beta)^{p-1}$ | 4.2.1 | `pS`, `specBox`, `v.sc` | the plot is in `homeo-fig-pfamily`; in the hero a "spectrum vs prediction" tile appears only for the Gaussian states and the ring's $p=1.5$ and $p=3$ |
| "Edges show: current update" control (`edgeSeg`) | coloured the circuit's edges by the batch update terms of $W$ and $M$ (per unit rate) instead of the stored weights | 2.3 | `edgeSeg`, `edgeMode`, `updScale`, `termsOf`, `drawLegend` | edges always show the stored weights (sign by colour, size by width and opacity) |
| Stat tiles beyond two | step, objective $J$, $\rho$ against $\rho^*$, live units, negative share, median field width, decode error, cos/sin $R^2$, and the Gram-mismatch, spectrum, whiteness and phase-lock tiles in states where another tile now comes first | 2.1.1, 2.1.2, 4.1-4.7, 5 | the old `buildStats` items | "learning residual" plus the first that applies of whiteness, spectrum vs prediction, phase lock, Gram mismatch |
| `hero-deriv-saddle`: dial/ingredient table, f-I table, stability paragraph | which dial sets which term; the four response curves; when the principal solution is locally stable | 2.1, 2.4; 2.2.1; 4.2.3-4.2.4 | — | links to `versus-fig-table` and `nonlin-deriv-shape`; stability moved to `homeo-deriv-stability` |
| Card text in `sec_hero_catalog.js` | the `readout` line of every state (shown on the 15 preset cards), and `objective` and `rule` for the eleven states that are not in the new zoo (the seven former cards, Gaussian $p=1.5$, $2$, $3$ and the replay) | 7.1-7.3, 4 | those fields | nothing; restore them with any zoo card that comes back |
| Prose on the browser engine, certification and the replay; the caption's warm-start sentence | how the page runs: live in the browser, validated settings, one labelled replay | 9 | — | the trust note; the warm-start sentence is in the figure's Details |

Moved, not removed: the $W$ and $M$ heatmaps and the objective and residual charts are in the closed disclosure
"Weights and learning curves" under the figure; the target and response Gram panels are in the main view; the
predictive controls and the Gaussian set are under "More controls".

### Dial 1: normalization (`homeo`)

| Item | What it showed | MATH.md | Removed | Now |
|---|---|---|---|---|
| Projection vs whitening (`homeo-fig-cloud`, `cloudFigure`), 836 px | a switch between the decay rule $yy^\top-M$ and the target rule $yy^\top-I$ with a validated warm start; the input and output clouds; bars of the output variances and of $\mathrm{eig}(M)$ against the input variances; four tiles | 2.1.1-2.1.3, 4.2.1, 4.2.2, 4.2.5 | `cloudFigure`, `RULES`, `projectInput`, `subspaceAngle`, `whitenDist`; `.homeo-cloud-top`, `-ctl`, `-side`, `-row`, `.homeo-bars-cell`, `.homeo-eq-big` | the output cloud is the left panel of `homeo-fig-pfamily`; $\mathrm{eig}(M)=\sigma_i/\beta$ is in the dropdown; the warm switch still runs in the hero |
| Stability plane (`homeo-fig-stability`, `stabilityFigure`), 1,100 px | the $(p,\rho)$ plane with the $\rho^*(p)$ curve, live runs, the $\rho=1$ replay and the 40 failed $p=3$ runs; Gaussian/ring switch, $p$ and $\rho$ dials, a verdict, residual and variance-ratio charts | 4.2.3, 4.2.4, 5, 8.1-8.3, Appendix A | `stabilityFigure`, `planeView`, `rhoStar`; `.homeo-plane*`, `.homeo-pt*`, `.homeo-verdict*` | one paragraph, `homeo-deriv-stability`; the replay still loads in the hero |
| Parameter → objective lookup (`homeo-fig-lookup`), 1,014 px | pick one of twelve parameters ($\beta$, $\gamma M$, $\gamma I$, $p$, $\alpha$, $\theta$, $\lambda$, rectification, gain, $\eta$, leak $\varepsilon$, budget $b$) and see its term in the circuit's equations, the saddle and $J$ (highlighted for all but the leak and the budget), with a card on what it does | 2.4 | `js/sec_homeo_lookup.js` (`buildLookup`); `.homeo-lk-*` | merged into the correspondence table `versus-fig-table`, without the leak and budget rows, the cards' effect text, the demo links and the highlighting |
| Locality callout (`homeo-locality-note`) | only $p=1$ and $p=2$ give local rules; $p=3$ needs $\sum_c M_{ac}M_{cb}$ | 2.3 | fragment markup | the figure's "Local / Not local" badge and `homeo-deriv-locality` |
| p-family tiles $\rho$ and $\rho^*(p)$; the deviation-during-learning chart (`devChart`) | the rate ratio and its stability threshold at the current $p$; the largest deviation from the law against step | 4.2.1, 4.2.3 | `devBox`, `devChart`, `drawDev`; stats `rho`, `rs` | $\rho=2$ in Details; $\rho^*=1.27$ at $p=1$ in the dropdown; the current deviation stays as a tile, its history chart is gone |
| Parts of the four dropdowns now merged into `homeo-deriv-spectrum` | the pair-block stability polynomial and its constant (`homeo-eq-c`), the growing-mode rate, step counts over seeds, the eigendecomposition formula for $(M^{p-1})_{ab}$ | 4.2.3, 4.2.4, Appendix A, 2.3 | — | nothing |

### Dial 2: factor shape (`nonlin`)

| Item | What it showed | MATH.md | Removed | Now |
|---|---|---|---|---|
| The f-I widget (`nonlin-fig-fi`, h3 `nonlin-fi`), 728 px | for each constraint (signed, nonnegative, $\ell_1$, both), the response $y_a$ against the drive $q_a$ with draggable drive, threshold and gain; the neuron's one-dimensional problem with its minimiser; one learned neuron's 120 (drive, response) pairs lying on the curve | 2.2, 2.2.1 | `js/sec_nonlin_fi.js` (`fiFigure`); `.nonlin-fi*` | the four-curve table in `nonlin-deriv-fi`; the factor-shape rows of the correspondence table |
| Tiling figure (`nonlin-fig-tiling`, h3 `nonlin-tiling`), 1,041 px | median field width against $\alpha$ and against $\lambda$ (validated and scan points); click a validated point to see its fields unrolled, with tiles for support, units active per stimulus, spacing CV and Gram error; spacing CV of four $k=7$ states against the $k=9$ scan | 4.3, 4.5, 8.6, 8.7 | `js/sec_nonlin_tiling.js` (`tilingFigure`); `.nonlin-tilerow`, `.nonlin-unrolled`, `.nonlin-cvhead`, `.nonlin-key` | `nonlin-deriv-width` keeps 255° → 156°, CV ≤ 2.3×10⁻⁴ at $k=7$ and the $k=9$ case; the $\lambda$ sweep (147°, 132°) and the widths at $\alpha=0.2$ with $\lambda$ are gone, except the hero's note "fields of about 111°" on the shifted sparse preset |
| Callout "Where positivity did not tile evenly" | with nine neurons the same objective came with unevenly spaced fields, still drifting | 4.3, 8.6 | fragment markup | one sentence of prose; the numbers in `nonlin-deriv-width` |
| Per-panel tiles, notes and recipe lines in the 2×2 grid | live units, support, Gram error and steps per panel; long notes; rates and initialisation | 4.3-4.6, 5 | per-cell `ui.stats`, `recipe` | one short line per panel; rates and starts in Details |

### Dial 3: the matrix (`similarity`)

| Item | What it showed | MATH.md | Removed | Now |
|---|---|---|---|---|
| Shift figure (`similarity-fig-shift`, `shiftFigure`), 1,116 px | an $\alpha$ slider (0 to 0.3) redrawing the target $K_\alpha$; the learned fields at $\alpha=0$ and 0.2; similarity against angle for the target and the learned $Y^\top Y$; the learned $Y^\top Y$ map; four tiles | 2.1.4, 4.3 | `shiftFigure`, `STATE`, `SCAN`, `drawTarget`, `drawProfile`, `maybeSwitch` (`sec_similarity.js` is now a 9-line loader); `.similarity-head`, `-row`, `-kcol`, `-profcol`, `-learned` and related | the paragraph `similarity-shift`, linking to the shifted tiling in the hero; the widths in `similarity-deriv-shift` |
| Toy panel of the predictive figure | the point turning on the circle with past and future increment arrows, bar charts of $p_t$ and $f_t$, "animate"; hovering a matrix cell moved the toy to that moment | 4.7.2 | `drawToy`, `TOY`, `playT`; `.similarity-toy*`, `.similarity-rowA` | nothing; the toy is described in Details |
| Matrix selector (`matSeg`, with the score matrix $G$), sample order (`ordSeg`), seed (`seedSeg`) | four matrices with notes; rows by phase or by time; seeds 0-4 | 4.7.1, 4.7.2 | `MATS`, `matNote` | one map of the current condition's target, ordered by phase; seed 0 |
| Decode-error validation chart (`decC`); tiles "samples decoded" and "steps" | in-sample decode error per condition against the 90° uniform level and 16 shuffles; the share of samples with any activity; the step count | 4.7.2 | `decBox`, `decC` | decode error as a tile; the phase-lock chart stays |
| Toy regeneration check (`regenerate`, `verify`) | rebuilt the toy from the lab's random stream and checked $GG^\top$ against the stored targets | 4.7.1 | `regenerate`, `verify`, `scoreG` | nothing |
| Parts of the predictive dropdown | the phase lock of 0.88 on a second data seed; an untested explanation of why the shuffled control keeps some locking (whitening equalises signal and nuisance, and a random pairing still passes some ring structure) | 4.7.2 | fragment | nothing |
| Callout "A demonstration with fixed features" | the features are computed offline; this is not Zenari et al.'s learning rule | 4.7.1 | `ui.callout` | one sentence in the prose |
| h3s "Shifted similarity" and "Predictive similarity", their intro paragraph; equation `similarity-eq-G`; the Gram error 0.37 at $\alpha=0.2$ | sub-headings for the two halves; the displayed $G=P^\top C_{pp}^{-1}C_{pf}C_{ff}^{-1}F$; the Gram error that stays because a rectified code cannot reach the negative targets | 4.7.1, 4.3 | fragment | the two ids are on the prose paragraphs; $G$ is inline in the dropdown |

### Circuit as algorithm (`versus`)

| Item | What it showed | MATH.md | Removed | Now |
|---|---|---|---|---|
| Trajectory comparisons in the old table figure (`versus-fig-table`, group B), whole figure 1,986 px | a forest plot, for seven configurations, of the fitted multiplier $c$ in the plain-gradient step $s=c\eta$ beside the preconditioner's $1/\mu$ range, and of the misfit (designated seed, held-out seeds, $\eta/2$, $2\eta$); the batch step fitted to the online circuit; the mean Gram misfit with the memory term dropped (below 2.23%) | 3.4, 3.3, 3.2.3, 8.8 | `js/sec_versus_table.js` (`buildTable`, `drawForest`, `FITS`); `.versus-forest`, `.versus-g*`, `.versus-key*` | a static four-column table of exact identities; the pair figure still runs the plain-gradient comparison for the ring signed and rectified codes ($c$ = 4.18 and 12.5), with their held-out misfit and the 93% misfit at $2\eta$ in Details; the other five configurations and the online fit are no longer on the page |
| Identity rows of the old table (group A) | twelve JS-built rows with a status column, "see it run" links into the pair figure, and a row for the activity memory | 2.1-2.4, 3.1-3.2 | same module | merged with the homeo lookup into the static table; the memory survives as "plus the memory term" |
| "Break the match" options "unmatch the decays", "drop the hysteresis", "go online" (`brkDial`) | what breaks the identity: unequal effective decays (Gaussian, $\eta_M=2\eta_W$), the memoryless iterate for constrained codes, online learning against a batch iterate | 3.2.1, 3.2.3, 3.3 | `GAUSS`, the `decay`/`hyst`/`online` branches, `available()` | "plain gradient, fitted step" remains; a measured sentence on the memory in `versus-deriv-hysteresis` |
| Codes signed shifted, rectified shifted and sparse $\ell_1$ (`codeSeg`) | three more ring codes for the side-by-side comparison | 3.2.2, 3.2.3, 3.4 | three `CODES` entries | signed and rectified |
| Circuit diagram in the left panel (`views.circ`) | the live $W$/$M$ network beside the circuit's code | — | `.versus-diag` | the circuit is in the hero |
| Five tiles; the objective and Gram-error charts (`jChart`, `eChart`) | Gram gap, mean gap, code difference, $J$ of each side; both quantities against step | 3.5, 2.1.1 | `stats`, `jChart`, `eChart` | the code-difference badge and the Gram-gap chart |
| Dropdown `versus-deriv-online` | online epochs against batch steps: the heuristic batch rate and the measured fits | 3.3 | fragment | nothing |
| `versus-deriv-limits` beyond one paragraph | the $p=1$ iterate as a gradient step followed by a polar projection | 3.1 | fragment | the $p>1$ drive identity is kept (a paragraph, its equation and a closing sentence) |
| Adam/Shampoo side note | the preconditioner likened to adaptive optimisers, by analogy only | 3.2.2 | side note | a heuristic paragraph in the dropdown |

### Reading the weights (`readout`)

| Item | What it showed | MATH.md | Removed | Now |
|---|---|---|---|---|
| Estimate figure (`readout-fig-estimate`, `buildEstimate`), 890 px | $\log\omega_i$ against $\log\mu_i$ for four ring and nine Gaussian rules, with known or fitted gain ratio and a table of $\hat p$; per-unit $\hat\alpha=\theta_a/(Wv)_a$ and $\hat\lambda$ against the true values | 7.3, 7.5, 4.2.2 | `buildEstimate`, `EST`, `THR`; `.ro-est-row`, `.ro-thr*`, `.ro-assume*` | a "$p$ read from the weights" tile in `readout-fig-signed` (ring, four rules, known gains); the $\hat p$ relation in `readout-deriv-estimate` and the $\hat\alpha$, $\hat\lambda$ formulas as rows of the table in `readout-deriv-signed`; nothing on the page computes $\hat\alpha$ or $\hat\lambda$ |
| Twins figure (`readout-fig-twins`), 948 px | two rules that leave identical weights: three neurons with a spread slider, or one neuron on an eigenvector; rule B and a refit or fixed gain; a verdict banner | 7.4 | `js/sec_readout_twins.js`; `chips()` in `sec_readout_util.js`; `.ro-verdict*`, `.ro-tw-grid`, `.ro-rule*` | the two cases in prose in `readout-deriv-estimate`, and one sentence on the page |
| Readout ledger (`readout-fig-ledger`), 884 px, and the tier bands (`readout-tier1`, `readout-tier2`) | every readout in two tiers, exact and conditional, with chips for the inputs each needs besides $W$ and $M$ | 7.1-7.4 | fragment markup; `.ro-ledger`, `.ro-band*`, `.ro-c*` | a ten-row table at the top of `readout-deriv-signed`; it has no rows for the commutator test, the retained covariance or fields on probe stimuli (gone), or for the KKT gap and the non-identifiable cases (prose below the table) |
| Signed figure: Gaussian data (`dsSeg`), online weights (`runDial`), the retained-covariance maps, tiles for the commutator and the two retained blocks; the discarded modes on the spectrum chart | the same readouts on the Gaussian set and on online weights; the read retained covariance $\beta W^\top(WW^\top)^{-1}MW$ against $P_kCP_k$; the commutator of $WW^\top$ and $M$ | 7.1, 7.5, 3.3 | `principalBlock`, `rowSpaceBlock` | ring data, batch checkpoints, the kept modes; the reveal now adds measured values, not the theory line |
| Tiling figure: predicted fields with and without the bias (`biasT`), online weights, the sparse, sparse shifted and signed sparse codes, four tiles, the "inputs used" chips | fields predicted from the frozen weights, with or without $\theta$; the true fields' peak against their circular mean; mean rates and gains from the weights; the width of the predicted fields | 7.2, 7.5 | the `frozenFields` path, `signNormalise` path | two codes (rectified, rectified shifted) and two tiles |
| Parts of the four dropdowns now merged into `readout-deriv-signed` | the commutator certificate and its step-0 caveat, every online error, lifetime sparseness, probe fields, the skewed-field example (peak and circular mean 15° apart), the sign normalisation for signed sparse codes, the diagonal KKT cases for $\ell_1$ and signed codes, the off-diagonal KKT term, the $\alpha$ readout along trajectories | 7.1-7.5 | — | nothing |

### Zoo (`zoo`)

| Item | What it showed | MATH.md | Removed | Now |
|---|---|---|---|---|
| Failure cards (`zoo-fail`), about 1,400 px | seven cards: nonnegative whitening diverged; shifted signed sparse is seed-dependent; whitening with equal rates (a replay); $p=3$ on the ring at $\rho=1,2$; positivity with nine neurons; sparse codes from random starts; the rest of the dial grid | 8.1, 8.3-8.7, 9 | `FAILS` in `sec_zoo.js` | dial settings that are not offered stay greyed in the hero with their reason; the trust note points to MATH.md section 8 |
| Five group headings and their prose (`zoo-base`, `zoo-penalty`, `zoo-constraint`, `zoo-matrix`, `zoo-two`) | cards grouped by which dial moved, three of the five groups with a sentence of result | 4 | `GROUPS` | one grid, `zoo-grid`, in dial order |
| "How to read a card" box; each card's readout row and gist line | how to read thumbnails, dials and tags; what the weights reveal for each preset; a one-line result per card | 7, 4 | `.zoo-how`, the card `readout` and `gist` | nothing |

### Sources and trust (`more`)

| Item | What it showed | MATH.md | Removed | Now |
|---|---|---|---|---|
| Dropdown `more-deriv-aux` | the two auxiliary-variable identities ($\max_z(z^\top w-\tfrac12\lVert z\rVert^2)=\tfrac12\lVert w\rVert^2$, giving the lateral term and the reconstruction error), their maximisers as the steady states of leaky populations $\dot z=w-z$, the caveat that unrestricted auxiliary variables impose no inhibitory or sign constraint, the general convex-loss form with the Huber case, and the citations to Seung (2018) and Lipshutz et al. (2023) | **not in MATH.md**: only in `v1-long:site/content/more.html` and, in a longer form, `docs/source_gpt_outline.md` | fragment markup | nothing; the Seung and Lipshutz citations remain in the captions and references |
| Longer card captions, their status tags and the "(identity)" links; the kicker "Beyond this page" | fuller accounts of the three neighbours: Seung's E/I network, the error population with a Huber loss, the CCA and SFA compartments | cited (Seung; Rao and Ballard; Lipshutz, the only one listed in MATH.md 11) | `.more-tag` | captions of at most 25 words that link to the references |

## Second pass, after review

The short page was reviewed by a fresh reader, checked claim by claim against `docs/MATH.md`, and code-reviewed.
The fixes removed or changed a few more things:

| Item | What changed | Why |
|---|---|---|
| Thesis chip row (`intro-thesis`) | removed: "which normalization + which factor constraints + which data relationship → …" | it repeated the schematic directly below it; old links go to `intro` |
| Section kickers ("The basic identity", "The interactive", "Neuron and algorithm", "Weight-space interpretability", "Presets") | removed; dial sections keep their badge kicker | one tier of labels fewer above every heading |
| Paragraph under the interactive's lead | removed | the introduction had already introduced $W$, $M$ and the two rules |
| The interactive's default state | now the rectified tiling (`ring.geometric.nonneg.decay`), not the PCA subspace | the sections above it show rectified bumps; the PCA preset still loads by link and from the zoo |
| Figure titles | short labels, not sentences of results | the lead already states each section's claim; title, lead and caption no longer repeat it |
| Setting names | one name per dial setting everywhere: decay, whitening, $p=1.5$, $p=3$; linear, rectified, sparse, rectified sparse; geometric, shifted, predictive | the page used up to eight names for one setting ("whiten", "target", "signed", "≥ 0", "nonnegative", …). Preset ids and URL values are unchanged |
| The matrix section's order | predictive similarity first; the shift is one closing sentence with a link to the interactive | one idea per section |
| MATH.md column of the correspondence table | removed; the caption cites the sections | one column fewer, and a shorter table on phones |
| Internal vocabulary in visible text ("certified", "validation seeds", "the lab", "(eq. 3)") | reworded in plain words or removed | it was the apparatus of the build, not something a reader needs |
| Zoo cards on phones | objective and rule sit behind a "formulas" toggle below 660 px | the zoo was about 4,200 px tall at 390 px; now about 1,900 |
| Part dividers | each part has a one-line blurb | the reader had no bridge into Part III |

The claims review found about forty statements that were wrong, too general, or missing a condition after the
compression (for example a reversed gradient sign in `versus`, canonical correlations quoted as their squares in
`similarity`, and conditions missing from the correspondence and readout tables). All were corrected on the page;
none needed a change to `docs/MATH.md`.

## Zoo cards removed

These seven presets no longer have a card, but each still loads in the circuit by link,
`#hero?hero.preset=<id>`, and from the hero's controls. A card needs its `objective` and `rule` strings back from
`v1-long:site/js/sec_hero_catalog.js`, and the Gaussian card (and the replay's failure card) also need the old
thumbnail code from `v1-long:site/js/sec_zoo.js`: the current thumbnail draws ring and rotation codes only.

| Preset | Card title | MATH.md |
|---|---|---|
| `ring.geometric.signed.p1_5` | Between PCA and whitening | 4.2 |
| `gauss.signed.p1_0` | Whitening a Gaussian cloud | 4.2 |
| `ring.shifted.signed.decay` | Shifted, signed | 2.1.4, 5 |
| `ring.shifted.nonneg_l1.decay` | Shifted nonnegative sparse | 4.5 |
| `rotation.predictive.signed.decay` | Predictive subspace | 4.7 |
| `rotation.shuffled.nonneg.decay` | Control: shuffled pairing | 4.7.2, 8.9 |
| `rotation.increments.nonneg.decay` | Control: raw increments | 4.7.2 |

The two controls are still options of the predictive figure in `similarity`. The failure cards are in the zoo
table above; the replay `gauss.signed.whiten_rho1` still loads in the hero.

## Retired URL keys

Old links that carry these keys still load the page; the key is ignored, or a value that no longer exists falls back
to the default.

| Section | Keys gone | Values gone |
|---|---|---|
| `rankone` | `code` (old `n` is still read when `on` is absent) | |
| `homeo` | `rule`, `pt`, `term` | |
| `nonlin` | `psi`, `neuron`, `state` | |
| `similarity` | `alpha`, `matrix`, `time`, `seed` | |
| `versus` | | `code`: `shsigned`, `shnonneg`, `l1` (fall back to `signed`); `brk`: `decay`, `hyst`, `online` (fall back to `none`) |
| `readout` | `sgd`, `sgrun`, `trun`, `tbias`, `estd`, `estg`, `nk`, `ns`, `nm`, `np`, `ng` | `tc`: `sp`, `sps`, `l1` (fall back to `nns`) |

`intro` and `hero` keep all their keys. In the hero, `mode=online` with seed 3 or 4 now snaps to seed 0 with a note
(online runs exist for seeds 0-2 only). In `rankone`, a link without `a` now enlarges neuron 4, not neuron 1.

## Old anchors

`OLD_ANCHORS` in `site/js/main.js` sends these retired ids to where their content went:

| Old id | Now lands on |
|---|---|
| `homeo-fig-cloud` | `homeo-fig-pfamily` |
| `homeo-fig-stability` | `homeo-deriv-stability` |
| `homeo-fig-lookup` | `versus-fig-table` |
| `homeo-locality-note` | `homeo-deriv-locality` |
| `nonlin-fig-fi`, `nonlin-fi` | `nonlin-deriv-fi` |
| `nonlin-fig-tiling`, `nonlin-tiling` | `nonlin-deriv-width` |
| `similarity-fig-shift` | `similarity-shift` |
| `readout-fig-ledger` | `readout-deriv-signed` |
| `readout-tier1` | `readout-fig-signed` |
| `readout-tier2`, `readout-fig-estimate`, `readout-fig-twins` | `readout-deriv-estimate` |
| `zoo-base`, `zoo-penalty`, `zoo-constraint`, `zoo-matrix`, `zoo-two` | `zoo` |
| `zoo-fail` | `more-trust` |
| `more-deriv-aux` | `more` |

Not in the map, so they land at the top of their section: `versus-deriv-online` (deliberately) and the removed
equation ids `homeo-eq-j2`, `homeo-eq-mode`, `homeo-eq-rho`, `homeo-eq-c`, `nonlin-eq-coord` and
`similarity-eq-G`. The ids the old zoo generated for its cards also land on `zoo`: `zoo-card-<preset id with dots
as hyphens>` for the seven removed presets, and `zoo-fail-nnwhite`, `-shiftl1`, `-rho1`, `-p3slow`, `-k9`,
`-random` and `-rest` (the map matches ids exactly, so these do not follow `zoo-fail`).

These old ids still exist, as paragraphs inside their section's dropdown, which a link opens:
`homeo-deriv-target`, `homeo-deriv-locality`, `homeo-deriv-stability`, `nonlin-deriv-fi`, `nonlin-deriv-width`,
`similarity-deriv-predictive`, `versus-deriv-hysteresis`, `versus-deriv-limits`, `readout-deriv-rows`,
`readout-deriv-kkt`, `readout-deriv-estimate`. The former h3s `similarity-shift` and `similarity-predictive` are
now prose paragraphs, and `versus-params` is the correspondence table's title.

## Shell changes

- Section numbers are gone from the headings (`.sec-num`), the navigation (`.nav-num`) and the side-note labels
  (which were "3.1"-style and now count 1, 2, 3 down the page). No text refers to a page section by number any
  more (the trust note still cites MATH.md's section 8).
- Part dividers and part labels in the navigation take their place, and the three dial sections show a dial badge.
- The dials are renumbered: on `v1-long` the intro schematic numbered the matrix 1 and the normalization 3; now
  normalization is 1, factor shape 2, the matrix 3.
- `versus` moved from after `hero` to after `similarity`.
- Navigation labels changed: "Rank-one factors" → "Rank-one tiles", "Neuron vs algorithm" → "Circuit as
  algorithm", "What is similar" → "The matrix", "What else fits" → "Sources and trust".
- The draft banner no longer says the figures are placeholders, and the masthead subtitle lists the dials in the
  new order.

## Candidates to bring back

These are the removed items a reader would most likely miss, judged against the author's original brief
(`docs/source_author_request.md`): a zoo, pedagogical visuals, homeostatic and plasticity parameters set against the
algorithm they stand for, and reading the answers off the weights.

1. **The estimate figure** (`readout-fig-estimate`). It is the only place on the long page that read rule
   parameters ($p$ with the gain ratio free, $\alpha$, $\lambda$) off trained weights, which is the brief's
   "read off the answers" in its strongest form. Cost: medium; `buildEstimate` comes back from
   `v1-long:site/js/sec_readout.js` into a module that has since changed, with its styles from
   `v1-long:site/css/sec_readout.css` and the removed `chips()` helper; the engine's `estimateAlpha` and
   `estimateLam` are still there; about 890 px.
2. **The twins figure** (`readout-fig-twins`). It shows, rather than states, when the weights do not identify the
   rule, the honest limit of weight-space interpretability. Cost: low; the module is self-contained, but it imports
   `chips()`, which has to be restored in `sec_readout_util.js`; about 950 px.
3. **The fitted correspondences** (the forest plot in `sec_versus_table.js`). The brief asks to identify
   plasticity parameters with the algorithm's, and the original site plan asked for fitted matches beside the
   exact identities; only two fitted steps survive, in the pair figure. Cost: medium; `drawForest` and `FITS` return as a
   block under the static table (estimated at about 400 px when the cut was planned).
4. **The synapse inspector** (hero). It is the one view in which a single synapse's Hebbian term meets its
   homeostatic term, which is where each plasticity parameter acts. Cost: high; its code was interleaved with the
   old `sec_hero.js`, which has been restructured; about 310 px.
5. **The seven zoo presets and the failure cards.** The zoo is the one thing the author named, and the failure
   cards were the page's only side-by-side record of what did not work. Cost: low for the ring and rotation
   presets (add the ids to the list in `sec_zoo.js` and restore their `objective` and `rule` strings), more for
   the Gaussian card, whose spectrum thumbnail has to come back too; low to medium for the failure cards (`FAILS`
   in `v1-long:site/js/sec_zoo.js`); the failure grid was about 1,400 px.
6. **The f-I widget** (`nonlin-fig-fi`). It is the clearest pedagogical visual of how an activity constraint
   becomes a neuron's response curve, with a learned neuron's points lying on it. Cost: low; `sec_nonlin_fi.js`
   is self-contained and everything it imports still exists; about 730 px.
