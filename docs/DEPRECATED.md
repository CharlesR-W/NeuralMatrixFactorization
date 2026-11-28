# What the page has removed

The page has been cut twice, both times on 2026-11-27. This file lists what each round removed and where each item
can still be found.

1. **Round 1, the shortening.** The long page before it is the tag `v1-long`; the short page it produced is the tag
   `v2-short`.
2. **Round 2, the factorization-first rebuild**, at the author's request: matrix factorization first, then the
   circuit, then recipes for known factorizations. It starts from `v2-short`; its result is on the branch
   `v3-factorization` (not tagged yet).

To see an earlier page, check out its tag and serve its `site/` directory, for example
`git worktree add /var/tmp/nmf-short v2-short` and `python3 -m http.server 8766 --bind 127.0.0.1 -d
/var/tmp/nmf-short/site` (`v1-long` for the long page). To recover a single file, use `git show v2-short:site/js/<file>`
or `git show v1-long:site/js/<file>` (and the same for `site/content/` and `site/css/`). The claim behind each removed
item is still in `docs/MATH.md`, in the section given, unless the entry says otherwise. Round 2 comes first below,
then round 1, then the candidates to bring back from either round.

## Round 3: the beginner's opening and tabs (2026-11-28)

Nothing was removed outright. Moved or condensed:
- `intro`: the lede's second sentence (the list of uses) and the paragraph "The same template underlies recommender
  systems, topic models, spectral clustering … computing such factorizations quickly." were cut; both are now said,
  for beginners, by the new `why` section (field guide of five illustrated problems, and the numerical-linear-algebra
  paragraph `why-nla`).
- The gallery (`intro-fig-gallery`), the three dial figures (`dials-fig-*`) and the cookbook cards now show one at a
  time under tabs (`ui.tabs`); all content is unchanged. Old anchors still land, opening the right tab.
- The masthead's first case point links to `#why` instead of `#intro`.

## Round 2: the factorization-first rebuild (from `v2-short`)

### What the page is now

The page argues three things in order: matrix factorization is the basic abstraction; a circuit with local rules
computes one, in two steps on two timescales; and here is how to wire that circuit for a known factorization, with how
far each recipe worked. It has three parts and a reference shelf and no section numbers. Every section's h2 is a
question and its lede the answer; every argued figure's title is a question.

- **Part I, the template** (no neurons). `intro`, new content under the old id: the template $X\approx AY$ on a toy of
  bars images (`intro-fig-template`) and a gallery of five reference methods (`intro-fig-gallery`: PCA, k-means,
  NMF, nonnegative ICA, CCA). `alternate`, new: Lloyd's algorithm one move at a time (`alternate-fig-kmeans`),
  where the two steps are named *inference* and *learning*.
- **Part II, the circuit.** `hero`, the interactive, now in five steps (Network, Inference, Learning, What it fits,
  Try the dials); it absorbed `rankone` and the old intro schematic. `dials`, new: three static comparisons of converged
  states, one per dial (`dials-fig-norm`, `dials-fig-shape`, `dials-fig-matrix`), and one dropdown; it replaced
  `homeo`, `nonlin` and `similarity`.
- **Part III, recipes and readings.** `cookbook`, new: five cards built from the lab's results (`cookbook-grid`); it
  replaced `zoo`. `versus`, now in two steps (linear, rectified; the fix round removed "plain"). `readout`, one figure in three steps
  (weights, read, data). `close`, new and static, with no figure.
- **Reference.** `more`.

New shared components: the network sketch (`js/sketch.js`), the equation box (`js/eqbox.js`), the factorization
picture (`factorPic` in `js/charts.js`), step chips (`ui.steps` in `js/ui.js`) and the gallery and cookbook entry
(`js/entries.js`). The dials keep their numbers, names and setting names; they no longer have sections, and their
badges appear only where a dial is cross-referenced.

| | `v2-short` | now |
|---|---|---|
| height at 1440 px wide | 16,638 px | 15,271 px |
| height at 390 px wide | 30,621 px | 27,775 px |
| sections | 10 | 9 |
| words in the section fragments (`wc -w`, markup and dropdowns included; text built by the modules not counted) | 7,975 | 9,689 |
| figures | 13: 10 argued figures and the three small static diagrams in `more` | 14: 11 argued figures (the cookbook's five cards are one) and the same three diagrams |
| maths dropdowns | 7 | 7: one in each argued section but `close` |
| figure Details | 8 | 10, plus a Details in each of the cookbook's five cards and one under `close` (`close-details`), all new in the fix round |
| catalogue of presets | the zoo, 8 cards | none; the cookbook's 5 cards come from the lab's results, not from presets |
| rows of the correspondence table (`versus-fig-table`) | 13 | 8 |

"Now" is the page after the last pass (2026-11-27), measured in a fresh load with every section initialised and every
dropdown closed; when this section was first written (`703750d`) it measured 14,728 and 26,949 px and had 8,656 words.
Heights of removed figures below are measured on `v2-short` at 1440 px wide (in that session the page measured
16,626 px).

**Files deleted:** `site/content/{rankone,homeo,nonlin,similarity,zoo}.html`;
`site/js/sec_{rankone,homeo,nonlin,nonlin_util,similarity,similarity_pred,zoo}.js`;
`site/css/sec_{rankone,homeo,nonlin,similarity,zoo}.css`.

### Removed, section by section

"Now" says what took the item's place. Unlike round 1, the old dropdown paragraph ids were not kept on the
paragraphs that carry their content: old links reach that content only through `OLD_ANCHORS` (below).

#### Introduction (`intro`)

| Item | What it showed | MATH.md | Removed | Now |
|---|---|---|---|---|
| Heading, lede and circuit paragraph | "neurons factorize a matrix built from their inputs": $W$, $M$, and decay making learning fit similarities | 2, 2.1.2, 2.3 | `intro.html` markup | "What is a matrix factorization for?"; neurons first appear in `hero` |
| Schematic `intro-fig-schematic`, its three dial rows, 643 px | for each dial its brain meaning, a knob stepping through the settings and its factorization meaning; hovering lit that part of the circuit drawing | 2, 2.4 | `ROWS`, `knobSvg`, `focusRow`, `drawCircuit`; `.is-*`, `.intro-slot` | the dials are the hero's "All" step; the brain and factorization texts are gone; the old id lands on `hero-fig-main?hero.step=all` |
| Schematic box "Inference dynamics" | the f-I formula per constraint, a small f-I icon, the full drive $q_a$ | 2.2, 2.2.1 | `fiPath`, `fiIcon`; `.is-fi*`, `.is-obox` | the equation box's inference tier; the four curves in `dials-deriv-fi` |
| Schematic box "Plasticity rule" | $\Delta W$, $\Delta M$ for decay, whitening or $p=1.5$, $\Delta\theta$ when shifted, a locality note | 2.3, 4.7.1 | `oRule` | the equation box's learning tier, with its "not local" tag |
| Schematic box "Receptive fields" | a result line for 11 states with a link into the circuit, or "Not offered" with its reason | 4.1-4.7, 8, 9 | `RESULT`, `REASONS`, `reasonText`; `.is-nc` | the reasons on the hero's greyed options; each state's gist under the figure at "All" |
| Trust line `.intro-trust` | everything is small and synthetic, with a link to `more-trust` | 9 | the paragraph | the masthead byline |

#### Rank-one tiles (`rankone`, merged into `hero`)

| Item | What it showed | MATH.md | Removed | Now |
|---|---|---|---|---|
| The section: heading, lede, prose, equation `rankone-eq-identity` | $Y^\top Y=\sum_af_af_a^\top\approx K=X^\top X$; what an entry of the sum means | 2.1.2 | `rankone.html`, `sec_rankone.js`, `sec_rankone.css` | the hero's step "What it fits" and `hero-deriv-tiles` with `hero-eq-tiles` |
| Enlarged outer product (in `rankone-fig-tiles`, 496 px) | one tile $f_af_a^\top$ with the profile on two edges, a crosshair, a tooltip and the two stimuli marked on the ring | 2.1.2 | `outerProduct`; `.rankone-op`, `.rankone-opcv`, `.rankone-sw` | nothing |
| Click-to-remove tiles and their note | taking tiles out of the sum ("Out of the sum: neurons …") | 2.1.2 | `st.on`, `drawSums`; `.rankone-note` | clicking a tile selects that neuron |
| "Gram error" tile | $\lVert K-\text{sum of tiles}\rVert/\lVert K\rVert$ | 2.1.2, 4.3 | the `err` stat | the "relative Gram mismatch" tile at "All" |
| Strip ending "$=Y^\top Y\approx K$", neurons ordered by angle | the tiles labelled $f_1f_1^\top,\dots$ with the sum and the target; rows sorted by circular mean | 2.1.2 | the `target`, `targetLabel`, `off` options of `tiles`; `orderByAngle` | the hero's strip with the sum and no target, beside `factorPic` $K\approx Y^\top\times Y$; the run's own row order |
| Caption and Details | a bump on the diagonal; $K_{tt}=1$ on average; 1,772 steps | 4.3 | fragment | the hero's Details keep the 1,772 steps and the $10^{-8}$ residual; the $K_{tt}$ note is gone |
| Dropdown `rankone-deriv-identity` with `rankone-eq-objective` | the identity, the Gram objective, Pehlevan et al., the rank bound, cp-rank | 2.1.2, 4.3 | fragment | `hero-deriv-tiles`, and the Pehlevan sentence after `hero-eq-gram` |

#### The circuit (`hero`)

| Item | What it showed | MATH.md | Removed | Now |
|---|---|---|---|---|
| Heading, lede, title and sub-line | "One circuit, three dials"; "Turn a dial; hover a neuron anywhere" | 2 | fragment | a question heading and lede; the title "Where are the neurons, and where are the factors?" |
| "In the circuit now" box | the state's title, a replay badge, "$p$ lies between the settings of dial 1", the gist | 4, 9 | `nowBox`, `nowText`; `.hero-now*` | the equation box's header (with a replay tag); the gist under the figure at "All"; the "between the settings" note is gone |
| $K$ and $Y^\top Y$ heatmap pair | linked target and Gram maps, with a note per $p$ ($p=2$ fits it up to $1/(4\gamma T^2)$; at $p=1$ the multipliers; otherwise "for comparison") | 2.1.2, 2.1.3 | `gTargetBox`, `gRespBox`, `gNote`, `linkHeatmaps`; `.hero-grams`, `.hero-gt`, `.hero-gr`, `.hero-gnote` | `factorPic` ($K\approx Y^\top\times Y$) at "What it fits" and at "All" when $p=2$, the table $Y$ otherwise; the notes are gone |
| "Learning residual" tile | the largest relative update | 2.3 | the `lr` stat | one tile, the first that applies of whiteness, spectrum, phase lock and Gram mismatch, beside the row |
| Dial 1 options $p=1.5$, $p=3$ in the main dial | the two non-local settings beside decay and whitening | 4.2 | — | a second dial "normalization, not local" under "More controls" |
| Notes on the settings of the three main dials | a formula and a locality note per setting | 2.2.1, 2.3, 4.7 | removed by `bare()` | only the reasons on greyed options remain |
| Ring ticks at each row of $W$'s circular mean, and their note | where each neuron's weights point | 7.2 | `prefs`, the `wRowCentre` call | `readout-fig-tiling` (already there at `v2-short`) |
| Circuit title, note and four-item legend; ring titles and notes; Gaussian and rotation notes | "x → W → y with lateral −M", how the node fill reads, what the dots and phase bins mean | 4.2, 4.7 | `circTitle`, `circNote`, `fieldTitle`, `fieldNote` text, `gNote`; `.hero-cnote` | words beside the role symbols; a two-item sign legend; one caption per data set |
| Autoplay | the playground ran when first seen | — | `autoplay: first` | no autoplay; the step "Learning" runs once, a link into "All" plays |
| Parts of `hero-deriv-saddle` | $\nabla S=\tfrac12C_{yy}$; the $p=1$ argument (the supremum is 0 or $+\infty$, positive modes saturate it); the solver's numerics (Cholesky, $10^{-10}$, the dormant-unit rule $M_{aa}\le10^{-12}\max$) | 2.1.1, 2.1.3, 2.2 | fragment | one sentence on $p=1$; Cholesky and $10^{-10}$ in Details; the dormant-unit rule is not on the page |
| Clause of the rectified tiling's gist | "(with nine neurons the spacing was uneven)" | 4.3, 8.6 | the `INFO` string | "each active over about 255°" |

Moved, not removed: the "Weights and learning curves" disclosure and Details now show at "All" only; seed,
batch or online, the sweep and the extra settings are under "More controls"; the output covariance is in the row.

#### Dial 1: normalization (`homeo`, merged into `dials`)

| Item | What it showed | MATH.md | Removed | Now |
|---|---|---|---|---|
| p-family figure `homeo-fig-pfamily`, 565 px | the Gaussian cloud relearned live at nine values of $p$ from 1 to 3 | 4.2.1 | `pFamilyFigure`, its transport; `.homeo-slot`, `.homeo-view` | `dials-fig-norm`: decay against whitening only, static, as bars of input and output variance per mode |
| $p$ slider | snapped to the nine validated presets | 4.2.1 | `slider`, `snapP` | $p=1.5$ and $3$ under the hero's "More controls"; $1.25$, $1.75$, $2.25$, $2.5$, $2.75$ load only by link (`hero.preset=`) |
| Output-cloud panel | the outputs on the first two directions, with their second moment now and predicted | 4.2.1 | `cloudPlot`, `inputAxes`, `outputCoords`, `moment2`; `.homeo-cloud*` | nothing |
| Log-log chart | $s_i$ against $\sigma_i$, one line per $p$, with the end points of earlier $p$ | 4.2.1 | `drawChart`, `tipAt`; `.homeo-chart-cell` | the per-mode bars for two presets |
| Rule display with the "Local / Not local" badge; tiles "steps" and "largest deviation" | $\Delta M\propto\langle yy^\top\rangle-\gamma M^{p-1}$ with the changed term; the locality verdict; step count and the deviation from the law | 2.3, 4.2.1 | `drawSide`, `ui.stats`; `.homeo-eq-side`, `.homeo-chg`, `.homeo-badge` | the shared equation box with dial 1 marked; locality in `dials-deriv-locality`; the step counts (674, 701) in Details |
| Dropdown `homeo-deriv-spectrum`, paragraph `homeo-deriv-target` | decay and whitening as the dual of $C_{yy}\preceq\gamma I$, with the "supremum is 0 or $+\infty$" step | 2.1.1-2.1.3 | fragment | `dials-deriv-spectrum`, without that step |
| Spectrum paragraph and equation `homeo-eq-jp` | $J(Y)$ with $\operatorname{tr}(C_{yy}/\gamma)^{p/(p-1)}$, the convex term per mode, the ratios $s_i/s_j$ | 4.2.1 | fragment | the result only, `dials-eq-spectrum` |
| "What $M$ stores" | $\operatorname{eig}M=\sigma_i/\beta$; $WW^\top=(\gamma/\beta)M^p$; $FC=\beta MF$ | 4.2.2 | fragment | $\operatorname{eig}M$ in `dials-deriv-spectrum`; the other two are gone |
| Paragraphs `homeo-deriv-locality`, `homeo-deriv-stability` | locality only at $p=1,2$; the $\rho^*$ criterion with 1.27, 5.42, the 40 failed runs and the $\eta_W$ bound | 2.3, 4.2.3-4.2.4, Appendix A | ids | `dials-deriv-locality`, `dials-deriv-stability`; the flow equations, the count $k(k-1)/2$ and the Appendix A citation are gone |

#### Dial 2: factor shape (`nonlin`, merged into `dials`)

| Item | What it showed | MATH.md | Removed | Now |
|---|---|---|---|---|
| Live 2 × 2 grid `nonlin-fig-grid`, 852 px | four circuits learning on the ring; the rectified sparse one warm-started when the rectified one converged | 4.3-4.6 | `CELLS`, `makeSims`, `startWaiting`, `tick`, `drawFrame`, the transport; `.nonlin-grid`, `-cell`, `-head`, `-slot` | `dials-fig-shape`: three static ring panels (linear, rectified, rectified sparse) from the fixtures' final states, with support dots |
| Signed sparse panel (`ring.geometric.l1.decay`) | single bumps of either sign | 4.4 | `CELLS.ss` | the hero only |
| Seed selector (0-4) | reran all four cells | 5 | `seedSeg`, `clampSeed` | seed 0 only |
| Row and column headers (sign × activity cost) | the grid's two factors | 2.2 | `.nonlin-corner`, `-colh`, `-rowh` | a heading per panel with its f-I glyph |
| Tile strips per panel, with $Y^\top Y$ and $K$ and hover linking; notes and status lines per panel | each code's rank-one tiles; a one-line result; convergence | 2.1.2, 4.3-4.5 | `tiles`, `share`, `sizeTiles`; `.nonlin-tiles`, `-note`, `-status` | tiles only in the hero's "What it fits"; one caption |
| `sec_nonlin_util.js` | `fiGlyph`, `dotChart`, `range`, `DEG` | — | the file | `fiGlyph` in `sketch.js`, `DEG` in `sec_dials_util.js`; `dotChart` is gone |
| Dropdown `nonlin-deriv-shape`: paragraphs `nonlin-deriv-fi` and the rotation and positivity paragraphs | the f-I table, the threshold, the gain $1/M_{aa}$; $(QY)^\top QY=Y^\top Y$, permutations, cp-rank, disjoint supports | 2.2, 2.2.1, 4.1, 4.3 | fragment | `dials-deriv-fi` and `dials-deriv-symmetry`; "the $\ell_1$ cost restricts nothing" is gone |
| Cited paragraph on NSM-1 | Sengupta et al. 2018, Prop. 1 | 4.3 (cited) | fragment | nothing |
| Paragraph `nonlin-deriv-width` and the heuristic paragraph | widths 255-258° and 156°; the sparse case (213° in four seeds; 258° and six units in the fifth); $k=9$ spacing CV 0.10-0.17; why $\ell_1$ picks localized harmonics | 4.3-4.6, 8.6 | fragment | `dials-deriv-width` keeps the widths and the $k=9$ case; the fifth seed, "same objective to six digits" and the heuristic (but for one sentence) are gone |

#### Dial 3: the matrix (`similarity`, merged into `dials` and, by link, `cookbook`)

| Item | What it showed | MATH.md | Removed | Now |
|---|---|---|---|---|
| Predictive figure `similarity-fig-predictive`, 543 px | a rectified circuit learning live on the rotation toy's predictive features | 4.7 | `predictiveFigure`, `sec_similarity.js`, `sec_similarity_pred.js`; `.similarity-*` | no figure. The old id lands on `cookbook-dynamics`, a different pipeline (CCA of a movie by whitening, an associator and PCA, 12.5) |
| Condition switch (predictive, shuffled pairing, raw increments) | the demo against its two controls | 4.7.2, 8.9 | `COND`, `condSeg`, `switchCond` | the hero's "All": "predictive" on dial 3, the two controls under "More controls" |
| Target map ordered by phase; ring of fields against phase | $cGG^\top$ (or $\hat P^\top\hat P$); fields in 10° phase bins | 4.7.1-4.7.2 | `drawMatrix`, `binY` | the hero's factorization picture and ring for those states |
| Tiles "phase lock" and "decode error"; the phase-lock validation chart | the live lock and in-sample decode error; five seeds against 16 shuffles | 4.7.2 | `ui.stats`, `dotChart`, `SHUF16`, `drawRefs`; `.similarity-side`, `-refhead`, `-refkey` | one phase-lock tile in the hero; decode errors only in the hero's gist lines; the chart is gone |
| Paragraph `similarity-predictive` and the toy's Details | the toy, Zenari et al., "fixed features, not their rule"; phase step, nuisance dimensions, increments, decode definition | 4.7.1-4.7.2 | fragment | a caption sentence in the hero for the rotation states; one bridge sentence in `dials` |
| Paragraph `similarity-shift` | $\alpha=0.2$ narrows the fields | 2.1.4, 4.3 | id | `dials-fig-matrix`: geometric against shifted, each a target map and a ring |
| Dropdown `similarity-deriv-shift`: the shift paragraph with `similarity-eq-shift`; paragraph `similarity-deriv-predictive` with `similarity-eq-GG` | $K_\alpha$ as the dual of the threshold; real features while $\alpha\le0.2987$; $G$ and $GG^\top=T(BP)^\top(BP)$; canonical correlations 0.966 and 0.959; locks 0.876-0.877 and the controls' numbers | 2.1.4, 4.7.1-4.7.2 | fragment | `dials-deriv-shift` with `dials-eq-shift` (adds "$\alpha>\min K$"); the old predictive paragraph's link lands on `cookbook-deriv-dynamics`, which treats the movie, not these numbers |

#### Rule = algorithm (`versus`)

| Item | What it showed | MATH.md | Removed | Now |
|---|---|---|---|---|
| Code control and algorithm dial | linear or rectified, preconditioned or plain gradient: four combinations | 3.2, 3.4 | `CODES`, `ALGOS`, `DEFAULTS`, `codeSeg`, `algDial`, `readParams`, `writeParams`; `.versus-controls` | `ui.steps`: linear, rectified, plain, one line each |
| "Rectified + plain gradient" view | the rectified code by the plain proximal step ($c=12.5$) | 3.4 | that branch of `describe` | its numbers in Details; old links go to "plain", which is linear |
| Conditions paragraph, the display equation, the sub-line | the full conditions of the identity; `versus-eq-identity`; "Pick a code and an algorithm…" | 3.2 | prose, `.fig-sub` | the conditions in Details; the equation, with its id, in `versus-deriv-identity` |
| Left panel's equations with numeric rates and the panel names | the circuit's inference and learning rules; "batch learning", "preconditioned by a running average", "plain proximal gradient" | 3.2 | `L.name`; `.versus-pname` | one line of rates; the rules in the rail's equation box, beside a sketch |
| Right panel's parameter lines | "$a=\dots$; $M_0$ is the circuit's", "$h_n$: the previous step's subgradient" | 3.2.3 | the `versus-pars` lines | an underbrace "memory" on $(1-a)h_n$ |
| Group header rows of the table (one per dial and "Not on a dial") | the rows grouped by dial | 2.4 | `.versus-grp` | a dial badge in each row |
| Rows $\beta$, $p>1$ and gain $1/M_{aa}$ | their terms in the objective and the algorithm | 2.4 | three rows; `.versus-rule` | the paragraph `versus-deriv-rows` |
| Rows "rectification" and "fixed threshold $\lambda$"; rows "similarity shift $\alpha$" and "adaptive threshold $\theta$" | the constraint and the $\ell_1$ weight; the shift and $\theta$ as its dual variable, $\theta^*=\alpha\bar y/\beta$ | 2.1.4, 2.4, 3.2.3 | four rows | two rows, "response curve" and "threshold $\theta$, shift $\alpha$"; "dual variable" in `versus-deriv-rows` |
| Detail in the remaining cells and the table caption | $W_*=C_{yx}/\beta$, $S(M)$, the fit's constant, "$M$ is the multiplier"; "every row is exact", the per-stimulus note, $G$ | 2.4, 3.2 | cell and caption text | shorter cells; the caption "The algorithm column holds step by step, under the conditions above" |

The table went from 13 rows ($\eta$; $W$; $\beta$; $M$; decay; whitening; $p>1$; rectification; $\lambda$; gain; $x$;
$\alpha$; $\theta$) to 8 ($W$; $M$; $\eta$; decay; whitening; response curve; input $x$; $\theta$ with shift $\alpha$).

#### Reading the weights (`readout`)

| Item | What it showed | MATH.md | Removed | Now |
|---|---|---|---|---|
| Signed figure `readout-fig-signed`, 865 px | linear neurons under the four rules: $W$, $M$ and the read $\beta WW^\top M^{-1}$ against the true $C_{yy}$; $\beta\operatorname{eig}M$ against the output variances; tiles for $\hat p$ and the $C_{yy}$ error; a checkpoint slider | 7.1, 7.3, 7.5, 4.2.2 | `buildSigned`, `SIGNED`, `RULES`; in `sec_readout_util.js` `maxAbs`, `maxAbsDiff`, `secondMoment`, `symEigs`, `fmtLog`, `fmtIntTick`; `.ro-sg-*`, `.ro-slot-signed`, `.ro-step`, `.ro-given*` | its claims in `readout-deriv-signed`, with a measured sentence that $\hat p$ matches the rule to six digits; one sentence after the figure points there |
| Opening fixed-point paragraph and the "rectified responses" bridge | $\beta W=\langle yx^\top\rangle$, $\gamma M^{p-1}=\langle yy^\top\rangle$; a row of $W$ as a response-weighted sum, $M$ as co-firing | 7, 7.2 | prose | the lede and Details |
| Rule-parameter paragraph | $p$, $\alpha$, $\lambda$ can be identified; the two non-identifiable cases | 7.3, 7.4 | prose | a sentence in `readout-deriv-estimate` |
| Tiling figure: code dial | rectified or rectified shifted, the shifted one the default | 7.2, 2.1.4 | `CODES`, `codeDial` | `ring.geometric.nonneg.decay` only |
| Tiling figure: reveal toggle, veil and button; panel subtitles; fixed caption | the true fields hidden until revealed | 7.2 | `revT`, `revBtn`; `.ro-veil`, `.ro-btn`, `.ro-hidden`, `.ro-controls`, `.ro-tl-*` | steps "weights", "read", "data", with the columns not yet reached ghosted; a caption per step; a sketch and an equation box in the rail; the two tiles at the step "data" |

#### Zoo (`zoo`, replaced by `cookbook`)

| Item | What it showed | MATH.md | Removed | Now |
|---|---|---|---|---|
| Eight cards (listed below) | a ring thumbnail, the dial settings with the changed ones marked, objective, rule, a tag | 4, 9 | `CARDS`, `thumbFor`, `dialRows`, `SHORT`; `sec_zoo.css` | five cookbook cards made from the lab's results; none links to a preset |
| Lede, "All use $\beta=\gamma=1$…", the "open in the circuit" marking, the phone "formulas" toggle | what a card holds; which card was loaded in the hero | 4 | fragment; `mark`, the `heroState` listener; `.zoo-ftog`, `.zoo-fopen` | nothing |

#### Sources and trust (`more`)

| Item | What it showed | MATH.md | Removed | Now |
|---|---|---|---|---|
| How similarity matching works | the responses' similarities match the inputs'; synapses as auxiliary variables; local rules for decay and whitening | 2, 2.3 | prose | one clause, "rules come out Hebbian and anti-Hebbian" |
| Sengupta's rectified eigenproblem; Lipshutz and Udell sentences | $[K_\alpha f]_+=\Lambda f$ and tiling "and other manifolds"; generalized eigenproblems; GLRM as vocabulary | 4.3, 11 (cited) | prose | "find localized fields that tile the ring"; Lipshutz only in the third card's caption; Udell cited for the template; new sources for Part I and the cookbook |
| Trust note: the data sets and the process | the ring, the Gaussian cloud, the noisy rotation; online and warm-start validation; how "in these runs" and "we expect" read | 9, 8 | prose | "Every example is small and synthetic", with sentences on scikit-learn, the cookbook's verdicts and whitening that diverged |

Also changed: the error-population card's dictionary is $A$, not $D$; the references went from 9 to 23, in
alphabetical order (Izenman, Kim and Park, Plumbley 2003 and Roweis are listed but not linked from the text).

### The zoo's retirement

The zoo's eight cards at `v2-short`:

| Preset | Card title | MATH.md |
|---|---|---|
| `ring.geometric.signed.decay` | PCA subspace | 4.1 |
| `ring.geometric.signed.whiten` | Whitening | 4.2 |
| `ring.geometric.signed.p3` | Sharpening, $p=3$ (not local) | 4.2, 2.3 |
| `ring.geometric.nonneg.decay` | Rectified tiling | 4.3 |
| `ring.geometric.l1.decay` | Sparse | 4.4 |
| `ring.geometric.nonneg_l1.decay` | Rectified sparse (warm start) | 4.5 |
| `ring.shifted.nonneg.decay` | Shifted tiling | 4.3, 2.1.4 |
| `rotation.predictive.nonneg.decay` | Predictive tiling (features offline) | 4.7 |

Every preset is still reachable in the hero's step "All". Its three dials give the twelve main states (dial 1 offers
decay and whitening); "More controls" adds $p=1.5$ and $p=3$, the predictive demo's two controls and the Gaussian
set, eighteen states in all. The other six (`gauss.signed.p1_25`, `p1_75`, `p2_25`, `p2_5`, `p2_75` and the replay
`whiten_rho1`) load only by link. `#hero?hero.preset=<id>` loads any of the 24 states and opens at "All"; an unknown id
loads the default with a notice. So all eight cards above and the seven presets of round 1's "Zoo cards removed"
still load, by control and by link. No page text indexes them any more: the cookbook links to none, and `dials` links
to three (`gauss.signed.p1_0`, `ring.geometric.signed.decay`, `ring.shifted.nonneg.decay`).

Left behind and unused: `ui.zooCard` in `ui.js`, the `.zoo-*` rules in `kit.css`, the `objective` and `rule` strings
in `sec_hero_catalog.js`, and the call `heroState.set` in `sec_hero.js`, which no section listens to now. A card
grid would need `sec_zoo.js` back from `v2-short` (and, for a Gaussian thumbnail, from `v1-long`) and a section to
hold it.

### Retired URL keys

`RETIRED_KEYS` and `rewriteKeys` in `site/js/main.js`. Old links still load; a retired key is dropped or rewritten.

| Section | Keys gone | What happens |
|---|---|---|
| `intro` | `m`, `c`, `p` | dropped |
| `rankone` | `a`, `on`, `n` (and round 1's `code`) | every key dropped |
| `homeo` | `p` (and round 1's `rule`, `pt`, `term`) | every key dropped |
| `nonlin` | `seed` (and round 1's `psi`, `neuron`, `state`) | every key dropped |
| `similarity` | `input` (and round 1's `alpha`, `matrix`, `time`, `seed`) | every key dropped |
| `zoo` | none existed | every key dropped |
| `versus` | `code`, `brk` | rewritten as `versus.step`: any `brk=plain` gives `plain`; otherwise `nonneg` gives `rectified` and `signed` (or none) `linear`; an unknown code is dropped and the default applies; a `versus.step` in the link wins. Since the fix round `plain` is not a step: it falls back to `linear` and the key is cleared |
| `readout` | `sgr`, `sgi`, `sgrev`, `tc`, `trev` | dropped; `trev=1` (or `true`) gives `readout.step=data` unless the link sets a step |

`hero` keeps `preset`, `seed` and `mode` and gains `step` (`net`, `infer`, `learn`, `fit`, `all`); a link with a
playground key and no step opens "All". `versus` and `readout` now read only `step`; `intro`, `alternate`,
`dials`, `cookbook` and `close` have no keys. A link with `readout.tc=nns` (the old default, the shifted tiling) now
shows the geometric tiling without saying so. Round 1's retired `readout` keys (`sgd`, `sgrun`, `trun`, `tbias`,
`estd`, `estg`, `nk`, `ns`, `nm`, `np`, `ng`) are not in `RETIRED_KEYS`: they stay in the address, unread.

### Old anchors

`OLD_ANCHORS` in `site/js/main.js` (46 ids, the blueprint's table exactly) is consulted only for an id that is not on
the page. A target may carry a query, which the link's own keys do not override.

| Old id | Now lands on |
|---|---|
| `rankone`, `rankone-fig-tiles` | `hero-fig-main?hero.step=fit` |
| `rankone-deriv-identity` | `hero-deriv-tiles` |
| `intro-fig-schematic` | `hero-fig-main?hero.step=all` |
| `intro-thesis` | `intro` |
| `homeo`, `homeo-fig-pfamily`, `homeo-fig-cloud` | `dials-fig-norm` |
| `homeo-deriv-spectrum`, `homeo-deriv-target` | `dials-deriv-spectrum` |
| `homeo-deriv-locality`, `homeo-locality-note` | `dials-deriv-locality` |
| `homeo-deriv-stability`, `homeo-fig-stability` | `dials-deriv-stability` |
| `homeo-fig-lookup` | `versus-fig-table` |
| `nonlin`, `nonlin-fig-grid` | `dials-fig-shape` |
| `nonlin-deriv-shape` | `dials-deriv` |
| `nonlin-deriv-fi`, `nonlin-fig-fi`, `nonlin-fi` | `dials-deriv-fi` |
| `nonlin-deriv-width`, `nonlin-fig-tiling`, `nonlin-tiling` | `dials-deriv-width` |
| `similarity`, `similarity-shift`, `similarity-fig-shift` | `dials-fig-matrix` |
| `similarity-fig-predictive`, `similarity-predictive` | `cookbook-dynamics` |
| `similarity-deriv-shift` | `dials-deriv-shift` |
| `similarity-deriv-predictive` | `cookbook-deriv-dynamics` |
| `readout-fig-signed`, `readout-fig-ledger`, `readout-tier1`, `readout-tier2`, `readout-fig-estimate`, `readout-fig-twins` | `readout-deriv-signed` |
| `zoo`, `zoo-grid`, `zoo-base`, `zoo-penalty`, `zoo-constraint`, `zoo-matrix`, `zoo-two` | `cookbook` |
| `zoo-fail` | `more-trust` |
| `more-deriv-aux` | `more` |

Any other id with a retired section's prefix lands at the top of its successor (`RETIRED` in `site/js/sections.js`:
`rankone` → `hero`; `homeo`, `nonlin`, `similarity` → `dials`; `zoo` → `cookbook`). These include the headings
`rankone-title`, `homeo-title`, `nonlin-title`, `similarity-title`, `zoo-title`; the equations
`rankone-eq-identity`, `rankone-eq-objective`, `homeo-eq-jp`, `similarity-eq-GG`, `similarity-eq-shift` and round 1's
unmapped `homeo-eq-j2`, `-mode`, `-rho`, `-c`, `nonlin-eq-coord`, `similarity-eq-G`; and the zoo's generated
`zoo-card-*`, `zoo-forms-*` and round 1's `zoo-fail-*`. `versus-deriv-online` still lands on `versus`.

Round 1's aliases now point straight at their round-2 targets. One moved although its old target still exists:
`readout-tier2`, `readout-fig-estimate` and `readout-fig-twins` went to `readout-deriv-estimate` and now go to
`readout-deriv-signed`. Three equation ids have an obvious successor but reach only the top of `dials` or `hero`:
`similarity-eq-shift` (→ `dials-eq-shift`), `rankone-eq-identity` (→ `hero-eq-tiles`) and, less clearly,
`homeo-eq-jp` (→ `dials-eq-spectrum`); and `rankone-title` reaches the top of `hero`, not its step "What it fits".

Still on the page: `versus-deriv-hysteresis`, `versus-deriv-limits`, `readout-deriv-rows`, `readout-deriv-kkt`,
`readout-deriv-estimate`, `versus-params`, `more-sources`, `more-trust`.

### Shell changes

- **Parts.** "The idea", "The three dials", "Reading it back" became "The template", "The circuit", "Recipes and
  readings" (ids `tmpl`, `circ`, `use`), with new one-line blurbs; "Reference" holds only `more`.
- **Navigation.** "Introduction" → "The template"; "Rank-one tiles" gone; "Two steps" new; "One circuit, three
  dials" → "The circuit"; "Normalization", "Factor shape" and "The matrix" → one entry, "Three dials"; "Zoo" →
  "Cookbook"; "Circuit as algorithm" → "Rule = algorithm"; "What it suggests" new.
- **Masthead.** The subtitle no longer lists the dials: "Matrix factorization as the basic abstraction for what
  neurons learn: the template, a circuit that computes it with local rules, and recipes for known factorizations."
  The byline's "All data on this page are synthetic" became "Every example is small and synthetic; how far to trust
  them is said at the end." Title, subtitle and byline are written from `PAGES` in `sections.js`.
- **Dial badges** left the section kickers (removed), the rail, the phone sheet, the top bar's current label and the
  Part II divider. `DIALS` gained `anchor` and `settings`, and its `sec` is `dials` for all three.
- **Headings.** h2s are questions; figure titles are question lines (`.fig-title.fig-q`); every `figure.fig` is a
  size container named `fig`.
- **Pages.** `PAGES` allows a second page later; a "Pages" list in the navigation stays hidden while there is one,
  and an alias may point to an id on another page (`file#id?query`).
- **Routing**, in a fixed order: resolve an old id through `OLD_ANCHORS` (a target may carry a query, which wins per
  key), else through the prefix map `RETIRED`; then rewrite retired keys; then apply the state. In-page links with
  "?" now set only the sections they name. `resolveHash`, `rewriteKeys`, `mergeLinkQuery` and `parseHash` are
  exported for the kit's routing tests.
- **Components.** New: `sketch` and `fiGlyph` (`js/sketch.js`), `eqbox` (`js/eqbox.js`), `ui.steps`,
  `charts.factorPic`, the entry (`js/entries.js`). Extended: `ui.simLayout` (`sideFirst`, `lead`, a 260 px context
  rail), the transport's `onTick` (`{manual}`), `lineChart` (`tickValues`, `xTickValues`), `circuit` (`tiers`,
  `mark`, `markLabel`). No exported function was removed from `ui.js`, `charts.js` or `circuit.js`; `main.js` lost
  `dialOf` and `navLabel`, and the kit lost its zoo demo.

### The fix round (`68ca17e`) and the last pass

After review, a fix round (commit `68ca17e`) stated the case in the masthead, gave each dial one name, added the
bridge $K=X^\top X\approx Y^\top Y$ to `hero`, made the cookbook cards lighter, and corrected claims against MATH.md. A
last pass on the same day corrected twenty more wordings. What they removed, by section:

#### Introduction (`intro`)

| Item | What it showed | MATH.md | Removed | Now |
|---|---|---|---|---|
| Layer panel of `intro-fig-template` | picking a pattern drew its rank-one layer, the pattern times its row of amounts ("layer *a*: column *a* × row *a*") | 0.1 | `layer: true` in `templateFigure` (the `.fp-layer` block of `factorPic`); the layer clause of the selection line; the `.intro-tpl-in` grid rule | picking a pattern counts the images that use it; "the product $AY$ is the sum of six layers" is in Details |
| Gallery column heads "its two factors", "what they mean" | that every row draws both factors | 0.7 | the `en-head-row` strings; `.en-factors::before`, `.en-meaning::before` | "what comes out", "what it means"; the caption says that for unmixing and dynamics only the codes are drawn |
| Gallery "image = its parts" (last pass) | an image as an equality with an unweighted sum of NMF's parts, each scaled on its own | 0.1, 0.7, 12.3 | the `=` and `+` of the parts row's last cell | "bars used": the image, an arrow and the parts its codes use |
| "this one template" (last pass) | that compression, grouping, parts, unmixing and prediction are five instances of one template | 0.1, 0.7, 0.8 | lede, figure title "What can the same template do?", "five uses of it" | "related methods unmix signals or link a movie's past to its future"; "What can factorizations do?"; "five related uses" |

#### Two steps (`alternate`)

| Item | What it showed | MATH.md | Removed | Now |
|---|---|---|---|---|
| The transport's scrubber; $A$ drawn to scale | the moves recorded so far; $A$ as a block a few pixels wide | 0.2 | `.u-scrub` hidden; $A$'s `fp-cv` hidden (`.alt-a-off`) | a progress bar over the whole run (`.alt-prog`); a wider $A$ (`.alt-a`, "not to scale") |

#### The circuit (`hero`)

| Item | What it showed | MATH.md | Removed | Now |
|---|---|---|---|---|
| "least squares, for comparison" rows of the equation box at Network, Inference and Learning | $A^\top A$ and $A^\top x$ above the circuit's lines | 0.3 | `EQ.{net,infer,learn}.mode: "compare"` (now `"circuit"`); `eqbox` draws them only with `compare: true`, which only the kit sets | the step sentences ("least squares' form", "never solved for $A$") and `hero-deriv-ls` |
| Factorization picture $K\approx Y^\top\times Y$ at "What it fits" (and at "Try the dials" when $p=2$) | target, $Y^\top$ and $Y$ linked; clicking $K$ picked a stimulus | 2.1.2 | `row.fpK`; `.hero-fp` | the table $Y$ with the tile strip under it, ending "≈ K" (`target`, `targetLabel` back on `tiles`); for many stimuli a pair $Y^\top Y\approx K$ (`fpG`, `fpT`, `.hero-pairpic`) |
| Physiological names beside the dial labels | "· homeostasis", "· nonlinearity", "· input statistics" | 2 | the `D.brain` span in the dial label | the name alone; the physiological description is in each `dials` figure's title (`DIALS.brain` is read only by the kit) |
| Formula labels of the target | "$K-\alpha\mathbf 1\mathbf 1^\top$", "$cGG^\top$" | 2.1.4, 4.7 | `targetLabel` strings | "K, shifted", "K, shuffled", "K, predictive" |
| Constants in the stat tiles and gists | "$\lVert\langle yy^\top\rangle-\gamma I\rVert$", the prediction $\gamma(\sigma/\beta)^{p-1}$, the Gram tile's formula; $\sigma_i^{1/2}$, $\sigma_i^2$, $\rho=8$, $\rho=2>\rho^*=1.27$, "canonical (CCA) subspace" | 2.1.2, 4.2, 4.7, 5 | `secondStat` strings; `INFO[*].gist` in `sec_hero_catalog.js` | words without constants; 1.27 only in the replay's gist; "top two past-score directions" |
| Lede clause; figure title | "with lateral decay the synapses track two averages, not the patterns"; "…where are the factors?" | 0.3 | fragment | the bridge `hero-eq-bridge`; "…what do they factor?" |
| Bridge gloss (last pass) | "the circuit factors it with its responses $Y$ as both factors" | 0.1, 2.1.2 | fragment | "here the circuit fits $K$ with $Y^\top Y$, not $X$ with $AY$"; the lede's fit is scoped to the default setting, and Details give the condition (lateral decay, no shift, unit gains) |

#### What chooses the factorization (`dials`)

| Item | What it showed | MATH.md | Removed | Now |
|---|---|---|---|---|
| Panel head "$y\ge0$, $+\lambda\mathbf 1^\top y$" | the rectified sparse cost term | 2.2 | `heads[2].term` | "$y\ge0$ + cost" |
| "mostly in faint tails" in the caption of `dials-fig-matrix` | where the narrowing happens | 4.3 | caption | Details, with the widths at half height |
| Bridge sentence "the same circuit fits a predictive similarity" | the cookbook's dynamics as one circuit | 4.7, 12.5 | prose | "builds such a table from blocks" |

#### Cookbook (`cookbook`)

| Item | What it showed | MATH.md | Removed | Now |
|---|---|---|---|---|
| Lede outcome computed from the files | the five statuses joined into one sentence | 12.7 | `data-slot="cookbook-outcome"`, `outcome()` | a fixed lede and a `.sec-uses` line |
| Per-card match line, caveat and note | criterion and counts; the caveat; unmixing's "each stage alone fails" | 12.1-12.5 | `rc.match`, `rc.caveat`, `rc.note`; `.en-match`, `.en-caveat`, `.en-note` and their grid areas | one result line (`.en-result`) and a Details in each card (`details.en-det`) with the criterion, counts, controls and conditions; "where FastICA succeeds" is gone |
| Labels on the wiring's arrows | $x$; $x$, $h$; frames, windows, $z$, $u$ | 12 | `edges` in `RECIPES` | unlabelled arrows (`sketch.js` hides bare stage variables unless `edgeSymbols`) |
| Dial-1 badge on stage 1's rule; dashed true sources | a badge before $\Delta M$; dashed traces | 12.4 | `dialBadgeHtml(1)` in `eq.tex`; `dash` in `paintTraces` | the $\Delta W$ and $\Delta M$ lines without badge; the true sources as a pale wide band |
| Lines of the grid's Details | "true sources dashed", "group colours matched…", "8 frames a second", "MATH.md 12.x" per card | 12 | `init` HTML | in each card; 8 frames a second only in the gallery |

#### Rule = algorithm (`versus`)

| Item | What it showed | MATH.md | Removed | Now |
|---|---|---|---|---|
| Third step "Without *M*" (`plain`) | plain gradient descent with fitted step $s=c\,a$ ($c=4.18$); right matrix "$\langle yy^\top\rangle$, in the gradient only" | 3.4 | `STEPS[2]`, `CODES[*].c`, `cfg.plain`; `.versus-fitbadge`, `.versus-mt` | one sentence after the figure (9-11% on held-out linear runs; one rectified run collapsed at twice the rate); the numbers in `versus-deriv-plain` |
| Gap chart "Gap between the codes' $Y^\top Y$" | the Gram gap over the steps, log scale, rounding level $10^{-13}$; its caption clause and Details paragraph | 3.2, 3.5 | `gapChart`, `drawChart`, `gramGap`, `covOf`, `pow10`, `ref.gramNorm`, the `lineChart` import; `.versus-chart` | nothing; the badge holds the largest code difference so far |
| Dial badge in each table row | one badge per dial row | 2.4 | the badges in the row heads; the caption's "(MATH.md 2.4, 3.2)" and "under the conditions above" | a dial column (`.versus-gk`) with one cell per dial; a caption that defines $\beta$, $\gamma$, $\bar y$, $\mathbf 1$ and, since the last pass, names the conditions |

#### Reading the weights, close and sources (`readout`, `close`, `more`)

| Item | What it showed | MATH.md | Removed | Now |
|---|---|---|---|---|
| `readout` lede, second sentence (fix round) | field centres and nearest neighbours read given the preferred angles | 7.2 | prose | a general sentence, "what was learned can be read from them"; the last pass narrowed it back to centres and neighbours given the input angles |
| `close` lede | "Nothing stores a loss…; three settings chose which algorithm" | — | fragment | the masthead's three points and the hero lede |
| Clause of `more-sources` | "whose rules come out Hebbian and anti-Hebbian" | 2.3 | prose | nothing in `more`; the claim is in `hero-deriv-saddle` |
| Pointer in `more-trust` | "in its section 8, what failed"; "failed to converge" | 8 | prose | "lists what failed"; "lost positive definiteness and stopped" |

#### Shell changes

- **Masthead.** The subtitle lost ": the template, a circuit that computes it with local rules, and recipes for known
  factorizations". Three linked points follow it (`ol.case`, from `PAGES[].case`). The last pass reworded the first two:
  "One template … covers compression, grouping, finding parts, unmixing and prediction" became "One viewpoint …
  links …", and "takes that template's two steps: activity settling is inference, synaptic change is learning" became
  "divides the work the same way: settling activity infers the codes, synaptic change learns".
- **Dial names.** Dial 3 "the matrix" became "the similarity table" (in `DIALS.name`, the dials figure's title, the
  table's labels and the equation box's blanks). Setting names did not change. The extra dials "normalization, not
  local" and "controls, a Gaussian set" became "normalization: settings that are not local" and "the similarity table:
  controls and a Gaussian cloud". The hero's last step "All" became "Try the dials" (its id is still `all`). The
  legend "weight > 0 / < 0" became "W, M > 0 / < 0".
- **Equation box.** The default fit line lost $\tfrac14T^{-2}$, $\lambda\langle\mathbf 1^\top y\rangle$, $K-\alpha\mathbf 1\mathbf 1^\top$ and
  $cGG^\top$ for words ("subject to", "with the shifted table", "with an activity cost"); the exact forms are behind
  `exact: true`, which only the kit uses.
- **Components removed.** `ui.callout` and `ui.zooCard`; `.callout*` in `base.css`, `.zoo-*` in `kit.css`.
- **Anchors.** No static id was lost and `OLD_ANCHORS` did not change. New ids: `hero-eq-bridge`, `versus-deriv-plain`,
  `close-details`.

## Round 1: the shortening (from `v1-long`)

### What the short page was

The short page (`v2-short`) had three parts and a reference shelf, and no section numbers. Part I, the idea: `intro`, `rankone`,
`hero`. Part II, the three dials: `homeo` (dial 1, normalization), `nonlin` (dial 2, factor shape), `similarity`
(dial 3, the matrix). Part III, reading it back: `versus` (moved here from just after `hero`) and `readout`.
Reference: `zoo` and `more`. Each argued section made one point with one figure (two in `versus` and `readout`)
and had at most one maths dropdown.

| | `v1-long` | `v2-short` |
|---|---|---|
| height at 1440 px wide | 37,273 px | 16,638 px |
| height at 390 px wide | not measured | 30,621 px |
| words in the ten section fragments (`wc -w`, markup and dropdowns included) | about 14,650 | about 7,950 |
| figures | 22 | 13: 10 argued figures and the three small static diagrams in `more` |
| maths dropdowns | 20 | 7: eleven were merged into their section's one dropdown, and two were removed |
| zoo cards | 22: 15 presets and 7 failure cards | 8 |

Heights of removed figures below are measured on `v1-long` at 1440 px wide.

### Removed, section by section

"Now" says what took the item's place. Where a dropdown was merged, its old id is on the paragraph that carries its
content, so old links still open it.

#### Introduction (`intro`)

| Item | What it showed | MATH.md | Removed | Now |
|---|---|---|---|---|
| Literature paragraphs | Pehlevan, Sengupta and Chklovskii's similarity matching, its nonnegative version, Sengupta's manifold tiling; Lipshutz's generalized eigenproblems; Udell's GLRM vocabulary | 2.1.2, 4.3, 11 | two paragraphs of `intro.html` | moved to `more`, condensed, under "Where this comes from" (`more-sources`) |
| Roadmap and certification paragraph | a section-by-section roadmap, the list of claim statuses, what "the lab" and "certified" mean | 9, and the tags at the top of MATH.md | one paragraph | one sentence linking to the trust note (`more-trust`) |
| Brain-reading paragraph | what each of the three choices means in the brain | 2.4 | one paragraph | the schematic's brain labels |
| "The claim of this page" paragraph | the Hebbian and anti-Hebbian models are settings of one circuit, and the rest are close relatives | 2 | one paragraph | rewritten as the new heading, lead and circuit paragraph |
| Schematic text | the full inference formula $q_a=(Wx)_a-\theta_a-\sum_{b\ne a}M_{ab}y_b$; "(positivity alone does not guarantee even tiling)"; "Not certified." | 2.2, 4.3 | strings in `sec_intro.js` | shorter text; "Not offered." |

#### Rank-one tiles (`rankone`)

| Item | What it showed | MATH.md | Removed | Now |
|---|---|---|---|---|
| Large-matrix row (`rowC`) | $K$, $Y^\top Y$ and the residual $K-Y^\top Y$ as three linked heatmaps, with each cell's top three neuron contributions, a "residual colours × 10" toggle (`magT`), and the Gram error against the number of tiles for every code (`curve`) | 2.1.2, 4.3 | `rowC`, `kBox`/`gBox`/`rBox`/`cBox`, `magT`, `curve`; `.rankone-maps`, `.rankone-mag`, `.rankone-curve` | the tile strip ends "$=Y^\top Y\approx K$"; one "Gram error" tile |
| Code switch (`codeSeg`, `CODES`) | the same $K$ tiled three ways: the nonnegative code, the signed code as learned (a seed-dependent mixture), and the signed code rotated to principal axes (a constant mode and cos/sin pairs) | 4.1 | `CODES`, `CODE_NOTE`, `principalAxes`, `jacobi`, the signed fixture fetch | the nonnegative code only |
| "First $n$" slider (`nSl`) and the "tiles in the sum" tile | put the first $n$ tiles into the sum | 2.1.2 | `nSl`, `isPrefix` | click tiles in and out |
| Rotation paragraph of `rankone-deriv-identity` | $(QY)^\top(QY)=Y^\top Y$: signed neurons are fixed only up to a rotation; with $Y\ge0$ the only orthogonal maps that keep every code nonnegative are permutations | 4.1, 4.3 | — | moved into `nonlin-deriv-shape` |

#### One circuit, three dials (`hero`)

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

#### Dial 1: normalization (`homeo`)

| Item | What it showed | MATH.md | Removed | Now |
|---|---|---|---|---|
| Projection vs whitening (`homeo-fig-cloud`, `cloudFigure`), 836 px | a switch between the decay rule $yy^\top-M$ and the target rule $yy^\top-I$ with a validated warm start; the input and output clouds; bars of the output variances and of $\mathrm{eig}(M)$ against the input variances; four tiles | 2.1.1-2.1.3, 4.2.1, 4.2.2, 4.2.5 | `cloudFigure`, `RULES`, `projectInput`, `subspaceAngle`, `whitenDist`; `.homeo-cloud-top`, `-ctl`, `-side`, `-row`, `.homeo-bars-cell`, `.homeo-eq-big` | the output cloud is the left panel of `homeo-fig-pfamily`; $\mathrm{eig}(M)=\sigma_i/\beta$ is in the dropdown; the warm switch still runs in the hero |
| Stability plane (`homeo-fig-stability`, `stabilityFigure`), 1,100 px | the $(p,\rho)$ plane with the $\rho^*(p)$ curve, live runs, the $\rho=1$ replay and the 40 failed $p=3$ runs; Gaussian/ring switch, $p$ and $\rho$ dials, a verdict, residual and variance-ratio charts | 4.2.3, 4.2.4, 5, 8.1-8.3, Appendix A | `stabilityFigure`, `planeView`, `rhoStar`; `.homeo-plane*`, `.homeo-pt*`, `.homeo-verdict*` | one paragraph, `homeo-deriv-stability`; the replay still loads in the hero |
| Parameter → objective lookup (`homeo-fig-lookup`), 1,014 px | pick one of twelve parameters ($\beta$, $\gamma M$, $\gamma I$, $p$, $\alpha$, $\theta$, $\lambda$, rectification, gain, $\eta$, leak $\varepsilon$, budget $b$) and see its term in the circuit's equations, the saddle and $J$ (highlighted for all but the leak and the budget), with a card on what it does | 2.4 | `js/sec_homeo_lookup.js` (`buildLookup`); `.homeo-lk-*` | merged into the correspondence table `versus-fig-table`, without the leak and budget rows, the cards' effect text, the demo links and the highlighting |
| Locality callout (`homeo-locality-note`) | only $p=1$ and $p=2$ give local rules; $p=3$ needs $\sum_c M_{ac}M_{cb}$ | 2.3 | fragment markup | the figure's "Local / Not local" badge and `homeo-deriv-locality` |
| p-family tiles $\rho$ and $\rho^*(p)$; the deviation-during-learning chart (`devChart`) | the rate ratio and its stability threshold at the current $p$; the largest deviation from the law against step | 4.2.1, 4.2.3 | `devBox`, `devChart`, `drawDev`; stats `rho`, `rs` | $\rho=2$ in Details; $\rho^*=1.27$ at $p=1$ in the dropdown; the current deviation stays as a tile, its history chart is gone |
| Parts of the four dropdowns now merged into `homeo-deriv-spectrum` | the pair-block stability polynomial and its constant (`homeo-eq-c`), the growing-mode rate, step counts over seeds, the eigendecomposition formula for $(M^{p-1})_{ab}$ | 4.2.3, 4.2.4, Appendix A, 2.3 | — | nothing |

#### Dial 2: factor shape (`nonlin`)

| Item | What it showed | MATH.md | Removed | Now |
|---|---|---|---|---|
| The f-I widget (`nonlin-fig-fi`, h3 `nonlin-fi`), 728 px | for each constraint (signed, nonnegative, $\ell_1$, both), the response $y_a$ against the drive $q_a$ with draggable drive, threshold and gain; the neuron's one-dimensional problem with its minimiser; one learned neuron's 120 (drive, response) pairs lying on the curve | 2.2, 2.2.1 | `js/sec_nonlin_fi.js` (`fiFigure`); `.nonlin-fi*` | the four-curve table in `nonlin-deriv-fi`; the factor-shape rows of the correspondence table |
| Tiling figure (`nonlin-fig-tiling`, h3 `nonlin-tiling`), 1,041 px | median field width against $\alpha$ and against $\lambda$ (validated and scan points); click a validated point to see its fields unrolled, with tiles for support, units active per stimulus, spacing CV and Gram error; spacing CV of four $k=7$ states against the $k=9$ scan | 4.3, 4.5, 8.6, 8.7 | `js/sec_nonlin_tiling.js` (`tilingFigure`); `.nonlin-tilerow`, `.nonlin-unrolled`, `.nonlin-cvhead`, `.nonlin-key` | `nonlin-deriv-width` keeps 255° → 156°, CV ≤ 2.3×10⁻⁴ at $k=7$ and the $k=9$ case; the $\lambda$ sweep (147°, 132°) and the widths at $\alpha=0.2$ with $\lambda$ are gone, except the hero's note "fields of about 111°" on the shifted sparse preset |
| Callout "Where positivity did not tile evenly" | with nine neurons the same objective came with unevenly spaced fields, still drifting | 4.3, 8.6 | fragment markup | one sentence of prose; the numbers in `nonlin-deriv-width` |
| Per-panel tiles, notes and recipe lines in the 2×2 grid | live units, support, Gram error and steps per panel; long notes; rates and initialisation | 4.3-4.6, 5 | per-cell `ui.stats`, `recipe` | one short line per panel; rates and starts in Details |

#### Dial 3: the matrix (`similarity`)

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

#### Circuit as algorithm (`versus`)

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

#### Reading the weights (`readout`)

| Item | What it showed | MATH.md | Removed | Now |
|---|---|---|---|---|
| Estimate figure (`readout-fig-estimate`, `buildEstimate`), 890 px | $\log\omega_i$ against $\log\mu_i$ for four ring and nine Gaussian rules, with known or fitted gain ratio and a table of $\hat p$; per-unit $\hat\alpha=\theta_a/(Wv)_a$ and $\hat\lambda$ against the true values | 7.3, 7.5, 4.2.2 | `buildEstimate`, `EST`, `THR`; `.ro-est-row`, `.ro-thr*`, `.ro-assume*` | a "$p$ read from the weights" tile in `readout-fig-signed` (ring, four rules, known gains); the $\hat p$ relation in `readout-deriv-estimate` and the $\hat\alpha$, $\hat\lambda$ formulas as rows of the table in `readout-deriv-signed`; nothing on the page computes $\hat\alpha$ or $\hat\lambda$ |
| Twins figure (`readout-fig-twins`), 948 px | two rules that leave identical weights: three neurons with a spread slider, or one neuron on an eigenvector; rule B and a refit or fixed gain; a verdict banner | 7.4 | `js/sec_readout_twins.js`; `chips()` in `sec_readout_util.js`; `.ro-verdict*`, `.ro-tw-grid`, `.ro-rule*` | the two cases in prose in `readout-deriv-estimate`, and one sentence on the page |
| Readout ledger (`readout-fig-ledger`), 884 px, and the tier bands (`readout-tier1`, `readout-tier2`) | every readout in two tiers, exact and conditional, with chips for the inputs each needs besides $W$ and $M$ | 7.1-7.4 | fragment markup; `.ro-ledger`, `.ro-band*`, `.ro-c*` | a ten-row table at the top of `readout-deriv-signed`; it has no rows for the commutator test, the retained covariance or fields on probe stimuli (gone), or for the KKT gap and the non-identifiable cases (prose below the table) |
| Signed figure: Gaussian data (`dsSeg`), online weights (`runDial`), the retained-covariance maps, tiles for the commutator and the two retained blocks; the discarded modes on the spectrum chart | the same readouts on the Gaussian set and on online weights; the read retained covariance $\beta W^\top(WW^\top)^{-1}MW$ against $P_kCP_k$; the commutator of $WW^\top$ and $M$ | 7.1, 7.5, 3.3 | `principalBlock`, `rowSpaceBlock` | ring data, batch checkpoints, the kept modes; the reveal now adds measured values, not the theory line |
| Tiling figure: predicted fields with and without the bias (`biasT`), online weights, the sparse, sparse shifted and signed sparse codes, four tiles, the "inputs used" chips | fields predicted from the frozen weights, with or without $\theta$; the true fields' peak against their circular mean; mean rates and gains from the weights; the width of the predicted fields | 7.2, 7.5 | the `frozenFields` path, `signNormalise` path | two codes (rectified, rectified shifted) and two tiles |
| Parts of the four dropdowns now merged into `readout-deriv-signed` | the commutator certificate and its step-0 caveat, every online error, lifetime sparseness, probe fields, the skewed-field example (peak and circular mean 15° apart), the sign normalisation for signed sparse codes, the diagonal KKT cases for $\ell_1$ and signed codes, the off-diagonal KKT term, the $\alpha$ readout along trajectories | 7.1-7.5 | — | nothing |

#### Zoo (`zoo`)

| Item | What it showed | MATH.md | Removed | Now |
|---|---|---|---|---|
| Failure cards (`zoo-fail`), about 1,400 px | seven cards: nonnegative whitening diverged; shifted signed sparse is seed-dependent; whitening with equal rates (a replay); $p=3$ on the ring at $\rho=1,2$; positivity with nine neurons; sparse codes from random starts; the rest of the dial grid | 8.1, 8.3-8.7, 9 | `FAILS` in `sec_zoo.js` | dial settings that are not offered stay greyed in the hero with their reason; the trust note points to MATH.md section 8 |
| Five group headings and their prose (`zoo-base`, `zoo-penalty`, `zoo-constraint`, `zoo-matrix`, `zoo-two`) | cards grouped by which dial moved, three of the five groups with a sentence of result | 4 | `GROUPS` | one grid, `zoo-grid`, in dial order |
| "How to read a card" box; each card's readout row and gist line | how to read thumbnails, dials and tags; what the weights reveal for each preset; a one-line result per card | 7, 4 | `.zoo-how`, the card `readout` and `gist` | nothing |

#### Sources and trust (`more`)

| Item | What it showed | MATH.md | Removed | Now |
|---|---|---|---|---|
| Dropdown `more-deriv-aux` | the two auxiliary-variable identities ($\max_z(z^\top w-\tfrac12\lVert z\rVert^2)=\tfrac12\lVert w\rVert^2$, giving the lateral term and the reconstruction error), their maximisers as the steady states of leaky populations $\dot z=w-z$, the caveat that unrestricted auxiliary variables impose no inhibitory or sign constraint, the general convex-loss form with the Huber case, and the citations to Seung (2018) and Lipshutz et al. (2023) | **not in MATH.md**: only in `v1-long:site/content/more.html` and, in a longer form, `docs/source_gpt_outline.md` | fragment markup | nothing; the Seung and Lipshutz citations remain in the captions and references |
| Longer card captions, their status tags and the "(identity)" links; the kicker "Beyond this page" | fuller accounts of the three neighbours: Seung's E/I network, the error population with a Huber loss, the CCA and SFA compartments | cited (Seung; Rao and Ballard; Lipshutz, the only one listed in MATH.md 11) | `.more-tag` | captions of at most 25 words that link to the references |

### Second pass, after review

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

### Zoo cards removed

Round 2 retired the zoo itself; where these presets load now is in round 2's "The zoo's retirement".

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

### Retired URL keys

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

### Old anchors

Round 2 retired most of the targets below. `OLD_ANCHORS` now sends each of these old ids straight to its round-2
target (round 2's table); of the paragraph ids listed as still existing, only `versus-deriv-hysteresis`,
`versus-deriv-limits`, `readout-deriv-rows`, `readout-deriv-kkt`, `readout-deriv-estimate` and `versus-params` are on
the page now.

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

### Shell changes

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

These are the removed items, from either round, that a reader would most likely miss. They are judged against the
author's two briefs: the original one (`docs/source_author_request.md`: a zoo, pedagogical visuals, plasticity
parameters set against the algorithm they stand for, reading the answers off the weights) and the request behind
round 2 (factorization as the basic abstraction, the question before the viewer, less load per figure, "if I wanted
to implement ICA, how would I do it?"). Costs are rough; heights are those of the removed figure.

1. **Reading rule parameters from the weights**: `readout-fig-signed` (round 2) and the estimate figure
   `readout-fig-estimate` (round 1). `readout` now asks "Can the answer be read from the weights?" but shows only the
   rectified tiling; these were the views that read $C_{yy}$, $p$ and (on the long page) $\alpha$ and $\lambda$ off trained
   weights. Cost: medium. `buildSigned` comes back from `v2-short:site/js/sec_readout.js` with the six helpers removed
   from `sec_readout_util.js`, recast as a step or a second figure; `buildEstimate` would come from `v1-long` on top of
   that; the engine's `estimateAlpha` and `estimateLam` still exist. About 865 px (signed) and 890 px (estimate).
2. **The predictive-similarity demo with its controls** (`similarity-fig-predictive`, round 2). It was the only
   place the page argued that a change of input features changes the fitted matrix, against a shuffled pairing and
   raw increments; its presets still load at the hero's "All", where each state's caption describes it, but the
   side-by-side comparison with its controls is gone, and the cookbook's
   dynamics card is a different, linear pipeline. Cost: medium; `sec_similarity_pred.js` (134 lines) is nearly
   self-contained but imports `dotChart` from the deleted `sec_nonlin_util.js`; as a static panel in the style of
   `dials` it would be cheaper. About 540 px.
3. **The twins figure** (`readout-fig-twins`, round 1). It shows, rather than states, when the weights do not identify
   the rule, the honest limit of item 1. Cost: low; the module is self-contained apart from the `chips()` helper,
   which has to come back into `sec_readout_util.js`. About 950 px.
4. **An index of the presets** (the zoo's role, retired in round 2). Eighteen states are reachable from the hero's
   controls and six only by link, and nothing on the page lists them. A short list or select at
   "All", or "run it in the circuit" links from the cookbook cards to the nearest preset, would restore that. Cost:
   low (the catalog's `objective` and `rule` strings and `ui.zooCard` are still in the code); a full card grid is
   medium (`sec_zoo.js` from `v2-short`, and its own section).
5. **The fitted correspondences** (the forest plot of `sec_versus_table.js`, round 1). The brief asks to identify
   plasticity parameters with the algorithm's; the page now has exact identities and one fitted step (linear), the
   rectified one only as a number in Details. Cost: medium; `drawForest` and `FITS` from `v1-long` as a block under
   the eight-row table, about 400 px.
6. **The f-I widget** (`nonlin-fig-fi`, round 1). The clearest view of how an activity constraint becomes a neuron's
   response curve, with a learned neuron's points on it; `dials-fig-shape` shows glyphs and `dials-deriv-fi` a
   table. Cost: low; `sec_nonlin_fi.js` from `v1-long` is self-contained, but it imported `sec_nonlin_util.js`,
   deleted in round 2 (`fiGlyph` now lives in `sketch.js`). About 730 px.
7. **The p-family** (`homeo-fig-pfamily`, round 2). The continuum $s_i=\gamma(\sigma_i/\beta)^{p-1}$ from whitening through
   PCA to sharpening is the main result of 4.2.1; `dials-fig-norm` shows only its two local ends. Cost: low as a
   static log-log panel from the nine Gaussian fixtures; medium to restore the live figure (`sec_homeo.js`, 179
   lines). About 565 px.
8. **The synapse inspector** (hero, round 1). The one view in which a single synapse's Hebbian term meets its
   homeostatic term. Cost: high; its code was interleaved with a `sec_hero.js` that has been rewritten twice. About
   310 px.
9. **The failure cards** (`zoo-fail`, round 1). The cookbook now states its failures card by card (raw-coordinate
   clustering, NMF's weights, the whitening blocks), but the dial settings that failed (nonnegative whitening, $p=3$
   at low $\rho$, nine neurons, random sparse starts) are only greyed options and MATH.md section 8. Cost: low to
   medium; `FAILS` in `v1-long:site/js/sec_zoo.js`, about 1,400 px as a grid, less as a short list in `more`.

Ready but never shown (not removed): the least-squares fixture `site/data/cookbook/lstsq.json` ships and no module
loads it (least squares is one clause of `close`, by decision); and the five fixtures the cards load carry
`trajectory` frames that they do not use, so no card animates its learning.
