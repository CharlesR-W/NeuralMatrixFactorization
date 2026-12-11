# Talk deck: handoff

The deck is the **Talk** page of the site: `site/talk.html`, linked from the top bar and footer of `site/index.html`.
Live at https://charlesr-w.github.io/NeuralMatrixFactorization/talk.html.

## Presenting

- Open the page in Chrome and press **P** (fullscreen; the 1920×1080 slide is scaled to fit).
- Next slide: → ↓ PageDown Space, or click.  Previous slide: ← ↑ PageUp Backspace, shift-click, or right-click while presenting.
- Home / End go to the first / last main slide.  **O** opens the overview, **B** toggles the backup slides, Escape leaves the current mode.
- The URL hash names the current slide (`talk.html#c6b`), so a reload keeps your place.

## Files

| file | what |
|---|---|
| `site/talk.html`, `site/js/talk.js`, `site/css/talk.css` | page, navigation, stage and HUD |
| `site/talk/slides.js`, `site/talk/slides.css` | **generated**: every slide as inline SVG, plus the palette and slide styles |
| `tools/build_talk.py` | builds the two generated files from the mock-ups |
| `tools/check_talk.py` | screenshots every slide at 1920×1080 and checks layout, colours, fonts, keys and console errors |

## Rebuilding and recolouring

The mock-ups the deck is built from live in `talk_options/`, which is local only and not in git.  The build needs that folder:

```
uv run --with playwright python tools/build_talk.py
uv run --with playwright python tools/check_talk.py http://<page-server>/site OUT_DIR
```

- **Recolour:** edit `PALETTE` at the top of `tools/build_talk.py`, then rebuild.  Every colour in the mock-ups maps to a palette name (`SOURCE`), and the build stops if it meets a colour it does not know.
- `#c4cad6` (`ink2`) is used both for secondary label text and for grey stimulus marks.  Where grey input marks sit next to cream units, `DIM_STIM` dims the non-text uses to `mute` on that slide only.  This currently applies to r1 and r1b.
- Slide order, part grouping and backups: `ORDER`.  Citation footers: `CITES`.  Text edits to a mock-up: `EDITS`.

## Order

Revised 11 Dec 2026 for a conceptual, one-on-one telling.  The order is the author's: first how the fast dynamics solves a problem (including the warm-start reading), then how the slow dynamics sets the problem to be solved.  Six sections (a section on distributed optimization follows the fast one since the fourth round); a timeline along the bottom shows which section is current (`SECTIONS` in `tools/build_talk.py`, drawn by `site/js/talk.js`).

| # | id | title | data |
|---|---|---|---|
| 0 | title | Neurons as distributed optimizers | |
| | | **I · The question** | |
| 1 | c2a | The dream of neural Darwinism | schematic |
| 2 | wb | What if not circuits? | schematic: the whiteboard sketch from the author's post, redrawn; footer link to the post |
| | | **II · Fast: activity solves the problem** | |
| 3 | d2 | Population Activity + Local Competition → Gradient Descent | drawn from the quadratic; the author's title and sentence; footer link: neural mass models |
| 4 | c6b | Progressive Resolution | schematic; the three populations drawn as the circuit glyph (injected from `talk_options/round2/inject.json`); footer cites the two LessWrong posts and the logit lens |
| 5 | w2 | Warm start: the feedforward pass is the first step | drawn from the quadratic: y* = M⁻¹Wx as Wx plus the settling terms, on the bowl of d2 |
| | | **III · Distributed optimization** | |
| 6 | d1 | Many choosers, one shared limit | schematic (from backup) |
| 7 | pd | What crosses the boundary: quantities or prices | schematic: primal and dual decomposition as an allocator or an enforcer over black boxes |
| 8 | by | Each scheme is a little circuit | schematic after Boyd, Parshakova, Ryu & Suh (NeurIPS 2024), §E.6 and §E.7: capacitor on a shared node, an inductor per box |
| 9 | bb | Coarse-graining: open only the boxes you want to model | schematic: black box = partial minimization |
| | | **IV · Slow: learning sets the problem** | |
| 10 | ts | Two clocks: activity settles, synapses learn | schematic |
| 11 | sm | Similarity matching: similar inputs, similar outputs | schematic: the objective, and its two terms as W (Hebbian) and M (anti-Hebbian); cites Pehlevan, Sengupta & Chklovskii 2018 |
| 12 | c5r | Genes write the rules, not the answer | schematic on the circuit glyph (receptive fields real, from the earlier c5c) |
| 13 | c5a | Change one rule, change the computation | real; the population drawn as the circuit glyph |
| | | **V · An example: prediction** | |
| 14 | cca | Past-future CCA: what in the past predicts the future | real and animated (SMIL): 74 frames of the movie and the two learned features from `site/data/cookbook/dynamics.json` |
| 15 | g2 | The error signal in one neuron | schematic in three steps (predict, compare, learn); cites Golkar et al. 2020 |
| | | **VI · Back to the dream** | |
| 16 | c8a | Where is the structure written? | schematic |
| 17 | wb2 | The same picture, as linear algebra | schematic: wb with areas as operations and the local rule as a learning rule |
| 18 | z1 | The dream of neural Darwinism (return) | tangle schematic; clouds real, from r1 |

Backups (press B): d3 (the author found it neither clear nor useful, 11 Dec), ccam (the earlier past-future CCA slide with the mathematics), m1, g1 (the earlier error-neuron drawing), nm, c3d, c1d, b1, r1, r1b, e1, c6a, c4b, p1, ik2, c7b, c7a, e2.

Each section opens with a divider slide (ids s-q, s-fast, s-slow, s-pred, s-end; drawn by `divider()` in `tools/build_talk.py`, not listed in the table).  A timeline runs along the bottom of every main slide: one segment per section, as wide as its share of the slides, the current one lit and filled as it is walked through (`.tk-line` in `site/css/talk.css`, filled in `site/js/talk.js`).  The slide is drawn 30px higher on the stage to make room; the section name that used to sit above the title is gone (the author's request, 11 Dec).

Third round (11 Dec 2026, the author's request): wb and wb2 are a pair with the same layout, taken from the whiteboard sketch in his post "What if not Circuits" (global connectivity; a local rule that is sufficient but not interpretable; any of many microstructures).  wb2 swaps the area circles for named operations (whitening, CCA, ICA, PCA) joined as a cascade, and the neurotrophin rule for the two learning rules; the author's point is that the picture becomes engineerable at all, and he says aloud that it is a gross simplification.  Section IV dwells on one example, past-future CCA, with the error neuron promoted from backup.  Equations added by `EDITS`: on w1, y* = M⁻¹Wx = Wx + (I − M)Wx + (I − M)²Wx + ⋯ (feedforward term cream, settling terms rose, matching the bar; the series needs the spectral radius of I − M below 1); on c6a, ẏ = Wx − My.  On cca: max tr UᵀC_pf V subject to UᵀC_pp U = I and VᵀC_ff V = I, the prediction b̂ = S a, and the solution as whiten, associate, whiten, then the SVD of C_pp^(−½) C_pf C_ff^(−½).  cca writes the two windows as p and f; g1 still uses x and y for the same two views.

Fourth round (11 Dec 2026, the author's requests): one circuit glyph (inputs, feedforward weights W in cream, two cells, inhibition M in rose; `mini()` in `talk_options/round2/r4.py`) stands for a population on every slide that shows one (d2, c6b, w2, sm, c5r, c5a, cca, bb).  New slides w2, sm, c5r, cca (animated), g2, pd, by, bb; the earlier w1 and c5c are dropped, and the earlier cca, m1 and g1 are backups.  The section on distributed optimization presents market clearing (d1), then what crosses the boundary in primal and in dual decomposition (pd), then the two circuits of Boyd et al. for them (by: potentials are primal variables, currents dual; §E.6 one capacitor on the shared node, C ė = −Σ yⱼ; §E.7 one inductor per box, L d iⱼ/dt = e − xⱼ), then black boxes as partial minimization (bb).  w2 makes one claim only, that y* = M⁻¹Wx = Wx + (I − M)Wx + ⋯ so the feedforward pass is the first step; the earlier slide's comparison of early and late learning is not in the saved results and was removed.  The market words are allowed in that section only (the build warns elsewhere).

The slides on page G are drawn by `talk_options/round2/gen.py` (which runs `r4.py` for the fourth round's), which writes `talk_options/round2/G.html`.  d2 and d3 plot the actual two-cell quadratic (M = [[1, 0.6], [0.6, 1]], Wx = (1, 0.8)): contours, the flow from rest and the minimum are computed, not sketched.  Neural mass models are a mention only (the author's decision): a footer link on d2, with the nm slide kept in the backups.

Every slide tagged SCHEMATIC on the mock-ups keeps the tag.  m1 keeps its on-slide provenance line ("in sample · 4 of 5 runs").  r1, r1b, e1, e2 and ik2 had no on-slide provenance label in the mock-ups; their sources (table above) were in the mock-up notes only.

## Changes from the mock-ups

- **title:** new slide, "Neurons as distributed optimizers / genes write the rules".
- **c6b:** muted footer, bottom right: nostalgebraist, "interpreting GPT: the logit lens" (LessWrong, 2020).
- **r1, r1b:** grey input scatter, ellipse and input nodes dimmed (see `DIM_STIM`).
- Palette applied throughout: units `#f3ead7`, inhibition `#e5687a`, rules `#5fd3bc`, mismatch `#ffb454`.

## Not done

- **Open design points from a no-context read:** amber carries several meanings (changed term, mismatch, corrections, markers); c1d's lower row does not say whether its outcome is worse or only different; c6b's three columns hold different objects without explanation; c3d's two panels differ only in labels; z1's thumbnails do not visibly lead to the groups below them.
- **Open points from the maths check (left as drawn):** c5c's fields come from the rectified, adaptive-threshold run while its card shows only the two updates; r1's lateral arcs are all in the inhibition colour though the signed circuit has both signs; c2a/z1's last panel adds links not in the tangle; c4b's "largest parts first" is true of the drawing, the solver's statement is that larger eigenvalues settle faster; g1's brace is slightly misplaced.
- **Animations:** only cca (the movie frames and the moving point); every other slide is static.  The slides that would gain most:
  1. c6a: mismatch relaxing step by step.
  2. c6b: forward guesses, then corrections flowing back, row by row.
  3. r1 → r1b: the whitened cloud forming in place of "?".
  4. ik2: the arm settling while the error curve descends.
  5. c1d: tuning curves spreading out to cover the stimulus.
  6. c2a / z1: the tangle pruning into groups.
