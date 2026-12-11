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

Revised 11 Dec 2026 for a conceptual, one-on-one telling: distributed optimization is the main point, anytime the secondary one.  Four sections; the section name shows above each title and the marks at top right show which of the four is current (`SECTIONS` in `tools/build_talk.py`, drawn by `site/js/talk.js`).

| # | id | title | data |
|---|---|---|---|
| 0 | title | Neurons as distributed optimizers | |
| | | **I · The question** | |
| 1 | c2a | The dream of neural Darwinism | schematic |
| | | **II · Neurons as distributed optimizers** | |
| 2 | d1 | Many choosers, one shared limit | schematic (new) |
| 3 | d2 | Each cell moves its own coordinate | schematic (new; the neural half of b1) |
| 4 | nm | The same loop, one scale up | schematic (new); footer: Wilson & Cowan 1972, OHBM course video |
| 5 | c6a | Mismatch relaxes, locally | schematic |
| | | **III · Genes write the rules** | |
| 6 | ts | Two clocks: activity settles, synapses learn | schematic (new) |
| 7 | c5c | Genes write the rules, not the answer | schematic (receptive fields real) |
| 8 | c5a | Change one rule, change the computation | real (retitled, from backup) |
| 9 | m1 | Prediction from a movie | real: `site/data/cookbook/dynamics.json` |
| | | **IV · Back to the dream** | |
| 10 | c8a | Where is the structure written? | schematic |
| 11 | z1 | The dream of neural Darwinism (return) | tangle schematic; clouds real, from r1 |

Backups (press B): c3d, c1d, b1, r1, r1b, e1, c6b, c4b, w1, g1, p1, ik2, c7b, c7a, e2.

The new slides (d1, d2, nm, ts) are drawn by `talk_options/round2/gen.py`, which writes `talk_options/round2/G.html`; an unused alternative (dc, cost bowls joined by a constraint) is on the same page.  The neural mass slide leaves the "E chooses, I enforces" reading off the slide: it holds only for a particular constraint and update law, so it is said aloud.

Every slide tagged SCHEMATIC on the mock-ups keeps the tag.  m1 keeps its on-slide provenance line ("in sample · 4 of 5 runs").  r1, r1b, e1, e2 and ik2 had no on-slide provenance label in the mock-ups; their sources (table above) were in the mock-up notes only.

## Changes from the mock-ups

- **title:** new slide, "Neurons as distributed optimizers / genes write the rules".
- **c5c:** "market / quantities / prices" relabelled "circuit / activity / competition".
- **c6b:** muted footer, bottom right: nostalgebraist, "interpreting GPT: the logit lens" (LessWrong, 2020).
- **r1, r1b:** grey input scatter, ellipse and input nodes dimmed (see `DIM_STIM`).
- Palette applied throughout: units `#f3ead7`, inhibition `#e5687a`, rules `#5fd3bc`, mismatch `#ffb454`.

## Not done

- **Open design points from a no-context read:** amber carries several meanings (changed term, mismatch, corrections, markers); c1d's lower row does not say whether its outcome is worse or only different; c6b's three columns hold different objects without explanation; c3d's two panels differ only in labels; z1's thumbnails do not visibly lead to the groups below them.
- **Open points from the maths check (left as drawn):** c5c's fields come from the rectified, adaptive-threshold run while its card shows only the two updates; r1's lateral arcs are all in the inhibition colour though the signed circuit has both signs; c2a/z1's last panel adds links not in the tangle; c4b's "largest parts first" is true of the drawing, the solver's statement is that larger eigenvalues settle faster; g1's brace is slightly misplaced.
- **Animations:** none; every slide is static.  The slides that would gain most:
  1. c6a: mismatch relaxing step by step.
  2. c6b: forward guesses, then corrections flowing back, row by row.
  3. r1 → r1b: the whitened cloud forming in place of "?".
  4. ik2: the arm settling while the error curve descends.
  5. c1d: tuning curves spreading out to cover the stimulus.
  6. c2a / z1: the tangle pruning into groups.
