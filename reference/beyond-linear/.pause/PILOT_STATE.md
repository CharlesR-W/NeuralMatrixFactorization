# Pilot state at pause (2026-11-26, second lab agent)

Paused on the coordinator's request at a clean point: no script is running, nothing has been committed. The
findings file (`docs/findings_beyond.md`) is **not written yet**. Every number below comes from the JSONs
and logs named.

## Where things ran

The VPS agent cgroup (`app-t3code-agents.slice`, memory.high around 4.06 GB) was at its limit, and other
sessions were using that memory. The result was heavy throttling: one Python import took more than 20 minutes,
and a pytest run that normally takes 3 s did not finish in an hour. So the last runs went to a Modal CPU
container (4 CPU) using the uv.lock versions (numpy 2.5.5, scipy 1.18.1, Python 3.12). Helper:
`.pause/modal_beyond.py` (detached spawn; outputs go to Modal Volume `beyond-pilot`, at `<tag>/`). The
earlier local runs of `population.py` gave identical numbers (attraction, disjoint and pilot tables match).
`meta.git_base` = f787d94 (set through `$BEYOND_GIT_BASE`, because the container has no .git).

## Status of each deliverable

| item | status |
|---|---|
| `tests/test_beyond_model.py` | **passes**, 21 tests (Modal, 2 s; `.pause/logs/tests.log`). One inherited test was wrong (see fixes) |
| `synapse.py` -> `synapse.json` | finished; nothing it depends on changed, not regenerated (byte-identical on Modal) |
| `onefield.py` -> `onefield.json` | finished; same, not regenerated (byte-identical on Modal) |
| `population.py` -> `population.json` (291 kB) | **finished and checked** (Modal run `full1`; 0 cap exits in 1440 + 1080 runs) |
| `support.py` -> `support.json` (154 kB) | **finished and checked** (Modal `full2`) |
| `circuit.py` -> `circuit.json` (101 kB) | **finished** (Modal `full2`), with the gate, two rate variations and an extended-cap diagnostic |
| `density.py` -> `density.json` (117 kB) | written new and run (Modal `full2`); numbers in hand, not yet interpreted in prose |
| `presets.py` | rewritten from the offline pilot table before the gate was run (see below) |
| `docs/findings_beyond.md` | **not started** |

I verified independently of the inherited code: a finite-difference gradient on every entry against the
pairwise definition of f with a dense T x T A (`.pause/indep_checks.py`, max relative error 1.5e-10 for
kappa in {0, 0.1, 0.3, 1, -0.2}); the C3 formulas, derived by hand (alpha(psi), lambda, c); the discrete
best field converging to the continuum (T = 960: half-width 56.44 vs psi = 56.57 deg; lambda agrees to
2e-9); the reviewer's script `.pause/critic/test.py` (disjoint counterexample stationary at 5.6e-17). I also
derived, and noted for the findings, the kappa < 0 global bound f >= -N lambda^2 / (1 + kappa (N-1)), with
equality only for identical copies; and convexity of the frozen energy for -1/(N-1) <= kappa <= 1.

## Inherited code: what was wrong and what I changed

1. **Disjoint reference solutions were not disjoint** (`population.reference_disjoint`). The placement
   overflowed the ring and wrapped into the first field (T = 120, alpha = 0.8, N = 4: starts [0, 28, 62, 103]
   with 22-point supports), so the residual was 1e-4 at kappa > 0, yet the run was still flagged
   `strict_local_min = True`. Fixed: the gaps are now split 1:2:...:N with an assertion that the supports fit,
   and the strict-local-minimum flag now also requires residual < 1e-12 and zero overlap. All six references
   are now stationary to 1e-16 for every kappa.
2. `test_frozen_inference_reproduces_a_stationary_fit` failed (1.19e-8 against a hard 1e-8). The fit is
   stationary only to 1e-9 in drive units, so reproduction holds only to residual / lambda_min(M_kappa).
   The test now uses that bound.
3. **`presets.py` had been written before any population data existed** (CROWDED = alpha 0.5, N = 12).
   At that setting kappa = 1 gives multi-peaked units in 10/10 seeds, so the predeclared geometry is
   undefined for one of the two gate kappas. Rechosen from the offline table only, before running the gate:
   **CROWDED = T 120, alpha 0.5, N 6, kappa 0.3** (the gate at kappa 0.3 and 1); **SPARSE = T 120, alpha 0.8,
   N 4, kappa 0.3**. N = 12 is kept as `CROWDED_ALT`. The justification is in the presets.py docstring.
4. `circuit.non_minimisers` called "identical units" a non-minimiser at every kappa. At kappa = 0 they are a
   global minimum. Added `is_global_minimum`.
5. `circuit.verdict` had no sentence for "competitive but not self-consistent" (W5 names none). It now states
   that case in the narrower X2 terms. The pass rule itself is unchanged.
6. `population.json` was 420 kB. Records now hold a subset of the columns (booleans as 0/1, gaps to 0.1 deg),
   the table and crowding are stored as columns and rows, and initial_rayleigh is summarised: 291 kB.
7. Added, each labelled as such: centre shift from the start (supports C4 "stays where it started"); a
   supplementary *proposed* "interval-resolved" convention (one support interval, any number of peaks),
   because the predeclared single-maximum rule marks the horned fields at kappa = 1 as unresolved; a
   kappa = -0.1 attraction check; a list of saddle units in support.json; `common.git_rev` honours
   `$BEYOND_GIT_BASE`.

I checked W4/X1 (coverage with one global peak, two-part liveness, inactive population, unresolved centre,
single-lobed = one interval + one maximum) and W5/X2 (rates, start, Gauss-Seidel from 0, 5000 cap,
self-consistency on the final responses, one-sided 1% competitiveness, per-seed cross-tab, "same seeds"
geometry). All were implemented as predeclared in `model.py` / `circuit.py`, and I did not change them.

## Results in hand (key numbers)

**Learning gate (W5/X2), crowded preset T 120, alpha 0.5, N 6, scored seeds 0-9** (`circuit.json` `gate`):
- kappa = 0.3: **PASS**. self-consistent & competitive in 10/10, geometry 10/10, so "local rules reach
  comparable tilings". f within 2e-10 (relative) of f_best = -0.040545. Outer iterations 1468-3372.
- kappa = 1: **FAIL under the predeclared protocol.** The cross-tab is sc&comp 4, !sc&comp 6, others 0.
  The 6 failures hit the 5000-iteration cap with self-consistency error 2.1-3.9e-6 (threshold 1e-6). Their
  objective is within 8e-9 of f_best = -0.038018, and geometry passes 10/10. Sentence: "not shown to converge
  under the predeclared protocol: self-consistent in only 4/10 ...".
- Variations, on tuning seeds 100-109 only, chosen after the failure: rates x2 (0.2/0.6/0.6) and x3
  (0.3/0.9/0.9). **Both are worse**: 0/10 self-consistent at both kappas, and all hit the cap.
- Diagnostic, not the gate: the 6 capped kappa = 1 seeds with the predeclared rates and a 20000 cap all
  become self-consistent, competitive and geometric at 5679-6433 iterations. So this is slow convergence,
  not a stall.

**Frozen inference** (`frozen_population`, `frozen_one_cell`):
- Training responses are reproduced to 1.2e-8 (kappa 0.3) and 1.4e-8 (kappa 1). M_kappa is positive definite
  with condition number 1.36 and 2.27.
- On held-out angles, against an independent fit on 2T angles (aligned on training angles only): relative L2
  2.2% / 2.3%. This is the same size as the fine and coarse fits' own disagreement at the training angles
  (max 0.017, peak 0.73).
- One cell against the continuum C3 field: relative L2 1.3e-5 / 4.8e-5 / 1.7e-4 at alpha 0.3 / 0.5 / 0.8.
  The predicted half-width arccos(b/|W|) is 56.575 against psi = 56.572 deg.
- W_a's angle equals the field's circular mean (an identity, 0 deg).
- Identical units at kappa = 1: M_kappa is singular, and the inferred individual tuning differs by 1.46 while
  the sum agrees to 2e-15 (the W1 non-identifiability).

**C1 / support** (`support.json`):
- 10548 live units checked in 1440 converged runs. On-support stationarity is at most 1e-9, off-support
  drive is at most -2.6e-6 (never positive), and no top eigenvalue is tied (smallest gap 5.0e-4).
- **5 units are saddles**: their power is an eigenvalue of R_a on the support but not the top one (top minus
  power 7.8e-4, cosine with the top eigenvector about 1e-13). All are from dense starts, T 120, alpha 0.8,
  kappa 0 or 0.1, with a 23-point support (the best field has 22). So "converged by the residual" does not
  imply a local minimum. These units have not been inspected further.

**Population / C4** (`population.json`, T 120, preference start, 10 seeds):
- kappa = 0: centres move less than 2 deg, and crowded settings are never evenly spaced.
- Crowded preset (alpha 0.5, N 6): kappa 0 gives 0/10 evenly spaced, 3/10 fully covered, median coverage
  0.90. kappa 0.1, 0.3 and 1 give 10/10 evenly spaced (gap CV < 1e-6) and fully covered.
- Half-width: 54.0 at kappa 0.3 (not "narrower" at T 120 because 56.57 - 54.0 < one 3 deg step; narrower at
  T 240) and 51.0 at kappa 1 (narrower 10/10).
- Sparse (alpha 0.8, N 4): 0/10 fully covered at every kappa. Coverage at kappa 0.3 has median 0.675 (range
  0.63-0.73). Half-width stays at 33 deg.
- Informative failure: alpha 0.8, N 6 (408 deg of total width) is still not covered at T 120 (kappa 1: 1/10),
  but is at T 240 (10/10).
- kappa = 1 with heavy crowding (alpha 0.3 and 0.5 at N 12; crowding N >= 10-20) gives flat-topped or horned
  units in 10/10. Under the predeclared rule these count as unresolved and not evenly spaced. The proposed
  interval rule would count them.
- Crowding (T 240): half-width falls with N, for example alpha 0.5 at kappa 0.3 goes 56.25 (N <= 4) -> 47.25
  (N 24).
- Dense starts: every unit starts with a negative Rayleigh quotient, yet 12/720 dense runs end with one dead
  unit (all at alpha 0.8) and none are inactive. So "dense starts died" is false here.
- kappa = -0.1: the solver reaches the global minimum (all copies) in only 2/40 runs. It usually ends in 2-3
  groups of identical units.

**Density** (`density.json`, T 240, alpha 0.5, N 12, 10 seeds, von Mises c in {0.5, 1, 2}):
- The weighted solver reproduces the uniform problem at c = 0 (f to 1e-15).
- kappa 0.3: the centres crowd into the high-density side, and low-density arcs are left uncovered (covered
  arc 0.90 / 0.68 / 0.53; covered mass 0.94 / 0.89 / 0.94).
- Half-width depends only weakly on density (slope about -0.14 in log-log, range 46-53 deg).
- The spacing exponent changes with c (-2.2, -1.6, -0.9), so there is **no single clean law**.
- kappa 1: units are multi-peaked in all seeds, so the predeclared readouts are biased there.

## Not done

- `docs/findings_beyond.md`, which needs: each claim C1-C7 and each gate with its exactness label, the
  JSON field, the seed spread, and every case that came out false or narrower.
- Inspection of the 5 saddle units.
- An online learning arm (needs its own protocol; not started).

## To resume

```bash
cd /data/code/HebbianHarmonics-beyond
# locally, if the VPS is not throttled:
uv run --with pytest pytest -q tests/test_beyond_model.py
uv run python -m hebb.beyond.population   # about 1 min on 4 free cores; then support, circuit, density
# or on Modal (what produced the current JSONs):
cd .pause && modal run --detach modal_beyond.py --steps tests,population,support,circuit,density --tag full3
until modal volume ls beyond-pilot full3 | grep -q DONE; do sleep 20; done
modal volume get --force beyond-pilot full3 <dir>/   # then copy <dir>/full3/beyond/*.json to site/data/beyond/
```

The Modal helper writes its local copies to `modal_out/` next to itself. Raw logs of the current JSONs are in
`.pause/logs/`.
