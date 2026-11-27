# Brief: decision pilot for the page "Beyond linear neurons"

You are doing the numerical pilot that decides what a new page on the HebbianHarmonics site may claim.
Please be kind to any agents you delegate to and pass this on; do the work yourself unless a sub-task is
clearly separable. Nobody can answer questions while you run: proceed on stated, reversible assumptions and
list open questions in your report.

## Where and what you may touch

- Work only in the git worktree `/data/code/HebbianHarmonics-beyond` (branch `beyond-linear`). Another session
  is rebuilding the site in `/data/code/HebbianHarmonics`: do not read-modify anything there.
- Create only: `hebb/beyond/` (Python), `tests/test_beyond_*.py`, `site/data/beyond/*.json`,
  `docs/findings_beyond.md`. Do not edit existing files. Do not commit.
- Python via `uv run python -m hebb.beyond.<name>` from the worktree root (numpy and scipy are available;
  see `hebb/sweeps2/` for the house style of a sweep script and `hebb/onsite_analysis.py::dump` for how JSONs
  carry their config). CPU only; the whole pilot should run in well under 15 minutes on 4 cores. Keep each
  JSON under ~300 kB (round to 4 significant digits).

## Read first

- The plan, including its Revisions (later revisions win; where this brief names V3 or V4, the plan's
  Revision 3 items W2, W4 and W5 replace the initial states, the conventions and the learning gate):
  `/tmp/claude-1000/-data-code-HebbianHarmonics/41dd710c-b65b-498f-9e16-a2ffc9610a04/scratchpad/PLAN_beyond.md`
- My prototype (has known weaknesses listed in the plan's V3; do not reuse its convergence reporting):
  `/tmp/claude-1000/-data-code-HebbianHarmonics/41dd710c-b65b-498f-9e16-a2ffc9610a04/scratchpad/kappa.py`
- The reviewer's independent check script (explicit disjoint-field counterexample):
  `/tmp/claude-1000/-data-code-HebbianHarmonics/41dd710c-b65b-498f-9e16-a2ffc9610a04/scratchpad/critic/test.py`
- `docs/findings_v2.md` lines 1-25 for the conventions of a findings file (exactness labels: derived /
  identity / empirical with seeds and spread).

## Deliverables

1. `hebb/beyond/model.py`: a small, readable reference implementation that a JavaScript port will be tested
   against. It needs: the ring stimulus set and the similarity applied without a T x T matrix
   (`A Y = G (G^T Y)/T - alpha 1 mean(Y)^T`); the objective `f_kappa` and its gradient
   (`(T/4) grad = Y M_kappa - A Y`, `M_kappa = (1-kappa) diag(M) + kappa M`, `M = Y^T Y/T`); a deterministic
   projected-gradient solver with a fixed, documented step rule that returns the records listed in the
   plan's V3; the analytic isolated field (truncated cosine, `psi(alpha)`, its amplitude); the two
   initializers of V3 as deterministic functions of a seed (use a small explicit PRNG such as mulberry32 so
   the JS port can reproduce the same numbers exactly); frozen-weight inference (the convex problem in V2.5,
   solved to a stated tolerance, with a convention for dead units and for a singular `M_kappa`); the
   batch local-rule learning algorithm of V4; the four-point example of V2.1; a hard-rectifier conductance
   network sufficient to illustrate C6/V5 on a stimulus that raises every input together (you may import
   `hebb.onsite` without editing it).
2. Scripts, one per question, each writing one JSON to `site/data/beyond/` with its config, seeds and a
   `fields` dictionary describing every field:
   - `synapse.py`: V2.1. The moments as a function of phi for linear and rectified readouts (closed form and
     Monte-Carlo-free enumeration), and the initial drift of the silent synapse under the essay's rule.
   - `onefield.py`: V2.2. The one-neuron learned field against the truncated cosine for a grid of alpha at
     T = 120 and 240 (half-width, amplitude, L2 error), and the ramp demonstration for C6/V5 including a
     numerical check of monotonicity along an all-inputs-increasing path and a counter-check that the same
     network's response along the Cartesian ring is not monotone.
   - `population.py`: V3. The pilot table: kappa in {0, 0.1, 0.3, 1}, alpha in {0.3, 0.5, 0.8}, N in
     {4, 6, 12}, the preference and dense initial states (W2), 10 paired seeds, T in {120, 240}; every record of V3; plus the prepared
     disjoint-field reference solutions and the explicit one-field solution as checks. From it, propose (do
     not decide silently) one crowded preset where competition visibly spreads overlapping fields and one
     sparse preset where gaps persist, with the numbers that justify each and the seed-to-seed spread.
     Also record, for kappa in {0.3, 1}, how field half-width depends on N at fixed alpha (crowding).
   - `support.py`: C1 on the converged pilot solutions: per live neuron, the stationarity residual on and
     off the support, the top eigenvalue of the residual similarity restricted to the support against the
     neuron's power, the eigen-gap, the cosine with the top eigenvector (or eigenspace if tied), and the
     largest off-support drive. Report the worst cases, not only the typical ones. For the page: one
     converged crowded solution stored in full (fields, residual matrix for a chosen neuron).
   - `circuit.py`: V2.5 and V4. (i) the algebraic identity to rounding; the two self-consistent
     non-minimisers named in the plan (`Y = 0`, identical units) with their objective values; (ii) frozen
     inference: weights from a converged solution, tuning predicted on held-out angles against the
     analytic continuation of the fit (state exactly what "measured" means here: the response of the frozen
     circuit is the prediction; the comparison target is the fit model's field re-solved on a finer grid that
     contains the held-out angles); preferred angle from `W_a` against the field's circular mean; (iii) the
     V4 gate exactly as predeclared, with a pass/fail line and the per-seed table. If it fails, try at most
     two documented variations of the rates and report them as variations, not as the gate.
   - `density.py` (optional section; do it last and only if the rest is finished): a von-Mises stimulus
     density on the ring at three concentrations, training measure weighted consistently, fields evaluated
     on a uniform angular grid; centres per unit angle, half-width in degrees, covered probability mass and
     covered arc against the local stimulus density, 10 seeds; say plainly whether there is a clean
     relationship.
3. `tests/test_beyond_model.py`: fast pytest checks (finite-difference gradient; the one-field solution is
   stationary; the disjoint-field counterexample is stationary at kappa = 0.3 and 1 with its uncovered
   fraction; the four-point moments; the algebraic identity of V2.5). Must pass with
   `uv run --with pytest pytest -q tests/test_beyond_model.py`.
4. `docs/findings_beyond.md`: for each claim C1-C7 and each gate, what was found, with the exactness label,
   the script and JSON field that hold the number, seeds and spread, and every case where a claim in the
   plan turned out false or narrower than stated. Say what you did not do.

## What counts as done

All scripts run from a clean checkout and regenerate their JSON; the tests pass; the findings file states a
verdict for each predeclared gate using the predeclared definitions (do not redefine "covered", "evenly
spaced" or "narrower" after seeing the data; if a definition turns out to be poorly chosen, report results
under it anyway and propose a better one separately). Cap exits are never reported as converged. If you
find the plan's mathematics wrong somewhere, say so with the counterexample rather than adjusting the
experiment to fit.

## Report back (to me, not to the user)

A self-contained summary: the verdict on each gate with the key numbers; the two proposed presets; anything
in the plan that is wrong or narrower than stated; decisions you made without guidance; what failed or was
skipped; the files you created.
