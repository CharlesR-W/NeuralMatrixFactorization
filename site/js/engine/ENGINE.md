# The simulation engine (`site/js/engine/`)

The browser port of the lab's reference code (`nmf/`): the circuit with its three dials, the matching
factorization iterate, the readouts, and a stepper for animation. It reads the lab's manifest
(`data/presets.json`) and fixtures and nothing else. Maths and notation: `docs/MATH.md`; manifest schema and
parity protocol: `site/data/README.md`. Vanilla ES modules, no dependencies; the same files run under Node for
the tests.

```js
import * as E from "./engine/index.js";          // from a section module in site/js/
```

| file | contents |
|---|---|
| `index.js` | everything below, re-exported |
| `manifest.js` | `loadManifest`, datasets, fixtures, hero grid, warm transitions |
| `sim.js` | `createSim` (the stepper), `createReplay`, warm-init helpers |
| `circuit.js` | inference, plasticity, objective, Gram error (port of `nmf/circuit.py`) |
| `iterate.js` | the factorization iterate (port of `nmf/iterate.py`) |
| `readouts.js` | field, phase and spectrum readouts; the section 7 weight readouts (ports of `nmf/analysis.py`, `nmf/readout.py`) |
| `linalg.js`, `prng.js` | small dense linear algebra; mulberry32 streams bit-identical to `nmf/prng.py` |

**Matrices** are `Mat {r, c, a}` with `a` a row-major `Float64Array` (entry `(i, j)` is `a[i * c + j]`).
`heatmap({values: m.a, rows: m.r, cols: m.c})` takes them directly; `m.row(i)` is a view of row `i` (neuron
`i`'s field when `m` is `Y`), `m.toRows()` a nested array, `m.copy()` a copy. Vectors (`theta`) are
`Float64Array`s. Columns of `X` (d × T) and `Y` (k × T) are samples.

## 1. Loading

```js
const m = await E.loadManifest();                   // data/presets.json; cached datasets and fixtures
const ring = await m.dataset("ring");               // {X, d, T, theta, phi, total, v}
m.state("ring.shifted.nonneg.decay");               // the manifest entry (spec, rates, init, expected, theory, ...)
```

Datasets are read from `data/fixtures/dataset_*.json` (the README allows this; nothing is regenerated). Ring
datasets carry `theta` (stimulus angles), `phi` (input preferred angles) and `v = 1/total` (the constant-sum
vector, `v'x = 1`); rotation datasets carry `phase`. Every loader is cached on the manifest object, so share
one `m` per page (load it once, e.g. in the hero, and pass it on, or load it in each section: it is one fetch).

## 2. The hero grid

```js
const cell = m.heroCell({ matrix: "shifted", constraint: "nonneg", penalty: "decay" });
// {state: "ring.shifted.nonneg.decay", entry, status: "live", note: ""}    or    {state: null, reason: "..."}
const opts = m.heroOptions(current);   // {matrix: [{value, state, reason, status}], constraint: [...], penalty: [...]}
dial.setOptions(opts.penalty.map(o => ({ value: o.value, label: o.value, disabled: !o.state, reason: o.reason })));
m.heroDialsOf("ring.geometric.l1.decay");   // {matrix, constraint, penalty} or null (controls, Gaussian states)
```

`E.HERO_DIALS` lists the setting ids of the three dials. Only the 48 hero combinations are valid input.

## 3. A live run

```js
const sim = await E.createSim(m, "ring.shifted.nonneg.decay", { seed: 0 });   // mode "batch" (default) or "online"
const tr = ui.transport({
  watch: figureEl,
  onTick: speed => frameOf(sim.step(speed, { timeBudgetMs: 10 })),     // speed = steps per frame, time-capped
  onReset: () => frameOf(sim.reset()),
  onSeek: f => draw(f),
});
function frameOf(s) {   // copy what you keep: snapshots share the live arrays unless {copy: true}
  draw(s);
  return { t: s.n, W: s.W.a.slice(), M: s.M.a.slice(), Y: s.Y.a.slice(), J: s.J, done: s.reason !== "running",
           doneLabel: s.reason === "criterion" ? "converged (learning residual < 10⁻⁴)" : s.reason };
}
```

- `sim.step(n, {stopAtCriterion = true, stopAtEnd = true, timeBudgetMs})`: `n` batch steps (online: epochs);
  stops early at the criterion, at a failure, or when the time budget is used up. `sim.stepFor(ms)` = as many
  as fit in `ms` (at least one). `sim.runToCriterion(maxSteps)` runs synchronously. All return the snapshot.
- `sim.snapshot({copy, gram})` (also returned by every step):

| field | meaning |
|---|---|
| `n` | batch steps (online: completed epochs) since the start or since the warm switch; `samples`: online position within the epoch |
| `W, M, theta, Y` | current weights and their code `Y = infer(W, M, theta; X)` (live arrays; `copy: true` for copies) |
| `J` | reduced objective $J(Y)$ (MATH.md 2.1.1); at $p = 1$ the smooth part only, and `whitenViol` $= \|C_{yy}-\gamma I\|_F$ |
| `gramErr` | $\|(\gamma/\beta)K_\alpha - Y^\top Y\|_F / \|(\gamma/\beta)K_\alpha\|_F$ (`gram: false` skips it) |
| `learnRes`, `criterion`, `converged`, `firstCrossing` | learning residual (`conventions.learn_residual`), the manifest's criterion `1e-4` (`null` for the failing replay state), whether it is met, the step it was first met |
| `budget`, `overBudget` | `live_budget_steps` (online: certified epochs), and whether a batch run has passed it without converging |
| `inferRes`, `inferSweeps`, `inferOk`, `dormant` | inference residual (drive units), worst sweeps per column, residual < tolerance, units held at 0 |
| `reason` | `running`, `criterion` (batch, converged), `epochs` (online, certified number done), or a stop: `M_not_pd`, `nonfinite`, `infer_unconverged` (`error` has the message) |

- `sim.readouts()`: the manifest's recorded readouts for the current code: `J`, `gram_err`, and on the ring
  `n_live, spacing_cv, width_median/min/max, major_lobes_max, frac_negative, coverage`; on the rotation data
  `phase_lock_mean, decode_err_deg` (nonneg) or `phase_r2_mean` (signed); for signed codes `spectrum` (output
  variances, descending) and `M_eigs`. Compare `spectrum` with `m.state(id).theory.output_variance`.
- `sim.reset({seed})` returns to the state's own start. Other fields: `sim.spec`, `sim.rates`, `sim.entry`, `sim.X`,
  `sim.dataset`, `sim.mode`, `sim.seed`.
- **Gating.** Inference is exact (Cholesky, or coordinate descent with an exact active-set polish) to residual
  `1e-10` (`conventions.inference.recommended_browser_tol`; pass `inferTol` to change it); a column that does not
  converge within 1000 sweeps stops the run with `infer_unconverged` (never seen: the validated runs need at most
  21). A step that leaves $M$ indefinite stops with `M_not_pd`, as the reference does.

**Online mode** (`{mode: "online"}`, only where `entry.online` is certified, else `createSim` rejects): one
sample at a time in the reference's Fisher-Yates order, rates from `entry.online`; `step(n)` counts epochs and
stops at the certified number (`reason: "epochs"`); `stepFor(ms)` and `stepSamples(m)` may stop inside an epoch
(the trajectory is identical however it is chunked). `Y` and the readouts come from a frozen-weight batch
inference, as in the reference's trace. Say "online" on the page only with MATH.md 3.3's qualifiers.

## 4. Changing a dial: warm or reset

```js
const res = sim.switchTo(cell.state);       // {kind: "warm" | "reset", reason, snapshot}
if (res.kind === "warm") caption("kept W, M, θ (certified warm start)"); else caption("restarted: " + res.reason);
```

`switchTo` keeps `W, M, theta` only when `sim.canWarm(toId).ok`: the pair is one of the manifest's 21 certified
warm transitions, the run is in batch mode and has met its criterion (the manifest certifies switching only
from there). Anything else (mid-learning, online, uncertified pair) resets to the target's own initial condition
with the same seed; `n` restarts at 0 either way. If the target uses another dataset, load it and pass it:
`sim.switchTo(id, {dataset: await m.datasetOf(id)})` (always a reset).

Two states start warm by recipe (`init.kind = "warm"`: the sparse nonnegative states start from the dense
tiling at its criterion). `createSim` computes that start without blocking the page and caches it (about 0.6 s
of work on a throttled phone, spread over frames). A synchronous `reset()` or a resetting `switchTo()` onto
such a state computes it in one go unless it is cached: call `await E.prepareInit(m, id, seed)` first (e.g.
when the dial is hovered or the section is shown).

## 5. Replays

```js
if (m.state(id).status === "replay") {
  const rp = await E.createReplay(m, id);           // frames at ~50 log-spaced steps; rp.length, rp.steps
  const f = rp.frame(i);                            // {n, W, M, theta, Y, J, learnRes, gramErr, whitenViol, stored, last, finalReason}
  ui.transport({ replay: true, onTick: () => { const f = rp.frame(Math.min(++i, rp.length - 1)); draw(f);
    return { t: f.n, i, done: f.last, doneLabel: `stopped at step ${rp.finalStep} (${rp.finalReason})` }; }, ... });
}
```

`Y` is recomputed by inference from each frame's weights (`J` and `learnRes` recomputed too; the stored values
are in `f.stored`). `rp.indexAt(step)` finds the frame at or before a step. The one replay state
(`gauss.signed.whiten_rho1`) is a failure by design: label it a replay and show its note.

## 6. The factorization iterate (section 3)

```js
const sim = await E.createSim(m, "ring.shifted.nonneg.decay");
const it = E.iterateFromState(sim.state, sim.X, sim.spec, { s: 0.3 * 14.0, precond: "none" });   // plain step s = c η
// Y0 = infer(W0, M0, θ0; X); "ema" also takes P0 = M0, "ema_memory" also H0 = W0 X − θ0 1ᵀ − M0 Y0 (MATH.md 3.5)
function tick() { const a = sim.step(1, { stopAtCriterion: false }), b = it.step(1); draw(a, b); }   // x-axis: steps
```

- `precond`: `"none"` (plain proximal gradient), `"diag"`, `"full"` (signed), `"ema"` (running-average
  preconditioner, $p = 2$), `"ema_memory"` (with the subgradient memory; unit gains). At $p = 1$ the iterate is
  the gradient step plus polar projection onto $C_{yy} = \gamma I$ (signed only), whatever `precond` says.
- `it.step(n)`, `it.snapshot({gram})` → `{n, Y, J, gramErr, res, reason, P, whitenViol?}`, `it.reset()`.
  `res` $=\max|Y_n - Y_{n-1}|/s$ (label it "iterate residual", not the circuit's learning residual).
- The fitted plain step sizes are $s = c\eta$ with $c$ from MATH.md 3.4 (e.g. 2.19 gauss signed, 14.0 ring
  shifted nonneg, 8.2 predictive nonneg), fitted at $\rho = 1$; show them as fitted, with the misfit. With
  matched rates and unit gains, `"ema_memory"` with `s = etaP = η` reproduces the batch circuit exactly
  (MATH.md 3.2.1; the tests check it to 1e-7), and for signed codes so does `"ema"`.

## 7. Readouts (`E.readouts`)

Every function names its inputs; none uses the data `X` unless stated.

```js
const R = E.readouts, { W, M, theta, Y } = sim.snapshot();
R.fieldStats(Y, ring.theta);          // per unit: live, centre, peak, width (deg), lobes, majorLobes; nLive, spacingCV, widthMedian, coverage, ...
R.outputSpectrum(Y);                  // eigenvalues of <yy'>, descending
R.phaseLock(Y, D.phase); R.phaseDecodeError(Y, D.phase); R.phaseR2(Y, D.phase);
```

Section 7, exact readouts (MATH.md 7.1-7.2). Each holds only in its stated domain; the first five are
for the **signed, unshifted** circuit (α = 0, θ = 0: MATH.md 7.1) and, except `filters`, only at a fixed point
of the W rule. Do not show them for the shifted signed state (there $y = M^{-1}(Wx - \theta)$ and the
covariance identities fail by ~50% at the criterion) or for constrained codes.

| function | returns | inputs |
|---|---|---|
| `filters(W, M)` | $F = M^{-1}W$: $y = Fx$ for signed codes with θ = 0 in any state (with a shift, $F$ is only the linear part of $y = M^{-1}(Wx-\theta)$) | W, M |
| `outputCov(W, M, beta)` | $C_{yy} = \beta WW^\top M^{-1}$ (signed, α = 0, fixed point of the W rule) | W, M, β |
| `retainedCov(W, M, beta)` | $P_WCP_W = \beta W^\top(WW^\top)^{-1}MW$ (same, W of full row rank) | W, M, β |
| `commutator(W, M)` | $\|[WW^\top, M]\|/(\|WW^\top\|\|M\|)$: zero at such fixed points, so nonzero certifies "not one" | W, M |
| `spectralPairs(W, M)` | `{mu, omega}`: eig $M$ (desc.) and $WW^\top$ in $M$'s eigenbasis (input to `estimateP`) | W, M |
| `kktGap(W, M, spec)` | $D = \beta WW^\top - g(M)M$ (diagonal: $\theta_a\bar y_a$, …) | W, M, β, γ, p |
| `meanRateFromTheta(theta, spec)` | $\bar y = \beta\theta/\alpha$ | θ, α, β |
| `meanRateFromCode(W, v, spec)` | $\bar y = \beta Wv$ (constant-sum code) | W, v, β |
| `lifetimeSparseness(theta, M, spec)` | $\bar y_a^2/\langle y_a^2\rangle$ ($p = 2$, α > 0) | θ, M, α, β, γ |
| `wRowCentre(W, phi)` | circular mean of each W row (a mean, not the peak) and resultant | W, φ |
| `fieldCentre(Y, theta)` | each field's response-weighted circular mean and its peak angle | Y, stimulus angles |
| `coactivation(M)` | $M_{ab}/\sqrt{M_{aa}M_{bb}}$ | M |
| `signNormalise(W, M, Y?)` | `{W: SW, M: SMS, Y: SY, signs}`, $S = \mathrm{diag}(\mathrm{sign}\,\bar y)$, for single-sign l1 units | W, M (Y optional) |
| `frozenFields(W, M, theta, spec, probes)` | responses to probe stimuli with frozen weights (needs the bias θ) | W, M, θ, ψ, λ, probes |

Conditional estimates (MATH.md 7.3; state the family and the identifiability condition next to them):

| function | assumed family | identifiable iff |
|---|---|---|
| `estimateP(W, M, {beta, gamma})` → `{p, perMode, identifiable}` | signed, α = 0, gains known | some $\mu_i \ne 1$ |
| `estimateP(W, M, {beta})` → `{p, logGain, identifiable}` | same, gain ratio free (line fit) | ≥ 2 distinct eigenvalues of $M$ |
| `estimateAlpha(W, theta, v)` (per unit) | adaptive threshold, constant-sum code | $(Wv)_a \ne 0$ |
| `estimateLam(W, M, theta, spec, ybar)` (per unit) | nonneg_l1, p known | $\bar y_a > 0$ |

Lower level (`E.circuit`): `solveActivity(M, U, spec, {Y0, tol})`, `infer(state, X, spec)`, `fICurve(q, m_aa, spec)`
(the f-I curve of MATH.md 2.2.1, for the coordinate-response widget), `objective`, `gramError`, `targetGram`
($(\gamma/\beta)K_\alpha$), `responseGram` ($Y^\top Y$), `optimalSynapses`, `learnResidual`, `whiteningViolation`,
`initState`, `makeSpec`. `E.linalg`: `eigh`, `cholesky`, `solve`, `matPow`, `matmul`, ….

## 8. Performance (measured 2026-11-26)

Headless Chrome on this VPS with 4× CPU throttling (`Emulation.setCPUThrottlingRate`), each live state from
its slowest validation seed, a `requestAnimationFrame` loop calling `sim.stepFor(budget)` plus a snapshot per
frame. Frames stayed at 60 per second. Script: `node tests/js/perf_chrome.mjs [--frame-ms 8]`.

| states | ms per batch step (throttled) | steps to criterion (slowest seed) | wall time to criterion, 8 ms / 12 ms per frame |
|---|---|---|---|
| ring signed (decay, p = 1.5, shifted) | 0.6-0.9 | 215-234 | 0.3 s / 0.2 s |
| ring signed p = 3 | 0.75 | 872 | 1.3 s / 0.8 s |
| ring whitening | 0.63 | 1963 | 2.5 s / 1.6 s |
| ring nonneg (geometric, shifted) | 0.8-1.0 | 200-608 | 0.3-1.2 s / 0.2-0.9 s |
| ring l1 | 0.9 | 2099 | 4.1 s / 2.8 s |
| ring nonneg_l1 (from the warm start) | 0.9-1.1 | 24-26 | < 0.05 s (plus 0.2-0.9 s to compute the warm start, non-blocking) |
| rotation predictive / shuffled / increments, nonneg (T = 400) | 1.6-1.8 | 865-1823 | 3.1-5.7 s / 2.1-4.0 s |
| rotation predictive signed (k = 2) | 0.3 | 226 | 0.1 s |
| gauss p-family (9 states) | 0.65-0.95 | 316-346 | 0.4-0.5 s / 0.3 s |

Online, per epoch (throttled): 4-13 ms on the ring and the rotation data, 4-9 ms for the Gaussian states at
p = 1, 2, and 23 ms at p = 3 (the matrix power is recomputed for each of the 400 samples), so the certified runs
(300, 200 or 100 epochs) take 0.4-4 s of engine time; `stepFor` splits epochs across frames.

**Recommendation.** Time-cap the engine per frame rather than fixing a step count: `sim.step(speed,
{timeBudgetMs: 8})` (or `sim.stepFor(8)`) leaves half a 60 Hz frame for drawing on a phone; on a desktop
(about 4× faster) the speed setting is what limits it. With the transport's default speeds `[1, 4, 16]`,
×16 is capped by the budget on a phone (about 5-13 steps per frame) and reaches every criterion within the
times above; ×1 is a slow-motion view (2099 steps take 35 s). Redraw heavy linked views (T × T Gram heatmaps)
every few frames, as DESIGN.md section 9 says; the snapshot's Gram error costs O(kdT), not O(T²).

## 9. Tests

`OPENBLAS_NUM_THREADS=1 uv run pytest -q tests/js` (also part of the full `uv run pytest`) runs every engine
test under Node, after writing a reference from `nmf/` for what the fixtures do not hold; it fails if Node is
missing. `node --test tests/js/*.test.mjs` runs the same tests except that comparison. They check, against
the fixtures: the PRNG bit for bit; inference for every constraint; every state's init recipe, batch
checkpoints 1-100 to relative 1e-6 (observed ~1e-9, the fixtures' 10-digit rounding) and its J trace; online
epochs 1-5; replay frames; README rule 5 and the budget for every live state and every seed 0-4 (the first
crossing of the criterion falls on the reference's step in all 115 runs); all 21 warm transitions; the
iterate for every preconditioner; every readout above at each fixture's final state.

## 10. Where the engine differs from `nmf/` (none changes a result)

- Constrained inference solves column by column and, from a warm start, first tries the exact solve on the
  warm start's active pattern; the reference sweeps first. The optimum is unique, so the codes agree to the
  tolerance (and the trajectories to ~1e-9).
- The browser's inference tolerance is 1e-10 (the manifest's recommendation; fixtures use 1e-12) and the sweep
  cap 1000 per column (reference 20000 per solve), with the `infer_unconverged` stop.
- Online `Y` (display only) is warm-started from the previous display code rather than from 0: same optimum.
- `iterate.snapshot().res` is attributed to the step that produced `Y_n` (the reference's trace attributes the
  same number to step n − 1).
