// The stepper: one live run of a manifest state (batch or certified online), suited to animation,
// and the replay player for states shipped as replays. See ENGINE.md.

import { Mat, cholesky, cholSolveVec } from "./linalg.js";
import {
  makeSpec, initState, copyState, stateFromJSON, infer, moments, plasticityTerms, learnResidualFromTerms,
  applyUpdate, mIsBroken, objectiveFromMoments, whiteningViolation, gramError, gramContext, gTarget, solveActivity,
  BROWSER_INFER_TOL,
} from "./circuit.js";
import { Rng, STREAM_ORDER } from "./prng.js";
import { codeReadouts } from "./readouts.js";

const now = () => (globalThis.performance ? performance.now() : Date.now());
const TERMINAL = new Set(["M_not_pd", "nonfinite", "infer_unconverged"]);
// Coordinate-descent sweep cap per column in the browser (the validated runs need at most 21 from a
// warm start; the reference's cap is 20000). Hitting it stops the run with reason "infer_unconverged".
export const BROWSER_MAX_SWEEPS = 1000;

function ratesOf(entry, mode) {
  const r = entry.rates;
  if (mode === "batch") return { ...r };
  const eta = entry.online.eta;
  return { eta_W: eta, eta_M: eta * r.eta_M / r.eta_W, eta_theta: eta * r.eta_theta / r.eta_W };
}

// Weights of `srcId` at the first batch step where it meets its browser criterion, run from its own
// random init with this seed: the start of a warm-init state (README `init.kind = warm`). Cached on the
// manifest per (source, seed, tolerance). The async form yields to the event loop every ~sliceMs so a
// page stays responsive while it runs (a few hundred steps; about 0.6 s on a throttled phone).
const endpointKey = (srcId, seed, tol) => `${srcId}|${seed}|${tol}`;

function endpointCache(manifest) {
  return manifest._endpoints || (manifest._endpoints = new Map());
}

function sourceSim(manifest, srcId, seed, dataset, inferTol) {
  const src = manifest.state(srcId);
  if (src.init.kind !== "random") throw new Error(`warm source ${srcId} must have a random init`);
  return new Sim(manifest, src, dataset, { seed, mode: "batch", inferTol });
}

function finishEndpoint(sim, srcId, seed) {
  if (!sim.converged) throw new Error(`warm source ${srcId} seed ${seed} did not meet its criterion (${sim.reason})`);
  return copyState(sim.state);
}

export function sourceEndpoint(manifest, srcId, seed, dataset, { inferTol = BROWSER_INFER_TOL } = {}) {
  const key = endpointKey(srcId, seed, inferTol), cache = endpointCache(manifest);
  if (!cache.has(key)) {
    const sim = sourceSim(manifest, srcId, seed, dataset, inferTol);
    sim.runToCriterion(manifest.state(srcId).batch.max_steps);
    cache.set(key, finishEndpoint(sim, srcId, seed));
  }
  return copyState(cache.get(key));
}

export async function sourceEndpointAsync(manifest, srcId, seed, dataset, { inferTol = BROWSER_INFER_TOL, sliceMs = 8 } = {}) {
  const key = endpointKey(srcId, seed, inferTol), cache = endpointCache(manifest);
  if (!cache.has(key)) {
    const sim = sourceSim(manifest, srcId, seed, dataset, inferTol);
    const cap = manifest.state(srcId).batch.max_steps;
    while (!sim.converged && sim.n < cap && !TERMINAL.has(sim.reason)) {
      sim.step(Infinity, { timeBudgetMs: sliceMs });
      await new Promise(r => setTimeout(r, 0));
    }
    cache.set(key, finishEndpoint(sim, srcId, seed));
  }
  return copyState(cache.get(key));
}

// Computes (asynchronously, without blocking a page) and caches whatever a later synchronous
// reset / switchTo onto state `id` with this seed needs: the warm source's endpoint for warm-init states.
export async function prepareInit(manifest, id, seed = 0, { inferTol = BROWSER_INFER_TOL } = {}) {
  const e = manifest.state(id);
  if (e.init.kind !== "warm") return;
  await sourceEndpointAsync(manifest, e.init.source, seed, await manifest.dataset(e.dataset), { inferTol });
}

export class Sim {
  // Prefer createSim(manifest, id, opts). opts: seed (0), mode ("batch" | "online"), inferTol (1e-10),
  // init ({W, M, theta} as Mats / nested arrays, overriding the state's recipe), force (allow a replay
  // or failing state to be run live, for tests).
  constructor(manifest, entry, dataset, opts = {}) {
    this.manifest = manifest;
    this.dataset = dataset;
    this.X = dataset.X;
    this.inferTol = opts.inferTol ?? BROWSER_INFER_TOL;
    this.maxSweeps = opts.maxSweeps ?? BROWSER_MAX_SWEEPS;
    this.mode = opts.mode || "batch";
    this.seed = opts.seed ?? 0;
    this._setEntry(entry, opts.force);
    this.reset({ init: opts.init });
  }

  _setEntry(entry, force = false) {
    if (entry.status !== "live" && !force) throw new Error(`${entry.id} is a ${entry.status} state: use createReplay`);
    if (this.mode === "online" && !entry.online) throw new Error(`${entry.id}: online learning is not certified`);
    if (entry.dataset !== this.dataset.name) throw new Error(`${entry.id} needs dataset ${entry.dataset}`);
    this.entry = entry;
    this.id = entry.id;
    this.spec = makeSpec(entry.spec);
    this.rates = ratesOf(entry, this.mode);
    this.criterion = entry.criterion.learn_res ?? null;   // null for expect_failure states
    this.budget = this.mode === "batch" ? entry.live_budget_steps : entry.online.epochs;
    this._gctx = gramContext(this.X, this.spec);
  }

  // Back to the state's own initial condition (random recipe for this seed, or the warm source's
  // endpoint), or to an explicit init. Returns the snapshot.
  reset({ seed = this.seed, init = null } = {}) {
    this.seed = seed;
    const e = this.entry;
    if (init) {
      this.state = init.W instanceof Mat ? copyState({ ...init, theta: Float64Array.from(init.theta) }) : stateFromJSON(init);
    } else if (e.init.kind === "random") {
      this.state = initState(e.k, this.X.r, seed, { w_scale: e.init.w_scale, m0: e.init.m0 });
    } else {
      this.state = sourceEndpoint(this.manifest, e.init.source, seed, this.dataset, { inferTol: this.inferTol });
    }
    this.n = 0;                 // batch steps, or online epochs, since the start
    this.samples = 0;           // online: updates within the current epoch
    this.firstCrossing = null;  // step at which learn_res first fell below the criterion
    this.reason = "running";
    this.error = null;
    this._order = this.mode === "online" ? new Rng(seed, STREAM_ORDER) : null;
    this._perm = null;
    this._refresh(null);
    if (this.criterion !== null && this.lr < this.criterion) this.firstCrossing = 0;
    return this.snapshot();
  }

  // Y = infer(current weights), then moments, plasticity terms and the learning residual.
  _refresh(Y0) {
    this._snap = null;
    try {
      const r = infer(this.state, this.X, this.spec, { Y0, tol: this.inferTol, maxSweeps: this.maxSweeps });
      this.Y = r.Y; this.inferRes = r.residual; this.inferSweeps = r.sweeps; this.dormant = r.dormant;
      this.mom = moments(this.Y, this.X);
      this.terms = plasticityTerms(this.state, this.mom, this.spec);
      this.lr = learnResidualFromTerms(this.state, this.terms, this.spec);
    } catch (err) {
      this.reason = "M_not_pd";
      this.error = String(err.message || err);
      this.lr = NaN;
      return false;
    }
    if (!Number.isFinite(this.lr)) { this.reason = "nonfinite"; return false; }
    if (!(this.inferRes < this.inferTol)) { this.reason = "infer_unconverged"; return false; }
    return true;
  }

  get converged() { return this.criterion !== null && this.lr < this.criterion; }
  get done() { return TERMINAL.has(this.reason) || this.reason === "criterion" || this.reason === "epochs"; }

  // ------------------------------------------------------------------- batch
  _batchStep() {
    applyUpdate(this.state, this.terms, this.rates);
    if (mIsBroken(this.state.M, this.spec)) { this.reason = "M_not_pd"; this.n++; return false; }
    this.n++;
    if (!this._refresh(this.Y)) return false;
    if (this.firstCrossing === null && this.converged) this.firstCrossing = this.n;
    return true;
  }

  // ------------------------------------------------------------------- online
  _onlineSample() {
    const { W, M, theta } = this.state, X = this.X, spec = this.spec, k = W.r, d = W.c, T = X.c;
    if (this.samples === 0) this._perm = this._order.permutation(T);
    const t = this._perm[this.samples];
    const x = new Float64Array(d), u = new Float64Array(k);
    for (let i = 0; i < d; i++) x[i] = X.a[i * T + t];
    for (let a = 0; a < k; a++) {
      let s = -theta[a];
      for (let i = 0; i < d; i++) s += W.a[a * d + i] * x[i];
      u[a] = s;
    }
    const { y, residual } = solveOne(M, u, spec, this.inferTol, this.maxSweeps);
    if (!(residual < this.inferTol)) { this.reason = "infer_unconverged"; return false; }
    const g = gTarget(M, spec);
    const r = this.rates;
    for (let a = 0; a < k; a++) for (let i = 0; i < d; i++) W.a[a * d + i] += r.eta_W * (y[a] * x[i] - spec.beta * W.a[a * d + i]);
    for (let a = 0; a < k; a++) for (let b = 0; b < k; b++) M.a[a * k + b] += r.eta_M * (y[a] * y[b] - g.a[a * k + b]);
    for (let a = 0; a < k; a++) for (let b = a + 1; b < k; b++) {
      const v = (M.a[a * k + b] + M.a[b * k + a]) / 2;
      M.a[a * k + b] = v; M.a[b * k + a] = v;
    }
    for (let a = 0; a < k; a++) theta[a] += r.eta_theta * (spec.alpha * y[a] - spec.beta * theta[a]);
    this.samples++;
    if (this.samples === T) {
      this.samples = 0;
      this.n++;
      if (mIsBroken(M, spec)) { this.reason = "M_not_pd"; return false; }
    }
    this._snap = null;
    return true;
  }

  _onlineSampleSafe() {
    try {
      return this._onlineSample();
    } catch (err) {
      this.reason = "M_not_pd"; this.error = String(err.message || err); return false;
    }
  }

  // ------------------------------------------------------------------- stepping
  // n batch steps (or n online epochs). Stops early at a terminal failure, at the criterion (batch,
  // unless stopAtCriterion = false) or after the certified number of epochs (online, unless
  // stopAtEnd = false), or when timeBudgetMs is used up. Returns the snapshot.
  step(n = 1, { stopAtCriterion = true, stopAtEnd = true, timeBudgetMs = Infinity } = {}) {
    const t0 = now();
    if (TERMINAL.has(this.reason)) return this.snapshot();
    if (this.reason === "criterion" || this.reason === "epochs") this.reason = "running";
    if (this.mode === "batch") {
      for (let i = 0; i < n; i++) {
        if (stopAtCriterion && this.converged) { this.reason = "criterion"; break; }
        if (!this._batchStep()) break;
        if (now() - t0 >= timeBudgetMs) break;
      }
    } else {
      // n epochs, sample by sample; the time budget is checked every 8 samples, so a frame can stop
      // inside an epoch. Y and the readouts come from a frozen-weight batch inference at the end.
      const T = this.X.c, target = n === Infinity ? Infinity : this.n + n;
      let moved = false;
      for (let j = 0; ; j++) {
        if (this.samples === 0 && (this.n >= target || (stopAtEnd && this.n >= this.budget))) break;
        if (!this._onlineSampleSafe()) { moved = false; break; }
        moved = true;
        if ((j & 7) === 7 && now() - t0 >= timeBudgetMs) break;
      }
      if (moved) this._refresh(this.Y);
    }
    if (this.reason === "running") {
      if (this.mode === "batch" && stopAtCriterion && this.converged) this.reason = "criterion";
      if (this.mode === "online" && stopAtEnd && this.n >= this.budget) this.reason = "epochs";
    }
    return this.snapshot();
  }

  // As many steps as fit in ms milliseconds (at least one), e.g. stepFor(8) per animation frame.
  stepFor(ms, opts = {}) { return this.step(Infinity, { ...opts, timeBudgetMs: ms }); }

  // Online only: m single-sample updates (for animating within an epoch). Y and the readouts are
  // recomputed by a frozen-weight batch inference when the snapshot is taken.
  // Stops at the certified number of epochs (reason "epochs") unless stopAtEnd = false.
  stepSamples(m = 1, { stopAtEnd = true } = {}) {
    if (this.mode !== "online") throw new Error("stepSamples is for online mode");
    if (this.reason === "epochs") this.reason = "running";
    let moved = false;
    for (let i = 0; i < m && !TERMINAL.has(this.reason); i++) {
      if (stopAtEnd && this.samples === 0 && this.n >= this.budget) break;
      if (!this._onlineSampleSafe()) { moved = false; break; }
      moved = true;
    }
    if (moved) this._refresh(this.Y);
    if (this.reason === "running" && stopAtEnd && this.samples === 0 && this.n >= this.budget) this.reason = "epochs";
    return this.snapshot();
  }

  // Steps until the criterion (batch), with a cap; returns the snapshot.
  runToCriterion(maxSteps = this.budget || 20000) {
    while (!this.converged && this.n < maxSteps && !TERMINAL.has(this.reason)) this._batchStep();
    if (this.converged) this.reason = "criterion";
    else if (!TERMINAL.has(this.reason)) this.reason = "cap";
    return this.snapshot();
  }

  // ------------------------------------------------------------------- readouts
  // Current values. W, M, theta, Y are the live arrays (copy: true for independent copies, e.g. to
  // store in a transport frame). gram: false skips the Gram error.
  snapshot({ copy = false, gram = true } = {}) {
    // only the derived numbers are cached (invalidated whenever Y changes); status is read live
    if (!this._snap || (gram && this._snap.gramErr === undefined)) {
      const c = { J: this.mom ? objectiveFromMoments(this.mom, this.Y, this.spec) : NaN };
      if (this.spec.p === 1 && this.Y) c.whitenViol = whiteningViolation(this.Y, this.spec);
      if (gram && this.Y) c.gramErr = gramError(this.Y, this.X, this.spec, this._gctx);
      this._snap = c;
    }
    const s = {
      id: this.id, mode: this.mode, seed: this.seed, n: this.n, samples: this.samples,
      reason: this.reason, error: this.error,
      learnRes: this.lr, criterion: this.criterion, converged: this.converged, firstCrossing: this.firstCrossing,
      budget: this.budget, overBudget: this.mode === "batch" && this.budget != null && this.n > this.budget && !this.converged,
      inferRes: this.inferRes, inferSweeps: this.inferSweeps, inferOk: this.inferRes < this.inferTol,
      dormant: this.dormant,
      ...this._snap, W: this.state.W, M: this.state.M, theta: this.state.theta, Y: this.Y,
    };
    if (copy) { s.W = s.W.copy(); s.M = s.M.copy(); s.theta = s.theta.slice(); s.Y = s.Y ? s.Y.copy() : null; }
    return s;
  }

  // The manifest's recorded readouts for the current code (field statistics on the ring, phase
  // statistics on the rotation data, output spectrum and M eigenvalues for signed codes), plus J and gramErr.
  readouts() {
    const sn = this.snapshot();
    return { J: sn.J, gram_err: sn.gramErr, dormant: this.dormant, ...codeReadouts(this.Y, this.state.M, this.dataset, this.spec) };
  }

  // ------------------------------------------------------------------- transitions
  // Whether switching to `toId` may keep W, M, theta: the pair is a certified warm transition, the
  // run is in batch mode and has met its criterion. Otherwise the switch resets.
  canWarm(toId) {
    const tr = this.manifest.warmTransition(this.id, toId);
    if (!tr) return { ok: false, reason: "not a certified warm transition" };
    if (this.mode !== "batch") return { ok: false, reason: "warm transitions are certified from batch runs only" };
    if (!this.converged) return { ok: false, reason: "the source has not met its criterion (switching mid-learning resets)" };
    return { ok: true, transition: tr };
  }

  // Switch to another state: warm (keep W, M, theta; steps count from here) when canWarm, else reset
  // to the target's own init with the same seed. The target must use the same dataset unless
  // `dataset` is passed. Returns {kind: "warm" | "reset", reason, snapshot}.
  // The switch is atomic: if the target is not allowed (not live, online not certified, wrong dataset)
  // or its initial condition cannot be computed, it throws and this run is left unchanged.
  switchTo(toId, { dataset = null, seed = this.seed } = {}) {
    const to = this.manifest.state(toId);
    const ds = dataset || this.dataset;
    if (to.status !== "live") throw new Error(`${toId} is a ${to.status} state: use createReplay`);
    if (this.mode === "online" && !to.online) throw new Error(`${toId}: online learning is not certified`);
    if (to.dataset !== ds.name) throw new Error(`${toId} needs dataset ${to.dataset}`);
    const changed = ds !== this.dataset;
    const w = changed ? { ok: false, reason: "dataset changed" } : this.canWarm(toId);
    if (!w.ok && to.init.kind === "warm") {
      // compute (or fetch from the cache) the target's warm start before touching this run
      sourceEndpoint(this.manifest, to.init.source, seed, ds, { inferTol: this.inferTol });
    }
    if (changed) { this.dataset = ds; this.X = ds.X; }
    if (w.ok) {
      const kept = copyState(this.state), Yprev = this.Y;
      this._setEntry(to);
      this.state = kept;
      this.n = 0; this.samples = 0; this.firstCrossing = null; this.reason = "running"; this.error = null;
      this._refresh(Yprev);
      if (this.converged) this.firstCrossing = 0;
      return { kind: "warm", reason: "certified warm transition", snapshot: this.snapshot() };
    }
    this._setEntry(to);
    const snap = this.reset({ seed });
    return { kind: "reset", reason: w.reason, snapshot: snap };
  }
}

// One column, any psi: argmin 1/2 y'My - y'u + psi(y) from y = 0 (online mode). Returns {y, residual}.
function solveOne(M, u, spec, tol, maxSweeps) {
  const k = M.r;
  if (spec.psi === "signed") {
    const L = cholesky(M);
    if (!L) throw new Error("M not positive definite in signed inference");
    const y = cholSolveVec(L, u.slice());
    let residual = 0;
    for (let a = 0; a < k; a++) {
      let g = -u[a];
      for (let b = 0; b < k; b++) g += M.a[a * k + b] * y[b];
      residual = Math.max(residual, Math.abs(g));
    }
    return { y, residual };
  }
  const r = solveActivity(M, new Mat(k, 1, u.slice()), spec, { tol, maxSweeps });
  return { y: r.Y.a, residual: r.residual };
}

// The usual way to start a run. For a warm-init state the source's endpoint is computed without
// blocking (sourceEndpointAsync) and cached, unless opts.init is given.
export async function createSim(manifest, id, opts = {}) {
  const entry = manifest.state(id);
  const dataset = await manifest.dataset(entry.dataset);
  if (!opts.init) await prepareInit(manifest, id, opts.seed ?? 0, { inferTol: opts.inferTol ?? BROWSER_INFER_TOL });
  return new Sim(manifest, entry, dataset, opts);
}

// ----------------------------------------------------------------------------- replay
// Frames of a state shipped as a replay (README fixtures/<state>.replay.json): W, M, theta at about 50
// log-spaced steps; Y is recomputed by inference with each frame's weights.
export class Replay {
  constructor(manifest, entry, dataset, json, { inferTol = BROWSER_INFER_TOL } = {}) {
    this.manifest = manifest; this.entry = entry; this.id = entry.id; this.dataset = dataset; this.X = dataset.X;
    this.spec = makeSpec(entry.spec);
    this.frames = json.frames;
    this.finalReason = json.final_reason;
    this.finalStep = json.final_step;
    this.steps = json.frames.map(f => f.step);
    this.inferTol = inferTol;
    this.replay = true;
    this._gctx = gramContext(this.X, this.spec);
    this._last = null;
  }
  get length() { return this.frames.length; }
  // Index of the last frame at or before step n.
  indexAt(n) {
    let i = 0;
    while (i + 1 < this.steps.length && this.steps[i + 1] <= n) i++;
    return i;
  }
  // Snapshot of frame i: the stored weights, their inferred code Y and the shared readouts (J and
  // learnRes are recomputed; the stored values are in `stored`).
  frame(i) {
    const f = this.frames[i];
    const state = stateFromJSON(f);
    const Y0 = this._last && Math.abs(this._last.i - i) === 1 ? this._last.Y : null;
    const r = infer(state, this.X, this.spec, { Y0, tol: this.inferTol });
    const mom = moments(r.Y, this.X);
    const terms = plasticityTerms(state, mom, this.spec);
    this._last = { i, Y: r.Y };
    const s = {
      id: this.id, replay: true, index: i, n: f.step, W: state.W, M: state.M, theta: state.theta, Y: r.Y,
      J: objectiveFromMoments(mom, r.Y, this.spec), learnRes: learnResidualFromTerms(state, terms, this.spec),
      gramErr: gramError(r.Y, this.X, this.spec, this._gctx), inferRes: r.residual,
      stored: { J: f.J, learnRes: f.learn_res }, finalReason: this.finalReason, finalStep: this.finalStep,
      last: i === this.frames.length - 1,
    };
    if (this.spec.p === 1) s.whitenViol = whiteningViolation(r.Y, this.spec);
    return s;
  }
}

export async function createReplay(manifest, id, opts = {}) {
  const entry = manifest.state(id);
  const [dataset, json] = await Promise.all([manifest.dataset(entry.dataset), manifest.replay(id)]);
  return new Replay(manifest, entry, dataset, json, opts);
}
