// The factorization iterate and the readouts.
//  - Identity (MATH.md 3.2, no Python needed): with matched rates and unit gains the "ema_memory"
//    iterate reproduces the batch circuit's codes for every constraint, and for signed codes the plain
//    "ema" iterate does too.
//  - Python reference (written by tests/js/test_js_engine.py, path in NMF_PYREF): iterate codes for
//    every preconditioner and the whitening iterate; code and weight readouts at every fixture's final
//    state. Skipped when run outside pytest.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { relErr, fmt } from "./helpers.mjs";
import { loadManifest, createSim, iterateFromState, Iterate, Mat, readouts as R, circuit } from "../../site/js/engine/index.js";

const m = await loadManifest();

for (const [id, precond] of [
  ["ring.shifted.nonneg.decay", "ema_memory"], ["ring.geometric.l1.decay", "ema_memory"],
  ["ring.shifted.nonneg_l1.decay", "ema_memory"], ["rotation.predictive.nonneg.decay", "ema_memory"],
  ["ring.shifted.signed.decay", "ema"], ["ring.geometric.signed.decay", "ema_memory"],
]) {
  test(`identity: ${precond} iterate = batch circuit, ${id}`, async () => {
    const entry = m.state(id);
    const fx = await m.fixture(id);
    const sim = await createSim(m, id, { init: fx.init, inferTol: 1e-12 });
    const eta = entry.rates.eta_W;
    assert.equal(entry.rates.eta_M, eta);
    const itr = iterateFromState(sim.state, sim.X, sim.spec, { s: eta, precond, inferTol: 1e-13 });
    let worst = 0;
    for (let n = 1; n <= 60; n++) {
      sim.step(1, { stopAtCriterion: false });
      itr.step(1);
      worst = Math.max(worst, relErr(itr.Y, sim.Y));
    }
    assert.ok(worst < 1e-7, `max relative code difference ${worst}`);
    const sn = itr.snapshot();
    assert.ok(Math.abs(sn.J - sim.snapshot().J) < 1e-9 * Math.abs(sn.J));
  });
}

test("iterate: snapshot fields, reset, whitening keeps <yy'> = gamma I", async () => {
  const sim = await createSim(m, "gauss.signed.p1_0", { seed: 0 });
  const itr = iterateFromState(sim.state, sim.X, sim.spec, { s: 0.01 });
  const a = itr.step(5);
  assert.equal(a.n, 5);
  assert.ok(a.whitenViol < 1e-10, fmt(a.whitenViol));
  assert.ok(a.res > 0 && Number.isFinite(a.gramErr));
  itr.reset();
  assert.equal(itr.snapshot().n, 0);
  const t = new Iterate({ X: sim.X, spec: sim.spec, s: 0.01, Y0: sim.Y });
  assert.equal(t.precond, "none");
});

const refPath = process.env.NMF_PYREF;
const ref = refPath ? JSON.parse(fs.readFileSync(refPath, "utf8")) : null;
const skip = ref ? false : "needs NMF_PYREF (run through pytest: tests/js/test_js_engine.py)";

test("Python reference: iterate trajectories, every preconditioner", { skip }, async t => {
  for (const c of ref.iterate) {
    const entry = m.state(c.state);
    const spec = circuit.makeSpec({ ...entry.spec, ...(c.spec || {}) });
    const fx = await m.fixture(c.state);
    const D = await m.dataset(entry.dataset);
    const st = circuit.stateFromJSON(fx.init);
    const itr = iterateFromState(st, D.X, spec, { s: c.s, precond: c.precond, inferTol: 1e-12 });
    const errs = [];
    let jerr = 0;
    for (let n = 1; n <= c.n; n++) {
      itr.step(1);
      jerr = Math.max(jerr, Math.abs(itr.snapshot({ gram: false }).J - c.J[n]) / Math.abs(c.J[n]));
      // the reference's res[n-1] is the step that produced Y_n
      assert.ok(Math.abs(itr.res - c.res[n - 1]) <= 1e-6 * c.res[n - 1] + 1e-12, `${c.state} ${c.precond} res at ${n}`);
      if (c.codes[String(n)]) errs.push([n, relErr(itr.Y, c.codes[String(n)])]);
    }
    t.diagnostic(`${c.state} ${c.precond} s=${c.s}${c.spec ? " " + JSON.stringify(c.spec) : ""}: codes ${errs.map(([n, e]) => `${n}:${fmt(e)}`).join(" ")}; J ${fmt(jerr)}`);
    for (const [n, e] of errs) assert.ok(e < 1e-7, `${c.state} ${c.precond} step ${n}: ${e}`);
    assert.ok(jerr < 1e-9, `${c.state} ${c.precond} J ${jerr}`);
  }
});

const close = (a, b, tol, what) => {
  if (b === null || b === undefined) { assert.ok(a === null || Number.isNaN(a) || a === undefined, `${what}: ${a} vs null`); return; }
  const e = typeof b === "number" ? Math.abs(a - b) / Math.max(Math.abs(b), 1e-12) : relErr(a, b);
  assert.ok(e < tol, `${what}: rel ${e}`);
};

test("Python reference: readouts at every fixture's final state", { skip }, async t => {
  for (const [id, r] of Object.entries(ref.readouts)) {
    const entry = m.state(id);
    const fx = await m.fixture(id);
    const D = await m.dataset(entry.dataset);
    const spec = circuit.makeSpec(entry.spec);
    const st = circuit.stateFromJSON(fx.batch.final);
    const { W, M, theta } = st;
    const Y = circuit.infer(st, D.X, spec, { tol: 1e-12 }).Y;
    close(Y, r.Y, 1e-8, `${id} Y`);
    close(circuit.objective(Y, D.X, spec), r.J, 1e-10, `${id} J`);
    close(circuit.gramError(Y, D.X, spec), r.gram_err, 1e-8, `${id} gram_err`);
    close(circuit.learnResidual(st, Y, D.X, spec), r.learn_res, 1e-3, `${id} learn_res`);
    // D is a small difference of O(|W|^2) terms near a fixed point: compare on the scale of beta W W'
    { const D = R.kktGap(W, M, spec), sc = spec.beta * Math.max(...Array.from(W.a, v => v * v)) * W.c;
      let d = 0; r.kkt_gap.flat().forEach((v, i) => { d = Math.max(d, Math.abs(D.a[i] - v)); });
      assert.ok(d < 1e-10 * sc, `${id} kkt: ${d}`); }
    close(R.coactivation(M), r.coactivation, 1e-12, `${id} coactivation`);
    if (spec.p === 1) close(circuit.whiteningViolation(Y, spec), r.whiten_viol, 1e-5, `${id} whitening violation`);
    const cr = R.codeReadouts(Y, M, D, spec);
    for (const key of ["n_live", "width_median", "width_min", "width_max", "major_lobes_max"]) if (key in r) assert.equal(cr[key], r[key], `${id} ${key}`);
    for (const key of ["spacing_cv", "frac_negative", "coverage", "phase_lock_mean", "decode_err_deg", "phase_r2_mean"]) {
      if (key in r) close(cr[key], r[key], key === "spacing_cv" ? 1e-4 : 1e-7, `${id} ${key}`);
    }
    if (r.spectrum) { close(cr.spectrum, r.spectrum, 1e-9, `${id} spectrum`); close(cr.M_eigs, r.M_eigs, 1e-12, `${id} M eigs`); }
    if (r.filters) {
      close(R.filters(W, M), r.filters, 1e-10, `${id} filters`);
      close(R.outputCov(W, M, spec.beta), r.output_cov, 1e-10, `${id} output cov`);
      // needs W of full row rank: the failing replay state ends with a rank-deficient W (cond(WW') ~ 1e16)
      if (entry.status === "live") close(R.retainedCov(W, M, spec.beta), r.retained_cov, 1e-8, `${id} retained cov`);
      assert.ok(Math.abs(R.commutator(W, M) - r.commutator) < 1e-12, `${id} commutator`);
      const sp = R.spectralPairs(W, M);
      close(sp.mu, r.spectral_pairs.mu, 1e-12, `${id} mu`);
      close(sp.omega, r.spectral_pairs.omega, 1e-10, `${id} omega`);
    }
    if (r.estimate_p_known) {
      const e1 = R.estimateP(W, M, { beta: spec.beta, gamma: spec.gamma });
      assert.equal(e1.identifiable, r.estimate_p_known.identifiable);
      close(e1.p, r.estimate_p_known.p, 1e-9, `${id} p (gains known)`);
      const e2 = R.estimateP(W, M, { beta: spec.beta });
      assert.equal(e2.identifiable, r.estimate_p_free.identifiable);
      close(e2.p, r.estimate_p_free.p, 1e-9, `${id} p (gain free)`);
      assert.ok(Math.abs(e2.logGain - r.estimate_p_free.log_gain) < 1e-9, `${id} log gain`);
    }
    if (r.field_stats) {
      const fs2 = R.fieldStats(Y, D.theta);
      assert.deepEqual(fs2.live, r.field_stats.live, `${id} live`);
      assert.deepEqual(Array.from(fs2.width), r.field_stats.width, `${id} widths`);
      assert.deepEqual(Array.from(fs2.lobes), r.field_stats.lobes, `${id} lobes`);
      assert.deepEqual(Array.from(fs2.majorLobes), r.field_stats.major_lobes, `${id} major lobes`);
      close(fs2.resultant, r.field_stats.resultant, 1e-9, `${id} resultant`);
      close(fs2.peak, r.field_stats.peak, 1e-12, `${id} peak`);
      const wc = R.wRowCentre(W, D.phi);
      close(wc.resultant, r.w_row_centre.resultant, 1e-10, `${id} W-row resultant`);
      const fc = R.fieldCentre(Y, D.theta);
      close(fc.peak, r.field_centre.peak, 1e-12, `${id} field peak`);
      for (const [a, b, what] of [[wc.centre, r.w_row_centre.centre, "W-row centre"], [fc.centre, r.field_centre.centre, "field centre"],
        [fs2.centre, r.field_stats.centre, "centre"]]) {
        b.forEach((v, i) => { const dlt = Math.abs(Math.atan2(Math.sin(a[i] - v), Math.cos(a[i] - v))); assert.ok(dlt < 1e-8, `${id} ${what} ${i}: ${dlt}`); });
      }
      close(R.meanRateFromCode(W, D.v, spec), r.mean_rate_code, 1e-10, `${id} mean rate (code)`);
      if (r.mean_rate_theta) {
        close(R.meanRateFromTheta(theta, spec), r.mean_rate_theta, 1e-12, `${id} mean rate (theta)`);
        close(R.estimateAlpha(W, theta, D.v), r.estimate_alpha, 1e-9, `${id} alpha`);
        close(R.lifetimeSparseness(theta, M, spec), r.lifetime_sparseness, 1e-10, `${id} lifetime sparseness`);
      }
      if (r.estimate_lam) close(R.estimateLam(W, M, theta, spec, R.meanRateFromCode(W, D.v, spec)), r.estimate_lam, 1e-8, `${id} lambda`);
      close(R.frozenFields(W, M, theta, spec, D.X, { tol: 1e-12 }), r.Y, 1e-8, `${id} frozen fields`);
    }
    if (r.phase_lock) {
      close(R.phaseLock(Y, D.phase), r.phase_lock, 1e-8, `${id} phase lock`);
      close(R.phaseR2(Y, D.phase), r.phase_r2, 1e-7, `${id} phase r2`);
      const de = R.phaseDecodeError(Y, D.phase);
      close(de.err, r.decode.err, 1e-8, `${id} decode`);
      close(de.frac, r.decode.frac, 1e-12, `${id} decode frac`);
    }
  }
  t.diagnostic(`${Object.keys(ref.readouts).length} states compared`);
});

test("signed readouts against inference, in their domain (alpha = 0) and outside it (shifted)", async t => {
  const rows = [];
  for (const entry of m.states.filter(s => s.status === "live" && s.spec.psi === "signed")) {
    const sim = await createSim(m, entry.id, { seed: 0 });
    // any state: y = F x when theta = 0
    if (entry.spec.alpha === 0) assert.ok(relErr(matmulFX(sim), sim.Y) < 1e-8, `${entry.id} F x at init`);
    sim.runToCriterion(entry.live_budget_steps);
    const { W, M } = sim.state, C = sim.mom.Cyy;
    const covErr = relErr(R.outputCov(W, M, entry.spec.beta), C);
    rows.push(`${entry.id}: |outputCov - Cyy| ${fmt(covErr)}`);
    if (entry.spec.alpha === 0) {
      assert.ok(relErr(matmulFX(sim), sim.Y) < 1e-8, `${entry.id} F x`);
      assert.ok(covErr < 1e-3, `${entry.id} output covariance ${covErr}`);
      assert.ok(R.commutator(W, M) < 1e-3, `${entry.id} commutator`);
    } else assert.ok(covErr > 0.1, `${entry.id}: the alpha = 0 identity should not hold with a shift`);
  }
  t.diagnostic(rows.join("; "));
});

function matmulFX(sim) {
  const F = R.filters(sim.state.W, sim.state.M), X = sim.X, k = F.r, d = F.c, T = X.c, out = new Float64Array(k * T);
  for (let a = 0; a < k; a++) for (let i = 0; i < d; i++) { const f = F.a[a * d + i]; for (let s = 0; s < T; s++) out[a * T + s] += f * X.a[i * T + s]; }
  return out;
}
