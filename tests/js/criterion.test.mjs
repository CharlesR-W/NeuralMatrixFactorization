// README parity rules 5-6 for every live state and every validation seed 0-4, with the browser's own
// inference tolerance (1e-10): from the state's init recipe (random draw, or the warm source's endpoint)
// the engine meets the criterion learn_res < 1e-4 within live_budget_steps, and the code at the first
// crossing passes the acceptance rule (J window, live units, lobes, width, spacing, spectrum). The
// step of the first crossing is compared with the reference's expected.steps_to_1e-04.
import { test } from "node:test";
import assert from "node:assert/strict";
import { fmt } from "./helpers.mjs";
import { loadManifest, createSim } from "../../site/js/engine/index.js";

const m = await loadManifest();
const SEEDS = [0, 1, 2, 3, 4];

export function rule5(entry, r) {
  const ex = entry.expected, ac = ex.at_criterion || {};
  const fails = [];
  const [lo, hi] = ex.J_window;
  if (!(lo <= r.J && r.J <= hi)) fails.push(`J ${r.J} outside [${lo}, ${hi}]`);
  if ("n_live" in r) {
    const allowed = new Set([...ac.n_live.all, ...ex.n_live.all]);
    if (!allowed.has(r.n_live)) fails.push(`n_live ${r.n_live}`);
    const lobes = new Set([...ac.major_lobes_max.all, ...ex.major_lobes_max.all]);
    if (!lobes.has(r.major_lobes_max)) fails.push(`major_lobes_max ${r.major_lobes_max}`);
    if (!(ac.width_median.min - 3 - 1e-9 <= r.width_median && r.width_median <= ac.width_median.max + 3 + 1e-9)) fails.push(`width_median ${r.width_median}`);
    if (!(r.spacing_cv <= Math.max(2 * ac.spacing_cv.max, 0.01))) fails.push(`spacing_cv ${r.spacing_cv}`);
  }
  if (entry.theory) {
    const th = entry.theory.output_variance;
    const dev = Math.max(...th.map((v, i) => Math.abs(r.spectrum[i] / v - 1)));
    if (!(dev < ex.spectrum_tol_at_criterion)) fails.push(`spectrum dev ${dev} >= ${ex.spectrum_tol_at_criterion}`);
  }
  return fails;
}

for (const entry of m.states.filter(s => s.status === "live")) {
  test(`criterion ${entry.id}`, async t => {
    const expSteps = entry.expected["steps_to_1e-04"].all;
    const got = [];
    for (const seed of SEEDS) {
      const sim = await createSim(m, entry.id, { seed });
      const sn = sim.runToCriterion(entry.live_budget_steps);
      assert.equal(sn.reason, "criterion", `seed ${seed}: ${sn.reason} after ${sn.n} steps (budget ${entry.live_budget_steps})`);
      assert.ok(sn.n <= entry.live_budget_steps, `seed ${seed}: ${sn.n} steps > budget`);
      assert.ok(sn.inferOk, `seed ${seed}: inference residual ${sn.inferRes}`);
      const fails = rule5(entry, sim.readouts());
      assert.deepEqual(fails, [], `seed ${seed}`);
      got.push(sn.n);
    }
    const diff = got.map((n, i) => n - expSteps[i]);
    t.diagnostic(`steps to 1e-4: engine ${got.join(",")}; reference ${expSteps.join(",")}; budget ${entry.live_budget_steps}`);
    // the browser tolerance (1e-10) may move a crossing by a step; anything more is a parity failure
    assert.ok(diff.every(d => Math.abs(d) <= 1), `step counts differ: ${diff}`);
  });
}

test("the deliberately failing state does not converge", async () => {
  const entry = m.state("gauss.signed.whiten_rho1");
  const sim = await createSim(m, entry.id, { force: true });
  assert.equal(sim.criterion, null);
  sim.step(entry.batch.max_steps);
  assert.notEqual(sim.reason, "criterion");
  assert.ok(sim.lr > 1e-4, fmt(sim.lr));
});
