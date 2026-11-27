// The 21 certified warm transitions (transitions.warm, fixtures/transition_<i>.json): the engine's
// source endpoint (seed 0, run to the source's criterion) is the fixture's init; from that init the
// target's batch checkpoints match to relative 1e-6 and the criterion is first met at the fixture's
// criterion_step; for the validation seeds 0-2 the engine's own warm switch meets the target's
// criterion at the validated step. Also the switching rules (warm only from a converged batch run).
import { test } from "node:test";
import assert from "node:assert/strict";
import { stateRel, fmt } from "./helpers.mjs";
import { loadManifest, createSim } from "../../site/js/engine/index.js";

const m = await loadManifest();
const warm = m.json.transitions.warm;

warm.forEach((tr, i) => {
  test(`transition ${i}: ${tr.from} -> ${tr.to}`, async t => {
    const fx = await m.transitionFixture(i);
    assert.equal(fx.frm, tr.from);
    assert.equal(fx.to, tr.to);
    // source endpoint, seed 0, exact inference
    const src = await createSim(m, tr.from, { seed: 0, inferTol: 1e-12 });
    src.runToCriterion(m.state(tr.from).batch.max_steps);
    const e0 = stateRel(src.state, fx.init);
    assert.ok(e0 < 1e-6, `source endpoint rel ${e0}`);
    // target checkpoints from the fixture init
    const sim = await createSim(m, tr.to, { init: fx.init, inferTol: 1e-12 });
    const errs = {};
    let crossing = sim.converged ? 0 : null;
    for (const n of [1, 2, 5, 10, 20, 50, 100]) {
      while (sim.n < n) {
        sim.step(1, { stopAtCriterion: false });
        if (crossing === null && sim.converged) crossing = sim.n;
      }
      errs[n] = stateRel(sim.state, fx.batch.checkpoints[String(n)]);
      assert.ok(errs[n] < 1e-6, `checkpoint ${n}: rel ${errs[n]}`);
    }
    while (crossing === null && sim.n < fx.batch.criterion_step + 5) {
      sim.step(1, { stopAtCriterion: false });
      if (sim.converged) crossing = sim.n;
    }
    assert.equal(crossing, fx.batch.criterion_step, "criterion step");
    // the engine's own switch, browser tolerance, validation seeds
    const steps = [];
    for (const seed of tr.validated.seeds) {
      const s = await createSim(m, tr.from, { seed });
      s.runToCriterion(m.state(tr.from).batch.max_steps);
      const sw = s.switchTo(tr.to);
      assert.equal(sw.kind, "warm", sw.reason);
      assert.equal(s.id, tr.to);
      assert.equal(s.n, 0);
      const sn = s.runToCriterion(Math.max(3 * fx.batch.criterion_step, 50));
      assert.equal(sn.reason, "criterion");
      steps.push(sn.n);
      const Jc = tr.validated.J_at_criterion[tr.validated.seeds.indexOf(seed)];
      assert.ok(Math.abs(sn.J - Jc) <= 1e-6 * Math.abs(Jc), `seed ${seed}: J ${sn.J} vs ${Jc}`);
    }
    t.diagnostic(`source endpoint rel ${fmt(e0)}; checkpoints ${Object.entries(errs).map(([n, e]) => `${n}:${fmt(e)}`).join(" ")}; ` +
      `criterion step ${crossing} (fixture ${fx.batch.criterion_step}); seeds ${tr.validated.seeds.join(",")}: ${steps.join(",")} (validated ${tr.validated.steps_to_1e_04.join(",")})`);
    steps.forEach((n, j) => assert.ok(Math.abs(n - tr.validated.steps_to_1e_04[j]) <= 1, `seed ${tr.validated.seeds[j]} steps`));
  });
});

test("switching rules: mid-learning, online, uncertified pairs and dataset changes reset", async () => {
  const s = await createSim(m, "ring.geometric.nonneg.decay", { seed: 0 });
  s.step(10);
  assert.equal(s.canWarm("ring.geometric.nonneg_l1.decay").ok, false);
  let sw = s.switchTo("ring.geometric.nonneg_l1.decay");       // mid-learning: reset to the target's own init
  assert.equal(sw.kind, "reset");
  const own = await createSim(m, "ring.geometric.nonneg_l1.decay", { seed: 0 });
  assert.ok(stateRel(s.state, { W: own.state.W.toRows(), M: own.state.M.toRows(), theta: Array.from(own.state.theta) }) === 0);
  // uncertified pair (signed -> nonneg) resets even when converged
  const g = await createSim(m, "ring.geometric.signed.decay", { seed: 1 });
  g.runToCriterion();
  assert.equal(g.canWarm("ring.geometric.nonneg.decay").ok, false);
  assert.equal(g.canWarm("ring.geometric.signed.whiten").ok, true);
  sw = g.switchTo("ring.geometric.nonneg.decay");
  assert.equal(sw.kind, "reset");
  assert.equal(g.seed, 1);
  assert.equal(g.n, 0);
  // online runs never warm-start
  const o = await createSim(m, "ring.geometric.nonneg.decay", { seed: 0, mode: "online" });
  assert.match(o.canWarm("ring.geometric.nonneg_l1.decay").reason, /batch/);
  o.step(2);
  assert.equal(o.n, 2);
  await assert.rejects(createSim(m, "ring.geometric.signed.whiten", { mode: "online" }), /online learning is not certified/);
  await assert.rejects(createSim(m, "gauss.signed.whiten_rho1"), /replay/);
  // a dataset change always resets
  const p = await createSim(m, "ring.shifted.nonneg.decay", { seed: 0 });
  p.runToCriterion();
  sw = p.switchTo("rotation.predictive.nonneg.decay", { dataset: await m.dataset("rotation_pred") });
  assert.equal(sw.kind, "reset");
  assert.equal(p.X.c, 400);
});

test("snapshots report the live status; sample stepping stops at the certified end; a rejected switch changes nothing", async () => {
  // reason after running past the criterion
  const g = await createSim(m, "gauss.signed.p2_0", { seed: 0 });
  g.runToCriterion();
  g.step(5, { stopAtCriterion: false });
  assert.equal(g.step(1).reason, "criterion");
  // iterate: a diverging step size stays stopped
  const { iterateFromState } = await import("../../site/js/engine/index.js");
  const itr = iterateFromState((await createSim(m, "gauss.signed.p2_0", { seed: 0 })).state, g.X, g.spec, { s: 1 });
  let last;
  for (let i = 0; i < 400; i++) last = itr.step(1);
  assert.notEqual(last.reason, "running");
  assert.equal(itr.step(1).reason, last.reason);
  // online: a sample chunk straddling the last epoch boundary stops there
  const o = await createSim(m, "gauss.signed.p2_0", { seed: 0, mode: "online" });
  o.step(99);
  let sn = o.stepSamples(o.X.c + 1);
  assert.equal(sn.n, 100);
  assert.equal(sn.samples, 0);
  assert.equal(sn.reason, "epochs");
  assert.equal(o.step(1).n, 100);
  assert.equal(o.stepSamples(3, { stopAtEnd: false }).samples, 3);
  // re-enabling the cap freezes the run wherever it is
  const frozen = { W: o.state.W.toRows(), M: o.state.M.toRows(), theta: Array.from(o.state.theta) };
  for (const sn2 of [o.stepSamples(1), o.step(1), o.stepFor(5)]) {
    assert.equal(sn2.reason, "epochs");
    assert.equal(sn2.n, 100);
    assert.equal(sn2.samples, 3);
  }
  assert.equal(stateRel(o.state, frozen), 0);
  // rejected switch: online ring run -> a state without an online recipe on another dataset
  const r = await createSim(m, "ring.shifted.nonneg.decay", { seed: 0, mode: "online" });
  r.step(1);
  const before = { W: r.state.W.toRows(), M: r.state.M.toRows(), theta: Array.from(r.state.theta) };
  const rot = await m.dataset("rotation_pred"), gauss = await m.dataset("gauss");
  assert.throws(() => r.switchTo("rotation.predictive.signed.decay", { dataset: rot }), /online/);
  assert.equal(r.id, "ring.shifted.nonneg.decay");
  assert.equal(r.X.c, 120);
  assert.equal(stateRel(r.state, before), 0);
  sn = r.step(1);
  assert.equal(sn.reason, "running");
  assert.equal(sn.n, 2);
  assert.throws(() => r.switchTo("ring.geometric.nonneg.decay", { dataset: gauss }), /needs dataset/);
  assert.equal(r.X.c, 120);
});
