// README parity rule 4 for every manifest state: from the fixture init, batch checkpoints 1, 10, 100
// (and the online epochs 1, 2, 5 where online is certified) to relative 1e-6 with exact inference
// (tol 1e-12); the fixture's J / learn_res / gram_err at those checkpoints and its J trace; the init
// recipe (random PRNG draw or warm source endpoint) for seed 0; replay frames.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readJSON, relErr, stateRel, fmt } from "./helpers.mjs";
import { loadManifest, createSim, createReplay, circuit } from "../../site/js/engine/index.js";

const m = await loadManifest();
const TOL = 1e-6;
const EXTRA = [2, 5, 20, 50, 200, 500, 1000];    // reported, and checked at a looser 1e-4

for (const entry of m.states) {
  test(`trajectory ${entry.id}`, async t => {
    const fx = await m.fixture(entry.id);
    const dataset = await m.dataset(entry.dataset);
    const force = entry.status !== "live";

    // init recipe for seed 0
    if (entry.init.kind === "random") {
      const s0 = circuit.initState(entry.k, dataset.d, 0, { w_scale: entry.init.w_scale, m0: entry.init.m0 });
      assert.ok(stateRel(s0, fx.init) < 1e-9, "random init");
    } else {
      const sim0 = await createSim(m, entry.id, { seed: 0, inferTol: 1e-12, force });
      const e = stateRel(sim0.state, fx.init);
      t.diagnostic(`warm init (source endpoint, seed 0) rel ${fmt(e)}`);
      assert.ok(e < TOL, `warm init rel ${e}`);
    }

    // batch checkpoints from the fixture init
    const sim = await createSim(m, entry.id, { init: fx.init, inferTol: 1e-12, force });
    const cks = Object.keys(fx.batch.checkpoints).map(Number).filter(n => n > 0 && n <= 1000).sort((a, b) => a - b);
    const trace = fx.batch.trace;
    let traceErr = 0;
    const errs = {};
    let ti = 0;
    const last = Math.max(...cks);
    for (let n = 0; n <= last; n++) {
      if (n > 0) sim.step(1, { stopAtCriterion: false });
      if (sim.done && sim.reason !== "criterion") break;
      while (ti < trace.step.length && trace.step[ti] < n) ti++;
      if (ti < trace.step.length && trace.step[ti] === n) {
        traceErr = Math.max(traceErr, Math.abs(sim.snapshot({ gram: false }).J - trace.J[ti]) / Math.abs(trace.J[ti]));
      }
      const ck = fx.batch.checkpoints[String(n)];
      if (n > 0 && ck) {
        const sn = sim.snapshot();
        errs[n] = stateRel(sim.state, ck);
        if (n <= 100) {
          assert.ok(errs[n] < TOL, `checkpoint ${n}: rel ${errs[n]}`);
          assert.ok(Math.abs(sn.J - ck.J) <= 1e-8 * Math.abs(ck.J) + 1e-14, `J at ${n}`);
          assert.ok(Math.abs(sn.learnRes - ck.learn_res) <= 1e-6 * ck.learn_res, `learn_res at ${n}: ${sn.learnRes} vs ${ck.learn_res}`);
          assert.ok(Math.abs(sn.gramErr - ck.gram_err) <= 1e-8 * ck.gram_err, `gram_err at ${n}`);
        } else assert.ok(errs[n] < 1e-4, `checkpoint ${n}: rel ${errs[n]}`);
      }
    }
    t.diagnostic(`batch rel err by checkpoint: ${Object.entries(errs).map(([n, e]) => `${n}:${fmt(e)}`).join(" ")}; J trace max rel ${fmt(traceErr)}`);
    assert.ok(traceErr < 1e-6, `J trace rel ${traceErr}`);

    // online epochs
    if (entry.online && fx.online) {
      const on = await createSim(m, entry.id, { init: fx.init, inferTol: 1e-12, mode: "online", force });
      assert.deepEqual(on.rates, fx.online.rates);
      const oerr = {};
      const ock = Object.keys(fx.online.checkpoints).map(Number).filter(n => n > 0 && n <= 50).sort((a, b) => a - b);
      for (const n of ock) {
        on.step(n - on.n);
        oerr[n] = stateRel(on.state, fx.online.checkpoints[String(n)]);
        if (n <= 5) assert.ok(oerr[n] < TOL, `online epoch ${n}: rel ${oerr[n]}`);
      }
      t.diagnostic(`online rel err by epoch: ${Object.entries(oerr).map(([n, e]) => `${n}:${fmt(e)}`).join(" ")}`);
    }

    // replay frames: the stored weights' inferred code gives the stored J and learn_res; a live run
    // from the fixture init reproduces the frames
    if (entry.status === "replay") {
      const rp = await createReplay(m, entry.id, { inferTol: 1e-12 });
      let fe = 0, le = 0;
      for (let i = 0; i < rp.length; i++) {
        const f = rp.frame(i);
        fe = Math.max(fe, Math.abs(f.J - f.stored.J) / Math.abs(f.stored.J));
        le = Math.max(le, Math.abs(f.learnRes - f.stored.learnRes) / f.stored.learnRes);
      }
      assert.ok(fe < 1e-7, `replay J ${fe}`);
      assert.ok(le < 1e-3, `replay learn_res ${le}`);
      const live = await createSim(m, entry.id, { init: fx.init, inferTol: 1e-12, force: true });
      const rerr = {};
      for (const f of rp.frames.filter(f => f.step > 0 && f.step <= 200)) {
        live.step(f.step - live.n, { stopAtCriterion: false });
        rerr[f.step] = stateRel(live.state, f);
      }
      t.diagnostic(`replay frames from a live run: ${Object.entries(rerr).map(([n, e]) => `${n}:${fmt(e)}`).join(" ")}`);
      assert.ok(Math.max(...Object.values(rerr)) < 1e-6);
      assert.equal(rp.indexAt(0), 0);
      assert.equal(rp.indexAt(1e9), rp.length - 1);
    }
  });
}

test("online: stepping by samples, by time budget or by epochs gives the same run", async () => {
  const id = "ring.shifted.nonneg.decay";
  const a = await createSim(m, id, { seed: 1, mode: "online" });
  a.step(2);
  const b = await createSim(m, id, { seed: 1, mode: "online" });
  while (b.n < 2) b.stepSamples(Math.min(37, (2 - b.n) * b.X.c - b.samples));
  const c = await createSim(m, id, { seed: 1, mode: "online" });
  while (c.n < 2) c.step(2 - c.n, { timeBudgetMs: 0.5 });
  assert.equal(b.samples, 0);
  assert.equal(c.samples, 0);
  const ref = { W: a.state.W.toRows(), M: a.state.M.toRows(), theta: Array.from(a.state.theta) };
  assert.equal(stateRel(b.state, ref), 0);
  assert.equal(stateRel(c.state, ref), 0);
  const end = await createSim(m, id, { seed: 0, mode: "online" });
  const sn = end.step(Infinity);
  assert.equal(sn.reason, "epochs");
  assert.equal(sn.n, m.state(id).online.epochs);
});
