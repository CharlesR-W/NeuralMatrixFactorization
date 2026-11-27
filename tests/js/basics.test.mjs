// README parity rules 1-2 (PRNG, inference), the linear algebra, the hero grid and dataset loading.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readJSON, relErr } from "./helpers.mjs";
import { Rng, Mat, linalg, circuit, loadManifest, HERO_DIALS } from "../../site/js/engine/index.js";

const prng = readJSON("fixtures/prng.json");

test("prng: uint32, uniforms, normals, permutations, init_state (rule 1)", () => {
  for (const [key, vals] of Object.entries(prng.uint32)) {
    const [seed, stream] = key.split(",").map(Number);
    const r = new Rng(seed, stream);
    assert.deepEqual(vals.map(() => r.uint32()), vals, key);
  }
  for (const [key, vals] of Object.entries(prng.random)) {
    const [seed, stream] = key.split(",").map(Number);
    const r = new Rng(seed, stream);
    assert.deepEqual(vals.map(() => r.random()), vals, key);
  }
  for (const [key, vals] of Object.entries(prng.normal)) {
    const [seed, stream] = key.split(",").map(Number);
    const got = new Rng(seed, stream).normal(vals.length);
    vals.forEach((v, i) => assert.ok(Math.abs(got[i] - v) <= 1e-15 * Math.max(1, Math.abs(v)), `${key}[${i}]`));
  }
  for (const [key, vals] of Object.entries(prng.permutation)) {
    const [seed, stream] = key.split(",").map(Number);
    assert.deepEqual(Array.from(new Rng(seed, stream).permutation(vals.length)), vals, key);
  }
  const ref = prng["init_state_k3_d4_seed5_wscale0.1"];
  const st = circuit.initState(3, 4, 5, { w_scale: 0.1 });
  assert.ok(relErr(st.W, ref.W) < 1e-15);
  assert.deepEqual(st.M.toRows(), ref.M);
  assert.deepEqual(Array.from(st.theta), ref.theta);
});

test("inference: every constraint to 1e-10 at tol 1e-12 (rule 2)", () => {
  for (const c of readJSON("fixtures/inference.json")) {
    const spec = circuit.makeSpec({ psi: c.psi, lam: c.lam });
    const r = circuit.solveActivity(Mat.from(c.M), Mat.from(c.U), spec, { tol: 1e-12 });
    const Yref = Mat.from(c.Y);
    let d = 0;
    for (let i = 0; i < Yref.a.length; i++) d = Math.max(d, Math.abs(r.Y.a[i] - Yref.a[i]));
    assert.ok(d < 1e-10, `${c.psi}: max |dY| = ${d}`);
    assert.ok(r.residual < 1e-12, `${c.psi}: residual ${r.residual}`);
    // warm start from a perturbed point reaches the same optimum
    const Y0 = r.Y.copy();
    for (let i = 0; i < Y0.a.length; i++) Y0.a[i] += 0.3 * Math.sin(i);
    const r2 = circuit.solveActivity(Mat.from(c.M), Mat.from(c.U), spec, { Y0, tol: 1e-12 });
    let d2 = 0;
    for (let i = 0; i < Yref.a.length; i++) d2 = Math.max(d2, Math.abs(r2.Y.a[i] - Yref.a[i]));
    assert.ok(d2 < 1e-10, `${c.psi} warm: ${d2}`);
  }
});

test("linalg: Jacobi eigh, Cholesky, solve, matrix powers", () => {
  const r = new Rng(3, 9);
  for (const n of [1, 2, 5, 8]) {
    const A = new Mat(n, n, r.normal(n * n));
    const S = linalg.matmulABt(A, A);
    for (let i = 0; i < n; i++) S.a[i * n + i] += 0.1;
    const { w, V } = linalg.eigh(S);
    for (let i = 1; i < n; i++) assert.ok(w[i] >= w[i - 1]);
    const AV = linalg.matmul(S, V);
    let res = 0;
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) res = Math.max(res, Math.abs(AV.a[i * n + j] - w[j] * V.a[i * n + j]));
    assert.ok(res < 1e-12 * w[n - 1], `eig residual ${res}`);
    const VtV = linalg.matmulAtB(V, V);
    assert.ok(relErr(VtV, Mat.eye(n)) < 1e-13);
    const L = linalg.cholesky(S);
    const B = new Mat(n, 3, r.normal(n * 3));
    const X1 = linalg.cholSolve(L, B), X2 = linalg.solve(S, B);
    assert.ok(relErr(X1, X2) < 1e-10);
    assert.ok(relErr(linalg.matmul(S, X1), B) < 1e-10);
    const half = linalg.matPow(S, 0.5);
    assert.ok(relErr(linalg.matmul(half, half), S) < 1e-12);
    const is = linalg.invSqrt(S);
    assert.ok(relErr(linalg.matmul(linalg.matmul(is, S), is), Mat.eye(n)) < 1e-10);
  }
  // repeated eigenvalues and an exactly diagonal input
  const D = Mat.from([[2, 0, 0], [0, 2, 0], [0, 0, 1]]);
  assert.deepEqual(Array.from(linalg.eigh(D).w), [1, 2, 2]);
  assert.equal(linalg.cholesky(Mat.from([[1, 2], [2, 1]])), null);
});

test("hero grid: every combination maps to a state or a reason; datasets load", async () => {
  const m = await loadManifest();
  let n = 0;
  for (const matrix of HERO_DIALS.matrix) for (const constraint of HERO_DIALS.constraint) for (const penalty of HERO_DIALS.penalty) {
    const c = m.heroCell({ matrix, constraint, penalty });
    n++;
    if (c.state) {
      assert.ok(m.has(c.state));
      assert.deepEqual(m.state(c.state).dials, { matrix, constraint, penalty });
      assert.deepEqual(m.heroDialsOf(c.state), { matrix, constraint, penalty });
    } else assert.ok(c.reason && c.reason.length > 5);
  }
  assert.equal(n, 48);
  assert.equal(m.heroCell({ matrix: "geometric", constraint: "nonneg", penalty: "decay" }).state, "ring.geometric.nonneg.decay");
  assert.match(m.heroCell({ matrix: "geometric", constraint: "nonneg", penalty: "whiten" }).reason, /diverged/);
  const opts = m.heroOptions({ matrix: "shifted", constraint: "l1", penalty: "decay" });
  assert.equal(opts.constraint.find(o => o.value === "nonneg").state, "ring.shifted.nonneg.decay");
  assert.equal(opts.matrix.find(o => o.value === "shifted").state, null);
  assert.throws(() => m.heroCell({ matrix: "gauss", constraint: "signed", penalty: "decay" }));
  for (const name of Object.keys(m.json.datasets)) {
    const D = await m.dataset(name);
    assert.equal(D.X.r, m.json.datasets[name].d);
    assert.equal(D.X.c, m.json.datasets[name].T);
  }
  const ring = await m.dataset("ring");
  // constant-sum code: v'x_t = 1 for every stimulus
  for (let t = 0; t < ring.T; t++) {
    let s = 0;
    for (let i = 0; i < ring.d; i++) s += ring.v[i] * ring.X.a[i * ring.T + t];
    assert.ok(Math.abs(s - 1) < 1e-10);
  }
});
