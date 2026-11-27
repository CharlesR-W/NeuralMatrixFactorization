// One circuit, three dials (docs/MATH.md sections 2.1-2.5; port of nmf/circuit.py).
//
//   inputs X (d x T, columns are samples), responses Y (k x T), synapses W (k x d), M (k x k,
//   symmetric; the recurrent connection is -M), theta (k) adaptive threshold.
//   Fast activity  y = argmin 1/2 y'My - y'(Wx - theta) + psi(y)
//   Slow plasticity dW = eta_W (<yx'> - beta W), dM = eta_M (<yy'> - gamma M^(p-1)),
//                   dtheta = eta_theta (alpha <y> - beta theta)

import { Mat, matmul, matmulABt, cholesky, cholSolve, cholSolveVec, submatrix, eigvalsh, matPow, frob,
  allFinite, symmetrize } from "./linalg.js";
import { Rng, STREAM_W } from "./prng.js";

export const PSI_KINDS = ["signed", "nonneg", "l1", "nonneg_l1"];
export const INFER_TOL = 1e-12;          // fixture tolerance
export const BROWSER_INFER_TOL = 1e-10;  // manifest conventions.inference.recommended_browser_tol
export const INFER_MAX_SWEEPS = 20000;
export const DORMANT_REL = 1e-12;

export function makeSpec(s = {}) {
  const spec = { psi: "signed", lam: 0, alpha: 0, p: 2, beta: 1, gamma: 1, ...s };
  if (!PSI_KINDS.includes(spec.psi)) throw new Error(`psi must be one of ${PSI_KINDS}`);
  if (spec.p < 1) throw new Error("p >= 1");
  if ((spec.psi === "l1" || spec.psi === "nonneg_l1") && !(spec.lam > 0)) throw new Error("sparse constraints need lam > 0");
  return Object.freeze(spec);
}

export const isNonneg = spec => spec.psi === "nonneg" || spec.psi === "nonneg_l1";
export const hasTheta = spec => spec.alpha !== 0;

// ----------------------------------------------------------------------------- state
export function makeState(W, M, theta) {
  return { W, M, theta };
}

export function copyState(s) {
  return { W: s.W.copy(), M: s.M.copy(), theta: s.theta.slice() };
}

export function stateFromJSON(j) {
  return { W: Mat.from(j.W), M: Mat.from(j.M), theta: Float64Array.from(j.theta) };
}

// W0 = w_scale * normal(k*d) row-major from stream 1 (absolute values if nonnegW), M0 = m0 I, theta0 = 0.
export function initState(k, d, seed, { w_scale = 0.1, m0 = 1.0, nonnegW = false } = {}) {
  const z = new Rng(seed, STREAM_W).normal(k * d);
  const W = new Mat(k, d);
  for (let i = 0; i < k * d; i++) W.a[i] = nonnegW ? Math.abs(w_scale * z[i]) : w_scale * z[i];
  return { W, M: Mat.eye(k, m0), theta: new Float64Array(k) };
}

// ----------------------------------------------------------------------------- penalty helpers
// g(M) = gamma M^(p-1): gamma I at p = 1, gamma M at p = 2, a matrix power otherwise (nonlocal).
export function gTarget(M, spec) {
  const k = M.r;
  if (spec.p === 1) return Mat.eye(k, spec.gamma);
  if (spec.p === 2) {
    const g = M.copy();
    for (let i = 0; i < g.a.length; i++) g.a[i] *= spec.gamma;
    return g;
  }
  const g = matPow(M, spec.p - 1);
  for (let i = 0; i < g.a.length; i++) g.a[i] *= spec.gamma;
  return g;
}

// ----------------------------------------------------------------------------- activity
export function proxScalar(v, psi, t) {
  switch (psi) {
    case "signed": return v;
    case "nonneg": return v > 0 ? v : 0;
    case "l1": { const m = Math.abs(v) - t; return m > 0 ? Math.sign(v) * m : 0; }
    default: { const m = v - t; return m > 0 ? m : 0; }
  }
}

// prox of step*psi applied elementwise to a Mat (new Mat).
export function prox(V, spec, step = 1) {
  const out = new Mat(V.r, V.c);
  const t = step * spec.lam;
  for (let i = 0; i < V.a.length; i++) out.a[i] = proxScalar(V.a[i], spec.psi, t);
  return out;
}

// The neuron's f-I curve: coordinate minimiser of 1/2 m_aa v^2 - q v + psi(v), as a function of the
// net drive q (MATH.md 2.2.1).
export function fICurve(q, m_aa, spec) {
  return proxScalar(q, spec.psi, spec.lam) / m_aa;
}

// u = W X - theta 1'
export function drive(state, X) {
  const U = matmul(state.W, X);
  const T = X.c, th = state.theta;
  for (let a = 0; a < U.r; a++) for (let t = 0; t < T; t++) U.a[a * T + t] -= th[a];
  return U;
}

// max |y - prox_psi(y - (My - u))| over all entries (drive units); zero exactly at the optimum.
export function inferenceResidual(Y, U, M, spec) {
  const k = Y.r, T = Y.c, m = M.a, y = Y.a, u = U.a;
  let r = 0;
  for (let t = 0; t < T; t++) {
    for (let a = 0; a < k; a++) {
      let g = -u[a * T + t];
      for (let b = 0; b < k; b++) g += m[a * k + b] * y[b * T + t];
      const ya = y[a * T + t];
      const e = Math.abs(ya - proxScalar(ya - g, spec.psi, spec.lam));
      if (e > r) r = e;
    }
  }
  return r;
}

export function dormantMask(M) {
  const k = M.r;
  let dmax = -Infinity;
  for (let a = 0; a < k; a++) dmax = Math.max(dmax, M.a[a * k + a]);
  const thr = DORMANT_REL * Math.max(dmax, 1e-300);
  const mask = new Uint8Array(k);
  for (let a = 0; a < k; a++) mask[a] = M.a[a * k + a] <= thr ? 1 : 0;
  return mask;
}

function colResidual(m, d, u, y, k, psi, lam) {
  let r = 0;
  for (let a = 0; a < k; a++) {
    let g = -u[a];
    for (let b = 0; b < k; b++) g += m[a * k + b] * y[b];
    const e = Math.abs(y[a] - proxScalar(y[a] - g, psi, lam));
    if (e > r) r = e;
  }
  return r;
}

// Exact solve on y's active pattern (sign pattern for l1): z_A = M_AA^-1 (u_A - lam s_A), z = 0
// elsewhere. Factorizations are cached per pattern for the duration of one solve (work.cache).
function polish(M, u, y, lamP, work) {
  const k = M.r, m = M.a, z = work.z, idx = work.idx, rhs = work.rhs;
  let n = 0, key = 0;
  for (let a = 0; a < k; a++) if (y[a] !== 0) { idx[n++] = a; key += 2 ** a; }
  z.fill(0);
  if (!n) return z;
  let L = work.cache.get(key);
  if (L === undefined) {
    const S = new Mat(n, n);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) S.a[i * n + j] = m[idx[i] * k + idx[j]];
    L = cholesky(S);
    work.cache.set(key, L);
  }
  if (!L) return null;
  for (let i = 0; i < n; i++) rhs[i] = u[idx[i]] - lamP * Math.sign(y[idx[i]]);
  cholSolveVec(L, rhs.subarray(0, n));
  for (let i = 0; i < n; i++) z[idx[i]] = rhs[i];
  return z;
}

// Constrained solve of one column: cyclic coordinate descent (the f-I curve) interleaved with an
// exact solve on the current active pattern, accepted only where it passes the KKT check (as
// nmf/circuit.py solve_activity with polish=True, column by column). Unlike the reference, a warm
// start's own pattern is tried first (same unique optimum, usually found without any sweep).
// y is the warm start, in/out.
function solveColumn(M, d, u, y, spec, tol, maxSweeps, work, warm) {
  const k = M.r, m = M.a, psi = spec.psi, lam = spec.lam;
  const lamP = (psi === "l1" || psi === "nonneg_l1") ? lam : 0;
  let sweeps = 0;
  if (warm) {
    const z = polish(M, u, y, lamP, work);
    if (z) {
      const rz = colResidual(m, d, u, z, k, psi, lam);
      if (rz < tol) { y.set(z); return { sweeps, res: rz }; }
    }
  }
  let res = colResidual(m, d, u, y, k, psi, lam);
  while (res >= tol && sweeps < maxSweeps) {
    for (let s = 0; s < 3; s++) {
      for (let a = 0; a < k; a++) {
        let h = u[a];
        for (let b = 0; b < k; b++) if (b !== a) h -= m[a * k + b] * y[b];
        y[a] = proxScalar(h, psi, lam) / d[a];
      }
    }
    sweeps += 3;
    const z = polish(M, u, y, lamP, work);
    if (z && colResidual(m, d, u, z, k, psi, lam) < tol) y.set(z);
    res = colResidual(m, d, u, y, k, psi, lam);
  }
  return { sweeps, res };
}

// argmin_y 1/2 y'My - y'u + psi(y) for every column u of U (k x T).
// Signed: Cholesky solve. Constrained: per-column coordinate descent with polish, from Y0 (default
// 0); dormant units (M_aa <= 1e-12 max M_bb) are held at 0 and the rest solved without them.
// Returns {Y, sweeps (max over columns), residual, dormant}. Throws if M is not positive definite
// (signed) or has a non-positive live self-weight.
export function solveActivity(M, U, spec, { Y0 = null, tol = INFER_TOL, maxSweeps = INFER_MAX_SWEEPS } = {}) {
  const k = U.r, T = U.c;
  if (spec.psi === "signed") {
    const L = cholesky(M);
    if (!L) throw new Error("M not positive definite in signed inference");
    const Y = cholSolve(L, U);
    return { Y, sweeps: 0, residual: inferenceResidual(Y, U, M, spec), dormant: 0 };
  }
  const mask = dormantMask(M);
  const live = [];
  for (let a = 0; a < k; a++) if (!mask[a]) live.push(a);
  const nl = live.length;
  const Y = new Mat(k, T);
  if (nl === 0) return { Y, sweeps: 0, residual: 0, dormant: k };
  const Ml = nl === k ? M : submatrix(M, live);
  const d = new Float64Array(nl);
  for (let i = 0; i < nl; i++) d[i] = Ml.a[i * nl + i];
  for (let i = 0; i < nl; i++) if (!(d[i] > 0)) throw new Error("non-positive self-weight M_aa");
  const y = new Float64Array(nl), u = new Float64Array(nl);
  const work = { z: new Float64Array(nl), idx: new Int32Array(nl), rhs: new Float64Array(nl), cache: new Map() };
  let sweeps = 0, residual = 0;
  for (let t = 0; t < T; t++) {
    for (let i = 0; i < nl; i++) {
      u[i] = U.a[live[i] * T + t];
      y[i] = Y0 ? Y0.a[live[i] * T + t] : 0;
    }
    const r = solveColumn(Ml, d, u, y, spec, tol, maxSweeps, work, !!Y0);
    if (r.sweeps > sweeps) sweeps = r.sweeps;
    if (r.res > residual) residual = r.res;
    for (let i = 0; i < nl; i++) Y.a[live[i] * T + t] = y[i];
  }
  return { Y, sweeps, residual, dormant: k - nl };
}

export function infer(state, X, spec, opts = {}) {
  return solveActivity(state.M, drive(state, X), spec, opts);
}

// ----------------------------------------------------------------------------- moments and updates
// Cyx = Y X'/T, Cyy = Y Y'/T, ybar = mean over columns.
export function moments(Y, X) {
  const T = X.c;
  const Cyx = matmulABt(Y, X), Cyy = matmulABt(Y, Y);
  for (let i = 0; i < Cyx.a.length; i++) Cyx.a[i] /= T;
  for (let i = 0; i < Cyy.a.length; i++) Cyy.a[i] /= T;
  const k = Y.r, ybar = new Float64Array(k);
  for (let a = 0; a < k; a++) {
    let s = 0;
    for (let t = 0; t < T; t++) s += Y.a[a * T + t];
    ybar[a] = s / T;
  }
  return { Cyx, Cyy, ybar };
}

// (dW, dM, dtheta, g) per unit rate from moments: <yx'> - beta W, <yy'> - g(M), alpha <y> - beta theta.
export function plasticityTerms(state, mom, spec) {
  const { W, M, theta } = state;
  const g = gTarget(M, spec);
  const dW = new Mat(W.r, W.c), dM = new Mat(M.r, M.c), dth = new Float64Array(theta.length);
  for (let i = 0; i < W.a.length; i++) dW.a[i] = mom.Cyx.a[i] - spec.beta * W.a[i];
  for (let i = 0; i < M.a.length; i++) dM.a[i] = mom.Cyy.a[i] - g.a[i];
  for (let a = 0; a < theta.length; a++) dth[a] = spec.alpha * mom.ybar[a] - spec.beta * theta[a];
  return { dW, dM, dth, g };
}

// Relative fixed-point residual of the plasticity map (conventions.learn_residual).
export function learnResidualFromTerms(state, terms, spec) {
  const wn = Math.max(spec.beta * frob(state.W), 1e-12);
  let r = Math.max(frob(terms.dW) / wn, frob(terms.dM) / Math.max(frob(terms.g), 1e-12));
  if (hasTheta(spec)) {
    r = Math.max(r, frob(terms.dth) / Math.max(spec.beta * frob(state.theta), 1e-12));
  } else if (state.theta.some(v => v !== 0)) {
    r = Math.max(r, spec.beta * frob(state.theta) / wn);
  }
  return r;
}

export function learnResidual(state, Y, X, spec) {
  return learnResidualFromTerms(state, plasticityTerms(state, moments(Y, X), spec), spec);
}

// In place: W += eta_W dW, M += eta_M dM then re-symmetrised, theta += eta_theta dtheta.
export function applyUpdate(state, terms, rates) {
  const { W, M, theta } = state;
  for (let i = 0; i < W.a.length; i++) W.a[i] += rates.eta_W * terms.dW.a[i];
  for (let i = 0; i < M.a.length; i++) M.a[i] += rates.eta_M * terms.dM.a[i];
  symmetrize(M);
  for (let a = 0; a < theta.length; a++) theta[a] += rates.eta_theta * terms.dth[a];
}

// Smallest eigenvalue of M (signed) or of its live block (constrained), as nmf _min_eig.
export function minEigLive(M, spec) {
  if (spec.psi === "signed") return eigvalsh(M)[0];
  const mask = dormantMask(M), live = [];
  for (let a = 0; a < M.r; a++) if (!mask[a]) live.push(a);
  if (!live.length) return 0;
  return eigvalsh(submatrix(M, live))[0];
}

export function mIsBroken(M, spec) {
  return !allFinite(M) || !(minEigLive(M, spec) > 0);
}

// ----------------------------------------------------------------------------- objective
// Reduced objective J(Y) (MATH.md 2.1.1); at p = 1 the indicator term is omitted (report
// whiteningViolation separately).
export function objectiveFromMoments(mom, Y, spec) {
  const { Cyx, Cyy, ybar } = mom;
  let val = -0.5 / spec.beta * sumSq(Cyx.a) + 0.5 * spec.alpha / spec.beta * sumSq(ybar);
  if (spec.p > 1) {
    const q = spec.p / (spec.p - 1);
    const w = eigvalsh(Cyy);
    let s = 0;
    for (const x of w) s += Math.pow(Math.max(x, 0) / spec.gamma, q);
    val += spec.gamma * (spec.p - 1) / (2 * spec.p) * s;
  }
  if (spec.psi === "l1") val += spec.lam * sumAbs(Y.a) / Y.c;
  else if (spec.psi === "nonneg_l1") val += spec.lam * sum(Y.a) / Y.c;
  return val;
}

export function objective(Y, X, spec) {
  return objectiveFromMoments(moments(Y, X), Y, spec);
}

// |<yy'> - gamma I|_F
export function whiteningViolation(Y, spec) {
  const T = Y.c, k = Y.r;
  const C = matmulABt(Y, Y);
  let s = 0;
  for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) {
    const v = C.a[i * k + j] / T - (i === j ? spec.gamma : 0);
    s += v * v;
  }
  return Math.sqrt(s);
}

// (gamma/beta) K_alpha = (gamma/beta)(X'X - alpha 1 1'), T x T.
export function targetGram(X, spec) {
  const T = X.c, d = X.r, K = new Mat(T, T), f = spec.gamma / spec.beta;
  for (let s = 0; s < T; s++) for (let t = s; t < T; t++) {
    let v = 0;
    for (let i = 0; i < d; i++) v += X.a[i * T + s] * X.a[i * T + t];
    v = f * (v - spec.alpha);
    K.a[s * T + t] = v; K.a[t * T + s] = v;
  }
  return K;
}

// Y'Y (T x T): the response Gram, one rank-one tile f_a f_a' per neuron.
export function responseGram(Y) {
  const T = Y.c, k = Y.r, G = new Mat(T, T);
  for (let s = 0; s < T; s++) for (let t = s; t < T; t++) {
    let v = 0;
    for (let a = 0; a < k; a++) v += Y.a[a * T + s] * Y.a[a * T + t];
    G.a[s * T + t] = v; G.a[t * T + s] = v;
  }
  return G;
}

// Data-side constants for a fast Gram error: |(g/b)K_alpha|_F^2 and the row sums.
export function gramContext(X, spec) {
  const T = X.c, d = X.r, f = spec.gamma / spec.beta;
  const XXt = matmulABt(X, X);       // d x d
  const xs = new Float64Array(d);    // X 1
  for (let i = 0; i < d; i++) { let s = 0; for (let t = 0; t < T; t++) s += X.a[i * T + t]; xs[i] = s; }
  // |K - a 1 1'|^2 = |X'X|^2 - 2a |X 1|^2 + a^2 T^2,   |X'X|_F = |X X'|_F
  const a = spec.alpha;
  const kk = f * f * (sumSq(XXt.a) - 2 * a * sumSq(xs) + a * a * T * T);
  return { X, spec, f, kNorm2: kk };
}

// |(gamma/beta) K_alpha - Y'Y|_F / |(gamma/beta) K_alpha|_F, computed from k x d and k x k moments,
// falling back to the explicit T x T difference when the error is small (cancellation).
export function gramError(Y, X, spec, ctx = null) {
  ctx = ctx || gramContext(X, spec);
  const T = X.c, k = Y.r, a = spec.alpha, f = ctx.f;
  const YXt = matmulABt(Y, X), YYt = matmulABt(Y, Y);
  const ys = new Float64Array(k);
  for (let i = 0; i < k; i++) { let s = 0; for (let t = 0; t < T; t++) s += Y.a[i * T + t]; ys[i] = s; }
  const cross = f * (sumSq(YXt.a) - a * sumSq(ys));    // tr((g/b)K_alpha Y'Y)
  const e2 = ctx.kNorm2 - 2 * cross + sumSq(YYt.a);
  const rel = Math.sqrt(Math.max(e2, 0) / ctx.kNorm2);
  if (rel > 1e-3) return rel;
  const K = targetGram(X, spec), G = responseGram(Y);
  let s = 0;
  for (let i = 0; i < K.a.length; i++) { const v = K.a[i] - G.a[i]; s += v * v; }
  return Math.sqrt(s / ctx.kNorm2);
}

// Inner optima of L for a given Y: W* = Cyx/beta, theta* = alpha ybar/beta, M* = (Cyy/gamma)^(1/(p-1))
// (M* = null at p = 1).
export function optimalSynapses(Y, X, spec, mom = null) {
  mom = mom || moments(Y, X);
  const W = mom.Cyx.copy();
  for (let i = 0; i < W.a.length; i++) W.a[i] /= spec.beta;
  const theta = mom.ybar.map(v => spec.alpha / spec.beta * v);
  let M = null;
  if (spec.p === 2) {
    M = mom.Cyy.copy();
    for (let i = 0; i < M.a.length; i++) M.a[i] /= spec.gamma;
  } else if (spec.p !== 1) {
    const C = mom.Cyy.copy();
    for (let i = 0; i < C.a.length; i++) C.a[i] /= spec.gamma;
    M = matPow(C, 1 / (spec.p - 1));
  }
  return { W, M, theta };
}

// ----------------------------------------------------------------------------- small helpers
export function sumSq(a) { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * a[i]; return s; }
export function sum(a) { let s = 0; for (let i = 0; i < a.length; i++) s += a[i]; return s; }
export function sumAbs(a) { let s = 0; for (let i = 0; i < a.length; i++) s += Math.abs(a[i]); return s; }
