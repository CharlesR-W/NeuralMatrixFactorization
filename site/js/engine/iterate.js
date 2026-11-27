// The factorization iterate: the circuit's objective J(Y) optimised directly in factor space
// (MATH.md section 3; port of nmf/iterate.py). One iterate step uses all T samples, so it lines up
// with one batch step or one online epoch of the circuit.
//
// Preconditioners:
//   "none"        plain proximal gradient  y <- prox_{s psi}(y - s G),  G = M* y - W* x + theta*
//   "diag"        diag(M*)/s (separable, any psi)
//   "full"        M*/s (signed only)
//   "ema"         P_{n+1} = (1 - eta_P) P_n + eta_P <yy'>(Y_n);
//                 y_{n+1} = argmin 1/2 y'P y - y'(P y_n - s G_n) + s psi(y)              (p = 2)
//   "ema_memory"  as "ema" plus (1 - s) Gamma_n in the linear term and the penalty unscaled; with
//                 s = eta_P = eta and unit gains it reproduces the batch circuit exactly (3.2.1)
// p = 1 (whitening target, signed only): gradient step on -(|Cyx|^2 - alpha|ybar|^2)/(2 beta) then the
// polar projection onto <yy'> = gamma I, whatever the preconditioner.

import { Mat, matmul, matmulABt, solve, invSqrt, allFinite } from "./linalg.js";
import { moments, optimalSynapses, prox, solveActivity, objective, gramError, gramContext, whiteningViolation,
  drive, infer, INFER_TOL } from "./circuit.js";

// G[:, t] = M* y_t - W* x_t + theta* (= T dJ_smooth/dy_t), and M*.
export function factorGradient(Y, X, spec) {
  const { W, M, theta } = optimalSynapses(Y, X, spec);
  const G = matmul(M, Y), WX = matmul(W, X), T = Y.c;
  for (let a = 0; a < G.r; a++) for (let t = 0; t < T; t++) G.a[a * T + t] += theta[a] - WX.a[a * T + t];
  return { G, M };
}

// One step. P is the preconditioner memory: a Mat for "ema", [P, Gamma] for "ema_memory", else null.
// Returns {Y, P}.
export function iterateStep(Y, X, spec, s, precond = "none", P = null, etaP = null, inferTol = INFER_TOL) {
  const T = X.c, k = Y.r;
  if (spec.p === 1) {
    if (spec.psi !== "signed") throw new Error("whitening iterate implemented for signed psi only");
    const { W, theta } = optimalSynapses(Y, X, spec);
    const Z = matmul(W, X);
    for (let a = 0; a < k; a++) for (let t = 0; t < T; t++) Z.a[a * T + t] = Y.a[a * T + t] + s * (Z.a[a * T + t] - theta[a]);
    const C = matmulABt(Z, Z);
    for (let i = 0; i < C.a.length; i++) C.a[i] /= T;
    const R = invSqrt(C);
    const Yn = matmul(R, Z);
    const g = Math.sqrt(spec.gamma);
    for (let i = 0; i < Yn.a.length; i++) Yn.a[i] *= g;
    return { Y: Yn, P };
  }
  if (precond === "ema" || precond === "ema_memory") {
    if (spec.p !== 2) throw new Error("ema iterate defined for p = 2");
    const mem = precond === "ema_memory";
    if (mem && (spec.beta !== 1 || spec.gamma !== 1)) throw new Error("ema_memory identity needs p = 2, beta = gamma = 1");
    const P0 = mem ? P[0] : P, Gam = mem ? P[1] : null;
    const mom = moments(Y, X);
    const Pn = new Mat(k, k);
    for (let i = 0; i < Pn.a.length; i++) Pn.a[i] = (1 - etaP) * P0.a[i] + etaP * mom.Cyy.a[i];
    // G = Cyy/gamma Y - Cyx/beta X + alpha/beta ybar
    const G = matmul(mom.Cyy, Y), CX = matmul(mom.Cyx, X);
    for (let a = 0; a < k; a++) for (let t = 0; t < T; t++) {
      const i = a * T + t;
      G.a[i] = G.a[i] / spec.gamma - CX.a[i] / spec.beta + spec.alpha / spec.beta * mom.ybar[a];
    }
    const PY = matmul(Pn, Y);
    if (mem) {
      const b = new Mat(k, T);
      for (let i = 0; i < b.a.length; i++) b.a[i] = PY.a[i] - s * G.a[i] + (1 - s) * Gam.a[i];
      const Yn = solveActivity(Pn, b, spec, { Y0: Y, tol: inferTol }).Y;
      const PYn = matmul(Pn, Yn);
      const Gn = new Mat(k, T);
      for (let i = 0; i < Gn.a.length; i++) Gn.a[i] = b.a[i] - PYn.a[i];
      return { Y: Yn, P: [Pn, Gn] };
    }
    // argmin 1/2 y'(Pn/s) y - y'(Pn y_n/s - G) + psi
    const Ps = new Mat(k, k), b = new Mat(k, T);
    for (let i = 0; i < Ps.a.length; i++) Ps.a[i] = Pn.a[i] / s;
    for (let i = 0; i < b.a.length; i++) b.a[i] = PY.a[i] / s - G.a[i];
    const Yn = solveActivity(Ps, b, spec, { Y0: Y, tol: inferTol }).Y;
    return { Y: Yn, P: Pn };
  }
  const { G, M } = factorGradient(Y, X, spec);
  if (precond === "none") {
    const Z = new Mat(k, T);
    for (let i = 0; i < Z.a.length; i++) Z.a[i] = Y.a[i] - s * G.a[i];
    return { Y: prox(Z, spec, s), P };
  }
  if (precond === "diag") {
    const out = new Mat(k, T);
    for (let a = 0; a < k; a++) {
      const di = 1 / M.a[a * k + a];
      const row = new Mat(1, T);
      for (let t = 0; t < T; t++) row.a[t] = Y.a[a * T + t] - s * di * G.a[a * T + t];
      const pr = prox(row, spec, s * di);
      out.a.set(pr.a, a * T);
    }
    return { Y: out, P };
  }
  if (precond === "full") {
    if (spec.psi !== "signed") throw new Error("full preconditioning needs signed psi (the prox is not separable)");
    const D = solve(M, G);
    const out = new Mat(k, T);
    for (let i = 0; i < out.a.length; i++) out.a[i] = Y.a[i] - s * D.a[i];
    return { Y: out, P };
  }
  throw new Error(`unknown preconditioner ${precond}`);
}

// A stepper for the iterate with the shared readouts of MATH.md 3.5.
//   new Iterate({X, spec, s, precond, etaP, Y0, P0, H0})
//   Y0 the initial code; P0 (= circuit M0) for "ema" / "ema_memory"; H0 (= W0 X - theta0 1' - M0 Y0) for
//   "ema_memory". etaP defaults to s.
// snapshot().res is max|Y_n - Y_{n-1}|/s for the step that produced Y_n (nmf/iterate.py attributes
// the same number to step n-1); 0 at n = 0.
export class Iterate {
  constructor({ X, spec, s, precond = "none", etaP = null, Y0, P0 = null, H0 = null, inferTol = INFER_TOL }) {
    this.X = X; this.spec = spec; this.s = s; this.precond = precond; this.etaP = etaP ?? s;
    this.inferTol = inferTol;
    this._init = { Y0: Y0.copy(), P0: P0 ? P0.copy() : null, H0: H0 ? H0.copy() : null };
    this._gctx = gramContext(X, spec);
    this.reset();
  }
  reset() {
    const { Y0, P0, H0 } = this._init;
    this.Y = Y0.copy();
    if (this.precond === "ema_memory") {
      if (!P0 || !H0) throw new Error("ema_memory needs P0 and H0");
      this.P = [P0.copy(), H0.copy()];
    } else if (this.precond === "ema") {
      if (!P0) throw new Error("ema needs P0");
      this.P = P0.copy();
    } else this.P = null;
    this.n = 0;
    this.res = 0;
    this.reason = "running";
    this._snap = null;
  }
  // n iterate steps (stops early, with reason "nonfinite", if the code blows up).
  step(n = 1) {
    for (let i = 0; i < n && this.reason === "running"; i++) {
      let out;
      try {
        out = iterateStep(this.Y, this.X, this.spec, this.s, this.precond, this.P, this.etaP, this.inferTol);
      } catch (e) {
        this.reason = "failed";
        this.error = String(e.message || e);
        break;
      }
      if (!allFinite(out.Y)) { this.reason = "nonfinite"; break; }
      let d = 0;
      for (let j = 0; j < out.Y.a.length; j++) d = Math.max(d, Math.abs(out.Y.a[j] - this.Y.a[j]));
      this.res = d / this.s;
      this.Y = out.Y; this.P = out.P; this.n++;
      this._snap = null;
    }
    return this.snapshot();
  }
  snapshot({ gram = true } = {}) {
    // only the derived numbers are cached (invalidated by every step); status is read live
    if (!this._snap || (gram && this._snap.gramErr === undefined)) {
      const c = { J: objective(this.Y, this.X, this.spec) };
      if (this.spec.p === 1) c.whitenViol = whiteningViolation(this.Y, this.spec);
      if (gram) c.gramErr = gramError(this.Y, this.X, this.spec, this._gctx);
      this._snap = c;
    }
    return {
      n: this.n, Y: this.Y, res: this.res, reason: this.reason, error: this.error ?? null,
      P: this.precond === "ema_memory" ? this.P[0] : this.P, ...this._snap,
    };
  }
}

// The iterate initialised from a circuit state per MATH.md 3.5: Y0 = infer(W0, M0, theta0; X),
// P0 = M0, H0 = W0 X - theta0 1' - M0 Y0.
export function iterateFromState(state, X, spec, { s, precond = "none", etaP = null, inferTol = INFER_TOL } = {}) {
  const Y0 = infer(state, X, spec, { tol: inferTol }).Y;
  const H0 = drive(state, X);
  const MY = matmul(state.M, Y0);
  for (let i = 0; i < H0.a.length; i++) H0.a[i] -= MY.a[i];
  return new Iterate({ X, spec, s, precond, etaP, Y0, P0: state.M, H0, inferTol });
}
