// Readouts used across the sections (ports of nmf/analysis.py and nmf/readout.py; MATH.md section 7).
//
// Response readouts take a code Y (k x T) and the dataset's stimulus metadata. Weight readouts take
// W, M, theta and list every other input they need; none of them uses the data X.

import { Mat, matmul, matmulABt, solve, inv, eigh, eigvalsh, frob } from "./linalg.js";
import { gTarget, solveActivity, drive } from "./circuit.js";

// field-statistic thresholds (conventions.field_stats)
export const LIVE_REL = 1e-3;
export const SUPPORT_REL = 1e-6;
export const COVER_REL = 0.01;
export const LOBE_REL = 0.05;

const TAU = 2 * Math.PI;
const mod2pi = x => ((x % TAU) + TAU) % TAU;

function runs(mask) {
  // number of circular runs of true values
  const n = mask.length;
  let any = false, all = true;
  for (let i = 0; i < n; i++) { if (mask[i]) any = true; else all = false; }
  if (all) return 1;
  if (!any) return 0;
  let s = 0;
  for (let i = 0; i < n; i++) if (mask[i] && !mask[(i - 1 + n) % n]) s++;
  return s;
}

function median(xs) {
  const s = Array.from(xs).sort((a, b) => a - b), n = s.length;
  if (!n) return NaN;
  return n % 2 ? s[(n - 1) / 2] : 0.5 * (s[n / 2 - 1] + s[n / 2]);
}

// Receptive-field statistics over stimulus angles theta (ring datasets); nmf/analysis.py field_stats.
// Returns per-unit arrays (live, centre, resultant, peak, width in degrees, lobes, majorLobes) and
// scalars nLive, spacingCV, coverage, fracNegative, widthMedian/Min/Max and majorLobesMax over live units.
export function fieldStats(Y, theta) {
  const k = Y.r, T = Y.c, y = Y.a;
  let amax = 0;
  for (let i = 0; i < y.length; i++) amax = Math.max(amax, Math.abs(y[i]));
  const live = new Array(k).fill(false), centre = new Float64Array(k), resultant = new Float64Array(k);
  const peak = new Float64Array(k), width = new Float64Array(k), lobes = new Int32Array(k), major = new Int32Array(k);
  for (let a = 0; a < k; a++) {
    let am = 0, im = 0, zr = 0, zi = 0, sa = 0;
    for (let t = 0; t < T; t++) {
      const v = Math.abs(y[a * T + t]);
      if (v > am) { am = v; im = t; }
      zr += v * Math.cos(theta[t]); zi += v * Math.sin(theta[t]); sa += v;
    }
    live[a] = am > LIVE_REL * amax;
    centre[a] = mod2pi(Math.atan2(zi, zr));
    resultant[a] = Math.hypot(zr, zi) / Math.max(sa, 1e-300);
    peak[a] = theta[im];
    if (!live[a]) continue;
    const thr = SUPPORT_REL * am, big = LOBE_REL * am;
    const pos = [], neg = [], bp = [], bn = [];
    let cnt = 0;
    for (let t = 0; t < T; t++) {
      const v = y[a * T + t];
      pos.push(v > thr); neg.push(v < -thr); bp.push(v > big); bn.push(v < -big);
      if (v > thr || v < -thr) cnt++;
    }
    width[a] = cnt * 360 / T;
    lobes[a] = runs(pos) + runs(neg);
    major[a] = runs(bp) + runs(bn);
  }
  const cl = [];
  for (let a = 0; a < k; a++) if (live[a]) cl.push(centre[a]);
  cl.sort((p, q) => p - q);
  let spacingCV = NaN;
  if (cl.length >= 2) {
    const gaps = [];
    for (let i = 0; i < cl.length; i++) gaps.push((i + 1 < cl.length ? cl[i + 1] : cl[0] + TAU) - cl[i]);
    const mean = gaps.reduce((s, g) => s + g, 0) / gaps.length;
    const sd = Math.sqrt(gaps.reduce((s, g) => s + (g - mean) ** 2, 0) / gaps.length);
    spacingCV = sd / mean;
  }
  let coverage = 0;
  const nLive = live.filter(Boolean).length;
  if (nLive) {
    let c = 0;
    for (let t = 0; t < T; t++) {
      let m = 0;
      for (let a = 0; a < k; a++) if (live[a]) m = Math.max(m, Math.abs(y[a * T + t]));
      if (m > COVER_REL * amax) c++;
    }
    coverage = c / T;
  }
  let nNeg = 0, nAct = 0;
  for (let i = 0; i < y.length; i++) {
    if (y[i] < -SUPPORT_REL * amax) nNeg++;
    if (Math.abs(y[i]) > SUPPORT_REL * amax) nAct++;
  }
  const lw = [], lm = [];
  for (let a = 0; a < k; a++) if (live[a]) { lw.push(width[a]); lm.push(major[a]); }
  return {
    live, nLive, centre, resultant, peak, width, lobes, majorLobes: major, spacingCV, coverage,
    fracNegative: nNeg / Math.max(nAct, 1),
    widthMedian: median(lw), widthMin: lw.length ? Math.min(...lw) : NaN, widthMax: lw.length ? Math.max(...lw) : NaN,
    majorLobesMax: lm.length ? Math.max(...lm) : 0,
  };
}

// Eigenvalues of <yy'> in descending order.
export function outputSpectrum(Y) {
  const C = matmulABt(Y, Y);
  for (let i = 0; i < C.a.length; i++) C.a[i] /= Y.c;
  return Array.from(eigvalsh(C)).reverse();
}

// Per-unit phase lock |sum_t y e^{i phase}| / sum_t y (nonnegative codes).
export function phaseLock(Y, phase) {
  const k = Y.r, T = Y.c, out = new Float64Array(k);
  for (let a = 0; a < k; a++) {
    let zr = 0, zi = 0, s = 0;
    for (let t = 0; t < T; t++) { const v = Y.a[a * T + t]; zr += v * Math.cos(phase[t]); zi += v * Math.sin(phase[t]); s += v; }
    out[a] = Math.hypot(zr, zi) / Math.max(s, 1e-300);
  }
  return out;
}

// In-sample population-vector decode error in degrees (chance 90) and the fraction of samples used.
export function phaseDecodeError(Y, phase) {
  const k = Y.r, T = Y.c, cen = new Float64Array(k);
  for (let a = 0; a < k; a++) {
    let zr = 0, zi = 0;
    for (let t = 0; t < T; t++) { const v = Y.a[a * T + t]; zr += v * Math.cos(phase[t]); zi += v * Math.sin(phase[t]); }
    cen[a] = Math.atan2(zi, zr);
  }
  let err = 0, n = 0;
  for (let t = 0; t < T; t++) {
    let zr = 0, zi = 0, s = 0;
    for (let a = 0; a < k; a++) { const v = Y.a[a * T + t]; zr += v * Math.cos(cen[a]); zi += v * Math.sin(cen[a]); s += v; }
    if (!(s > 0)) continue;
    const dlt = Math.atan2(zi, zr) - phase[t];
    err += Math.abs(Math.atan2(Math.sin(dlt), Math.cos(dlt))) * 180 / Math.PI;
    n++;
  }
  return { err: n ? err / n : 90, frac: n / T };
}

// Per-unit R^2 of a least-squares fit a + b cos(phase) + c sin(phase) (signed codes).
export function phaseR2(Y, phase) {
  const k = Y.r, T = Y.c, out = new Float64Array(k);
  const A = new Mat(T, 3);
  for (let t = 0; t < T; t++) { A.a[3 * t] = 1; A.a[3 * t + 1] = Math.cos(phase[t]); A.a[3 * t + 2] = Math.sin(phase[t]); }
  const AtA = new Mat(3, 3);
  for (let t = 0; t < T; t++) for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) AtA.a[i * 3 + j] += A.a[3 * t + i] * A.a[3 * t + j];
  for (let a = 0; a < k; a++) {
    const b = new Mat(3, 1);
    let mean = 0;
    for (let t = 0; t < T; t++) { const v = Y.a[a * T + t]; mean += v; for (let i = 0; i < 3; i++) b.a[i] += A.a[3 * t + i] * v; }
    mean /= T;
    const c = solve(AtA, b).a;
    let rm = 0, r2 = 0, v2 = 0;
    const res = new Float64Array(T);
    for (let t = 0; t < T; t++) {
      const v = Y.a[a * T + t];
      res[t] = v - (c[0] + c[1] * A.a[3 * t + 1] + c[2] * A.a[3 * t + 2]);
      rm += res[t];
      v2 += (v - mean) ** 2;
    }
    rm /= T;
    for (let t = 0; t < T; t++) r2 += (res[t] - rm) ** 2;
    out[a] = 1 - (r2 / T) / Math.max(v2 / T, 1e-300);
  }
  return out;
}

// The scalar readouts the manifest records for a code (nmf/presets.py readouts): J and gram_err are
// supplied by the caller; this adds field statistics (ring), phase statistics (rotation) and the
// output spectrum (signed).
export function codeReadouts(Y, M, dataset, spec) {
  const s = {};
  if (dataset.theta) {
    const fs = fieldStats(Y, dataset.theta);
    Object.assign(s, {
      n_live: fs.nLive, spacing_cv: fs.spacingCV, width_median: fs.widthMedian, width_min: fs.widthMin,
      width_max: fs.widthMax, major_lobes_max: fs.majorLobesMax, frac_negative: fs.fracNegative, coverage: fs.coverage,
    });
  }
  if (dataset.phase) {
    if (spec.psi === "signed") s.phase_r2_mean = mean(phaseR2(Y, dataset.phase));
    else {
      s.phase_lock_mean = mean(phaseLock(Y, dataset.phase));
      s.decode_err_deg = phaseDecodeError(Y, dataset.phase).err;
    }
  }
  if (spec.psi === "signed") {
    s.spectrum = outputSpectrum(Y);
    s.M_eigs = Array.from(eigvalsh(M)).reverse();
  }
  return s;
}

const mean = a => { let s = 0; for (const v of a) s += v; return s / a.length; };

// ============================================================================= weight readouts (section 7)
// --- exact readouts, signed linear circuit (7.1)

// F = M^-1 W: the map y = F x of the signed circuit with theta = 0 (any state); with a shift it is only
// the linear part of y = M^-1 (W x - theta). The next four readouts assume signed, alpha = 0 (MATH.md 7.1).
export function filters(W, M) { return solve(M, W); }

// <yy'> = beta W W' M^-1 at a fixed point of the W rule (any lateral rule). Needs beta.
export function outputCov(W, M, beta = 1) {
  const C = matmul(matmulABt(W, W), inv(M));
  for (let i = 0; i < C.a.length; i++) C.a[i] *= beta;
  return C;
}

// P_W C P_W = beta W'(WW')^-1 M W (fixed point of the W rule, W of full row rank). Needs beta.
export function retainedCov(W, M, beta = 1) {
  const WWt = matmulABt(W, W);
  const Z = solve(WWt, matmul(M, W));            // k x d
  const out = new Mat(W.c, W.c);
  for (let i = 0; i < W.c; i++) for (let j = 0; j < W.c; j++) {
    let s = 0;
    for (let a = 0; a < W.r; a++) s += W.a[a * W.c + i] * Z.a[a * W.c + j];
    out.a[i * W.c + j] = beta * s;
  }
  return out;
}

// |[WW', M]|_F / (|WW'|_F |M|_F): zero at every fixed point of the W rule (signed, exact inference).
export function commutator(W, M) {
  const A = matmulABt(W, W);
  const AM = matmul(A, M), MA = matmul(M, A);
  let s = 0;
  for (let i = 0; i < AM.a.length; i++) s += (AM.a[i] - MA.a[i]) ** 2;
  return Math.sqrt(s) / (frob(A) * frob(M));
}

// Eigenvalues mu_i of M (descending) and omega_i = v_i' W W' v_i in M's eigenbasis.
export function spectralPairs(W, M) {
  const { w, V } = eigh(M);
  const A = matmulABt(W, W), k = M.r;
  const pairs = [];
  for (let i = 0; i < k; i++) {
    let om = 0;
    for (let a = 0; a < k; a++) for (let b = 0; b < k; b++) om += V.a[a * k + i] * A.a[a * k + b] * V.a[b * k + i];
    pairs.push([w[i], om]);
  }
  pairs.sort((p, q) => q[0] - p[0]);
  return { mu: pairs.map(p => p[0]), omega: pairs.map(p => p[1]) };
}

// --- conditional estimate of p (7.3): family dM ~ <yy'> - gamma M^(p-1), dW ~ <yx'> - beta W,
// fixed points omega_i = (gamma/beta) mu_i^p.
//   gamma given:  per-mode p_i = log(beta omega_i/gamma)/log mu_i, identified iff some mu_i != 1
//                 (|log mu| > 1e-3); p is their mean.
//   gamma null:   least-squares line log omega = log(gamma/beta) + p log mu, identified iff M has
//                 two distinct eigenvalues.
export function estimateP(W, M, { beta = 1, gamma = null } = {}) {
  const { mu, omega } = spectralPairs(W, M);
  const lm = mu.map(Math.log), lo = omega.map(Math.log);
  if (gamma !== null && gamma !== undefined) {
    const per = lm.map((l, i) => Math.abs(l) > 1e-3 ? (Math.log(beta / gamma) + lo[i]) / l : NaN);
    const ok = per.filter(v => !Number.isNaN(v));
    return { p: ok.length ? mean(ok) : NaN, logGain: Math.log(gamma / beta), identifiable: ok.length > 0, perMode: per };
  }
  const spread = Math.max(...lm) - Math.min(...lm);
  if (spread < 1e-6) return { p: NaN, logGain: NaN, identifiable: false, perMode: null };
  const n = lm.length, mx = mean(lm), my = mean(lo);
  let sxy = 0, sxx = 0;
  for (let i = 0; i < n; i++) { sxy += (lm[i] - mx) * (lo[i] - my); sxx += (lm[i] - mx) ** 2; }
  const p = sxy / sxx;
  return { p, logGain: my - p * mx, identifiable: true, perMode: null };
}

// --- any psi (7.2)

// D = beta W W' - g(M) M; at a fixed point D = <y (theta + d psi(y))'>. Needs beta, gamma, p.
export function kktGap(W, M, spec) {
  const D = matmulABt(W, W);
  const GM = matmul(gTarget(M, spec), M);
  for (let i = 0; i < D.a.length; i++) D.a[i] = spec.beta * D.a[i] - GM.a[i];
  return D;
}

// <y_a> = beta theta_a / alpha (alpha > 0, fixed point of the theta rule).
export function meanRateFromTheta(theta, spec) { return theta.map(v => spec.beta * v / spec.alpha); }

// <y_a> = beta (W v)_a for a constant-sum code (v'x = 1 for every stimulus). Needs beta and v.
export function meanRateFromCode(W, v, spec) {
  const out = new Float64Array(W.r);
  for (let a = 0; a < W.r; a++) { let s = 0; for (let i = 0; i < W.c; i++) s += W.a[a * W.c + i] * v[i]; out[a] = spec.beta * s; }
  return out;
}

// alpha_a = theta_a / (W v)_a for every unit (constant-sum code, fixed point); spread = consistency.
export function estimateAlpha(W, theta, v) {
  const wv = meanRateFromCode(W, v, { beta: 1 });
  return theta.map((t, a) => t / wv[a]);
}

// nonneg_l1 at a fixed point: lam_a = D_aa / <y_a> - theta_a (ybar from either mean-rate readout).
export function estimateLam(W, M, theta, spec, ybar) {
  const D = kktGap(W, M, spec), k = M.r;
  return theta.map((t, a) => D.a[a * k + a] / ybar[a] - t);
}

// <y_a>^2 / <y_a^2> = (beta theta_a/alpha)^2 / (gamma M_aa) (p = 2, alpha > 0, fixed point).
export function lifetimeSparseness(theta, M, spec) {
  const yb = meanRateFromTheta(theta, spec), k = M.r;
  return yb.map((v, a) => v * v / (spec.gamma * M.a[a * k + a]));
}

// Circular mean of each W row over the inputs' preferred angles phi (radians in [0, 2 pi)) and the
// resultant length relative to the row sum.
export function wRowCentre(W, phi) {
  const k = W.r, d = W.c, centre = new Float64Array(k), resultant = new Float64Array(k);
  for (let a = 0; a < k; a++) {
    let zr = 0, zi = 0, s = 0;
    for (let i = 0; i < d; i++) { const w = W.a[a * d + i]; zr += w * Math.cos(phi[i]); zi += w * Math.sin(phi[i]); s += w; }
    centre[a] = mod2pi(Math.atan2(zi, zr));
    resultant[a] = Math.hypot(zr, zi) / s;
  }
  return { centre, resultant };
}

// Response-weighted circular mean of each field over the stimulus angles, and the angle of its maximum.
export function fieldCentre(Y, thetaGrid) {
  const k = Y.r, T = Y.c, cm = new Float64Array(k), peak = new Float64Array(k);
  for (let a = 0; a < k; a++) {
    let zr = 0, zi = 0, best = -Infinity, ib = 0;
    for (let t = 0; t < T; t++) {
      const v = Y.a[a * T + t];
      zr += v * Math.cos(thetaGrid[t]); zi += v * Math.sin(thetaGrid[t]);
      if (v > best) { best = v; ib = t; }
    }
    cm[a] = mod2pi(Math.atan2(zi, zr));
    peak[a] = thetaGrid[ib];
  }
  return { centre: cm, peak };
}

// M_ab / sqrt(M_aa M_bb) (cosine similarity of the fields at a p = 2 fixed point).
export function coactivation(M) {
  const k = M.r, out = new Mat(k, k);
  for (let a = 0; a < k; a++) for (let b = 0; b < k; b++) out.a[a * k + b] = M.a[a * k + b] / Math.sqrt(M.a[a * k + a] * M.a[b * k + b]);
  return out;
}

// Sign convention for single-sign signed (l1) units: S = diag(sign ybar). Returns {W, M, Y} flipped
// (SW, SMS, SY) so readouts do not depend on each unit's arbitrary sign (MATH.md 7.2).
export function signNormalise(W, M, Y) {
  const k = W.r, T = Y ? Y.c : 0, s = new Float64Array(k);
  for (let a = 0; a < k; a++) {
    let m = 0;
    if (Y) for (let t = 0; t < T; t++) m += Y.a[a * T + t];
    else for (let i = 0; i < W.c; i++) m += W.a[a * W.c + i];
    s[a] = m < 0 ? -1 : 1;
  }
  const W2 = W.copy(), M2 = M.copy(), Y2 = Y ? Y.copy() : null;
  for (let a = 0; a < k; a++) {
    for (let i = 0; i < W.c; i++) W2.a[a * W.c + i] *= s[a];
    for (let b = 0; b < k; b++) M2.a[a * k + b] *= s[a] * s[b];
    if (Y2) for (let t = 0; t < T; t++) Y2.a[a * T + t] *= s[a];
  }
  return { W: W2, M: M2, Y: Y2, signs: s };
}

// Responses to probe stimuli (d x n) with frozen weights: needs W, M, theta (the bias), psi and the
// probes' encoding, not the data distribution.
export function frozenFields(W, M, theta, spec, probes, opts = {}) {
  return solveActivity(M, drive({ W, M, theta }, probes), spec, opts).Y;
}
