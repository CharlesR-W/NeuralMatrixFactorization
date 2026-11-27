// Small dense linear algebra on row-major Float64Array matrices (k <= ~24, d <= ~16, T <= ~400).
// A matrix is a Mat {r, c, a}; a[i * c + j] is entry (i, j). Everything here is exact up to
// rounding (no iterative approximations except the cyclic Jacobi eigensolver, run to machine
// precision).

export class Mat {
  constructor(r, c, a) {
    this.r = r;
    this.c = c;
    this.a = a || new Float64Array(r * c);
  }
  static from(rows) {
    // nested array of rows (or a flat array with r, c given via Mat constructor)
    const r = rows.length;
    const c = r ? rows[0].length : 0;
    const m = new Mat(r, c);
    for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) m.a[i * c + j] = rows[i][j];
    return m;
  }
  static eye(n, s = 1) {
    const m = new Mat(n, n);
    for (let i = 0; i < n; i++) m.a[i * n + i] = s;
    return m;
  }
  get(i, j) { return this.a[i * this.c + j]; }
  set(i, j, v) { this.a[i * this.c + j] = v; }
  row(i) { return this.a.subarray(i * this.c, (i + 1) * this.c); }
  copy() { return new Mat(this.r, this.c, this.a.slice()); }
  toRows() {
    const out = [];
    for (let i = 0; i < this.r; i++) out.push(Array.from(this.row(i)));
    return out;
  }
}

export function vec(n) { return new Float64Array(n); }

export function matmul(A, B, out) {
  // A (r x n) B (n x c)
  const r = A.r, n = A.c, c = B.c;
  const C = out || new Mat(r, c);
  const a = A.a, b = B.a, o = C.a;
  o.fill(0);
  for (let i = 0; i < r; i++) {
    const io = i * c, ia = i * n;
    for (let l = 0; l < n; l++) {
      const v = a[ia + l];
      if (v === 0) continue;
      const lb = l * c;
      for (let j = 0; j < c; j++) o[io + j] += v * b[lb + j];
    }
  }
  return C;
}

export function matmulABt(A, B, out) {
  // A (r x n) B' with B (c x n): out_ij = sum_l A_il B_jl
  const r = A.r, n = A.c, c = B.r;
  const C = out || new Mat(r, c);
  const a = A.a, b = B.a, o = C.a;
  for (let i = 0; i < r; i++) {
    for (let j = 0; j < c; j++) {
      let s = 0;
      const ia = i * n, jb = j * n;
      for (let l = 0; l < n; l++) s += a[ia + l] * b[jb + l];
      o[i * c + j] = s;
    }
  }
  return C;
}

export function matmulAtB(A, B, out) {
  // A' B with A (n x r), B (n x c)
  const n = A.r, r = A.c, c = B.c;
  const C = out || new Mat(r, c);
  const a = A.a, b = B.a, o = C.a;
  o.fill(0);
  for (let l = 0; l < n; l++) {
    for (let i = 0; i < r; i++) {
      const v = a[l * r + i];
      if (v === 0) continue;
      for (let j = 0; j < c; j++) o[i * c + j] += v * b[l * c + j];
    }
  }
  return C;
}

export function transpose(A) {
  const T = new Mat(A.c, A.r);
  for (let i = 0; i < A.r; i++) for (let j = 0; j < A.c; j++) T.a[j * A.r + i] = A.a[i * A.c + j];
  return T;
}

export function add(A, B, sa = 1, sb = 1) {
  const C = new Mat(A.r, A.c);
  for (let i = 0; i < A.a.length; i++) C.a[i] = sa * A.a[i] + sb * B.a[i];
  return C;
}

export function scale(A, s) {
  const C = new Mat(A.r, A.c);
  for (let i = 0; i < A.a.length; i++) C.a[i] = s * A.a[i];
  return C;
}

export function frob(A) {
  const a = A.a || A;
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * a[i];
  return Math.sqrt(s);
}

export function maxAbs(a) {
  a = a.a || a;
  let m = 0;
  for (let i = 0; i < a.length; i++) { const v = Math.abs(a[i]); if (v > m) m = v; }
  return m;
}

export function allFinite(a) {
  a = a.a || a;
  for (let i = 0; i < a.length; i++) if (!Number.isFinite(a[i])) return false;
  return true;
}

export function symmetrize(A) {
  const n = A.r, a = A.a;
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
    const v = (a[i * n + j] + a[j * n + i]) / 2;
    a[i * n + j] = v; a[j * n + i] = v;
  }
  return A;
}

export function submatrix(A, idx) {
  const n = idx.length, S = new Mat(n, n);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) S.a[i * n + j] = A.a[idx[i] * A.c + idx[j]];
  return S;
}

// ----------------------------------------------------------------------------- Cholesky
// Lower factor of a symmetric positive definite matrix (reads the symmetric part).
// Returns null if the matrix is not positive definite.
export function cholesky(A) {
  const n = A.r, a = A.a, L = new Float64Array(n * n);
  for (let j = 0; j < n; j++) {
    let s = 0.5 * (a[j * n + j] + a[j * n + j]);
    for (let l = 0; l < j; l++) s -= L[j * n + l] * L[j * n + l];
    if (!(s > 0)) return null;
    const d = Math.sqrt(s);
    L[j * n + j] = d;
    for (let i = j + 1; i < n; i++) {
      let t = 0.5 * (a[i * n + j] + a[j * n + i]);
      for (let l = 0; l < j; l++) t -= L[i * n + l] * L[j * n + l];
      L[i * n + j] = t / d;
    }
  }
  return new Mat(n, n, L);
}

// Solve L L' x = b in place for one vector b (length n), with L from cholesky.
export function cholSolveVec(L, b) {
  const n = L.r, l = L.a;
  for (let i = 0; i < n; i++) {
    let s = b[i];
    for (let j = 0; j < i; j++) s -= l[i * n + j] * b[j];
    b[i] = s / l[i * n + i];
  }
  for (let i = n - 1; i >= 0; i--) {
    let s = b[i];
    for (let j = i + 1; j < n; j++) s -= l[j * n + i] * b[j];
    b[i] = s / l[i * n + i];
  }
  return b;
}

// Solve L L' X = B for every column of B (n x m); returns a new Mat.
export function cholSolve(L, B) {
  const n = L.r, m = B.c, l = L.a;
  const X = B.copy(), x = X.a;
  for (let i = 0; i < n; i++) {
    const li = i * n;
    for (let j = 0; j < i; j++) {
      const v = l[li + j];
      if (v === 0) continue;
      for (let t = 0; t < m; t++) x[i * m + t] -= v * x[j * m + t];
    }
    const di = 1 / l[li + i];
    for (let t = 0; t < m; t++) x[i * m + t] *= di;
  }
  for (let i = n - 1; i >= 0; i--) {
    for (let j = i + 1; j < n; j++) {
      const v = l[j * n + i];
      if (v === 0) continue;
      for (let t = 0; t < m; t++) x[i * m + t] -= v * x[j * m + t];
    }
    const di = 1 / l[i * n + i];
    for (let t = 0; t < m; t++) x[i * m + t] *= di;
  }
  return X;
}

// General solve A X = B by Gaussian elimination with partial pivoting (A square, B n x m).
export function solve(A, B) {
  const n = A.r, m = B.c;
  const a = A.a.slice(), x = B.a.slice();
  for (let k = 0; k < n; k++) {
    let p = k, best = Math.abs(a[k * n + k]);
    for (let i = k + 1; i < n; i++) { const v = Math.abs(a[i * n + k]); if (v > best) { best = v; p = i; } }
    if (best === 0) throw new Error("singular matrix in solve");
    if (p !== k) {
      for (let j = 0; j < n; j++) { const t = a[k * n + j]; a[k * n + j] = a[p * n + j]; a[p * n + j] = t; }
      for (let j = 0; j < m; j++) { const t = x[k * m + j]; x[k * m + j] = x[p * m + j]; x[p * m + j] = t; }
    }
    const piv = a[k * n + k];
    for (let i = k + 1; i < n; i++) {
      const f = a[i * n + k] / piv;
      if (f === 0) continue;
      for (let j = k; j < n; j++) a[i * n + j] -= f * a[k * n + j];
      for (let j = 0; j < m; j++) x[i * m + j] -= f * x[k * m + j];
    }
  }
  for (let k = n - 1; k >= 0; k--) {
    const piv = a[k * n + k];
    for (let j = 0; j < m; j++) {
      let s = x[k * m + j];
      for (let l = k + 1; l < n; l++) s -= a[k * n + l] * x[l * m + j];
      x[k * m + j] = s / piv;
    }
  }
  return new Mat(n, m, x);
}

export function inv(A) { return solve(A, Mat.eye(A.r)); }

// ----------------------------------------------------------------------------- symmetric eigenproblem
// Cyclic Jacobi on the symmetric part of A. Returns {w, V} with eigenvalues w ascending (as
// numpy.linalg.eigh) and eigenvectors as the columns of V.
export function eigh(A) {
  const n = A.r;
  const a = new Float64Array(n * n);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) a[i * n + j] = 0.5 * (A.a[i * n + j] + A.a[j * n + i]);
  const v = new Float64Array(n * n);
  for (let i = 0; i < n; i++) v[i * n + i] = 1;
  for (let sweep = 0; sweep < 60; sweep++) {
    let off = 0;
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) off += Math.abs(a[i * n + j]);
    if (off === 0) break;
    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        const apq = a[p * n + q];
        if (apq === 0) continue;
        const app = a[p * n + p], aqq = a[q * n + q];
        // negligible off-diagonal entry (Numerical Recipes' test): zero it without rotating
        const g = 100 * Math.abs(apq);
        if (sweep > 3 && Math.abs(app) + g === Math.abs(app) && Math.abs(aqq) + g === Math.abs(aqq)) {
          a[p * n + q] = 0; a[q * n + p] = 0;
          continue;
        }
        const theta = (aqq - app) / (2 * apq);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < n; k++) {
          const akp = a[k * n + p], akq = a[k * n + q];
          a[k * n + p] = c * akp - s * akq;
          a[k * n + q] = s * akp + c * akq;
        }
        for (let k = 0; k < n; k++) {
          const apk = a[p * n + k], aqk = a[q * n + k];
          a[p * n + k] = c * apk - s * aqk;
          a[q * n + k] = s * apk + c * aqk;
        }
        a[p * n + q] = 0; a[q * n + p] = 0;
        for (let k = 0; k < n; k++) {
          const vkp = v[k * n + p], vkq = v[k * n + q];
          v[k * n + p] = c * vkp - s * vkq;
          v[k * n + q] = s * vkp + c * vkq;
        }
      }
    }
  }
  const order = Array.from({ length: n }, (_, i) => i).sort((i, j) => a[i * n + i] - a[j * n + j]);
  const w = new Float64Array(n), V = new Mat(n, n);
  order.forEach((src, dst) => {
    w[dst] = a[src * n + src];
    for (let k = 0; k < n; k++) V.a[k * n + dst] = v[k * n + src];
  });
  return { w, V };
}

export function eigvalsh(A) { return eigh(A).w; }

// V diag(f(w)) V'
export function symFunc(A, f) {
  const { w, V } = eigh(A);
  const n = A.r, out = new Mat(n, n), fw = w.map(f);
  for (let i = 0; i < n; i++) for (let j = i; j < n; j++) {
    let s = 0;
    for (let l = 0; l < n; l++) s += V.a[i * n + l] * fw[l] * V.a[j * n + l];
    out.a[i * n + j] = s; out.a[j * n + i] = s;
  }
  return out;
}

// M^e for symmetric positive definite M; throws if M is not positive definite (as nmf mat_pow).
export function matPow(M, e) {
  const { w } = eigh(M);
  if (w[0] <= 0) throw new Error(`M not positive definite (min eig ${w[0].toExponential(3)})`);
  return symFunc(M, x => Math.pow(x, e));
}

export function invSqrt(C) { return symFunc(C, x => 1 / Math.sqrt(x)); }
