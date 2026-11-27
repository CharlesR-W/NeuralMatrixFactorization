// Section "readout": small helpers shared by its figures (layout pieces, matrix helpers, error measures).
import * as ui from "./ui.js";
import * as E from "./engine/index.js";

const L = E.linalg;
export const DEG = 180 / Math.PI;
export const range = n => Array.from({ length: n }, (_, i) => i);

// A titled panel inside a figure: {el, body, title}
export function panel(cls, titleHtml, subHtml) {
  const title = ui.h("div", { class: "chart-title", html: titleHtml });
  const body = ui.h("div", { class: "ro-pbody" });
  const el = ui.h("div", { class: "ro-panel " + (cls || "") }, title, subHtml ? ui.h("div", { class: "ro-psub", html: subHtml }) : null, body);
  ui.renderMath(el);
  return { el, body, title };
}

// Input chips (the ledger's grammar): ["W", "M", "+β", ...]; a leading "+" marks extra information.
export function chips(list) {
  const el = ui.h("span", { class: "ro-in" });
  for (const c of list) {
    if (c === "W" || c === "M") el.append(ui.h("i", { class: "ro-c", "data-r": c, text: c }));
    else if (c === "+family") el.append(ui.h("i", { class: "ro-c ro-fam", text: "family" }));
    else el.append(ui.h("i", { class: "ro-c ro-x", text: c.replace(/^\+/, "") }));
  }
  return el;
}

export const mat = a => E.Mat.from(a);
export function maxAbs(a) { let s = 0; for (let i = 0; i < a.length; i++) { const v = Math.abs(a[i]); if (v > s) s = v; } return s; }
export function maxAbsDiff(a, b) { let s = 0; for (let i = 0; i < a.length; i++) { const v = Math.abs(a[i] - b[i]); if (v > s) s = v; } return s; }

// <x x'> (uncentred) of the columns of X, and <y y'> of Y
export function secondMoment(X) {
  const C = L.matmulABt(X, X);
  for (let i = 0; i < C.a.length; i++) C.a[i] /= X.c;
  return C;
}

// Top-k block P_k C P_k and the eigenvalues of C (descending).
export function principalBlock(C, k) {
  const { w, V } = L.eigh(C), d = C.r;
  const idx = range(d).sort((i, j) => w[j] - w[i]);
  const out = new E.Mat(d, d);
  for (const c of idx.slice(0, k)) for (let i = 0; i < d; i++) for (let j = 0; j < d; j++) out.a[i * d + j] += w[c] * V.a[i * d + c] * V.a[j * d + c];
  return { block: out, eigs: idx.map(c => w[c]) };
}

// P_W C P_W with P_W = W'(WW')^-1 W
export function rowSpaceBlock(W, C) {
  const Z = L.solve(L.matmulABt(W, W), W);           // k x d
  const P = L.matmulAtB(W, Z);                       // d x d
  return L.matmul(L.matmul(P, C), P);
}

// Eigenvalues (descending) of the symmetric part of a square matrix.
export function symEigs(A) {
  const n = A.r, S = new E.Mat(n, n);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) S.a[i * n + j] = (A.a[i * n + j] + A.a[j * n + i]) / 2;
  return Array.from(L.eigh(S).w).sort((a, b) => b - a);
}

const SUP = { "-": "⁻", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" };
// tick labels for log axes: powers of ten outside [0.01, 1000) as 10ⁿ, the rest plainly
export function fmtLog(v) {
  const e = Math.log10(v), r = Math.round(e);
  if (Math.abs(e - r) < 1e-9 && (v < 0.01 || v >= 1000)) return "10" + String(r).split("").map(c => SUP[c] ?? c).join("");
  return ui.fmt(v, 2);
}
export const fmtIntTick = v => (Math.abs(v - Math.round(v)) < 1e-9 ? String(Math.round(v)) : "");

export const angDiff = (a, b) => Math.abs(Math.atan2(Math.sin(a - b), Math.cos(a - b)));
export const f32 = m => Float32Array.from(m.a);

// One fetch for everything the section needs from the manifest; cached on the module.
let mPromise = null;
export function manifest() { return (mPromise ||= E.loadManifest()); }
