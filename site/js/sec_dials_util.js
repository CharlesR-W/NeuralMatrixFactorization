// Helpers for section "dials" (WP4): load the preset manifest, saved fixtures and datasets once, and build the
// pieces every card shares (the context rail, the panel heading).
// Nothing here runs the circuit: every panel is drawn from a fixture's saved final state (batch.final).
import * as ui from "./ui.js";
import { loadManifest } from "./engine/manifest.js";
import { Mat, eigvalsh } from "./engine/linalg.js";
import { sketch } from "./sketch.js";
import { eqbox } from "./eqbox.js";

let manifestP = null;
const cache = new Map();
export const manifest = () => (manifestP ||= loadManifest());
const once = (key, f) => { if (!cache.has(key)) cache.set(key, f()); return cache.get(key); };

// The saved final state of a preset's seed-0 reference run: {Y (Mat k x T), W, M, theta, step}.
export const finalState = id => once(`final:${id}`, async () => {
  const m = await manifest(), f = (await m.fixture(id)).batch.final;
  return { Y: Mat.from(f.Y), W: f.W, M: f.M, theta: f.theta, step: f.step };
});
export const dataset = name => once(`ds:${name}`, async () => (await manifest()).dataset(name));
export const stateOf = async id => (await manifest()).state(id);

// Output variances: the eigenvalues of <yy'> = YY'/T, largest first.
export function outputVariances(Y) {
  const k = Y.r, T = Y.c, C = new Mat(k, k);
  for (let a = 0; a < k; a++) for (let b = a; b < k; b++) {
    let s = 0; for (let t = 0; t < T; t++) s += Y.a[a * T + t] * Y.a[b * T + t];
    C.a[a * k + b] = C.a[b * k + a] = s / T;
  }
  return Array.from(eigvalsh(C)).sort((x, y) => y - x);
}

// The target table with unit gains: K = X'X - alpha 11' (T x T, row-major).
export function targetTable(X, alpha = 0) {
  const T = X.c, d = X.r, K = new Float32Array(T * T);
  for (let s = 0; s < T; s++) for (let t = s; t < T; t++) {
    let v = 0; for (let i = 0; i < d; i++) v += X.a[i * T + s] * X.a[i * T + t];
    K[s * T + t] = K[t * T + s] = v - alpha;
  }
  return K;
}

export const rows = Y => Array.from({ length: Y.r }, (_, a) => Y.a.subarray(a * Y.c, (a + 1) * Y.c));

// The context rail of one card: the sketch (dial n's element marked) and the equation box showing one setting's rule
// with dial n's terms highlighted (no header: the card's question names the dial). `reveal` drops a tier whose
// unmarked line would mislead (dial 1: the fit is a different expression under whitening).
export function rail(parent, { n, base, sketch: sk, reveal = ["tiers", "inference", "learning", "fit"] }) {
  const L = ui.simLayout({ parent, side: 260, sideFirst: true });
  const skHost = ui.h("div", { class: "sk-host" }), boxHost = ui.h("div");
  L.side.append(skHost, boxHost);
  sketch(skHost, { kind: "net", nIn: 4, nOut: 3, tiers: false, size: "s", ...sk });   // the box below names the tiers
  eqbox(boxHost, { state: base, mark: [n], reveal });
  return L;
}

// A panel heading, in reading order: the setting (with its f-I glyph on dial 2), the term it puts in the rule
// (highlighted as the box highlights it), then the factorization it gives, and an optional muted qualifier.
export function panelHead({ glyph, setting, term, name, qualifier = null }) {
  const head = ui.h("div", { class: "dials-ph" });
  head.append(ui.h("p", { class: "dials-ph-t", html:
    (glyph ? `<span class="dials-glyph">${glyph}</span>` : "") + `<b>${setting}</b> <span class="dials-term">${term}</span>` }));
  head.append(ui.h("p", { class: "dials-ph-n", text: `→ ${name}` }));
  if (qualifier) head.append(ui.h("p", { class: "dials-ph-q", text: qualifier }));
  return head;
}

export const DEG = 180 / Math.PI;
