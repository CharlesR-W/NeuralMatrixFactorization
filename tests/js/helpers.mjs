// Shared helpers for the engine parity tests (node --test tests/js/*.test.mjs).
import fs from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";

export const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
export const DATA = path.join(ROOT, "site", "data");
export const ENGINE = path.join(ROOT, "site", "js", "engine", "index.js");

export const readJSON = rel => JSON.parse(fs.readFileSync(path.join(DATA, rel), "utf8"));

const flat = x => (x && x.a) ? x.a : (Array.isArray(x) ? x.flat(Infinity) : Array.from(x));

// max |a - b| / max |b| (README parity protocol: "relative"); atol guards all-zero references.
export function relErr(a, b, atol = 1e-12) {
  const fa = flat(a), fb = flat(b);
  if (fa.length !== fb.length) throw new Error(`length ${fa.length} vs ${fb.length}`);
  let d = 0, s = 0;
  for (let i = 0; i < fa.length; i++) {
    d = Math.max(d, Math.abs(fa[i] - fb[i]));
    s = Math.max(s, Math.abs(fb[i]));
  }
  return s > atol ? d / s : (d <= atol ? 0 : d / atol);
}

export function stateRel(state, ref) {
  return Math.max(relErr(state.W, ref.W), relErr(state.M, ref.M), relErr(state.theta, ref.theta));
}

export const fmt = x => (typeof x === "number" ? x.toExponential(2) : String(x));
