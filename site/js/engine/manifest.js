// Loading the lab's preset manifest (site/data/presets.json, schema in site/data/README.md), its
// datasets and fixtures; the hero-grid lookup; certified warm transitions.
//
// Paths are resolved against the data directory, by default ../../data/ relative to this module
// (site/data/). In the browser that is a fetch; under Node (file: URLs) a file read.

import { Mat } from "./linalg.js";

export const DEFAULT_DATA_BASE = new URL("../../data/", import.meta.url);

export async function loadJSON(rel, base = DEFAULT_DATA_BASE) {
  const url = new URL(rel, base);
  if (url.protocol === "file:") {
    const fs = await import("node:fs/promises");
    return JSON.parse(await fs.readFile(url, "utf8"));
  }
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return r.json();
}

const HERO_DIALS = {
  matrix: ["geometric", "shifted", "predictive"],
  constraint: ["signed", "nonneg", "l1", "nonneg_l1"],
  penalty: ["decay", "whiten", "p=1.5", "p=3"],
};

export class Manifest {
  constructor(json, base = DEFAULT_DATA_BASE) {
    this.json = json;
    this.base = base;
    this.states = json.states;
    this._byId = new Map(json.states.map(s => [s.id, s]));
    this._cache = new Map();
  }

  state(id) {
    const s = this._byId.get(id);
    if (!s) throw new Error(`unknown state ${id}`);
    return s;
  }
  has(id) { return this._byId.has(id); }
  get conventions() { return this.json.conventions; }
  get dials() { return this.json.dials; }

  async _load(rel) {
    if (!this._cache.has(rel)) this._cache.set(rel, loadJSON(rel, this.base));
    return this._cache.get(rel);
  }

  // {name, label, X (Mat d x T), d, T, theta?, phi?, phase?, rho?, lams?, total?, v?}
  // v = 1/total (the constant-sum vector, v'x = 1 for every ring stimulus).
  async dataset(name) {
    const key = `dataset:${name}`;
    if (!this._cache.has(key)) {
      this._cache.set(key, this._load(this.json.datasets[name].fixture).then(j => {
        const X = Mat.from(j.X);
        const out = { name, label: j.label, X, d: X.r, T: X.c };
        for (const k of ["theta", "phi", "phase", "rho", "lams"]) if (j[k]) out[k] = Float64Array.from(j[k]);
        if (j.total) {
          out.total = j.total;
          out.v = new Float64Array(X.r).fill(1 / j.total);
        }
        return out;
      }));
    }
    return this._cache.get(key);
  }

  async datasetOf(id) { return this.dataset(this.state(id).dataset); }
  async fixture(id) { return this._load(this.state(id).fixture); }
  async replay(id) {
    const s = this.state(id);
    if (!s.replay) throw new Error(`${id} has no replay`);
    return this._load(s.replay);
  }
  async transitionFixture(i) { return this._load(this.json.transitions.warm[i].fixture); }

  // ---- hero grid
  // The hero cell for three dial settings: {state, entry, status, note} when certified, else
  // {state: null, reason}. Throws on settings that are not hero dial values.
  heroCell({ matrix, constraint, penalty }) {
    const cell = this.json.hero_grid.find(c => c.matrix === matrix && c.constraint === constraint && c.penalty === penalty);
    if (!cell) throw new Error(`not a hero dial combination: ${matrix} / ${constraint} / ${penalty}`);
    if (!cell.state) return { state: null, reason: cell.reason };
    const entry = this.state(cell.state);
    return { state: cell.state, entry, status: entry.status, note: entry.note || "" };
  }

  // For the current dial settings, every option of every hero dial with the cell it would select if
  // only that dial changed: {matrix: [{value, state, reason}], constraint: [...], penalty: [...]}.
  heroOptions(dials) {
    const out = {};
    for (const [dial, values] of Object.entries(HERO_DIALS)) {
      out[dial] = values.map(value => {
        const c = this.heroCell({ ...dials, [dial]: value });
        return { value, state: c.state, reason: c.reason || null, status: c.status || null };
      });
    }
    return out;
  }

  // The hero dial settings of a state, or null if it is not on the hero grid.
  heroDialsOf(id) {
    const c = this.json.hero_grid.find(c => c.state === id);
    return c ? { matrix: c.matrix, constraint: c.constraint, penalty: c.penalty } : null;
  }

  // ---- transitions
  // The certified warm transition from -> to (with its index and validation record), or null.
  warmTransition(from, to) {
    const i = this.json.transitions.warm.findIndex(t => t.from === from && t.to === to);
    return i < 0 ? null : { index: i, ...this.json.transitions.warm[i] };
  }
}

export async function loadManifest(base = DEFAULT_DATA_BASE) {
  if (typeof base === "string") base = new URL(base, globalThis.location ? globalThis.location.href : undefined);
  return new Manifest(await loadJSON("presets.json", base), base);
}

export { HERO_DIALS };
