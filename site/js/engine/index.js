// The in-browser simulation engine (plan step B2). API and examples: ENGINE.md.
export { loadManifest, loadJSON, Manifest, HERO_DIALS, DEFAULT_DATA_BASE } from "./manifest.js";
export { createSim, createReplay, Sim, Replay, sourceEndpoint, sourceEndpointAsync, prepareInit } from "./sim.js";
export { Iterate, iterateFromState, iterateStep, factorGradient } from "./iterate.js";
export * as circuit from "./circuit.js";
export * as readouts from "./readouts.js";
export * as linalg from "./linalg.js";
export { Mat } from "./linalg.js";
export { Rng } from "./prng.js";
