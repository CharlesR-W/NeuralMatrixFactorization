// Section "readout": small helpers for its figure (a titled panel, matrix helpers, angles, the manifest).
import * as ui from "./ui.js";
import * as E from "./engine/index.js";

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

export const mat = a => E.Mat.from(a);
export const angDiff = (a, b) => Math.abs(Math.atan2(Math.sin(a - b), Math.cos(a - b)));
export const f32 = m => Float32Array.from(m.a);

// One fetch for everything the section needs from the manifest; cached on the module.
let mPromise = null;
export function manifest() { return (mPromise ||= E.loadManifest()); }
