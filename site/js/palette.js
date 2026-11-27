// Colour grammar for JS. Values are read from the CSS custom properties in css/tokens.css (the single source of
// truth). `P` is one long-lived object: when the theme changes, its fields are refreshed in place and a
// "palettechange" event is dispatched on window, which every chart in charts.js / ring.js / circuit.js listens to
// and redraws. Read colours from P at draw time (never copy them into a closure at import).
// What each map means: DESIGN.md section 6.

const list = (v, prefix, n) => Array.from({ length: n }, (_, i) => v(`${prefix}${i}`));

export const P = {};
function read() {
  const css = getComputedStyle(document.documentElement);
  const v = name => css.getPropertyValue(name).trim();
  Object.assign(P, {
    bg: v("--bg"), surface: v("--surface"), fg: v("--fg"), ink2: v("--ink-2"), mute: v("--mute"), mute2: v("--mute-2"),
    line: v("--line"), line2: v("--line-2"), wash: v("--wash"), axis: v("--axis"), accent: v("--accent"), focus: v("--focus"),
    // roles: the recurring objects (identity colours for x, y, W, M; K and X share x's, Y'Y shares y's)
    role: { x: v("--c-x"), y: v("--c-y"), W: v("--c-W"), M: v("--c-M"), K: v("--c-x"), G: v("--c-y") },
    roleText: { x: v("--c-x-text"), y: v("--c-y-text"), W: v("--c-W-text"), M: v("--c-M-text"), K: v("--c-x-text"), G: v("--c-y-text") },
    cat: list(v, "--c-cat-", 8),        // neuron / series identity, fixed order
    other: v("--c-other"),
    seq: list(v, "--c-seq-", 9), ink: list(v, "--c-ink-", 9), div: list(v, "--c-div-", 9), cyc: list(v, "--c-cyc-", 12),
    dark: getComputedStyle(document.documentElement).colorScheme === "dark",
  });
  for (const k in cache) delete cache[k];
}
const cache = {};
read();

// Theme plumbing: main.js calls setTheme(); OS changes are followed while the reader has not chosen.
export function currentTheme() { return P.dark ? "dark" : "light"; }
export function refreshPalette() { read(); window.dispatchEvent(new Event("palettechange")); }
window.matchMedia?.("(prefers-color-scheme: dark)").addEventListener?.("change", () => refreshPalette());

// ---- colour arithmetic
export function hexToRgb(hex) {
  const h = hex.replace("#", "");
  const n = parseInt(h.length === 3 ? h.split("").map(c => c + c).join("") : h, 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}
export const rgbToCss = ([r, g, b], a = 1) => a >= 1 ? `rgb(${r | 0},${g | 0},${b | 0})` : `rgba(${r | 0},${g | 0},${b | 0},${+a.toFixed(3)})`;
export const withAlpha = (hex, a) => rgbToCss(hexToRgb(hex), a);
const toLin = c => { c /= 255; return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4); };
const toSrgb = c => 255 * (c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(c, 1 / 2.4) - 0.055);

// ---- colour maps: t in [0, 1] -> [r, g, b], piecewise linear in linear-light RGB through the token stops.
// "seq" | "ink" | "div" | "cyc" (cyclic: t and t + 1 give the same colour).
function stops(name) {
  if (!cache[name]) cache[name] = (P[name] || P.seq).map(h => hexToRgb(h).map(toLin));
  return cache[name];
}
export function cmap(name) {
  const cyc = name === "cyc";
  return t => {
    const s = stops(name), n = cyc ? s.length : s.length - 1;
    t = Number.isFinite(t) ? t : 0;
    t = cyc ? t - Math.floor(t) : Math.max(0, Math.min(1, t));
    const x = t * n, i = Math.min(n - 1, Math.floor(x)), f = x - i, a = s[i], b = s[(i + 1) % s.length];
    return [toSrgb(a[0] + (b[0] - a[0]) * f), toSrgb(a[1] + (b[1] - a[1]) * f), toSrgb(a[2] + (b[2] - a[2]) * f)];
  };
}
// CSS colour for value x on map `name` over [lo, hi]. For "div", pass a symmetric range [-m, m].
export function colorOf(name, x, lo = 0, hi = 1) { return rgbToCss(cmap(name)((x - lo) / ((hi - lo) || 1))); }
// Colour of an angle (radians) on the cyclic map.
export const angleColor = th => rgbToCss(cmap("cyc")(th / (2 * Math.PI)));
// 256-entry RGBA lookup table for fast canvas rendering. Rebuilt per call (cheap); cache it per draw, not forever.
export function lut(name, n = 256) {
  const f = cmap(name), out = new Uint8ClampedArray(n * 4);
  for (let i = 0; i < n; i++) { const c = f(i / (n - 1)); out[4 * i] = c[0]; out[4 * i + 1] = c[1]; out[4 * i + 2] = c[2]; out[4 * i + 3] = 255; }
  return out;
}
// CSS linear-gradient string for a colour bar
export function gradientCss(name, dir = "to right") {
  const f = cmap(name);
  return `linear-gradient(${dir}, ${Array.from({ length: 9 }, (_, i) => rgbToCss(f(i / 8)) + ` ${(i / 8 * 100).toFixed(1)}%`).join(", ")})`;
}

// Theme-safe colours: anywhere a component takes a colour you may pass a token name ("--c-W", "--c-cat-2") instead of
// a hex value; it is resolved at draw time, so it follows theme changes. A hex value you pass is used as given
// (and will not change with the theme). resolve(c) does the lookup; cssColor(c) gives a string usable in CSS.
export function resolve(c) {
  if (typeof c !== "string" || !c.startsWith("--")) return c;
  return getComputedStyle(document.documentElement).getPropertyValue(c).trim() || c;
}
export const cssColor = c => (typeof c === "string" && c.startsWith("--") ? `var(${c})` : c);

// Neuron / series identity by index; past the end it folds to "other" (never cycled).
export const catColor = i => (i >= 0 && i < P.cat.length ? P.cat[i] : P.other);
// Role colour by name: "x" | "y" | "W" | "M" | "K" | "G" (G = Y'Y, the output Gram).
export const roleColor = (r, text = false) => (text ? P.roleText : P.role)[r] || P.fg;
