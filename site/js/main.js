// Page shell: builds the page named by <body data-page> from js/sections.js (PAGES: its sections, part dividers and
// the grouped navigation, with a "Pages" list once there are two pages), fills the masthead, loads each section's
// fragment and module, renders maths, side notes and heading anchors, routes deep links (retired ids through
// OLD_ANCHORS, retired URL keys through RETIRED_KEYS), keeps per-section URL state, drives the sticky navigation and
// the theme toggle. Section authors never edit this file (DESIGN.md section 1).
//
// Hash grammar (DESIGN.md section 2):
//   #<id>                 scroll to any element id (a section "dials", a figure "dials-fig-norm", a derivation)
//   #<id>?<sec>.<k>=<v>&… the same, carrying section state (each key is namespaced by its section id)
//   #kit                  the component kit (a hidden demo page for section authors)
// Routing order (blueprint 3, section 7; binding): 1 canonicalize the anchor (an id on the page stays; else
// OLD_ANCHORS, whose values may be "id", "id?query" or "file#id?query"; else a retired section's prefix falls back
// to its successor), 2 merge the alias's query over the link's own keys (the alias wins per key), 3 rewrite
// retired keys, 4 apply the params to the sections, 5 initialise the target section and scroll to it.
// The pure steps (resolveHash, rewriteKeys, mergeLinkQuery, navTree) are exported for the kit's routing tests.
import { PAGES, RETIRED, TITLE } from "./sections.js";
import { renderMath, h } from "./ui.js";
import { refreshPalette } from "./palette.js";

const PAGE = PAGES.find(p => p.id === document.body.dataset.page) || PAGES[0];
const SECTIONS = PAGE.sections, PARTS = PAGE.parts;
const byId = new Map(SECTIONS.map(s => [s.id, s]));
const partById = new Map(PARTS.map(p => [p.id, p]));
const KIT = { id: "kit", nav: "Component kit", num: null, js: true };

// Retired element ids -> where their content lives now (blueprint 3, section 7). Consulted only when the id itself
// is not on the page (checked once its section's fragment has loaded), so an id that still exists keeps working
// until its author removes it. Values: "id", "id?query" (the query is merged, the alias winning per key), or
// "<file>#<id>[?query]" for an id on another page.
export const OLD_ANCHORS = {
  "rankone": "hero-fig-main?hero.step=fit", "rankone-fig-tiles": "hero-fig-main?hero.step=fit",
  "rankone-deriv-identity": "hero-deriv-tiles",
  "intro-fig-schematic": "hero-fig-main?hero.step=all",
  "intro-thesis": "intro",
  "homeo": "dials-fig-norm", "homeo-fig-pfamily": "dials-fig-norm", "homeo-fig-cloud": "dials-fig-norm",
  "homeo-deriv-spectrum": "dials-deriv-spectrum", "homeo-deriv-target": "dials-deriv-spectrum",
  "homeo-deriv-locality": "dials-deriv-locality", "homeo-locality-note": "dials-deriv-locality",
  "homeo-deriv-stability": "dials-deriv-stability", "homeo-fig-stability": "dials-deriv-stability",
  "homeo-fig-lookup": "versus-fig-table",
  "nonlin": "dials-fig-shape", "nonlin-fig-grid": "dials-fig-shape",
  "nonlin-deriv-shape": "dials-deriv",
  "nonlin-deriv-fi": "dials-deriv-fi", "nonlin-fig-fi": "dials-deriv-fi", "nonlin-fi": "dials-deriv-fi",
  "nonlin-deriv-width": "dials-deriv-width", "nonlin-fig-tiling": "dials-deriv-width", "nonlin-tiling": "dials-deriv-width",
  "similarity": "dials-fig-matrix", "similarity-shift": "dials-fig-matrix", "similarity-fig-shift": "dials-fig-matrix",
  "similarity-fig-predictive": "cookbook-dynamics", "similarity-predictive": "cookbook-dynamics",
  "similarity-deriv-shift": "dials-deriv-shift",
  "similarity-deriv-predictive": "cookbook-deriv-dynamics",
  "readout-fig-signed": "readout-deriv-signed", "readout-fig-ledger": "readout-deriv-signed", "readout-tier1": "readout-deriv-signed",
  "readout-tier2": "readout-deriv-signed", "readout-fig-estimate": "readout-deriv-signed", "readout-fig-twins": "readout-deriv-signed",
  "zoo": "cookbook", "zoo-grid": "cookbook", "zoo-base": "cookbook", "zoo-penalty": "cookbook", "zoo-constraint": "cookbook",
  "zoo-matrix": "cookbook", "zoo-two": "cookbook",
  "zoo-fail": "more-trust",
  "more-deriv-aux": "more",
  // versus-deriv-online is retired without an entry: it falls back to its section, versus
};

// Retired URL keys (blueprint 3, section 7): dropped, or rewritten as the section's new `step` key. "*" drops every
// key of a retired section. A new key wins over an old one in the same section, and the old one is dropped.
export const RETIRED_KEYS = {
  intro: ["m", "c", "p"], rankone: "*", homeo: "*", nonlin: "*", similarity: "*", zoo: "*",
  readout: ["sgr", "sgi", "sgrev", "tc", "trev"], versus: ["code", "brk"],
};
// the hero's playground keys: any of them without hero.step means the playground ("All")
const HERO_PLAYGROUND = ["preset", "seed", "mode"];

// rewriteKeys(params) -> a new URLSearchParams with retired keys dropped or rewritten (step 3 of the routing order)
export function rewriteKeys(params) {
  const out = new URLSearchParams(params);
  const has = k => out.has(k), get = k => out.get(k);
  // versus: code + brk -> versus.step (linear, rectified, plain); defaults code=signed, brk=none
  if (has("versus.code") || has("versus.brk")) {
    if (!has("versus.step")) {
      const code = get("versus.code") ?? "signed", brk = get("versus.brk") ?? "none";
      const step = brk === "plain" ? "plain" : code === "nonneg" ? "rectified" : code === "signed" ? "linear" : null;
      if (step) out.set("versus.step", step);
    }
  }
  // readout: trev=1 -> readout.step=data
  if (!has("readout.step") && ["1", "true"].includes(get("readout.trev"))) out.set("readout.step", "data");
  for (const [sec, keys] of Object.entries(RETIRED_KEYS))
    for (const k of [...out.keys()]) if (k.startsWith(sec + ".") && (keys === "*" || keys.includes(k.slice(sec.length + 1)))) out.delete(k);
  // hero: a playground key without a step opens the playground
  if (!has("hero.step") && HERO_PLAYGROUND.some(k => has("hero." + k))) out.set("hero.step", "all");
  return out;
}

// The page (from PAGES) that holds a section id, or null.
function pageOfSection(pages, id) { return pages.find(p => p.sections.some(s => s.id === id)) || null; }
const prefixOf = id => (id || "").split(/[-?]/)[0];

// resolveHash(anchor, params, {exists(id), pages?, page?, oldAnchors?, retired?}) -> {anchor, params, file, alias}
// Steps 1-3 of the routing order, without touching the page: `exists` says whether an id is on the current page
// (its section's fragment loaded). file is null for this page, else the file of the page that holds the anchor.
export function resolveHash(anchor, params, { exists, pages = PAGES, page = PAGE, oldAnchors = OLD_ANCHORS, retired = RETIRED } = {}) {
  let file = null, alias = null, merged = new URLSearchParams(params);
  if (anchor && anchor !== "kit" && prefixOf(anchor) !== "kit") {
    const onPage = page.sections.some(s => s.id === prefixOf(anchor));
    if (!(onPage && exists(anchor)) && oldAnchors[anchor] != null) {
      alias = oldAnchors[anchor];
      let rest = alias;
      const hi = rest.indexOf("#");
      if (hi >= 0) { file = rest.slice(0, hi) || null; rest = rest.slice(hi + 1); }
      const qi = rest.indexOf("?");
      anchor = qi < 0 ? rest : rest.slice(0, qi);
      if (qi >= 0) { const aq = new URLSearchParams(rest.slice(qi + 1)); for (const [k, v] of aq) merged.set(k, v); }
    }
    const pre = prefixOf(anchor);
    if (!file && !page.sections.some(s => s.id === pre)) {
      const other = pageOfSection(pages, pre);
      if (other) file = other.file;                       // an id on another page
      else if (retired[pre]) anchor = retired[pre];       // a retired section's id: its successor section
    }
    if (file === page.file) file = null;
  }
  return { anchor: anchor || null, params: rewriteKeys(merged), file, alias };
}

// mergeLinkQuery(href, current) -> the hash an in-page link leads to. Without "?" it carries all current state;
// with a query it sets only the sections its query names, and every other section keeps its current state.
export function mergeLinkQuery(href, current) {
  const raw = href.replace(/^#/, ""), qi = raw.indexOf("?");
  if (qi < 0) { const qs = current.toString(); return "#" + raw + (qs ? "?" + qs : ""); }
  const own = new URLSearchParams(raw.slice(qi + 1)), named = new Set([...own.keys()].map(k => k.split(".")[0]));
  const out = new URLSearchParams();
  for (const [k, v] of current) if (!named.has(k.split(".")[0])) out.append(k, v);
  for (const [k, v] of own) out.append(k, v);
  const qs = out.toString();
  return "#" + raw.slice(0, qi) + (qs ? "?" + qs : "");
}

// ---------------------------------------------------------------- theme
const THEME_KEY = "nmf-theme";
function setTheme(t) {
  document.documentElement.dataset.theme = t;
  try { localStorage.setItem(THEME_KEY, t); } catch { /* private mode: the choice lasts for this page only */ }
  refreshPalette();
  syncThemeButton();
}
const isDark = () => getComputedStyle(document.documentElement).colorScheme === "dark";
function syncThemeButton() {
  const b = document.getElementById("theme-toggle"); if (!b) return;
  const dark = isDark();
  b.setAttribute("aria-label", dark ? "Switch to light theme" : "Switch to dark theme");
  b.title = b.getAttribute("aria-label");
  b.dataset.mode = dark ? "dark" : "light";
}
document.getElementById("theme-toggle")?.addEventListener("click", () => setTheme(isDark() ? "light" : "dark"));
window.matchMedia?.("(prefers-color-scheme: dark)").addEventListener?.("change", syncThemeButton);

// ---------------------------------------------------------------- URL state
// The query stays encoded for URLSearchParams (so %26 and %2B survive); only the anchor is decoded, and a malformed
// escape never throws.
export function parseHash(hash = location.hash) {
  const raw = hash.replace(/^#/, ""), qi = raw.indexOf("?"), a = qi < 0 ? raw : raw.slice(0, qi);
  let anchor = a; try { anchor = decodeURIComponent(a); } catch { /* keep it raw */ }
  let params; try { params = new URLSearchParams(qi < 0 ? "" : raw.slice(qi + 1)); } catch { params = new URLSearchParams(); }
  return { anchor: anchor || null, params };
}
// the keys of one section, without their "<sec>." prefix
function paramsOf(id, all = parseHash().params) {
  const out = new URLSearchParams(), pre = id + ".";
  for (const [k, v] of all) if (k.startsWith(pre)) out.set(k.slice(pre.length), v);
  return out;
}
const sectionOfId = anchor => {
  if (!anchor) return null;
  const pre = prefixOf(anchor);
  return byId.has(pre) || pre === "kit" ? pre : null;
};
const hashOf = (anchor, params) => { const qs = params.toString(); return anchor || qs ? `#${anchor || ""}${qs ? "?" + qs : ""}` : ""; };

// the rail steps aside while a full-bleed figure is on screen
const bleeds = new Set();
const bleedObs = new IntersectionObserver(es => { es.forEach(e => e.isIntersecting ? bleeds.add(e.target) : bleeds.delete(e.target)); document.body.classList.toggle("bleed-on", bleeds.size > 0); });
function watchBleeds(root) { root.querySelectorAll(".fig.bleed:not([data-bleed-watched])").forEach(f => { f.dataset.bleedWatched = "1"; bleedObs.observe(f); }); }

// ---------------------------------------------------------------- decoration (maths, anchors, side notes, dropdowns)
function decorate(root, rec) {
  const sec = rec.sec;
  root.querySelectorAll("h2[id], h3[id]").forEach(hd => {
    if (hd.querySelector(":scope > .anchor")) return;
    hd.prepend(h("a", { class: "anchor", href: `#${hd.id}`, "aria-label": "Link to this heading", text: "#" }));
  });
  // the section heading (its question): no number; a link target for the section
  const h2 = root.querySelector(".sec-head h2");
  if (h2 && !h2.id) { h2.id = `${sec.id}-title`; }
  // side notes: margin notes on wide screens, tap-to-open below; numbered 1, 2, 3 down the page (numberSidenotes)
  let added = false;
  root.querySelectorAll(".sidenote:not([data-sn])").forEach(sn => {
    added = true; sn.dataset.sn = "";
    const b = h("button", { type: "button", class: "sn-ref", "aria-expanded": "false" });
    sn.prepend(h("span", { class: "sn-num" }));
    sn.before(b); snRef.set(sn, b);
    b.addEventListener("click", () => { const open = sn.classList.toggle("open"); b.setAttribute("aria-expanded", String(open)); });
  });
  if (added) numberSidenotes(root.closest("#essay, #kit") || root);
  root.querySelectorAll("img:not([loading])").forEach(img => img.loading = "lazy");
  watchBleeds(root);
  // derivation dropdowns: the summary is a flex row, so its content must be one flex item
  root.querySelectorAll("details.deriv > summary").forEach(sm => {
    if (sm.querySelector(":scope > .deriv-title")) return;
    const t = h("span", { class: "deriv-title" });
    while (sm.firstChild) t.appendChild(sm.firstChild);
    sm.appendChild(t);
  });
  renderMath(root);
}

// Side notes are numbered in page order, across sections (the kit counts on its own). Fragments arrive in any
// order, so every new note renumbers the notes after it.
const snRef = new WeakMap();
function numberSidenotes(scope) {
  scope.querySelectorAll(".sidenote[data-sn]").forEach((sn, i) => {
    const label = String(i + 1); if (sn.dataset.sn === label) return;
    sn.dataset.sn = label;
    sn.querySelector(":scope > .sn-num").textContent = label;
    const b = snRef.get(sn); if (b) { b.textContent = label; b.setAttribute("aria-label", `Side note ${label}`); }
  });
}

// ---------------------------------------------------------------- per-section ctx
function makeCtx(rec) {
  const { sec, root } = rec, prefix = sec.id + "-";
  const hooks = rec.hooks = { show: [], hide: [], params: [] };
  const full = name => (name.startsWith(prefix) ? name : prefix + name);
  const ctx = {
    // num: the section's index in SECTIONS (never display it); page: the page's id (PAGES)
    id: sec.id, num: sec.num, page: PAGE.id, dial: null, root, prefix,
    idOf: name => full(name),
    slot(name) { return root.querySelector(`[data-slot="${full(name)}"]`); },
    $: sel => root.querySelector(sel), $$: sel => [...root.querySelectorAll(sel)],
    get params() { return paramsOf(sec.id); },
    param(name, fallback) {
      const v = ctx.params.get(name);
      if (v == null || v === "") return fallback;
      if (typeof fallback === "number") { const x = Number(v); return Number.isFinite(x) ? x : fallback; }
      if (typeof fallback === "boolean") return v === "1" || v === "true";
      return v;
    },
    // merge into this section's URL state; null/undefined deletes a key. replaceState: no history entry, no scroll.
    // The URL's anchor is kept when it is inside this section; otherwise it becomes this section's id, so a copied
    // link opens on the figure being played with. keepAnchor: true leaves the anchor as it is (for a section
    // normalising its own keys by itself, e.g. correcting an invalid value from a link that points elsewhere).
    setParams(obj, { push = false, keepAnchor = false } = {}) {
      const { anchor, params } = parseHash();
      for (const [k, v] of Object.entries(obj)) {
        const key = sec.id + "." + k;
        if (v == null) params.delete(key);
        else params.set(key, typeof v === "number" ? String(+v.toPrecision(4)) : typeof v === "boolean" ? (v ? "1" : "0") : String(v));
      }
      const a = keepAnchor || sectionOfId(anchor) === sec.id ? anchor : sec.id;
      const hash = hashOf(a, params);
      rec.lastQs = paramsOf(sec.id, params).toString();
      if (hash === location.hash) return;
      const url = hash || location.pathname + location.search;   // no anchor and no state left: drop the hash
      if (push) history.pushState(null, "", url); else history.replaceState(history.state, "", url);
    },
    // fn(params) when this section's URL state changes from outside (a link, back/forward, an edited address),
    // including when keys were removed: a missing key means its default. Make it idempotent.
    onParams(fn) { hooks.params.push(fn); },
    // the section entering / leaving the screen (and the browser tab being shown / hidden)
    onShow(fn) { hooks.show.push(fn); if (rec.visible) fn(); },
    onHide(fn) { hooks.hide.push(fn); },
    get visible() { return !!rec.visible && document.visibilityState === "visible"; },
    renderMath,
    decorate: el => decorate(el || root, rec),
    // a tiny event bus shared by all sections
    emit(topic, data) { (bus.get(topic) || []).forEach(f => f(data, sec.id)); },
    on(topic, fn) { if (!bus.has(topic)) bus.set(topic, new Set()); bus.get(topic).add(fn); return () => bus.get(topic).delete(fn); },
    // scroll to an element id (anywhere on the page, or on another page), carrying the current state
    go(id) { location.hash = mergeLinkQuery("#" + id, parseHash().params); },
  };
  return ctx;
}

// ---------------------------------------------------------------- loading
const recs = new Map();                 // id -> {sec, root, ctx, fragment: Promise, init: Promise | null, hooks}
const bus = new Map();                  // topic -> Set(fn), shared by every section (ctx.emit / ctx.on)
const essay = document.getElementById("essay");
const kitRoot = document.getElementById("kit");
function register(sec, root) {
  const rec = { sec, root, init: null, visible: false, lastQs: paramsOf(sec.id).toString() };
  rec.ctx = makeCtx(rec);
  recs.set(sec.id, rec);
  rec.fragment = (async () => {
    try {
      const r = await fetch(`content/${sec.id}.html`, { cache: "no-cache" });
      if (!r.ok) throw new Error(`content/${sec.id}.html: HTTP ${r.status}`);
      root.innerHTML = await r.text();
    } catch (e) {
      console.error(`section ${sec.id}:`, e);
      root.innerHTML = `<div class="sec-error">This section could not be loaded (${e.message}).</div>`;
    }
    root.classList.remove("loading");
    decorate(root, rec);
  })();
  return rec;
}
// import and run the module (once). Resolves when init has finished (or failed).
function initSection(id) {
  const rec = recs.get(id); if (!rec) return Promise.resolve();
  if (rec.init) return rec.init;
  rec.init = (async () => {
    await rec.fragment;
    if (!rec.sec.js) return;
    try {
      const mod = await import(rec.sec.id === "kit" ? "./kit.js" : `./sec_${rec.sec.id}.js`);
      rec.lastQs = rec.ctx.params.toString();
      if (typeof mod.init === "function") await mod.init(rec.root, rec.ctx);
      decorate(rec.root, rec);
    } catch (e) {
      console.error(`section ${rec.sec.id}:`, e);
      rec.root.append(h("div", { class: "sec-error", text: `The interactive part of this section failed to load: ${e.message}` }));
    }
  })();
  return rec.init;
}

// ---------------------------------------------------------------- page assembly
// The masthead from the page's entry (index.html carries the same text, so nothing flashes).
{
  const set = (sel, text) => { const e = document.querySelector(sel); if (e && text && e.textContent !== text) e.textContent = text; };
  set(".masthead .title", PAGE.title); set(".masthead .subtitle", PAGE.subtitle); set(".masthead .byline-note", PAGE.byline);
  // the case: numbered points under the subtitle, each a link to the part that supports it (rebuilt only if it differs)
  const ol = document.querySelector(".masthead .case");
  if (ol) {
    const pts = PAGE.case || [], same = ol.children.length === pts.length && pts.every((p, i) => { const a = ol.children[i].firstElementChild; return a && a.getAttribute("href") === p.href && a.textContent === p.text; });
    if (!same) ol.replaceChildren(...pts.map(p => h("li", {}, h("a", { href: p.href, text: p.text }))));
    ol.hidden = !pts.length;
  }
}
// navTree(pages, page, {part: (p) => label html}) -> the <li> items of one navigation list: a "Pages" group (hidden
// while there is one page), then one group per part (a non-link label above its sections). No dial badges.
const partName = p => (p.label ? `${p.label.replace(/^Part /, '<span class="np-word">Part </span>')} · ${p.title}` : p.title);
export function navTree(pages, page) {
  const items = [];
  const pl = h("ol");
  for (const p of pages) pl.append(h("li", {}, h("a", { href: p === page ? "#top" : p.file, "data-page": p.id, "aria-current": p === page ? "page" : null, html: `<span class="nav-label">${p.nav || p.title}</span>` })));
  items.push(h("li", { class: "nav-group nav-pages", hidden: pages.length < 2 }, h("span", { class: "nav-part", text: "Pages" }), pl));
  const parts = new Map(page.parts.map(p => [p.id, p]));
  let last = null, ol = null;
  for (const sec of page.sections) {
    if (sec.part !== last) {
      last = sec.part;
      const p = parts.get(sec.part) || { id: sec.part, label: "", title: "" };
      ol = h("ol");
      items.push(h("li", { class: "nav-group", "data-part": p.id }, h("span", { class: "nav-part", html: partName(p) }), ol));
    }
    ol.append(h("li", {}, h("a", { href: `#${sec.id}`, "data-sec": sec.id, html: `<span class="nav-label">${sec.nav}</span>` })));
  }
  return items;
}
for (const list of [document.getElementById("secnav-list"), document.getElementById("rail-list")]) list?.append(...navTree(PAGES, PAGE));
// Each part: a divider before its first section (small-caps label, the title, the blurb; no badges).
{
  let lastPart = null;
  for (const sec of SECTIONS) {
    if (sec.part !== lastPart) {
      lastPart = sec.part;
      const p = partById.get(sec.part) || { id: sec.part, label: "", title: "" };
      essay.append(h("div", { class: "part-head", "data-part": p.id }, p.label ? h("span", { class: "part-k", text: p.label }) : null, h("span", { class: "part-t", text: p.title }),
        p.blurb ? h("p", { class: "part-b", text: p.blurb }) : null));
    }
    const root = h("section", { class: "sec loading", id: sec.id, "data-part": sec.part, "aria-label": sec.nav });
    essay.append(root);
    register(sec, root);
  }
}

// lazy init: a section's module runs when the section comes within about one viewport of the screen
const near = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { near.unobserve(e.target); initSection(e.target.id); } }), { rootMargin: "100% 0px 100% 0px" });
// visibility (onShow / onHide) and the current section for the navigation
const seen = new IntersectionObserver(es => es.forEach(e => {
  const rec = recs.get(e.target.id); if (!rec) return;
  const was = rec.visible; rec.visible = e.isIntersecting;
  if (rec.visible !== was) (rec.visible ? rec.hooks.show : rec.hooks.hide).forEach(f => f());
}), { threshold: 0 });
for (const rec of recs.values()) { near.observe(rec.root); seen.observe(rec.root); }
document.addEventListener("visibilitychange", () => {
  for (const rec of recs.values()) if (rec.visible) (document.visibilityState === "visible" ? rec.hooks.show : rec.hooks.hide).forEach(f => f());
});

// scrollspy: the section whose top is above the 35% line is current
let currentSec = null;
function spy() {
  if (document.body.dataset.view === "kit") return;
  const line = window.innerHeight * 0.35;
  let cur = SECTIONS[0].id;
  for (const s of SECTIONS) { const r = recs.get(s.id).root.getBoundingClientRect(); if (r.top <= line) cur = s.id; }
  if (cur === currentSec) return;
  currentSec = cur;
  document.querySelectorAll("a[data-sec]").forEach(a => a.toggleAttribute("aria-current", a.dataset.sec === cur));
  const lab = document.getElementById("secnav-current");
  if (lab) lab.innerHTML = `<span class="nav-label">${byId.get(cur).nav}</span>`;
}
// progress bar and masthead visibility (the top bar shows the title once the masthead has scrolled away)
const progress = document.getElementById("progress"), masthead = document.querySelector(".masthead");
function onScroll() {
  spy();
  const max = document.documentElement.scrollHeight - innerHeight;
  if (progress) progress.style.transform = `scaleX(${max > 0 ? Math.min(1, scrollY / max) : 0})`;
  document.body.classList.toggle("scrolled", masthead ? masthead.getBoundingClientRect().bottom < 0 : scrollY > 200);
}
addEventListener("scroll", onScroll, { passive: true });
addEventListener("resize", onScroll);

// the phone navigation sheet
const sheetBtn = document.getElementById("secnav-toggle"), sheet = document.getElementById("secnav-sheet");
function setSheet(open) { if (!sheet) return; sheet.hidden = !open; sheetBtn?.setAttribute("aria-expanded", String(open)); }
sheetBtn?.addEventListener("click", () => setSheet(sheet.hidden));
sheet?.addEventListener("click", e => { if (e.target.closest("a")) setSheet(false); });
document.addEventListener("keydown", e => { if (e.key === "Escape") setSheet(false); });
document.addEventListener("click", e => { if (sheet && !sheet.hidden && !e.target.closest("#secnav-sheet, #secnav-toggle")) setSheet(false); });

// ---------------------------------------------------------------- routing
let navGen = 0, releaseHold = null;
async function route({ force = false } = {}) {
  const gen = ++navGen, stale = () => gen !== navGen;
  releaseHold?.(); setSheet(false);
  const parsed = parseHash();
  const kit = parsed.anchor === "kit" || sectionOfId(parsed.anchor) === "kit";
  showView(kit ? "kit" : "essay");
  // 1-3: canonicalize the anchor (after its section's fragment, so an id still on the page is kept), merge an
  // alias's query, rewrite retired keys
  const owner = sectionOfId(parsed.anchor);
  if (owner && owner !== "kit") await recs.get(owner).fragment;
  if (stale()) return;
  const res = resolveHash(parsed.anchor, parsed.params, { exists: id => !!document.getElementById(id) });
  if (res.file) { location.replace(res.file + hashOf(res.anchor, res.params)); return; }   // an id on another page
  const { params } = res;
  let to = res.anchor;
  if (hashOf(to, params) !== location.hash && (to || params.toString() || location.hash)) history.replaceState(history.state, "", hashOf(to, params) || location.pathname + location.search);
  // 4: apply URL state to every section that has run init and whose keys changed
  for (const rec of recs.values()) {
    if (!rec.init) continue;
    const qs = paramsOf(rec.sec.id, params).toString();
    if (qs !== rec.lastQs || force) {
      await rec.init;
      if (stale()) return;                     // a newer navigation owns the state now
      rec.lastQs = qs; rec.hooks.params.forEach(f => f(paramsOf(rec.sec.id, params), { force }));
    }
  }
  if (!to) return;
  // sections above the target: fragments are all loading already; await them so the layout above is final
  await Promise.all([...recs.values()].map(r => r.fragment));
  if (stale()) return;
  // 5: the id itself (after its section's init, which may create it); else its section, as before
  const find = async id => {
    const own = sectionOfId(id);
    let t = document.getElementById(id);
    if (own && (!t || recs.get(own)?.root.contains(t))) { await initSection(own); t = document.getElementById(id); }
    return t;
  };
  let target = await find(to);
  if (stale()) return;
  if (!target) { const s = sectionOfId(to); if (s && s !== "kit") { to = s; target = document.getElementById(s); } }
  if (!target) return;
  // show where the link landed, so a copied link is current; the state is kept. Read the query again: the sections
  // initialised or updated above may have normalised their keys since (and moved the anchor).
  const now = parseHash();
  if (now.anchor !== to) history.replaceState(history.state, "", hashOf(to, now.params));
  if (target.matches("details")) target.open = true;
  for (let d = target.parentElement?.closest("details"); d; d = d.parentElement?.closest("details")) d.open = true;
  for (let p = target.closest('[role="tabpanel"]'); p; p = p.parentElement?.closest('[role="tabpanel"]')) p._reveal?.();   // ui.tabs
  requestAnimationFrame(() => {
    if (stale()) return;
    target.scrollIntoView({ block: "start" });
    // like native fragment navigation, move the keyboard focus start point to the target (skip link, contents)
    if (!target.matches("a[href], button, input, select, textarea, summary, [tabindex]")) target.setAttribute("tabindex", "-1");
    target.focus({ preventScroll: true });
    holdOn(target);
  });
}
function showView(v) {
  if (document.body.dataset.view === v) return;
  document.body.dataset.view = v;
  essay.hidden = v === "kit"; document.querySelector(".masthead").hidden = v === "kit";
  if (kitRoot) kitRoot.hidden = v !== "kit";
  document.title = v === "kit" ? `Component kit · ${TITLE}` : PAGE.title;
  const lab = document.getElementById("secnav-current");
  if (v === "kit") {
    if (lab) lab.innerHTML = `<span class="nav-label">Component kit</span>`;
    if (!recs.has("kit")) { register(KIT, kitRoot); initSection("kit"); }
    window.scrollTo(0, 0);
  } else { currentSec = null; requestAnimationFrame(onScroll); }
}
// After a jump, content above the target can still grow (lazy sections, fonts, maths). Keep the target in place
// while the page settles: re-scroll on size changes for up to 3 s, until the reader scrolls.
function holdOn(target) {
  releaseHold?.();
  const t0 = performance.now();
  const ro = new ResizeObserver(() => { if (performance.now() - t0 < 3000) target.scrollIntoView({ block: "start" }); else release(); });
  const evs = ["wheel", "touchstart", "keydown", "pointerdown"];
  const release = () => { ro.disconnect(); evs.forEach(ev => removeEventListener(ev, release, true)); clearTimeout(timer); if (releaseHold === release) releaseHold = null; };
  evs.forEach(ev => addEventListener(ev, release, { capture: true, passive: true }));
  const timer = setTimeout(release, 3000);
  ro.observe(target.closest("main, #kit") || document.body);
  releaseHold = release;
}
addEventListener("hashchange", () => route());
// In-page links (DESIGN.md section 2): without "?" they carry the current state along, so following them does not
// reset the figures; with a query they set only the sections the query names. A link to the hash we are already on
// re-applies it and scrolls again.
document.addEventListener("click", e => {
  const a = e.target.closest("a[href^='#']");
  if (!a || e.defaultPrevented || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button) return;
  const href = a.getAttribute("href");
  if (href === "#top") {   // the title in the top bar: back to the top of the essay, state kept
    e.preventDefault(); const qs = parseHash().params.toString();
    history.pushState(null, "", qs ? `#?${qs}` : location.pathname + location.search); route(); scrollTo(0, 0); return;
  }
  e.preventDefault();
  const to = mergeLinkQuery(href, parseHash().params);
  if (to === location.hash) route({ force: true }); else location.hash = to;
});

function start() {
  syncThemeButton();
  onScroll();
  route();
}
if (window.renderMathInElement) start(); else addEventListener("load", start, { once: true });
