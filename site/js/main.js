// Page shell: builds the single scrolling page from js/sections.js (sections, part dividers, the grouped navigation,
// the dial kickers), loads each section's fragment and module, renders maths, side notes and heading anchors,
// routes deep links (including retired ids, OLD_ANCHORS), keeps per-section URL state, drives the sticky
// navigation and the theme toggle. Section authors never edit this file (DESIGN.md section 1).
//
// Hash grammar (DESIGN.md section 2):
//   #<id>                 scroll to any element id (a section "homeo", a figure "homeo-fig-spectrum", a derivation)
//   #<id>?<sec>.<k>=<v>&… the same, carrying section state (each key is namespaced by its section id)
//   #kit                  the component kit (a hidden demo page for section authors)
// A hash naming an id that does not exist is resolved through OLD_ANCHORS (retired ids), and otherwise, if its
// prefix names a section, lands on that section.
import { SECTIONS, PARTS, DIALS, TITLE } from "./sections.js";
import { renderMath, h, dialBadge, dialBadgeHtml } from "./ui.js";
import { refreshPalette } from "./palette.js";

const byId = new Map(SECTIONS.map(s => [s.id, s]));
const partById = new Map(PARTS.map(p => [p.id, p]));
const dialOf = sec => DIALS.find(d => d.n === sec.dial) || null;
const KIT = { id: "kit", nav: "Component kit", num: null, dial: null, js: true };

// Retired element ids (from the long version of the page) -> where their content lives now. Consulted only when
// the id itself is not on the page, after its section has loaded, so old and new fragments both resolve.
const OLD_ANCHORS = {
  "intro-thesis": "intro",
  "homeo-fig-cloud": "homeo-fig-pfamily",
  "homeo-fig-stability": "homeo-deriv-stability",
  "homeo-fig-lookup": "versus-fig-table",
  "homeo-locality-note": "homeo-deriv-locality",
  "nonlin-fig-fi": "nonlin-deriv-fi", "nonlin-fi": "nonlin-deriv-fi",
  "nonlin-fig-tiling": "nonlin-deriv-width", "nonlin-tiling": "nonlin-deriv-width",
  "similarity-fig-shift": "similarity-shift",
  "readout-fig-ledger": "readout-deriv-signed",
  "readout-tier1": "readout-fig-signed",
  "readout-tier2": "readout-deriv-estimate", "readout-fig-estimate": "readout-deriv-estimate", "readout-fig-twins": "readout-deriv-estimate",
  "zoo-base": "zoo", "zoo-penalty": "zoo", "zoo-constraint": "zoo", "zoo-matrix": "zoo", "zoo-two": "zoo",
  "zoo-fail": "more-trust",
  "more-deriv-aux": "more",
  // versus-deriv-online is retired without an entry: it falls back to its section, versus
};
const recs = new Map();                 // id -> {sec, root, ctx, fragment: Promise, init: Promise | null, hooks}
const bus = new Map();                  // topic -> Set(fn), shared by every section (ctx.emit / ctx.on)
const essay = document.getElementById("essay");
const kitRoot = document.getElementById("kit");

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
function parseHash(hash = location.hash) {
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
  const pre = anchor.split("-")[0];
  return byId.has(pre) || pre === "kit" ? pre : null;
};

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
  // the section heading: no number; a link target for the section
  const h2 = root.querySelector(".sec-head h2");
  if (h2 && !h2.id) { h2.id = `${sec.id}-title`; }
  // dial sections: the shell owns the kicker ("[badge] normalization · homeostasis"), replacing any in the fragment
  const dial = dialOf(sec), head = root.querySelector(".sec-head");
  if (dial && head && !head.querySelector(":scope > .sec-kicker[data-shell]")) {
    head.querySelectorAll(":scope > .sec-kicker").forEach(k => k.remove());
    head.prepend(h("p", { class: "sec-kicker", "data-shell": "" }, dialBadge(dial.n), `${dial.name} · ${dial.brain}`));
  }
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
    // num: the section's index in SECTIONS (never display it); dial: its DIALS entry, or null
    id: sec.id, num: sec.num, dial: dialOf(sec), root, prefix,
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
      const qs = params.toString(), hash = a || qs ? `#${a || ""}${qs ? "?" + qs : ""}` : "";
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
    // a tiny event bus shared by all sections (e.g. the zoo asks the hero to load a preset)
    emit(topic, data) { (bus.get(topic) || []).forEach(f => f(data, sec.id)); },
    on(topic, fn) { if (!bus.has(topic)) bus.set(topic, new Set()); bus.get(topic).add(fn); return () => bus.get(topic).delete(fn); },
    // scroll to an element id (anywhere on the page), carrying the current state
    go(id) { const { params } = parseHash(), qs = params.toString(); location.hash = `#${id}${qs ? "?" + qs : ""}`; },
  };
  return ctx;
}

// ---------------------------------------------------------------- loading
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
// Each part: a divider before its first section (Part II's shows the three dial badges) and a group in the
// navigation (the rail and the phone sheet), a non-link part label above its sections. Dial sections show their
// badge in the navigation; other sections show nothing before the label.
const nav = document.getElementById("secnav-list"), rail = document.getElementById("rail-list");
// "Part II · The three dials"; the rail, being narrow, hides the word "Part"
const partName = p => (p.label ? `${p.label.replace(/^Part /, '<span class="np-word">Part </span>')} · ${p.title}` : p.title);
const navLabel = sec => `${sec.dial ? dialBadgeHtml(sec.dial) : ""}<span class="nav-label">${sec.nav}</span>`;
let lastPart = null, groups = [];
for (const sec of SECTIONS) {
  if (sec.part !== lastPart) {
    lastPart = sec.part;
    const p = partById.get(sec.part) || { id: sec.part, label: "", title: "" };
    const dials = p.id === "dials" ? h("span", { class: "part-dials" }, DIALS.map(d => dialBadge(d.n))) : null;
    essay.append(h("div", { class: "part-head", "data-part": p.id }, p.label ? h("span", { class: "part-k", text: p.label }) : null, h("span", { class: "part-t", text: p.title }), dials,
      p.blurb ? h("p", { class: "part-b", text: p.blurb }) : null));
    groups = [nav, rail].map(list => {
      const ol = h("ol");
      list?.append(h("li", { class: "nav-group", "data-part": p.id }, h("span", { class: "nav-part", html: partName(p) }), ol));
      return ol;
    });
  }
  const root = h("section", { class: "sec loading", id: sec.id, "data-part": sec.part, "aria-label": sec.nav });
  essay.append(root);
  register(sec, root);
  for (const ol of groups) ol.append(h("li", {}, h("a", { href: `#${sec.id}`, "data-sec": sec.id, html: navLabel(sec) })));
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
  const sec = byId.get(cur), lab = document.getElementById("secnav-current");
  if (lab) lab.innerHTML = navLabel(sec);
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
  releaseHold?.();
  const { anchor, params } = parseHash();
  const kit = anchor === "kit" || sectionOfId(anchor) === "kit";
  showView(kit ? "kit" : "essay");
  // apply URL state to every section that has run init and whose keys changed
  for (const rec of recs.values()) {
    if (!rec.init) continue;
    const qs = paramsOf(rec.sec.id, params).toString();
    if (qs !== rec.lastQs || force) {
      await rec.init;
      if (stale()) return;                     // a newer navigation owns the state now
      rec.lastQs = qs; rec.hooks.params.forEach(f => f(paramsOf(rec.sec.id, params), { force }));
    }
  }
  if (!anchor) return;
  // sections above the target: fragments are all loading already; await them so the layout above is final
  await Promise.all([...recs.values()].map(r => r.fragment));
  if (stale()) return;
  // the id itself (after its section's init, which may create it); else a retired id's new home; else its section
  const find = async id => {
    const owner = sectionOfId(id);
    let t = document.getElementById(id);
    if (owner && (!t || recs.get(owner)?.root.contains(t))) { await initSection(owner); t = document.getElementById(id); }
    return t;
  };
  let to = anchor, target = await find(anchor);
  if (stale()) return;
  if (!target && OLD_ANCHORS[anchor]) { to = OLD_ANCHORS[anchor]; target = await find(to); if (stale()) return; }
  if (!target) { const s = sectionOfId(to) || sectionOfId(anchor); if (s && s !== "kit") { to = s; target = document.getElementById(s); } }
  if (!target) return;
  // show where the link landed, so a copied link is current; the state is kept. Read the query again: the sections
  // initialised or updated above may have normalised their keys since it was parsed (and moved the anchor).
  const now = parseHash();
  if (to !== anchor || now.anchor !== to) {
    const qs = now.params.toString();
    history.replaceState(history.state, "", `#${to}${qs ? "?" + qs : ""}`);
  }
  if (target.matches("details")) target.open = true;
  for (let d = target.parentElement?.closest("details"); d; d = d.parentElement?.closest("details")) d.open = true;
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
  document.title = v === "kit" ? `Component kit · ${TITLE}` : TITLE;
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
// In-page links without state (#homeo-deriv-spectrum, the navigation) carry the current state along, so following
// them does not reset the figures. A link to the hash we are already on re-applies it and scrolls again.
document.addEventListener("click", e => {
  const a = e.target.closest("a[href^='#']");
  if (!a || e.defaultPrevented || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button) return;
  let href = a.getAttribute("href");
  if (href === "#top") {   // the title in the top bar: back to the top of the essay, state kept
    e.preventDefault(); const qs = parseHash().params.toString();
    history.pushState(null, "", qs ? `#?${qs}` : location.pathname + location.search); route(); scrollTo(0, 0); return;
  }
  if (!href.includes("?")) { const qs = parseHash().params.toString(); if (qs) href += "?" + qs; }
  e.preventDefault();
  if (href === location.hash) route({ force: true }); else location.hash = href;
});

function start() {
  syncThemeButton();
  onScroll();
  route();
}
if (window.renderMathInElement) start(); else addEventListener("load", start, { once: true });
