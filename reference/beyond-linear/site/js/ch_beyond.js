// #beyond (Beyond linear neurons): an essay-like page assembled from one HTML fragment and one module per section.
//
// SECTION AUTHOR CONTRACT. Section <key> (synapse, field, population, support, weights, density, summary) owns
// exactly two files:
//   content/beyond_<key>.html   the section's prose; starts with <h2 id="beyond-<key>">heading</h2>
//   js/ch_beyond_<key>.js       export async function init(root, ctx)
// (plus optional helpers js/ch_beyond_<key>_*.js imported by it). Page-wide CSS is css/beyond.css (page owner).
// - root is the section's container <section class="beyond-sec" data-beyond-sec="<key>">, holding your fragment.
// - Ids are page-global: prefix every id with "beyond-<key>-" (the h2 itself is "beyond-<key>").
// - Slots: mark places with data-slot="name" in your fragment and get them with ctx.slot("name"); here ctx.slot
//   looks only inside root, so slot names need no prefix. (ctx.panel / ctx.article are the whole page.)
// - URL state: ctx.param / ctx.setParams as in DESIGN.md §2, but the URL is shared by all sections, so prefix
//   every key with your section's short prefix: syn-, fld-, pop-, sup-, wts-, den-, sum- (e.g. "pop-theta").
//   ctx.prefix is "beyond-<key>-" (for ids); ctx.key is <key>. ctx.onShow/onHide/onParams/visible/renderMath
//   are the page's (onParams fires for every section; read only your own keys and make it idempotent).
// - When init runs: the fragment is in the page (headings, side notes and maths already decorated) from the
//   start; init runs the first time the section comes within ~1.5 screens of the viewport, so fetch data inside
//   init. After init resolves, maths inside root is rendered again. Put headings, side notes and deep-link
//   targets in the fragment, not in JS: the shell decorates only what is in the page when the chapter loads.
// - Errors are isolated: a throw in your init (or a failed fetch of your fragment) shows an error box in your
//   section only and is logged; the other sections still work. The page must still have zero console errors.
// - Derivations: <details class="more beyond-deriv" id="beyond-<key>-deriv-…"><summary>Derivation: …</summary>
//   … </details>. A link to the disclosure, or to any id inside a closed one, opens it before scrolling.
// - Tag line under a heading: <p class="beyond-addget"><span class="beyond-add"><b>We add</b> …</span>
//   <span class="beyond-get"><b>We get</b> …</span></p>. Example of both in content/beyond_summary.html.
// - Numbered equations (data-num) are numbered by hand; the page owner assigns ranges (see the report).
import { parseHash } from "./ui.js";

const CSS_HREF = new URL("../css/beyond.css", import.meta.url).href;

function injectCss() {
  if (document.querySelector("link[data-beyond-css]")) return;
  const l = document.createElement("link");
  l.rel = "stylesheet"; l.href = CSS_HREF; l.dataset.beyondCss = "";
  document.head.append(l);
}

const errorBox = msg => {
  const box = document.createElement("div");
  box.className = "placeholder panel-error"; box.textContent = msg;
  return box;
};

// Open every closed <details> around el (and el itself if it is one), so a deep link can scroll to it.
function revealIn(el) {
  for (let d = el.closest("details"); d; d = d.parentElement?.closest("details")) d.open = true;
}

export async function init(panel, ctx) {
  injectCss();
  const roots = [...panel.querySelectorAll("[data-beyond-sec]")];
  const keyOf = root => root.dataset.beyondSec;

  // 1. Fetch every fragment in parallel and insert them in page order before returning, so the shell decorates them.
  await Promise.all(roots.map(async root => {
    const key = keyOf(root);
    try {
      const r = await fetch(`content/beyond_${key}.html`, { cache: "no-cache" });
      if (!r.ok) throw new Error(`content/beyond_${key}.html: HTTP ${r.status}`);
      root.innerHTML = await r.text();
    } catch (e) {
      console.error(`beyond section ${key}:`, e);
      root.dataset.failed = "";
      root.append(errorBox(`This section failed to load: ${e.message}`));
    }
  }));

  // Render maths in a disclosure when it opens (covers content a section adds into a closed disclosure later).
  panel.addEventListener("toggle", e => { if (e.target.matches?.("details.beyond-deriv") && e.target.open) ctx.renderMath(e.target); }, true);

  // 2. Lazy per-section init with error isolation.
  const started = new Map();            // key -> Promise
  const ensureInit = root => {
    const key = keyOf(root);
    if (started.has(key)) return started.get(key);
    const p = (async () => {
      if (Object.hasOwn(root.dataset, "failed")) return;
      try {
        const mod = await import(`./ch_beyond_${key}.js`);
        if (typeof mod.init === "function") await mod.init(root, sectionCtx(ctx, key, root));
        ctx.renderMath(root);
      } catch (e) {
        console.error(`beyond section ${key}:`, e);
        root.append(errorBox(`The interactive part of this section failed to load: ${e.message}`));
      }
    })();
    started.set(key, p);
    return p;
  };
  const io = new IntersectionObserver(entries => {
    for (const en of entries) if (en.isIntersecting) { io.unobserve(en.target); ensureInit(en.target); }
  }, { rootMargin: "150% 0px 150% 0px" });
  // Start observing after the shell's deep-link scroll (it runs in a rAF after init returns), so a cold
  // #beyond/beyond-weights does not first initialise the sections at the top of the page.
  requestAnimationFrame(() => requestAnimationFrame(() => roots.forEach(r => io.observe(r))));

  // 3. Deep links: open disclosures around the target; if the target is in a section whose JS builds it,
  //    initialise that section now and scroll once it exists.
  const followAnchor = () => {
    let { tab, anchor } = parseHash();
    if (tab !== ctx.tab) { anchor = tab; }                 // a bare #id
    if (!anchor) return;
    const el = panel.querySelector(`#${CSS.escape(anchor)}`);
    if (el) { revealIn(el); return; }
    const root = roots.find(r => anchor.startsWith(`beyond-${keyOf(r)}-`));
    if (!root) return;
    ensureInit(root).then(() => {
      const t = panel.querySelector(`#${CSS.escape(anchor)}`);
      if (t && !panel.hidden) { revealIn(t); t.scrollIntoView({ block: "start" }); }
    });
  };
  followAnchor();                                        // cold load: before the shell scrolls (it does so in a rAF)
  addEventListener("hashchange", () => { if (!panel.hidden || parseHash().tab === ctx.tab) followAnchor(); });
}

// The ctx a section sees: the page's ctx, with slot() scoped to the section and its key / id prefix.
function sectionCtx(ctx, key, root) {
  const s = Object.create(ctx);
  s.key = key;
  s.root = root;
  s.prefix = `beyond-${key}-`;
  s.slot = name => root.querySelector(`[data-slot="${name}"]`);
  return s;
}
