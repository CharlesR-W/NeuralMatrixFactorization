# Neurons as Matrix Factorization Machines: design contract for section authors

The site is one scrolling page (with seams for a second), the companion to the essay of the same name (maths,
notation and what may be claimed: `docs/MATH.md`, its section 0 first). It argues three things in order: matrix
factorization is the basic abstraction (Part I, no neurons); a circuit with local rules computes one, with its two
steps on two timescales, and its learning is exactly an algorithm (Part II and `versus`); and here is how to wire a
circuit for the factorization you want (Part III). **The case is stated up front and the sections are its evidence**
(decision E1, section 3): the masthead lists it in three numbered points (`PAGES[].case`), each a link to the part
that supports it. Every section opens with its **question**, every figure with its
own question, a **sketch** of the network and the **equation box**. One figure carries each section's point; a few
sentences of prose sit around it; derivations live in one dropdown per section. Audience: LessWrong readers, a pure
mathematician, a TCS friend. Plain static site: vanilla ES modules, no build step, served from `site/` by GitHub
Pages (`.github/workflows/pages.yml`, on push to `main`). Light and dark themes; works at 390 px.

The design behind this contract is `/var/tmp/nmf-reorg/BLUEPRINT3.md` (blueprint 3); where they differ, this file
is what the shell does.

**The component kit** at `#kit` (not linked from the page) shows every component below with fake data, and runs the
shell's self-tests (the equation box's resolver gate and the routing cases; a failure prints in red and logs a
console error). Its markup is `content/kit.html` and its code `js/kit.js`: copy from there.

**Shell changes of 2026-11-27 (after the section authors' reports).** The equation box sets one rule per line and
fits a 260 px rail at 12 px maths (5.3); a part it does not reveal takes no space; its compare line reads "least
squares, for comparison" with "when invertible", `rest` is glossed "at an exact batch fixed point", the CCA header
names the past scores, and the constraint's badge stands before the argmin. Step-chip ghosts take no space unless a
slot opts in with `{reserve: true}` (5.4): figures grow as steps are reached. The circuit's mark label sits above the
topmost outline in either order of marks (section 9). No signature changed.

**Shell changes of 2026-11-27, final round (FIXES3: decisions E1-E6, items S1-S7).** The masthead states the case
in three numbered links under a one-line subtitle (`PAGES[].case`). `DIALS` names are now the one name per dial:
normalization, factor shape, **the similarity table**; `brain` holds the physiological description, for the `dials`
cards only. The equation box drops constants and prefactors in every mode (the fit reads $\lVert K-Y^\top Y\rVert^2$
with its variants in words), keeps the exact forms behind `exact: true`, shows the least-squares rows only with
`compare: true`, puts k-means' constraint under its argmin, says "of the second moment (uncentred)" for the PCA
family and "features computed outside the circuit" for the predictive states, names the blank header "The term set by
③ the similarity table", and keeps "not local" in `compact`. The sketch's net label no longer states a size; pipeline
arrows drop stage variables; a new stage kind `block` (solid) is a learned block that is not the page's circuit (the
associator). New style `.sec-uses` (decision E4). Removed: `ui.zooCard`, `ui.callout` and their styles (no caller).
No other signature changed.

## 0. Running it

```bash
python3 -m http.server 8765 --bind 127.0.0.1 -d site      # then http://127.0.0.1:8765/  (and /#kit)
```

Everything is fetched with relative URLs, so it must be served over HTTP (not `file://`). `http.server` lets the
browser cache modules: after editing JS, reload with the cache disabled, or serve with a `Cache-Control: no-store`
handler. Zero console errors is a requirement (section 11).

## 1. Files and who owns what

```
site/
  index.html          shell: top bar, rail, masthead, the <main> the sections go in, all CSS links      (shell)
  css/tokens.css      ALL colours, both themes (single source of truth; JS reads it)                     (shell)
  css/base.css        type, top bar and navigation, section grid, prose, figure frames and question lines,
                      derivation dropdowns, role tags, tables, tooltip                                    (shell)
  css/kit.css         components: controls, step chips, transport, tiles, legends, charts, the context
                      rail, the factorization picture, the equation box, the sketch, the kit page        (shell)
  js/sections.js      PAGES, the sections in page order (SECTIONS), the parts (PARTS), the dials (DIALS)  (shell)
  js/main.js          builds the page, lazy loading, routing (old ids and keys), URL state, maths, theme  (shell)
  js/ui.js            controls and small components (section 7)                                           (shell)
  js/charts.js        heatmap, line, scatter, bars, image grid, filmstrip, tiles, small multiples,
                      factorPic (section 8)                                                               (shell)
  js/sketch.js        the network sketch (section 5.2)                                                    (shell)
  js/eqbox.js         the equation box and its resolver (section 5.3)                                     (shell)
  js/ring.js          ring plot (section 8);  js/circuit.js  circuit diagram (section 8)                  (shell)
  js/engine/          the in-browser simulator for live runs (js/engine/ENGINE.md); sections import it, read-only
  js/palette.js       colours for JS (reads tokens.css, follows theme changes)                            (shell)
  content/kit.html, js/kit.js                     the component kit and the shell's self-tests            (shell)
  vendor/             KaTeX 0.16 and fonts (Source Serif 4, Inter, JetBrains Mono); nothing from a CDN

  content/<id>.html   one section's fragment                                     (that section's author)
  js/sec_<id>.js      its module (+ helpers js/sec_<id>_*.js: today sec_hero_catalog, sec_dials_util,
                      sec_readout_util, sec_readout_tiling)                      (that section's author)
  css/sec_<id>.css    its styles, every rule scoped under #<id>                  (that section's author)
  js/entries.js       the gallery row and cookbook card (section 5.6)                    (WP1)
  data/<id>/          its precomputed data                                       (that section's author)
  data/presets.json, data/fixtures/, data/README.md      the lab's preset manifest and fixtures   (the lab, read-only here)
  data/cookbook/      the cookbook's files and sample payloads                   (the lab, read-only here)
```

`data/cookbook/lstsq.json` (least squares by whitening and an associator, MATH.md 12.6) is loaded by nothing: least
squares is not a card, its result is one clause of `close`. The file stays.

An author edits only their section's files. Shared files are changed only by the shell owner: if you need a new
component, a new colour or a shared style, ask for it rather than forking one into your section.

**Owners (blueprint 3, section 8).** WP1 `intro`, `cookbook`, `js/entries.js`; WP2 `alternate`; WP3 `hero` and `sec_hero_catalog.js`; WP4 `dials` and `sec_dials_util.js`;
WP5 `versus`, `readout` and their helpers; WP6 `close`, `more`, `docs/DEPRECATED.md`, `README.md`.

**Retired sections.** The shell does not touch a section's files. The retired sections (`rankone`, `homeo`, `nonlin`,
`similarity`, `zoo`) are no longer on the page or in `index.html`, and their files are deleted. Their ids and keys
still route (section 2, `OLD_ANCHORS`).

## 2. The page: sections, parts, dials, URL state

### The list

`js/sections.js` is the page structure. Each entry gives the section id (one lower-case word, no hyphens, unique
across every page), its short navigation label and its part; the order is the page order. **There are no section
numbers**: headings, the navigation and side notes carry none, and no text may say "section N". Refer to another
section by name and link ("the circuit above", `<a href="#dials-fig-norm">the normalization dial</a>`).

| part | id | nav label | heading (h2): the section's question |
|---|---|---|---|
| I · The template | `why` | Why factorize | Why care about matrix factorization? |
| | `intro` | Two tables | What is a matrix factorization? |
| | `alternate` | Two steps | How is a factorization computed? |
| II · The circuit | `hero` | The circuit | Can neurons take these two steps? |
| | `dials` | Three dials | What chooses which factorization the circuit computes? |
| III · Recipes and readings | `cookbook` | Cookbook | To get a known factorization, how would you wire the circuit? |
| | `versus` | Rule = algorithm | Is the learning rule an algorithm, or only like one? |
| | `readout` | Reading the weights | Can the answer be read from the weights? |
| | `close` | What it suggests | What does this suggest? (static, `js: false`) |
| Reference | `more` | Sources and trust | Where does this come from, and how far can it be trusted? (static) |

**Parts.** `PARTS = [{id, label, title, blurb?}]`: `tmpl` "Part I" The template, `circ` "Part II" The circuit,
`use` "Part III" Recipes and readings, `ref` (no label) Reference. The shell puts a divider (`div.part-head`:
small-caps label, the title in serif, a hairline above, then the blurb `p.part-b`) before the first section of each
part, and groups the rail and the phone sheet under non-link part labels. No badges, tints or per-part colours.
Dividers are not focusable and have no id. Blurbs (verbatim in `sections.js`):
- Part I: "No neurons yet: what a factorization is, what it is used for, and one common way to compute it."
- Part II: "The same division of work between a fast step and a slow one, done by neurons with local rules, and the three settings that choose what they fit."
- Part III: "Wiring recipes for five known factorizations and how far each works, why the learning rule is an algorithm and not an analogy, and reading the answer back from the weights."

**Pages.** `PAGES = [{id, file, nav, title, subtitle, case, byline, sections, parts}]` has one entry, `learning`
(`index.html`). `main.js` builds the page named by `<body data-page>` and fills the masthead's title, subtitle, case
(`case: [{href, text}]`, the numbered list `ol.case`) and byline note from its entry; `index.html` carries the same
text so nothing flashes. The case, verbatim: 1. "One viewpoint, approximating a table by a product of two, links
compression, grouping, finding parts, unmixing and prediction." (`#why`) 2. "A circuit with only local rules divides
the work the same way: settling activity infers the codes, synaptic change learns. No loss function is stored
anywhere." (`#hero`) 3. "Its physiological settings are an algorithm's parameters, and circuits compose into
pipelines for several known factorizations." (`#cookbook`) A section that carries one of the three says so in a
clause; `close` may refer to them rather than restate them. The rail and the phone sheet carry a "Pages" list above the parts, hidden while there is
one page. A second page later is a new entry and an HTML file; section ids stay unique across pages, and an anchor
whose section is on another page (or an `OLD_ANCHORS` value `<file>#<id>`) navigates there with the state.

**The dials.** The three dials survive as the circuit's three settings, with the same numbers, names, setting names
and badges as before, but no sections of their own: all three live in `dials`, one figure each. `DIALS` defines the
numbering; import it, do not write it:

| n | `key` (manifest and hero catalog) | `sec` | `anchor` | `role` (badge colour) | `name` (the one name) | `brain` (`dials` cards only) | `settings` (page names) |
|---|---|---|---|---|---|---|---|
| 1 | `penalty` | `dials` | `dials-fig-norm` | `M` (plum) | normalization | the lateral rule's homeostatic term | decay, whitening, $p=1.5$, $p=3$ |
| 2 | `constraint` | `dials` | `dials-fig-shape` | `y` (amber) | factor shape | the neuron's response curve | linear, rectified, sparse, rectified sparse |
| 3 | `matrix` | `dials` | `dials-fig-matrix` | `x` (teal) | the similarity table | an adaptive threshold or different input features | geometric, shifted, predictive |

**One name per dial, everywhere a reader sees it** (decision E2): ① **normalization**, ② **factor shape**, ③ **the
similarity table**, and the badge always comes with that name. The physiological description (`brain`) appears only
in the `dials` section, once per card. Not names: "homeostasis", "nonlinearity", "the matrix", "input statistics",
"target similarity".

Each `settings` entry is `{name, value}` with the manifest's value (`whiten`, `signed`, `nonneg`, `l1`,
`nonneg_l1`, …). The badge (`ui.dialBadge(n)` / `ui.dialBadgeHtml(n)`: the number in an outlined circle in the
dial's role colour) appears **only where a reader cross-references a dial**: the `dials` figures' questions, the
equation box's highlighted term, the hero's dial controls (step "All"), the cookbook's wiring chips, and the
parameter table's group rows. Not in the navigation, the top bar, kickers (gone) or the part dividers. The word
"dial" is used only for these three circuit settings; Part I speaks of "the table" and "constraints".

**To register a section**: add `{ id, nav, part }` to `SECTIONS` (with `js: false` for a static one), create
`content/<id>.html`, `js/sec_<id>.js` and `css/sec_<id>.css`, and link the CSS in `index.html` (shell). The shell
creates `<section id="<id>" class="sec">`, its navigation entry, the part divider and the lazy loading.

### How a section loads

1. At start-up every fragment `content/<id>.html` is fetched in parallel and inserted into its `<section>`, then
   decorated: maths rendered, heading anchors, side notes numbered. So every anchor exists and the page has nearly
   its final height early (deep links, find-in-page).
2. The module `js/sec_<id>.js` is imported and its `init(root, ctx)` run **once, when the section first comes within
   about one viewport of the screen**, or at once when a deep link targets anything inside it. Put a static first
   frame or a placeholder of the right height in the fragment so the page does not jump, and create heavy things
   inside `init`.
3. After `init` resolves, the section is decorated again. A failure in your fragment or `init` shows an inline
   error in your section only, and is logged.

**Fragments** are plain HTML: no `<html>`, `<head>`, `<body>` or `<script>`. Follow the section template (section
3), and mark the places your module fills with `data-slot="<id>-<name>"`. **Naming**: every element id and
`data-slot` in a section starts with `<id>-` (`dials-fig-norm`, `data-slot="dials-norm"`, `dials-deriv-fi`).

### The module and `ctx`

```js
// js/sec_dials.js
import * as ui from "./ui.js";
import { sketch } from "./sketch.js";
import { eqbox } from "./eqbox.js";

export async function init(root, ctx) {
  const L = ui.simLayout({ parent: ctx.slot("norm"), side: 260, sideFirst: true });
  const sk = ui.h("div", { class: "sk-host" }), bx = ui.h("div");
  L.side.append(sk, bx);                                      // the rail: sketch first, then the equation box
  sketch(sk, { kind: "net", mark: "M", markLabel: "this rule" });
  eqbox(bx, { state: { blank: 1, base: "gauss.signed.p2_0" }, mark: [1] });
  // … the panels go in L.view (section 5)
}
```

| member | meaning |
|---|---|
| `ctx.id`, `ctx.root`, `ctx.prefix`, `ctx.page` | `"dials"`, the `<section>`, `"dials-"`, the page's id (`"learning"`) |
| `ctx.num` | the section's index in `SECTIONS`, for code that needs an order; never display it |
| `ctx.slot(name)` | the `[data-slot]` in your section, by short (`"norm"`) or full name (`"dials-norm"`) |
| `ctx.idOf(name)` | `"dials-" + name` |
| `ctx.$(sel)`, `ctx.$$(sel)` | `querySelector` / `querySelectorAll` (as an array) inside your section |
| `ctx.params`, `ctx.param(name, fallback)` | your URL state; `param` is typed by the fallback: number, boolean (`1`/`true`) or string |
| `ctx.setParams(obj, {push = false, keepAnchor = false})` | merge into your URL state; `null`/`undefined` deletes a key; numbers to 4 significant digits, booleans as `1`/`0`; `history.replaceState`. The anchor moves to your section unless `keepAnchor: true` (use that when your section corrects its own keys by itself: an invalid preset, seed, mode or step from a link that points elsewhere) |
| `ctx.onParams(fn)` | `fn(params)` when your state changes from outside (a link, back/forward, an edited address), **including when keys were removed**: a missing key means its default. Make it idempotent |
| `ctx.onShow(fn)`, `ctx.onHide(fn)`, `ctx.visible` | your section entering / leaving the screen, or the browser tab shown / hidden |
| `ctx.emit(topic, data)`, `ctx.on(topic, fn)` | a small event bus shared by all sections (`on` returns an unsubscribe) |
| `ctx.go(id)` | scroll to any element id, keeping the current state |
| `ctx.renderMath(el)`, `ctx.decorate(el?)` | render `$…$` in `el`; re-run maths, side notes and heading anchors on content added after `init` |

`ctx.dial` is always `null` now (there are no dial sections).

### URL state and deep links

Hash grammar: `#<element-id>?<sec>.<key>=<value>&…`. The query holds every section's state, each key namespaced by
its section id (`#hero?hero.step=all&hero.preset=ring.shifted.nonneg.decay`). You read and write your keys without
the prefix.

- Write every reader-facing setting with `ctx.setParams`, so any view can be shared as a link. Keys short and
  lower-case (`step`, `preset`, `seed`). Remove a key when it returns to its default.
- **Step ids** (binding): hero `net`, `infer`, `learn`, `fit`, `all`; versus `linear`, `rectified`, `plain`;
  readout `weights`, `read`, `data`. The key is `step`.
- **A loaded URL** (typed, pasted, a new tab, back/forward, an edited address) applies exactly the state it carries.
  **An in-page link** without "?" (the navigation, heading anchors, `<a href="#dials-deriv-fi">`) carries all
  current state; an in-page link **with** a query sets only the sections its query names, and every other section
  keeps its current state (so `href="#hero?hero.step=all&hero.preset=…"` from `dials` does not reset `versus`).
- A deep link `#<id>` waits for the fragments and the owning section's `init`, opens the `<details>` it names and
  every closed `<details>` around it, scrolls it under the top bar and holds it there for up to 3 s while content
  above settles (until the reader scrolls).
- **The routing order** (binding): 1. canonicalize the anchor: an id on the page stays; otherwise `OLD_ANCHORS`
  (`main.js`; values `id`, `id?query` or `<file>#<id>[?query]`); otherwise a retired section's prefix falls back to
  its successor (`rankone-*` → `hero`; `homeo-*`, `nonlin-*`, `similarity-*` → `dials`; `zoo-*` → `cookbook`;
  `RETIRED` in `sections.js`). 2. merge: the alias's query over the link's keys, the alias winning per key (an alias
  that sets only a step leaves the section's other keys as the link carried them). 3. rewrite retired keys
  (`RETIRED_KEYS`): `intro.m/c/p`, every `rankone.*`, `homeo.*`, `nonlin.*`, `similarity.*`, `zoo.*` dropped;
  `readout.sgr/sgi/sgrev/tc/trev` dropped with `trev=1` → `readout.step=data`; `versus.code`+`brk` → `versus.step`
  (`signed`+`none` → `linear`, `nonneg`+`none` → `rectified`, any `plain` → `plain`); a new key wins over an old one;
  **a hero playground key (`preset`, `seed`, `mode`) without `hero.step` gets `hero.step=all`** (shell decision: the
  rule "a `hero.preset` without `hero.step` means All" is applied once, in the router, so every old zoo and preset
  link lands in the playground; the hero still treats a missing step with a playground key as "all" for safety).
  4. apply the params. 5. initialise the target section and scroll. A target id that does not exist after all of
  this lands on its section. Do not reuse a retired key for something new (`intro.m`, `intro.c`, `intro.p`,
  `readout.tc`, … are dropped on every load).
- **Retired ids.** When you merge or remove a dropdown or paragraph, **keep the old id on the element that carries
  its content** (inside a `details` it still opens it); ask the shell for an `OLD_ANCHORS` entry when content
  leaves your section. Until an author removes an old id (e.g. `intro-fig-schematic`, `readout-fig-signed`), links to
  it still land on it: the alias applies only once the id is gone.
- Cross-section: load a preset into the hero with a plain link (`href="#hero?hero.step=all&hero.preset=…"`); use
  `ctx.emit` / `ctx.on` only for things that are not URL state.

## 3. The section template and the writing rules

Every section follows one template, so a reader learns once where the question, the answer, the figure and the maths
are, and a figure can be read in any order: each one carries its question, its sketch, its equation box and its
legend.

```html
<header class="sec-head">
  <h2>How is a factorization computed?</h2>                       <!-- the section's question -->
  <p class="lede">One common way alternates two steps, …</p>     <!-- its answer: the claim in full, once -->
</header>
<p>At most ~80 words: what the figure cannot say, not the lede again. Optional.</p>
<figure class="fig card wide" id="<id>-fig-…">
  <div class="fig-title fig-q">What do the two steps do, one at a time?</div>   <!-- the figure's question -->
  <div class="fig-sub">Play, or step one move at a time.</div>                 <!-- optional: how to use it -->
  <div data-slot="<id>-…"></div>                                               <!-- context rail + viewer -->
  <figcaption>How to read it, at most two sentences.</figcaption>
  <details class="fig-details"><summary>Details</summary>unit gains, parameters, seeds, file names</details>
</figure>
<p>At most two sentences: what to notice, or the bridge to the next figure. Optional.</p>
<details class="deriv" id="<id>-deriv-…">…</details>   <!-- at most one per section -->
```

**Decisions of the final round (FIXES3; binding).**
- **E1. The case up front.** The masthead states it (section 2, `PAGES`); a section that carries one of its three
  points says so in a clause; a recipe that needs two blocks in series is presented as composition working, with its
  conditions, not as a shortfall.
- **E2. One name per dial** (section 2): normalization, factor shape, the similarity table, each with its badge.
- **E3. $K$ is defined where it is used**: "$K=X^\top X$, the table of how alike each pair of inputs is", in words at
  the first use in `hero`, `dials`, `versus` and `readout` (a clause, or the uses line). The step from $X\approx AY$ to
  $K\approx Y^\top Y$ is made once, in `hero`, in one displayed line.
- **E4. The uses line** for reading in any order: `hero`, `dials`, `cookbook`, `versus` and `readout` each have one
  `<p class="sec-uses">` under the lede (inside `header.sec-head` after the lede, or right after the header), naming
  the two or three things from earlier sections a reader landing there needs, with links, in at most 25 words:
  "Uses: the ring (…); $K$, how alike each pair of inputs is; the rectified circuit with decay." Sans 13.5 px,
  `--mute`. In the 680 px column one line holds about 95 characters; a longer one takes two lines. No section says
  "as we saw".
- **E5. No undefined symbols in main-text figures.** Constants ($T$, $\beta$, $\gamma$, $\eta$, $a$, $c$,
  $\tfrac14T^{-2}$) and stage variables ($h$, $z$, $u$) do not appear in equation boxes, sketches, labels or step
  sentences outside dropdowns and Details, except in the `versus` identity and its table, where each symbol is
  defined in the same figure. The equation box's default forms obey this (`exact: true` for a dropdown); the
  pipeline sketch drops stage variables from its arrows.
- **E6. MATH.md references** are not in ledes, step sentences, captions or labels. In Details and dropdowns they are
  links to `https://github.com/CharlesR-W/NeuralMatrixFactorization/blob/main/docs/MATH.md` (no anchors).

**Headings are questions, ledes their answers.**
- The `h2` is the section's question, verbatim from the table in section 2. No kicker, no number.
- The lede is the answer: the claim in full, once; one sentence, or two short ones where the section names a term.
- The **question line** (`.fig-title.fig-q`) is the figure's title: the concrete question that figure answers. At
  most about 12 words, ending in "?", answerable by looking at the figure, never containing its answer, never
  repeating the h2, no number, no result, no "Q:". In a `dials` figure it starts with the dial's badge
  (`ui.dialBadgeHtml(n)` or its markup). It is set in the lede's serif at 19 px, `--fg`, weight 600 (17.5 px on
  phones). The three static cards in `more` are reference figures and keep label titles (plain `.fig-title`).
- The sub-line (`.fig-sub`) says how to use the figure in one line; write "point at or tap" where the action matters.
- The caption says only how to read the figure, in at most two sentences, and restates neither the question nor the
  lede. Parameters, seeds, solver settings and file names go in Details; every figure with an equation box says
  once, in Details, that the box uses unit gains $\beta=\gamma=1$.

**Limits.**
- **Say each claim once.** The lede states it; the figure question asks; the caption tells how to read. A paragraph
  that repeats the lede is cut.
- **Inside a figure:** at most three primary controls plus the transport; at most **two** stat tiles; one legend;
  no callouts. A figure gets **steps** only by the rule of section 5.4.
- **At most one** maths dropdown (`details.deriv`) per section; each claim in it carries its status from
  `docs/MATH.md` as a `span.claim`.
- Argued sections (everything but `more`) use no `h3`, callouts or side notes.
- Height and word budgets per section are in blueprint 3, section 9; they are upper bounds, measured with JS text and
  step lines included.

**The vocabulary of the two steps** (MATH.md 0.6; binding). The two steps of alternating factorization are named once,
in `alternate`, by what they hold fixed, and the same two words are used everywhere after:
- **inference**: the patterns (in a circuit, the weights) fixed, find each sample's code; in a circuit it is
  **fast**: "the activity settles";
- **learning**: the codes fixed, update the patterns; in a circuit it is **slow**: "the synapses change". The
  circuit's learning updates $W$, $M$ (and $\theta$), not patterns $A$; do not say it solves for the patterns.
- Notation from MATH.md 0: $A$ ($d\times k$) for the patterns, $Y$ for the codes; $X\approx AY$. $D$ is no longer
  used for the patterns. The page is about what the synapses learn; what the fast loop computes on its own (least
  squares, inverse kinematics, control) is said once, in `close`.

**One name per dial setting, everywhere** (dial options, the equation box, prose, captions, the parameter table,
the cookbook's chips):

| dial | setting names |
|---|---|
| ① normalization | **decay** ($p=2$), **whitening** ($p=1$), $p=1.5$, $p=3$ |
| ② factor shape | **linear**, **rectified**, **sparse**, **rectified sparse** |
| ③ the similarity table | **geometric**, **shifted**, **predictive** |

Not names: whiten, target, covariance target, signed, nonnegative, "≥ 0", soft threshold, threshold-linear, signed
sparse, nonnegative sparse. The mechanism may be described once where it is explained. Preset ids and URL values
do not change. **Names of what a state computes** come from the equation box's resolver (`resolve(id).name`, MATH.md
0.4): "Symmetric NMF of the input similarities" with "not NMF of the data" on first use per figure; never "NMF" alone
for a circuit fit.

**The rule for caveats.**
1. A caveat sits in the sentence it qualifies and costs at most a clause: measured claims say "in these runs" or
   "on this toy"; heuristic ones say "we expect" or "our reading". Nothing else in running text.
2. Method caveats (synthetic data, browser engine, seeds, certification, "the lab", replays) never appear in
   running text. They live in the trust note (`#more-trust`), in figure Details, and in the replay tag.
3. If a sentence needs more than a clause of caveat, reword it until it claims only what holds, or move it into
   the dropdown. Cutting a caveat is allowed only together with the claim it qualified.
4. Claim-status tags (`span.claim`) appear only inside dropdowns.
5. Greyed dial settings keep their reasons (built into `ui.dial`); replays keep `replay: true`.
6. **The claim check.** Before handing in, check every sentence of your section (fragment and module strings, step
   lines included) against `docs/MATH.md` **section 0** (the template, alternating minimization, the inference
   expansion and "same form, not the same problem", the names of the similarity problems, least squares by settling,
   the vocabulary, the reference methods' ambiguities, CCA) and **section 8** (item 10 especially): no locality for
   $p\ne1,2$, no closed-form fields, no global convergence, no reproduction of Zenari et al.'s rule, no exact online
   fixed point, no "stationary for every $p$" without refitted gains, no uniqueness from nonnegativity; "the same
   iterates" only in `versus`, where it is a theorem; NMF's learning step is nonnegative least squares, not clipping.

## 4. HTML patterns (in fragments)

Every top-level element of a fragment sits in the text column (680 px). Add `wide` (1080 px) or `bleed` (the full
window) to a top-level element to widen it. On phones `wide` takes the text column, so wide items keep the text's
16 px gutter. Every `figure.fig` is a size container named `fig`: **breakpoints inside figures are container queries
on the figure** (`@container fig (min-width: 760px) { … }`), not viewport media queries.

**Figures.** `card` gives the framed surface (use it for anything interactive). Sizes: none, `wide`, `bleed`.
- Empty frame while building: `<div data-slot="…" class="fig-placeholder" style="--ph-h: 320px"><div><b>Placeholder</b>What goes here.</div></div>`.
- Side by side: `<div class="fig-row wide"><figure class="fig card">…</figure><figure class="fig card">…</figure></div>` (stacks below ~660 px).
- Several charts in one figure: `<div class="chart-row">` (children flex from 220 px; set `--chart-min` to change).
- **The context rail**: `ui.simLayout({ side: 260, sideFirst: true })` (section 5.1).

**Derivation dropdown** ("Show the maths"; text-column width; maths rendered while closed; a link to its id or any id
inside it opens it):
```html
<details class="deriv" id="dials-deriv">
  <summary>Why each term does what it does</summary>
  <p id="dials-deriv-locality"><span class="claim">proved</span>Short paragraphs, with displayed maths where it is the point:</p>
  <div class="eq" id="dials-eq-target" data-num="2">$$\Delta M \propto y y^\top - M^{p-1}$$</div>
</details>
```

**Role tags**: `<span class="role" data-role="W">W</span>` (`x`, `y`, `W`, `M`, `K`, `G` for YᵀY). In maths,
`$\cW{W}$`, `$\cM{M}$`, `$\cx{x}$`, `$\cy{y}$`, `$\cK{K}$` colour a symbol; also `\T`, `\R`, `\tr`, `\diag`.
**Maths**: KaTeX auto-render, inline `$…$`, display `$$…$$`; a literal dollar is `\$`. **Tables**:
`<div class="table-scroll"><table class="data">…</table></div>`. **Placeholders**: `<p class="ph"><span
class="ph-tag">Placeholder</span>…</p>`. **Swatch**: `<span class="swatch" style="--sw: var(--c-cat-0)"></span>`.
**Link pill**: `<a class="explore-link" href="#hero?hero.step=all&hero.preset=…">run it in the circuit</a>`.
The scrolly (sticky figure with scrolling captions, `ui.scrolly`) is still available but no figure uses it: stepped
figures use step chips.

## 5. The shared components

**Tabs (`ui.tabs`, added 2026-11-28).** Parallel examples that a reader compares one at a time are shown as tabs, one
panel visible: the field guide (`why`, key `why.p`), the gallery (`intro`, `intro.g`), the three dial figures
(`dials`, `dials.d`) and the cookbook (`cookbook`, `cookbook.r`). Panels stay in the DOM; a link to any id inside a
hidden panel opens its tab (`main.js` calls the panel's `_reveal`, and `ui.tabs` reads the landing anchor on
creation). Build the tabs after the panels have drawn, so charts size while visible. Without JS every panel shows.

All of them: colours only from tokens; redraw on `palettechange` or style SVG through CSS classes; work at 390 px;
no hover-only information (every hover has a tap and focus equivalent that persists until another selection); every
linked figure opens with a neuron or entry already selected. They take everything as arguments and never assume a
section id or a page.

### 5.1 The context rail — `ui.simLayout({ side: 260, sideFirst: true })`

`simLayout({parent, side: 260, sideFirst: true})` returns `{el, view, side, below, lead}`. `side` is the rail: a
left column of 260 px while the figure's interior is at least 760 px (a container query on the layout), holding,
**in this order**, the sketch, the equation box, and any controls (the hero: transport from step 3; at "All" the
three dials, two stat tiles and "More controls"). The viewer goes in `view` (its own tracks fluid), linked views
under it in `below`. Narrower, the rail becomes a block above the view, sketch first. `lead` (optional) sits at the
top of the main column when wide and comes **first of all** when narrow, before the rail: the hero puts its circuit
drawing there (the drawing is its sketch), so a phone reader meets the network before its equations. Empty slots
take no space. The equation box keeps its place in the rail between the steps of a stepped figure and grows as
it gains tiers. Without `sideFirst`,
`simLayout` is the old layout (view left, side right, stacks below 900 px of viewport).

### 5.2 The network sketch — `js/sketch.js`

```js
import { sketch, fiGlyph } from "./sketch.js";
const s = sketch(el, { kind: "net", nIn: 4, nOut: 3, lateral: true, bias: false,
  glyph: null | "linear" | "rectified" | "sparse" | "rectified sparse", input: "x" | "x̃", tiers: true,
  mark: null | "x" | "y" | "W" | "M" | "θ" | ["W", "M"], markLabel: "point at these", size: "m" | "s" });
const p = sketch(el, { kind: "pipe", stages: [
    { kind: "data", label: "movie" },
    { kind: "offline", label: "predictive features", note: "computed once" },        // dashed: not a circuit
    { kind: "circuit", name: "rectified", dials: { 1: "decay", 2: "rectified", 3: "predictive" } },
    { kind: "data", label: "code" } ],
  edges: ["frames", "x̃", "y"], edgeSymbols: false, mark: null | 2 });
// stage kinds: "data"; "circuit" (the page's circuit); "block" ({kind: "block", label, note?}: solid, a block learned
// by a local rule that is not the page's circuit, e.g. the associator); "offline" (dashed: not learned by a local rule)
p.slots;                // per stage: an empty div.sk-slot under each circuit stage (null otherwise), for eqbox compact
s.update(opts); s.destroy(); s.el;
fiGlyph(shape, title?)  // the f-I curve as an SVG string in currentColor: the page's one f-I glyph, never redrawn
```

A small static schematic of the network or pipeline a figure is about, with the element the reader is asked about
marked (a dashed `--fg` outline and a leader to `markLabel`, at most three words). Net: at most 5 inputs and 4
neurons, 200 × 150 (`"m"`, default) or 150 × 110 (`"s"`); it renders `"s"` whenever its host is under 260 px wide.
`tiers` adds the labels "y · settles (inference)" and "W, M · change (learning)" at the left. Pipe: a wrapping row
of stages (a break after every three), circuit stages as a rounded box with a mini-net, its name and its three
settings as badge chips; a `block` stage (the associator: a Hebbian rule that needs the future and the delayed past at
one synapse, MATH.md 12.5) a solid box with its label and note; `offline` stages (wiring, a fixed code, centring: not
learned by a local rule) dashed with a note. **Only stages that are not learned by a local rule are dashed.** Edge
labels: words and the defined symbols $x$, $\tilde x$, $y$ are drawn; any other bare symbol (a stage variable $h$, $z$,
$u$) is left off the arrow (decision E5) unless the figure defines it and passes `edgeSymbols: true`. The net's
accessible label names its parts and says "(schematic)", never a count (the drawing is not the run's size). Classes `sk sk-net sk-x sk-y sk-W sk-M sk-th sk-mark
sk-pipe sk-stage sk-blk sk-off sk-blk-l sk-slot sk-arrow`; colours from CSS. Static: no values, no animation, no hover; never
where the figure already draws the same network. Put it in the rail first; wrap its host as `<div class="sk-host">`.

### 5.3 The equation box — `js/eqbox.js`

One component, the same everywhere from `alternate` to `readout`. A header (what this state computes, from the
resolver), then INFERENCE (fast · the activity settles) and LEARNING (slow · the synapses change), then "together
they fit" (muted). It never explains itself beyond its labels; one per figure (except the cookbook grid's compact
lines).

**Lines and size.** Every line is set on its own and never wraps: one rule per line (ΔW, then ΔM, then Δθ when
shifted; in `rest`, W, then M, then θ; k-means' two parts of inference likewise). An expression too long for the rail
breaks at a fixed point onto an indented continuation line: the inference after its argmin when there is a shift or
an activity cost, the fit before its cost (or constraint) when there is a cost or a shift. The maths is 12 px (×1.05
for KaTeX), sized so that every line of every preset state, mode and mark fits a **260 px** rail (checked in the
kit); in a narrower host a line that would overflow shrinks (to at most 80 %) instead of wrapping. Do not widen the
rail to make the box fit.

```js
import { eqbox, resolve, changedDials, settingName, STATES, PLAIN } from "./eqbox.js";
const box = eqbox(el, {
  state: "ring.geometric.nonneg.decay" | { settings: { norm, shape, matrix }, dataset? } | { blank: n, base: "<preset id>" } | "kmeans",
  mode: "circuit" | "kmeans" | "compare" | "rest" | "compact",
  mark: [] | [1] | [1, 3] | ["inference"] | ["learning"] | ["fit"] | "changed",
  blank: null | 1 | 2 | 3,
  reveal: ["tiers", "inference", "learning", "fit", "name"],   // default all
  online: false,
  name: null,                                                    // override the header (HTML)
  exact: false,                                                  // true: the exact forms, for a dropdown
  compare: false,                                                // true: mode "compare" shows the least-squares rows
});
box.set({ state, mode, mark, blank, reveal, online, name, exact, compare });   // any subset
box.info;  box.el;  box.destroy();
resolve(state, { online, status, exact }) -> { kind, id, name, nameHtml, qualifier, qualifierIn, inference: [tex], learning: [tex],
  fit, fitLines: [tex], compact, compactParts: [tex], nonlocal, replay, settings: { 1, 2, 3 } (page names), changed: [n],
  p, dataset, text: { inference, learning, fit, compact } }
  // one array entry per displayed line; a continuation line starts with "\quad "; fit is fitLines on one line
```

- **States.** A preset id from `data/presets.json` `states` (all 24 resolve; the table `STATES` holds each one's
  dials and spec exactly as the manifest writes them, checked in the kit); `{settings: {norm, shape, matrix},
  dataset?}` in page names or manifest values (the cookbook's stages); `{blank: n, base}` (the `dials` cards: dial
  n's term is an empty box holding its badge, every other term from `base`, the header "The term set by" + the dial's
  badge and name ("The term set by ③ the similarity table"), and
  the fit the base's with dial n's part blanked: dial 1 blanks the whole fit, dial 2 the constraint or cost, dial 3
  the table); `"kmeans"`. Anything else resolves to the generic entry "Not available" (`status: "unavailable"`
  forces it; `status: "replay"` marks a recording).
- **Modes.** `circuit` (default); `kmeans` (`alternate`: tier glosses "patterns fixed" / "codes fixed", inference
  $y=\arg\min\lVert x-Ay\rVert^2$ with one-hot codes, learning "each centre ← the mean of its points (an empty group
  keeps its centre)", fit $\lVert X-AY\rVert^2$; the one-hot constraint sits under the argmin,
  $y=\arg\min_{y\in\{e_1,\dots,e_k\}}\lVert x-Ay\rVert^2$, with "$e_j$: one 1, the rest 0" on the continuation line);
  `compare` (with LEARNING marked the two averages are underlined; **the "least squares, for comparison" rows appear
  only when the caller passes `compare: true`**: then in each tier a muted line "least squares, for comparison" above
  the circuit's lines "circuit", $A^\top$ and $W$ indigo, $A^\top A$ and $M$ plum, no arrow, and the learning
  comparison $A=\langle xy^\top\rangle\langle yy^\top\rangle^{-1}$ "when invertible". Without the flag `compare`
  draws like `circuit`; the hero no longer passes it and makes the comparison in words); `rest` (`readout`: the learning tier, glossed "at an
  exact batch fixed point", shows what the synapses then hold, $W=\langle yx^\top\rangle$ and $M=\langle
  yy^\top\rangle$; MATH.md 0.3: with lateral decay they **track** the averages while learning and **equal** them only
  at an exact batch fixed point, which a stopped run need not be; with `online` the gloss stays "at an exact batch
  fixed point", without "one sample"); `compact` (the terms that differ from the plain circuit, each after its badge,
  or "the plain circuit", in a row that wraps between dials, never inside one; no header, no tiers; one sample's
  moments when `online`; a matrix power keeps its "not local" tag).
- **mark.** Dial numbers highlight that dial's terms (class `eq-hl`, the old zoo's `hz-chg` look) with a 0.8 em badge
  just before each (the constraint's badge stands before the argmin, at full size, not in its subscript); several at
  once (`[2, 3]`); `"changed"` marks every dial whose setting differs from the plain
  circuit (linear, decay, geometric): use it at the hero's "All". A tier name gives that tier a 3 px `--fg` rule and
  full ink, the others `--ink-2`. Pointing at, tapping or focusing a highlighted term shows "② factor shape:
  rectified" under the box until the next one (the line takes no space until then). Marking never re-typesets.
- **reveal** shows parts progressively, and a part not shown **takes no space**: the box is only as tall as what it
  shows (with `["tiers"]` alone, just the two tier labels; without `"name"`, no header). A figure that wants a stable
  height across steps reserves it in its own host; the box does not. Maths is typeset only when the formulas change,
  never per frame. Calling `set` in an animation frame with an unchanged state is
  cheap but pointless: call it on step or state changes.
- **online: true** rewrites the three moment terms ($yx^\top$, $yy^\top$, $y$) as one sample's and adds "one sample"
  to the learning gloss.
- **qualifier.** Shown under the header unless `qualifierIn === "details"` (no state uses that now). `"first"` marks
  "not NMF of the data": the box shows it; a figure with several panels shows it on the first only. The signed PCA
  family (PCA, whitening, the $p$ states) carries "of the second moment (uncentred)" (MATH.md 0.7: the circuit
  analyses $\langle xx^\top\rangle$, not the covariance; on the ring the top uncentred mode is the constant one).
- **Notation in the box** (decision E5): unit gains, no learning rates; batch averages $\langle\cdot\rangle$;
  constraints under the argmin, costs added. **Default forms** (every mode): no constants or prefactors; the fit is
  $\lVert K-Y^\top Y\rVert^2$ with its variants named in words, each on its own continuation line where long:
  "subject to $Y\ge0$", "with an activity cost", "with the shifted table", "with $K$ of $\tilde x$"; shifted: drive
  $Wx-\theta$ and $\Delta\theta\propto\alpha\langle y\rangle-\theta$ ($\alpha$, the shift, is the one constant kept: it is
  the setting); predictive: $\tilde x$ for $x$; whitening: $\Delta M\propto\langle yy^\top\rangle-I$, fit
  $\max\lVert\langle yx^\top\rangle\rVert^2$ subject to $\langle yy^\top\rangle\preceq I$; $p$: $\Delta
  M\propto\langle yy^\top\rangle-M^{p-1}$ tagged "not local", and the fit is the reduced objective, never $K\approx
  Y^\top Y$. **`exact: true`** (for dropdowns and Details): the fit with its coefficients
  ($\tfrac14T^{-2}\lVert K-\alpha\mathbf 1\mathbf 1^\top-Y^\top Y\rVert^2+\lambda\langle\mathbf 1^\top y\rangle$,
  $cGG^\top$ for the predictive table) and, for a constrained or penalised response, "over live units; dormant ones
  fixed at 0" under the inference (MATH.md 2.5). The kit checks that no default form of any preset contains
  $\beta$, $\gamma$, $\eta$, $T^{-2}$, $c$ or $\mathbf 1\mathbf 1^\top$.
- **Not shown by the box:** after a warm switch from a shifted to an unshifted setting the run keeps a decaying
  threshold $\theta$ (MATH.md 2.5); the box shows the unshifted rules. The figure that allows the switch says so in
  its transition note.
- **The headers** (from MATH.md 0.4 and 4): Principal subspace (PCA) · PCA whitening · Between PCA and whitening (p =
  value) / Sharpened PCA (p = value), "not a local rule" · PCA whitening with equal rates, "this run fails: a
  recording" · Symmetric NMF of the input similarities, "not NMF of the data" · … with an activity cost · Similarity
  fit with an activity cost · Principal subspace of the shifted similarity · Symmetric NMF of the shifted similarity
  (… with an activity cost), "a nonnegative fit; negative targets cannot be met" · Symmetric NMF of the predictive
  similarity, "features computed outside the circuit" · Canonical-correlation (CCA) subspace of past scores (MATH.md
  0.8.3: the principal solution spans the past canonical scores), "features computed outside the circuit" ·
  Symmetric NMF of a shuffled predictive similarity (control) · Symmetric NMF of the increments' similarities
  (control) · The term set by ⓝ (the dial's name) · k-means (Lloyd's algorithm). PCA, PCA whitening and the $p$
  states add "of the second moment (uncentred)". Use `resolve(id).name` in panel headings rather
  than retyping them.
- **Never** a sentence in the box, $\beta$, $\gamma$ or rates, two boxes in one figure, or a name the resolver does
  not give. The INFERENCE tier is where a later page about inference plugs in.

### 5.4 Step chips — `ui.steps` — and when a figure gets steps

```js
const st = ui.steps({ parent, items: [{ id: "net", label: "Network", text: "One sentence…" }, …, { id: "all", label: "All" }],
  value: ctx.param("step", "net"),
  onChange: id => { show(id); ctx.setParams({ step: id === "net" && !otherKeys() ? null : id }); },
  onInvalid: (bad, first) => ctx.setParams({ step: null }, { keepAnchor: true }) });
ctx.onParams(q => { st.set(q.get("step") ?? "net"); show(st.get()); });   // set() is silent: no onChange
st.get(); st.ghost(slotEl, "learn"); st.ghost(slotEl, "learn", { reserve: true }); st.line; st.destroy();
```

Markup: `div.steps` (`role="tablist"`, arrow keys, Home/End) of chips "1 Network · 2 Inference · … · All" (a number
and a label of at most 12 characters; the item `all` is unnumbered), then `p.step-line` with the current step's
sentence (may contain `$TeX$`) and a "next →" button. An unknown value falls back to the first step and calls
`onInvalid`. The caller writes the URL: it removes `step` at the first step **only** when no other key of its section
is set; otherwise it writes the first step explicitly (the hero writes `hero.step=net` whenever a playground key
remains). **Cumulative figures grow as steps are reached.** `st.ghost(el, stepId)` registers a slot that appears at
`stepId`; before it the slot takes **no space and shows nothing** (class `step-ghost`, `display: none`), so step 1
shows only what step 1 is about, with no empty frames for what is to come. Only with `{ reserve: true }` does a slot
keep its final size before its step, with a one-line dashed ghost label in `--mute-2` ("step 3 · learning", or the
label alone for an unnumbered step: "All"), at figure widths of 900 px and more; use it only where a slot's
appearance would otherwise move something the reader is looking at. A section that toggles `step-ghost` itself gets
the same: add `step-reserve` to keep the space. A chart in a slot that was hidden must redraw when shown (the shell's
charts do, through `sized`). Phone: the chips wrap, labels never truncate.

**When a figure gets steps.** Only if it shows three or more ideas that build on one base view and cannot be split
into simpler figures without redrawing that view; otherwise one view and at most one control. On this page: the hero,
`versus-fig-pair`, `readout-fig-tiling`. Steps never advance on scroll or a timer, never exceed five chips including
"All", hide nothing the step's sentence does not account for, and never change state that belongs to another step's
model.

**The hero's two state models (binding for WP3).** The **tutorial** (steps 1-4) is pinned: ring data, preset
`ring.geometric.nonneg.decay`, seed 0, batch. Steps 1 and 2 show the saved final weights of that preset's fixture
("trained weights, from a saved run"); step 3 owns a live run from that preset's random start (entering step 3
directly shows step 0, paused); step 4 shows the step-3 run's current state with its transport if it has started,
else the saved final state with no transport. Leaving step 3 or 4 **pauses** the run explicitly
(`transport.pause()`); returning shows it where it was, paused. Neuron 4 is selected on entry; one selection is
shared by the circuit, ring, $Y$ table and tiles, using the run's own row ids. The **playground** ("All") is today's
interactive with its own simulator and state (preset, seed, mode, dials); leaving "All" pauses it; the tutorial and
the playground never change each other. A link with any playground key and no `hero.step` opens at "All" (the router
adds `hero.step=all`).

**Transport.** `ui.transport` calls `onTick(speed, { manual })`, with `manual: true` for the step button, so a figure
that animates slowly (Lloyd's algorithm) advances exactly one move per click.

### 5.5 The factorization picture — `factorPic` in `js/charts.js`

```js
const fp = factorPic(el, {
  M: { values, rows, cols, label: "data X", sub: "36 pixels × 16 images", role: "x", map: "div" | "seq", range },
  L: { values, rows, cols, label: "patterns A", sub: "36 × 6", role: "W", map, range },
  R: { values, rows, cols, label: "codes Y", sub: "6 × 16", role: "y", map, range },
  op: "≈" | "=", sym: false, show: ["M", "L", "R"], maxPx: 220, layer: true,
  onSelect(sel) { },            // sel = {factor: a} | {sample: t} | null, from pointer, tap or keyboard
});
fp.update({ M?, L?, R? });       // values (and ranges) only: repaints, never relayouts
fp.select({ factor: a } | { sample: t } | null);   // silent
fp.selection; fp.destroy();
```

The page's constant visual object: a matrix ≈ factor × factor, as blocks whose shapes show the dimensions (the
largest side `maxPx`, the others in proportion, minimum 12 px, all shrunk to fit), each labelled underneath (`label`
in its role's text colour, `sub` in `--mute`) with its role rule above. `values` are row-major typed arrays or arrays
of rows. Pointing at M picks a sample (its column), at L or R a factor (L's column, R's row); the picture is
focusable (← → sample, ↑ ↓ factor, Esc clears) and a selection persists. Factor $a$ outlines column $a$ of L and
row $a$ of R and, with `layer`, shows its rank-one layer on M's colour scale in a fourth, smaller panel whose place is
kept. Sample $t$ outlines column $t$ of M and R (row $t$ of L when `sym`). `sym: true` draws L as the transpose of R
($K\approx Y^\top Y$; pass `L: {label: "Yᵀ", …}` without values). Below 600 px of container width the blocks stack:
M, then the operator, then L × R. Changing `show`, `sym` or shapes is `destroy()` and a new `factorPic`. What a
factor looks like in the data's own terms (images, points, traces, a curve on a ring) is the caller's job: a
pattern is a column of the left factor, its amounts a row of the right; a neuron's response curve and an unmixed
source are rows of $Y$, never columns of $A$. Used in `intro`, `alternate`, hero steps 2 and 4; not in gallery rows.

### 5.6 The gallery and cookbook entry — `js/entries.js` (WP1)

Owned by WP1 and specified in blueprint 3, section 3.6 (`toEntry(json)`, `entries.row`, `entries.card`, status
badges as text). It builds on `sketch` (kind `pipe`, with an `eqbox` in `compact` mode in each `slots[i]`) and
`factorPic` where it needs one.

## 6. Interaction conventions

- Anything beyond the primary controls goes in a "More controls" disclosure (`ui.controls({advanced})`).
- **Dials** (`ui.dial`) for choosing among a few named settings. Settings that are not offered stay visible, struck
  through and greyed, and show their reason when hovered, focused or clicked. The hero's three dials take
  `symbol: ui.dialBadgeHtml(n)` and the label `DIALS[n - 1].name` alone (decision E2: no second name beside it).
- **Linked views**: pointing at a neuron anywhere (circuit node, ring curve, tile, heatmap row, a block of the
  factorization picture) highlights the same neuron in every view of the figure, and a tap does the same and stays.
  One `ui.linked()` per figure; components' `highlight()` / `select()` never fire their own callbacks.
- Every chart has a tooltip that names its quantities (`ui.tipRows`); nothing is only in a tooltip.
- **Fixed colour ranges** across frames of one figure (pass `range`, `wmax`, `mmax`).
- Live simulations start paused unless the figure is the section's centrepiece; they pause off screen and when the
  tab is hidden; `prefers-reduced-motion` turns autoplay off. Precomputed traces use the transport with `replay: true`.

## 7. Colour

All colours are tokens in `css/tokens.css`, with light and dark values. Never write a hex value in a section: use
a token (in CSS `var(--c-W)`; in JS the token name `"--c-W"`, which every component resolves at draw time, or the
`P` object read at draw time).

**Roles: one colour per recurring object**, for its nodes, tags, labels, legend keys and the thin rule over its
heatmap, never for data values:

In Part I the same colours mark the data $X$ (teal), the patterns $A$ (indigo) and the codes $Y$ (amber), so they
carry over to inputs $x$, feedforward weights $W$ and activity $y$ in Part II; $A^\top A$ takes plum like $M$.

| object | token | light / dark | shape in diagrams |
|---|---|---|---|
| input $x$; also $X$ and $K = X^\top X$ (the input side) | `--c-x` | teal `#1ea381` / `#22ac8c` | outlined square |
| activity $y$; also $Y$ and the output Gram $Y^\top Y$ | `--c-y` | amber `#b86200` / `#d3721e` | outlined circle |
| feedforward weights $W$ (Hebbian) | `--c-W` | indigo `#5954cc` / `#8979f6` | edges from inputs up to neurons |
| lateral weights $M$ (anti-Hebbian) | `--c-M` | plum `#8e0f6d` / `#b0559f` | arcs above the neuron row |
| a neuron's rank-one tile $f_a f_a^\top$ | the neuron's identity colour | | small square heatmap with a colour bar under it |

Each role has a `-text` variant (`--c-x-text` …) with at least 4.4:1 contrast for coloured text and maths. The four
role colours are validated as a set (all pairs) with the dataviz validator in both themes.

**Dials** take the role colour of the object they act on, through aliases (no new hues): `--c-dial-1` /
`--c-dial-1-text` = `--c-M` / `--c-M-text`, `--c-dial-2…` = `--c-y…`, `--c-dial-3…` = `--c-x…`. Use them only
through the badge (`.dial-badge[data-dial="n"]`, and the equation box's badge `.eq-bN`).

**Values** are encoded with maps, never with role colours:

| map | tokens | JS | use |
|---|---|---|---|
| diverging `div` | `--c-div-0…8` | `cmap("div")` | anything signed: $K$, $W$, $M$, Gram matrices, residuals, signed fields, circuit edges (edge colour = the colour of that entry in the heatmap). Always a symmetric range $[-m, m]$; zero is grey |
| sequential `seq` | `--c-seq-0…8` | `cmap("seq")` | non-negative magnitudes: activity $y \ge 0$, errors, counts |
| sequential `ink` | `--c-ink-0…8` | `cmap("ink")` | non-negative weight magnitudes $|w|$ |
| cyclic `cyc` | `--c-cyc-0…11` | `cmap("cyc")`, `angleColor(θ)` | an angle only: a neuron's preferred position on the ring |
| categorical | `--c-cat-0…7`, `--c-other` | `catColor(i)` | identity of individual neurons or series, fixed order, never cycled; past 8 use `--c-other`, the cyclic map (ring tilings), or highlight-one-grey-the-rest |

Text never takes a data colour (`--fg`, `--ink-2`, `--mute`, `--mute-2`). `--accent` is chrome only (the replay tag,
unavailable-setting reasons, error lines). Surfaces: `--bg` (page), `--surface` (cards), `--wash` (controls, tiles), `--line`,
`--line-2`, `--axis`.

**Themes.** Light by default; dark when the OS prefers it, or when the reader picks it with the top-bar toggle
(stored in `localStorage` as `nmf-theme`). On a change, `palette.js` refreshes `P` and dispatches `palettechange`;
every component redraws itself. Anything you draw yourself must do the same:
`window.addEventListener("palettechange", redraw)`, and read colours at draw time.

`palette.js` exports: `P` (`bg surface fg ink2 mute mute2 line line2 wash axis accent focus`, `role.{x,y,W,M,K,G}`,
`roleText.{…}`, `cat[]`, `other`, `seq[] ink[] div[] cyc[]`, `dark`), `cmap(name) -> t => [r,g,b]`,
`colorOf(name, x, lo, hi)`, `angleColor(θ)`, `lut(name)`, `gradientCss(name)`, `catColor(i)`, `roleColor(r, text?)`,
`resolve(tokenOrColor)`, `cssColor(tokenOrColor)`, `hexToRgb`, `rgbToCss`, `withAlpha(hex, a)`.

## 8. `js/ui.js`

Every factory takes one options object and returns `{el, …}`; `parent` appends it. Labels, help and option labels may
contain `$TeX$`. Callbacks: `onInput(v)` (continuous, sliders) and `onChange(v)` (committed). `set(v)` never fires
callbacks.

- **`dialBadge(n)`** / **`dialBadgeHtml(n)`**: the dial badge as an element / an HTML string. Only where a dial is
  cross-referenced (section 2).
- **`steps({parent, items, value, onChange, onInvalid?, next?})`**: step chips (section 5.4).
- **`simLayout({parent, side?, sideFirst?})`** → `{el, view, side, below, lead}`: the context rail with
  `sideFirst: true` (section 5.1); without it, the old view-left / side-right layout.
- **`dial({label, symbol?, options: [{value, label, note?, disabled?, reason?}], value, onChange})`**: `set(v)`,
  `get()`, `setDisabled(value, reason | false)`, `setOptions(options, value?)`.
- **`segmented({label?, options, value, onChange, help?, stack?})`**, **`slider({label, min, max, value, step?, log?,
  sig?, fmt?, unit?, help?, marks?, onInput?, onChange?})`** (`set(v, {silent: false})` fires callbacks),
  **`select({label?, options, value, onChange})`**, **`toggle({label, value, onChange})`**,
  **`chips({label?, items: [{id, label, note?}], active?, onPick(item)})`**.
- **`transport({onTick(speed, {manual}) -> frame, onSeek(frame, i), onReset() -> frame, onRestore?(frame), speeds?,
  speed?, timeFmt?, autoplay?, replay?, maxHistory?, watch?})`**: play/pause, step (calls `onTick` with
  `manual: true`), reset, a scrubber over the recorded run. A frame is `{t, …}`; return `{…, done: true, doneLabel?}`
  to stop. Methods `play pause toggle step reset record seek clearHistory setStatus setSpeed destroy`. Hiding a
  transport does not pause it: call `pause()` when a step leaves the run.
- **`controls({title?, primary, advanced?, advancedLabel?, open?})`**, **`stats({items: [{key, label, unit?, fmt?,
  help?, role?}], cols? = 2})`** (`set(key, value, sub?)`, `update({…})`), **`legend({items: [{label, color, shape,
  onHover?}], title?})`**, **`colorbar({map, range, label?, ticks?, fmt?, width?})`**, **`roleTag(role, text?)`**,
  **`figure({title?, sub?, caption?, size?, card?, id?})`**, **`scrolly(el, {onStep})`**, **`linked(initial?)`**.
  (`zooCard` and `callout` are gone: the zoo is retired and argued sections use no callouts.)
- Helpers: `h(tag, attrs, ...children)`, `setKids`, `renderMath(el)`, `MACROS`, `fmt(v, sig = 3)`, `fmtFixed`,
  `fmtPct`, `fmtInt`, `sub(n)`, `showTip`, `hideTip`, `tipRows(head, rows, note?)`, `animate(el, fn(dt))`,
  `every(ms)`, `reducedMotion()`.

## 9. Figure primitives

All charts: `const c = kind(el, opts); c.update(partial); c.destroy()`. They fill their container's width, redraw on
resize and on a theme change, are sharp on HiDPI screens, and show a tooltip on hover. Colours may be token names.

### `js/charts.js`

- **`heatmap(el, {values, rows, cols, map?, range?, size? = 520, square? = true, cellH?, groups?, rowLabels?, colLabels?, xlabel?, ylabel?, zlabel?, colorbar? = true, role?, tooltip?, onHover?, onClick?})`**;
  `mark(i, j)`; **`linkHeatmaps([a, b, …], {mode})`**.
- **`lineChart(el, {series: [{name, y, x?, color?, dash?, width?, band?, dots?, points?}], x?, xlog?, ylog?, xrange?, yrange?, xlabel?, ylabel?, height? = 220, refs?, cursor?, legend?, tooltip?(x), tickValues?, xTickValues?})`**:
  `tickValues` draws the y ticks and gridlines only at the values given (e.g. `[1, 1e-5, 1e-10, 1e-15]` on a log
  axis), `xTickValues` the same for x. `c.setCursor(x)`.
- **`scatter(el, {x, y, color? | category? | value? + map? + range?, size?, shape?, anchors?, equal?, xlabel?, ylabel?, height? = 320, tooltip?, onHover?, onSelect?})`**; `c.highlight(i)`.
- **`barChart(el, {labels, values? | series?: [{name, values, color?}], colors?, color?, overlay?, yrange?, xlabel?, ylabel?, height? = 180})`**.
- **`tiles(el, {factors, colors?, labels?, map? = "div", range?, sum? = true, target?, targetLabel? = "K", off?, tile? = 64, onHover?, onClick?, tooltip?})`**: the rank-one tiles; `c.highlight(a)`.
- **`factorPic(el, …)`**: section 5.5. **`smallMultiples(el, {items, render, title?, sub?, minWidth?, shared?, onHover?})`**,
  **`imageGrid`**, **`filmstrip`**; low level `svgEl`, `scale`, `niceTicks`, `logTicks`, `hidpi`, `sized`.

### `js/ring.js`

**`ringPlot(el, {angles, fields, colors?, signed?, range?, prefs?, showData? = true, dataColors?, size? = 340, angleTicks? = true, labels?, tooltip?, onHover?, onClick?})`**:
receptive fields over a dataset on a circle; neuron $a$'s response is a closed curve at radius base + scale·$f_a$
(signed fields inward where negative). Fix `range` across frames; `c.highlight(a)`.

### `js/circuit.js`

**`circuit(el, {nIn, nOut, W, M, x?, y?, edgeColor? = "sign", wmax?, mmax?, xmax?, ymax?, minEdge? = 0.03, inLabels?, outLabels?, nodeColors?, height? = 260, groupLabels? = true, tiers? = false, mark?, markLabel?, tooltip?, onHover?, onClick?})`**:
inputs (outlined squares, x colour) along the bottom, neurons (outlined circles, y colour) above, $W$ edges, $M$ arcs
above the neuron row. Edge colour is the sign on the diverging map; width and opacity grow with $|w|/w_{\max}$. Node
fill shows `x` / `y`. `tiers: true` adds the sketch's tier labels at the left and `mark` / `markLabel` its dashed mark
(`"x" | "y" | "W" | "M" | ["W", "M"]`, in either order), so the hero's drawing can be its sketch. The label sits above
the topmost outline, right-aligned, with a halo in the surface colour; with `M` marked the arcs start lower to make
room for it. $W$'s outline starts below the neuron labels; with $W$ alone marked, the label sits inside its top right
corner. `hit = {kind: "x" | "y", i}`;
`c.highlight(hit | null)`; elements are built once per shape and restyled on `update({W, M, x, y})`.

## 10. Performance and lifecycle

- Never run a loop that is not gated on visibility: use `ui.transport` or `ui.animate`.
- **One live figure at a time.** All transports share one animation-frame loop, and per frame at most one of them
  advances: of those playing, on screen and in a visible tab, the one the reader last touched (pointerdown, keydown,
  focus or a click inside its `watch` element or its controls), else the one with the most visible pixels. The
  others are *held*, not paused: `playing` stays true, the transport element gets the class `held`, and they resume
  when they become the one that advances. While a transport advances, `ui.animate` loops of other figures are held
  too. Nothing in the public API changed.
- **What costs time (measured 2026-11-26, headless Chrome, 4× CPU throttling).** Any DOM or SVG change in a frame
  (a stat tile's text, the transport's time, an SVG edge) makes the browser lay out and repaint the page: about
  25 ms for one changed text node, 60-140 ms for a frame that rebuilds charts. A canvas redraw does not touch layout
  or paint, but its pixels are rasterised on the main thread (a 300 px ring plot about 6 ms). The engine's
  `timeBudgetMs` (6-10 ms) is the rest.
- **So, in `onTick`:** redraw canvases (ring plots, heatmaps, clouds) every frame; a ring plot in a figure with
  several, or with 400 points, every other frame (about 30 Hz). Make DOM and SVG changes (stat tiles, circuits,
  badges, status lines) only in throttled frames, `const dom = domDue()` with `const domDue = ui.every(100)`, and
  heavier ones (T × T Gram maps, SVG line charts, tile strips, reference strips) only when also
  `heavy = dom && heavyDue()` (`ui.every(200)` or `300`). `ui.every(ms)` is true at most once per `ms`, on the first
  frame of each period of the page's frame clock, so the throttled updates of every figure and the transport's own
  time readout (also 100 ms) share frames; it also waits until 1.5 times the last such frame's length has passed, so
  on a slow device DOM frames take at most about 40% of the time. Never set text or attributes to the value they
  already have (`circuit` caches its attributes).
- **Exact at rest.** A run that stops between frames for any reason other than `done` (pause, step, held, scrolled
  off screen, hidden tab) makes the transport call `onSeek(latest frame)`, so the figure redraws in full; a `done`
  frame must draw everything itself (pass `f.done` through as "draw all"). On `onSeek` update everything. Copy
  arrays into frames (`W.slice()`).
- Charts help: `heatmap.update({values})` at an unchanged shape and colour range repaints only its canvas; `lineChart`
  with unchanged axes, references and series styles only moves its paths; `tiles` with the same tiles repaints its
  canvases in place; `sized` charts never read `clientWidth` on update (no forced layout).
- Fetch precomputed data inside `init` and show a short "loading…" line in the slot meanwhile. Data paths are
  relative (`data/<id>/run.json`). The lab's manifest is `data/presets.json` (read it, never edit it).
- Live learning in the browser comes from the JS engine (`js/engine/`, documented in `js/engine/ENGINE.md`);
  failed or slow states the lab ships as replays are played with `replay: true`.

## 11. Before handing in

1. Serve the site, open it at your section and at `#kit` to compare, use every control and every step, and follow
   every link in your section (old links too: the kit's routing table lists them).
2. Zero console errors: `playwright-cli -s=<name> open http://127.0.0.1:<port>/#<id> --browser=chrome`, then
   `playwright-cli -s=<name> console`. Work from a temporary directory so snapshots stay out of the repo; one tab,
   closed when you are not looking.
3. Screenshots at 1440 × 900 and 390 × 844, light and dark (toggle with `playwright-cli click "#theme-toggle"`), and
   at 1,000 px for a rail figure; look at them for overlaps, clipped labels, raw TeX, colours that vanish in one
   theme, and layout jumps between steps (other than the figure growing as a step adds its parts).
4. Check the section against the template (section 3): its h2 and figure titles are questions, the lede answers, one
   dropdown, at most two stat tiles and three primary controls per figure, steps only where section 5.4 allows, no
   `h3`, callouts or side notes, no "section N" anywhere (fragments and module strings).
5. The claim check (section 3, rule 6): every sentence against `docs/MATH.md` sections 0 and 8.
6. Measure your section's height at 1440 px and its visible words (dropdowns and Details closed, JS text and step
   lines included) against the budgets in blueprint 3, section 9.
