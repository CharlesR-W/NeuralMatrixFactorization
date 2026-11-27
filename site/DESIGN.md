# Neurons as Matrix Factorization Machines: design contract for section authors

The site is one scrolling page, the companion to the essay of the same name (maths, notation and what may be
claimed: `docs/MATH.md`). Ten sections sit in three parts and a reference shelf. It argues with figures: one
figure carries each section's point, a few sentences of prose sit around it, and derivations live in one "Show
the maths" dropdown per section. The page is short on purpose: every section follows one template with hard limits
(section 3). Audience: LessWrong readers. Plain static site: vanilla ES modules, no build step, served from
`site/` by GitHub Pages (`.github/workflows/pages.yml`, on push to `main`). Light and dark themes; works at phone
width.

**The component kit** at `#kit` (not linked from the page) shows every component below with fake data. Its markup
is `content/kit.html` and its code `js/kit.js`: copy from there.

## 0. Running it

```bash
python3 -m http.server 8765 --bind 127.0.0.1 -d site      # then http://127.0.0.1:8765/  (and /#kit)
```

Everything is fetched with relative URLs, so it must be served over HTTP (not `file://`). `http.server` lets the
browser cache modules: after editing JS, reload with the cache disabled, or serve with a `Cache-Control: no-store`
handler. Zero console errors is a requirement (section 10).

## 1. Files and who owns what

```
site/
  index.html          shell: top bar, rail, masthead, the <main> the sections go in, all CSS links      (shell)
  css/tokens.css      ALL colours, both themes (single source of truth; JS reads it)                     (shell)
  css/base.css        type, top bar and navigation, section grid, prose, figure frames, scrolly,
                      derivation dropdowns, callouts, side notes, role tags, tables, tooltip             (shell)
  css/kit.css         components: controls, transport, tiles, legends, charts, zoo cards, the kit page   (shell)
  js/sections.js      the sections in page order, the parts (PARTS) and the three dials (DIALS)         (shell)
  js/main.js          builds the page (sections, part dividers, grouped navigation, dial kickers), lazy
                      loading, routing (with retired ids), URL state, maths, side notes, theme            (shell)
  js/ui.js            controls and small components (section 7)                                           (shell)
  js/charts.js        heatmap, line, scatter, bars, image grid, filmstrip, rank-one tiles, small multiples (shell)
  js/ring.js          ring plot: receptive fields on a circle (section 8)                                 (shell)
  js/circuit.js       circuit diagram: x -W-> y with lateral M (section 8)                                (shell)
  js/palette.js       colours for JS (reads tokens.css, follows theme changes)                            (shell)
  content/kit.html, js/kit.js                     the component kit                                       (shell)
  vendor/             KaTeX 0.16 and fonts (Source Serif 4, Inter, JetBrains Mono); nothing from a CDN

  content/<id>.html   one section's fragment                                     (that section's author)
  js/sec_<id>.js      its module (+ helpers js/sec_<id>_*.js)                    (that section's author)
  css/sec_<id>.css    its styles, every rule scoped under #<id>                  (that section's author)
  data/<id>/          its precomputed data                                       (that section's author)
  data/presets.json, data/fixtures/, data/README.md      the lab's preset manifest and fixtures   (the lab, read-only here)
```

An author edits only their section's files. Shared files (`index.html`, `main.js`, `ui.js`, `charts.js`, `ring.js`,
`circuit.js`, `palette.js`, `tokens.css`, `base.css`, `kit.css`) are changed only by the shell owner: if you need a
new component, a new colour or a shared style, ask for it rather than forking one into your section. The hero
(`hero`) and the zoo (`zoo`) share state and have one author.

## 2. Sections

### The list

`js/sections.js` is the page structure. Each entry gives the section id (one lower-case word, no hyphens), its
short navigation label, its part, and for the three dial sections its dial number; the order is the page order.
**There are no section numbers**: headings, the navigation and side notes carry none, and no text may say "section
N". Refer to another section by name and link ("the circuit above", `<a href="#homeo">dial 1</a>`, "the
correspondence table").

| part | id | nav label | heading (h2) | kicker |
|---|---|---|---|---|
| I · The idea | `intro` | Introduction | Neurons factorize a matrix built from their inputs | none |
| | `rankone` | Rank-one tiles | Each active neuron adds one rank-one tile | none |
| | `hero` | One circuit, three dials | One circuit, three dials | none |
| II · The three dials | `homeo` | ① Normalization | Homeostasis picks the normalization | shell: ① normalization · homeostasis |
| | `nonlin` | ② Factor shape | The nonlinearity picks the factor shape | shell: ② factor shape · nonlinearity |
| | `similarity` | ③ The matrix | The matrix picks what is similar | shell: ③ the matrix · input statistics |
| III · Reading it back | `versus` | Circuit as algorithm | The circuit runs a factorization algorithm | none |
| | `readout` | Reading the weights | Reading the answers off the weights | none |
| Reference | `zoo` | Zoo | A zoo of factorizations | none |
| | `more` | Sources and trust | What else fits, and where this comes from | none |

**Kickers** appear only in the three dial sections, and the shell writes them. No other section has one (no
"The basic identity", "The interactive", "Neuron and algorithm", "Weight-space interpretability", "Presets").

① ② ③ stand for the dial badge (below); the shell draws it, it is not a character in any label.

**Parts.** `PARTS = [{id, label, title, blurb?}]`: `idea` "Part I" The idea, `dials` "Part II" The three dials, `back`
"Part III" Reading it back, `ref` (no label) Reference. The shell puts a divider (`div.part-head`: small-caps label,
the title in serif, a hairline above; Part II's also shows the three badges; then the blurb, `p.part-b`, one line in
the lede's serif at 17 px in `--ink-2`) before the first section of each part,
and groups the rail and the phone sheet under non-link part labels. Parts are structural only: no tints and no
per-part colours. Dividers are not focusable and have no id. The blurbs, verbatim:

- Part I: "What the circuit is, and the identity everything else rests on."
- Part II: "Each dial changes one term of the same objective. One section per dial, from the simplest."
- Part III: "If the circuit is a factorization, two things follow: its learning rule is an algorithm with a name, and
  its weights can be read without running it."
- Reference: none.

**Dials.** The numbering is defined once, in `DIALS`, and everything else reads it:

| n | `key` (hero catalog) | `sec` | `role` (badge colour) | `name` (factorization) | `brain` | `sym` |
|---|---|---|---|---|---|---|
| 1 | `penalty` | `homeo` | `M` (`--c-dial-1` = `--c-M`, plum) | normalization | homeostasis | `$S(M)$` |
| 2 | `constraint` | `nonlin` | `y` (`--c-dial-2` = `--c-y`, amber) | factor shape | nonlinearity | `$\psi$` |
| 3 | `matrix` | `similarity` | `x` (`--c-dial-3` = `--c-x`, teal) | the matrix | input statistics | `$K$` |

Each dial has one identity, the same everywhere: its number in an outlined circle in the role colour of the circuit
object it acts on (`ui.dialBadge(n)` / `ui.dialBadgeHtml(n)`, section 7). The badge appears only in the intro
schematic, the hero's dial headers, the dial sections' kickers, the rail, the phone sheet and the top-bar label,
the Part II divider, the correspondence table's group rows and the zoo cards' dial rows. Never as decoration, and
no other per-dial icons. Import the numbering rather than writing it: `import { DIALS } from "./sections.js"`.

**To register a section**: add `{ id, nav, part, dial? }` to `SECTIONS` in `js/sections.js`, create
`content/<id>.html`, `js/sec_<id>.js` (or set `js: false` for a static section) and `css/sec_<id>.css`, and link the
CSS file in `index.html`. Nothing else: the shell creates `<section id="<id>" class="sec">`, its navigation entry,
the part divider and the lazy loading.

### How a section loads

1. At start-up every fragment `content/<id>.html` is fetched in parallel and inserted into its `<section>`, then
   decorated: maths rendered, heading anchors, side notes numbered, and in dial sections the kicker written (the
   shell replaces any `.sec-kicker` the fragment has, or inserts one). So every anchor exists and the page has
   nearly its final height early (deep links, find-in-page).
2. The module `js/sec_<id>.js` is imported and its `init(root, ctx)` run **once, when the section first comes within
   about one viewport of the screen**, or at once when a deep link targets anything inside it. So put a static
   first frame or a placeholder of the right height in the fragment (a `.fig-placeholder` with `--ph-h`, or a
   `min-height` on the slot in your CSS) so the page does not jump when `init` fills it, and create heavy things
   (simulations, big fetches) inside `init`.
3. After `init` resolves, the section is decorated again (maths and side notes you added are handled). A failure in
   your fragment or `init` shows an inline error in your section only, and is logged.

**Fragments** are plain HTML: no `<html>`, `<head>`, `<body>` or `<script>`. Follow the section template (section
3), and mark the places your module fills with `data-slot="<id>-<name>"`.

**Naming.** Ids are page-global: every element id and `data-slot` in a section starts with `<id>-`
(`homeo-fig-pfamily`, `data-slot="homeo-pfamily"`, `homeo-deriv-locality`, `homeo-eq-target`). The shell maps the
prefix to your section, so an id your `init` creates is still deep-linkable. URL keys need no prefix in your code
(section 2, URL state).

### The module and `ctx`

```js
// js/sec_homeo.js
import * as ui from "./ui.js";
import { lineChart } from "./charts.js";

export async function init(root, ctx) {
  const p = ctx.param("p", 2);                          // #homeo?homeo.p=1.5 -> 1.5; default 2
  const chart = lineChart(ctx.slot("spectrum"), { series: [], xlog: true, ylog: true, xlabel: "input eigenvalue λ", ylabel: "output eigenvalue s" });
  const s = ui.slider({ parent: ctx.slot("controls"), label: "exponent $p$", min: 1, max: 3, step: 0.05, value: p,
    onInput: v => { draw(v); ctx.setParams({ p: v }); } });
  ctx.onParams(q => { const v = +(q.get("p") ?? 2); s.set(v); draw(v); });   // a link, back/forward
  function draw(v) { /* ... */ }
  draw(p);
}
```

| member | meaning |
|---|---|
| `ctx.id`, `ctx.root`, `ctx.prefix` | `"homeo"`, the `<section>`, `"homeo-"` |
| `ctx.dial` | the section's `DIALS` entry (`{n, key, sec, role, name, brain, sym}`), or `null` outside the dial sections |
| `ctx.num` | the section's index in `SECTIONS`, for code that needs an order; never display it |
| `ctx.slot(name)` | the `[data-slot]` in your section, by short (`"spectrum"`) or full name (`"homeo-spectrum"`) |
| `ctx.idOf(name)` | `"homeo-" + name` |
| `ctx.$(sel)`, `ctx.$$(sel)` | `querySelector` / `querySelectorAll` (as an array) inside your section |
| `ctx.params`, `ctx.param(name, fallback)` | your URL state (section below); `param` is typed by the fallback: number, boolean (`1`/`true`) or string |
| `ctx.setParams(obj, {push = false, keepAnchor = false})` | merge into your URL state; `null`/`undefined` deletes a key; numbers written to 4 significant digits, booleans as `1`/`0`. `history.replaceState`: no history entry, no scroll. The anchor moves to your section (below) unless `keepAnchor: true`, which leaves it as it is: use that when your section corrects its own keys by itself (an invalid preset, seed or mode from a link that points elsewhere) |
| `ctx.onParams(fn)` | `fn(params)` when your state changes from outside (a link, back/forward, an edited address), **including when keys were removed**: a missing key means its default (`q.get(k) ?? default`). Make it idempotent |
| `ctx.onShow(fn)`, `ctx.onHide(fn)`, `ctx.visible` | your section entering / leaving the screen, or the browser tab shown / hidden |
| `ctx.emit(topic, data)`, `ctx.on(topic, fn)` | a small event bus shared by all sections (`fn(data, fromId)`; `on` returns an unsubscribe) |
| `ctx.go(id)` | scroll to any element id on the page, keeping the current state |
| `ctx.renderMath(el)`, `ctx.decorate(el?)` | render `$…$` in `el`; re-run maths, side notes and heading anchors on content added after `init` |

### URL state and deep links

Hash grammar: `#<element-id>?<sec>.<key>=<value>&…`. The part before `?` is any element id (a section, a figure, a
derivation); the query holds every section's state, each key namespaced by its section id
(`#hero?hero.preset=pca&homeo.p=1.5`). You read and write your keys without the prefix, so sections never collide.

- Write every reader-facing setting with `ctx.setParams`, so any view can be shared as a link. Keys short and
  lower-case (`p`, `preset`, `seed`, `step`). Remove a key when it returns to its default (`v === dflt ? null : v`).
- When you write state, the URL's anchor becomes your section (unless it already points inside it), so a copied
  link opens on the figure being played with. A correction the reader did not ask for (normalising an invalid or
  retired value from a link) passes `{keepAnchor: true}`, so `#readout?hero.preset=missing` stays at `#readout`.
- A link applies exactly the state it carries: `#hero?hero.preset=pca` resets every other hero key to its default.
  In-page links without a query (`<a href="#homeo-deriv-locality">`, the navigation, heading anchors) carry the
  current state along, so following them does not reset any figure.
- A deep link `#<id>` waits for the fragments above it and for the owning section's `init`, opens the `<details>`
  it names and every closed `<details>` around it, scrolls it under the top bar, and holds it there for up to 3 s
  while content above settles (until the reader scrolls).
- **Retired ids.** If the id is not on the page, the shell looks it up in `OLD_ANCHORS` in `main.js` (ids of the
  long version of the page and where their content went, e.g. `homeo-fig-lookup` → `versus-fig-table`,
  `nonlin-fi` → `nonlin-deriv-fi`, `zoo-fail` → `more-trust`); failing that, a hash whose prefix names a section
  lands on that section. The address then shows where the link landed, with the query as the sections left it
  after normalising their keys (not the one the link carried). When you merge a dropdown or paragraph,
  **keep the old id on the element that carries its content** (inside a `details` it still opens it); ask the
  shell owner for a map entry only when the content left your section.
- Cross-section: the zoo loads a preset into the hero with a plain link (`href="#hero?hero.preset=nsm"`), which
  scrolls there and calls the hero's `onParams`; use `ctx.emit` / `ctx.on` only for things that are not URL state.

## 3. The section template and the writing rules

Every section follows one template, so a reader learns once where the point, the figure and the maths are:

```html
<header class="sec-head">                          <!-- no kicker: dial sections get theirs from the shell -->
  <h2>The point, as a sentence</h2>
  <p class="lede">One sentence: the claim, in full, once.</p>
</header>
<p>At most ~80 words: what the figure cannot say, not the lead again. Optional.</p>
<figure class="fig card wide" id="<id>-fig-…">
  <div class="fig-title">A short label, at most ~8 words</div><div class="fig-sub">…</div>
  <div data-slot="<id>-…"></div>
  <figcaption>How to read it, at most two sentences.</figcaption>
  <details class="fig-details"><summary>Details</summary>parameters, seeds, file names</details>
</figure>
<p>At most two sentences: what to notice, or the bridge to the next figure. Optional.</p>
<!-- a second figure only where the section's spec gives one -->
<details class="deriv" id="<id>-deriv-…">…</details>   <!-- at most one per section -->
```

**Limits.**
- The heading states the section's point as a sentence; the lead is one sentence. Kickers: only the dial sections
  have one, written by the shell.
- **Say each claim once.** The **lead** states the claim in full, once. The **figure title** is a short label of
  what is shown (at most about eight words, e.g. "The 2 × 2: four circuits on the same ring"), not a sentence of
  results and not the lead again. The **caption** says only how to read the figure, in at most two sentences, and
  restates neither. A paragraph that repeats the lead is cut.
- **Inside a figure:** at most three primary controls plus the transport above the views; at most **two** stat
  tiles; one legend; no callouts inside figures.
- **At most one** maths dropdown (`details.deriv`) per section. Derivations, proofs, stability conditions and
  parameter tables go there; each claim in it carries its status from `docs/MATH.md` as a `span.claim` (section 4).
- Argued sections (everything but `zoo` and `more`) use no sub-headings (`h3`), no callouts and no side notes. The
  `more` section keeps its `h3`s.
- Each section has a height and word budget in the reorganisation blueprint; they are upper bounds, and shorter is
  better.

**Figures.**
- **Title** (`.fig-title`): a short label of what is shown, at most about eight words ("Output variances against
  $p$", "The 2 × 2: four circuits on the same ring"). The claim is the lead's job.
- **Sub-line** (`.fig-sub`, optional): one line on how to use it ("Drag $p$; hover a bar for its value").
- **Caption** (`figcaption`): at most two sentences, on how to read the figure; it does not restate the title or the
  lead. Axes are labelled in words with a symbol if useful. Parameters, seeds, solver settings and file names go in
  `<details class="fig-details">`.
- **Notation** follows `docs/MATH.md`. Use the role colours (section 6) for the recurring objects, never other hues.

**One name per dial setting, everywhere** (dial options, notes, the intro schematic, prose, captions, the
correspondence table, the zoo's dial rows, the readout controls):

| dial | setting names |
|---|---|
| ① normalization | **decay** ($p=2$), **whitening** ($p=1$), $p=1.5$, $p=3$ |
| ② factor shape | **linear**, **rectified**, **sparse**, **rectified sparse** |
| ③ the matrix | **geometric**, **shifted**, **predictive** |

Not names any more: whiten, target, covariance target, fixed target; signed, nonnegative, "≥ 0", soft threshold,
threshold-linear, signed sparse, nonnegative sparse. The mechanism may be described once where it is explained
("whitening: the rule subtracts a fixed target $\gamma I$"; "rectified neurons, that is nonnegative factors"), and the
correspondence table and the dropdowns may use the mathematical words in their formulas' explanations. Preset ids and
URL values do not change; zoo card titles may stay descriptive.

**The rule for caveats.**
1. A caveat sits in the sentence it qualifies and costs at most a clause: measured claims say "in these runs" or
   "on this toy"; heuristic ones say "we expect" or "our reading". Nothing else in running text.
2. Method caveats (synthetic data, browser engine, seeds, certification, "the lab", replays) never appear in
   running text. They live in the trust note (`#more-trust`), in figure Details, and in the replay label on the
   transport.
3. If a sentence needs more than a clause of caveat, reword it until it claims only what holds, or move it into
   the dropdown. Cutting a caveat is allowed only together with the claim it qualified.
4. Claim-status tags (`span.claim`) appear only inside dropdowns.
5. Greyed dial settings keep their reasons (built into `ui.dial`); replays keep `replay: true` (the transport's
   "replay" tag, or the `zoo-status` tag on a card).
6. Before handing in, check every sentence of your section against `docs/MATH.md` section 8 (item 10 especially):
   no locality for $p\ne1,2$, no closed-form fields, no global convergence, no reproduction of Zenari et al.'s
   rule, no exact online fixed point, no "stationary for every $p$" without refitted gains, no uniqueness from
   nonnegativity.

## 4. HTML patterns (in fragments)

Every top-level element of a fragment sits in the text column (680 px). Add `wide` (1080 px) or `bleed` (the full
window) to a top-level element to widen it: figures, `div.fig-row`, `div.scrolly`, `div.zoo-grid`. Only top-level
elements can be widened. On phones `wide` takes the text column, so wide items keep the text's 16 px gutter.

**Section head** (first thing in every fragment; no number, the shell adds none):
```html
<header class="sec-head">                          <!-- no kicker: the shell writes the dial sections' -->
  <h2>Reading the answers off the weights</h2>
  <p class="lede">One sentence: the section's point.</p>
</header>
```
In the `more` section only, sub-headings are `<h3 id="more-…">` (give them ids).

**Figures.** `card` gives the framed surface (use it for anything interactive). Sizes: none, `wide`, `bleed`.
```html
<figure class="fig card wide" id="homeo-fig-pfamily">
  <div class="fig-title">Output variances against p</div>
  <div class="fig-sub">Drag p.</div>
  <div data-slot="homeo-pfamily"></div>
  <figcaption>Each dot is one learned output eigenvalue; the dashed line is s = λ^(p−1).</figcaption>
  <details class="fig-details"><summary>Details</summary>T = 400 samples, 24 neurons, seed 3.</details>
</figure>
```
- Empty frame while building: `<div data-slot="…" class="fig-placeholder" style="--ph-h: 320px"><div><b>Placeholder</b>What goes here.</div></div>`.
- Side by side: `<div class="fig-row wide"><figure class="fig card">…</figure><figure class="fig card">…</figure></div>` (stacks below ~660 px).
- Several charts in one figure: `<div class="chart-row">` (children flex from 220 px; set `--chart-min` to change).
- Interactive layout inside a figure: `ui.simLayout` (view left, 300 px side column for dials, transport and stat tiles, linked views underneath; stacks below 900 px). The hero pattern is the bleed figure in the kit.

**Sticky figure with scrolling captions** (scrollytelling; available, but not part of the section template). Desktop: captions scroll in a 360 px column on the left
while the figure sticks on the right. Phone: the figure sticks at the top and the captions scroll over it.
```html
<div class="scrolly wide" id="rankone-story">
  <div class="scrolly-fig"><figure class="fig card"><div data-slot="rankone-story"></div></figure></div>
  <div class="scrolly-steps">
    <div class="step"><span class="step-k">Step 1</span><p>The data's similarity matrix $K$.</p></div>
    <div class="step"><p>One neuron's rank-one tile.</p></div>
  </div>
</div>
```
```js
ui.scrolly(ctx.$("#rankone-story"), { onStep: (i, el) => showStep(i) });   // called once with 0 at start
```
Keep each step to one or two sentences and make every step's state reachable without scrolling too (a deep link,
or a control in the figure), since readers skim.

**Derivation dropdown** ("Show the maths"; text-column width; maths rendered while closed; a link to its id or any id
inside it opens it):
```html
<details class="deriv" id="homeo-deriv-locality">
  <summary>Why the general-p rule is not local</summary>
  <p><span class="claim">proved</span>Short paragraphs, with displayed maths where it is the point:</p>
  <div class="eq" id="homeo-eq-target" data-num="2">$$\Delta M \propto y y^\top - M^{p-1}$$</div>
</details>
```
Cite as `<a href="#homeo-deriv-locality">the derivation</a>`, an equation as `<a href="#homeo-eq-target">(2)</a>`.

**Callouts** (`aside.callout`) and **side notes** (`span.sidenote`) are not used in argued sections (section 3). The
shell still styles them; side notes are numbered 1, 2, 3 down the page (margin notes from 1240 px, tap-to-open
below).

**Role tags** for the recurring objects in text: `<span class="role" data-role="W">W</span>` (`x`, `y`, `W`, `M`,
`K`, `G` for YᵀY). In maths, `$\cW{W}$`, `$\cM{M}$`, `$\cx{x}$`, `$\cy{y}$`, `$\cK{K}$` colour a symbol; use them
where a symbol is introduced or in a legend-like equation, not everywhere. Also defined: `\T` (ᵀ), `\R`, `\tr`, `\diag`.

**Maths**: KaTeX auto-render: inline `$…$` or `\(…\)`, display `$$…$$` or `\[…\]`; a literal dollar is `\$`.

**Tables**: `<div class="table-scroll"><table class="data">…</table></div>`; numeric cells `class="num"`.
**Placeholders while drafting**: `<p class="ph"><span class="ph-tag">Placeholder</span>…</p>`.
**Inline swatch**: `<span class="swatch" style="--sw: var(--c-cat-0)"></span>` (`round` for a dot).
**Link pill**: `<a class="explore-link" href="#hero?hero.preset=pca">open it in the circuit</a>`.

## 5. Interaction conventions

- Anything beyond the primary controls goes in a "More controls" disclosure (`ui.controls({advanced})`).
- At most three primary controls plus the transport in a figure (section 3); the hero's three dials are its three.
- **Dials** (`ui.dial`) for choosing among a few named settings. Settings that are not offered stay visible, struck
  through and greyed, and show their reason when hovered, focused or clicked. Never hide them. The three dials of
  the circuit take `symbol: ui.dialBadgeHtml(n)` and the label `normalization <span class="mute">· homeostasis</span>`
  (names from `DIALS`), in dial order 1, 2, 3.
- **Linked views**: hovering a neuron anywhere (circuit node, ring curve, tile, heatmap row) highlights the same
  neuron in every view of the figure. Use one `ui.linked()` per figure; components' `highlight()` never fire their
  own callbacks, so there are no loops.
- Every chart has a hover tooltip (built in); tooltips name their quantities (`ui.tipRows`).
- **Fixed colour ranges** across frames of one figure (pass `range`, `wmax`, `mmax`), so a change of colour is a
  change of value.
- Live simulations start paused unless the figure is the section's centrepiece (`autoplay: true`). They pause off
  screen and when the browser tab is hidden (automatic in `ui.transport` and `ui.animate`). `prefers-reduced-motion`
  turns autoplay off (`ui.reducedMotion()`).
- Precomputed traces use the same transport with `replay: true`.

## 6. Colour

All colours are tokens in `css/tokens.css`, with light and dark values. Never write a hex value in a section: use
a token (in CSS `var(--c-W)`; in JS the token name `"--c-W"`, which every component resolves at draw time, or the
`P` object read at draw time).

**Roles: one colour per recurring object**, for its nodes, tags, labels, legend keys and the thin rule over its
heatmap, never for data values:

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
through the badge (`.dial-badge[data-dial="n"]` sets `--dc` and `--dc-t` from them) or, rarely, for a dial's own
mark next to it.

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

## 7. `js/ui.js`

Every factory takes one options object and returns `{el, …}`; `parent` appends it. Labels, help and option labels may
contain `$TeX$`. Callbacks: `onInput(v)` (continuous, sliders) and `onChange(v)` (committed). `set(v)` never fires
callbacks.

- **`dialBadge(n)`** → `<span class="dial-badge" data-dial="n" role="img" aria-label="dial n">n</span>` as an element;
  **`dialBadgeHtml(n)`** → the same as an HTML string (for `dial`'s `symbol`, `zooCard` row keys, `innerHTML`). The
  badge is a 1.3em outlined circle in the dial's colour; it has fixed smaller sizes in the navigation, the kicker,
  `.dial-sym` and `.zoo-k` (`kit.css`).
- **`dial({label, symbol?, options: [{value, label, note?, disabled?, reason?}], value, onChange})`**: the hero's dials.
  `symbol` and `label` are HTML (a badge from `dialBadgeHtml(n)`, or short TeX). `note` is shown under the dial while
  selected; disabled options show `reason`. `set(v)`, `get()`, `setDisabled(value, reason | false)`,
  `setOptions(options, value?)`.
- **`segmented({label?, options, value, onChange, help?, stack?})`**: options `[{value, label, title?}]` or plain values. `setDisabled(value, bool)`.
- **`slider({label, min, max, value, step?, log?, sig?, fmt?, unit?, help?, marks?: [{value, label}], onInput?, onChange?})`**:
  double-click the readout to reset; `set(v, {silent: false})` fires callbacks; `setDisabled(b)`.
- **`select({label?, options, value, onChange})`**, **`toggle({label, value, onChange})`**.
- **`chips({label?, items: [{id, label, note?}], active?, onPick(item)})`**: named states ("tours"). Call `moved()` when the
  reader then changes a control (the note offers "back to this view").
- **`transport({onTick(speed) -> frame, onSeek(frame, i), onReset() -> frame, onRestore?(frame), speeds?, speed?, timeFmt?, autoplay?, replay?, maxHistory?, watch?})`**:
  play/pause, step, reset, a scrubber over the recorded run (thinned past `maxHistory` = 400 frames). A frame is
  `{t, …whatever you need to redraw}`; return `{…, done: true, doneLabel?}` to stop. Runs only while `watch`
  (default: itself; pass the figure) is on screen and the tab visible. Methods `play pause toggle step reset record seek clearHistory setStatus setSpeed destroy`.
- **`controls({title?, primary, advanced?, advancedLabel?, open?})`**: a control stack with a "More controls" disclosure.
- **`stats({items: [{key, label, unit?, fmt?, help?, role?}], cols? = 2})`**: stat tiles; `role` adds a role-coloured bar.
  `set(key, value, sub?)`, `update({key: value})`.
- **`legend({items: [{label, color, shape, onHover?}], title?})`**: shapes `input` (outlined square: an input node),
  `ring` (outlined circle: a neuron), `line`, `dash`, `dot`, `square`, `band`, `tile`. `set(items)`.
- **`colorbar({map, range, label?, ticks?, fmt?, width?})`**: `set({…})`.
- **`roleTag(role, text?)`**: the inline role tag as an element.
- **`figure({title?, sub?, caption?, size?, card?, id?})`** → `{el, body, setCaption(html)}`: a figure built from JS.
- **`callout({kind?, title?, html})`** (not in argued sections), **`simLayout({side?})`** → `{view, side, below}`.
- **`scrolly(el, {onStep(i, stepEl)})`** → `{index, go(i), destroy()}` (section 4).
- **`zooCard({id, title, dials: [{k, v}], objective?, rule?, readout?, thumb?(box), href? | onLoad?(id), status?})`**: one
  preset card for `<div class="zoo-grid wide">`; `k` and `v` are HTML (the dial rows use `k: dialBadgeHtml(n)` in
  order 1, 2, 3; a badge-only key gets a narrow key column); `thumb(box)` draws the thumbnail (e.g. a `ringPlot`
  with `angleTicks: false`).
- **`linked(initial?)`** → `{get(), set(v, source), on(fn(v, source))}`: one shared selection for linked views.
- Helpers: `h(tag, attrs, ...children)`, `renderMath(el)`, `fmt(v, sig = 3)` (true minus, `×10ⁿ` outside [1e-3, 1e5)),
  `fmtFixed`, `fmtPct`, `fmtInt`, `sub(n)` (subscript digits), `showTip(x, y, content)`, `hideTip()`,
  `tipRows(head, [{name, value, color?, shape?}], note?)`, `animate(el, fn(dt))` (rAF loop only while on screen),
  `reducedMotion()`.

## 8. Figure primitives

All charts: `const c = kind(el, opts); c.update(partial); c.destroy()`. They fill their container's width, redraw on
resize and on a theme change, are sharp on HiDPI screens, and show a tooltip on hover. Colours may be token names.

### `js/charts.js`

- **`heatmap(el, {values, rows, cols, map?: "div"|"seq"|"ink"|fn, range?, size? = 520, square? = true, cellH?, groups?, rowLabels?, colLabels?, xlabel?, ylabel?, zlabel?, colorbar? = true, role?, tooltip?(i, j, v), onHover?(i, j, v), onClick?(i, j, v)})`**.
  Canvas, fast to ~1500². `values`: row-major `Float32Array` or array of rows; NaN cells in the wash colour. `range`
  fixed when given, else `[-m, m]` for `div`, `[min, max]` otherwise. `role` draws a thin role-coloured rule above the
  matrix (`"K"`, `"G"`, `"W"`, `"M"`). Linking: `c.mark(i, j)` outlines a cell (`mark(i, null)` a row, `mark(null, j)` a
  column, `mark(null)` clears); **`linkHeatmaps([a, b, …], {mode: "cell"|"row"|"col"|"transpose"})`** wires hover
  between maps (e.g. $K$, $Y^\top Y$ and the residual).
- **`lineChart(el, {series: [{name, y, x?, color?, dash?, width?, band?, dots?, points?}], x?, xlog?, ylog?, xrange?, yrange?, xlabel?, ylabel?, height? = 220, refs?: [{x|y, label?, color?}], cursor?, legend?, tooltip?(x)})`**.
  SVG. `c.setCursor(x)` moves a "now" line (link it to the transport). Legend with hover-to-isolate when > 1 series.
- **`scatter(el, {x, y, color? | category? | value? + map? + range?, size?, shape?, anchors?, equal?, xlabel?, ylabel?, height? = 320, tooltip?(i), onHover?(i), onSelect?(i)})`**. Canvas; `c.highlight(i)`.
- **`barChart(el, {labels, values? | series?: [{name, values, color?}], colors?, color?, overlay?, yrange?, xlabel?, ylabel?, height? = 180})`**. SVG.
- **`tiles(el, {factors: [f_a], colors?, labels?, map? = "div", range?, sum? = true, target?, targetLabel? = "K", tile? = 64, onHover?(a), onClick?(a), tooltip?(a)})`**:
  the rank-one tiles $f_a f_a^\top$, `+`, `= Y^\top Y`, optionally `≈ K`; one shared colour range. `c.highlight(a)`.
- **`smallMultiples(el, {items, render(box, item, i) -> chart, title?(item, i), sub?(item, i), minWidth? = 180, shared?, onHover?(i)})`**:
  a grid of equal panels, one per item, filled by `render`. Give all panels one scale and say so in `shared`.
  `c.cells`, `c.highlight(i)`, `c.update({items})`.
- **`imageGrid(el, {arrays, w, h, map?, range?, labels?, colors?, tile?, rows?, tooltip?, onHover?, onClick?})`** and
  **`filmstrip(el, {frames, frameLabels?, sliderLabel?, range?, …heatmap opts})`**: tiles of small images; one heatmap
  stepped through snapshots.
- Low level: `svgEl`, `scale(kind, d0, d1, r0, r1)`, `niceTicks`, `logTicks`, `hidpi(canvas, w, h)`, `sized(el, draw, onTheme?)`.

### `js/ring.js`

**`ringPlot(el, {angles, fields, colors?, signed?, range?, prefs?, showData? = true, dataColors?, size? = 340, angleTicks? = true, labels?, tooltip?(a, i), onHover?(a), onClick?(a)})`**:
receptive fields over a dataset on a circle. The base circle is a hairline in `--axis` and the data points are small
quiet marks on it, under the fields; a point given a colour in `dataColors` (e.g. the current stimulus, `"--fg"`;
other entries `null`) is drawn large in that colour, on top. Neuron $a$'s response
is a closed curve at radius base + scale·$f_a$ (non-negative fields are filled between the base circle and the
curve; signed fields use the base circle as zero, negative inward). `colors`: an array (token names fine),
`"angle"` (cyclic colour of each field's preferred angle) or the categorical default. Fix `range` across frames.
`prefs` marks angles outside the ring (e.g. the direction of $W$'s row $a$). `c.highlight(a)`.

### `js/circuit.js`

**`circuit(el, {nIn, nOut, W, M, x?, y?, edgeColor? = "sign", wmax?, mmax?, xmax?, ymax?, minEdge? = 0.03, inLabels?, outLabels?, nodeColors?, height? = 260, groupLabels? = true, tooltip?(hit), onHover?(hit), onClick?(hit)})`**:
inputs (outlined squares in the x colour) along the bottom, neurons (outlined circles in the y colour) above, $W$
edges between them, $M$ as arcs above the neuron row (diagonal not drawn). Edge width and opacity grow with
$|w|/w_{\max}$; colour is the sign on the diverging map (`edgeColor: "role"` colours $W$ and $M$ edges by role and
dashes negative ones). Node fill shows `x` / `y` values (sequential if all ≥ 0, else diverging). `nodeColors` adds an
identity ring per neuron. `hit = {kind: "x" | "y", i}`; hovering a node highlights its synapses. Elements are built
once per shape and restyled on `update({W, M, x, y})`, so it can follow a live run. `c.highlight(hit | null)`.

## 9. Performance and lifecycle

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

## 10. Before handing in

1. Serve the site, open it at your section and at `#kit` to compare, use every control.
2. Zero console errors: `playwright-cli -s=<name> open http://127.0.0.1:<port>/#<id> --browser=chrome`, then
   `playwright-cli -s=<name> console`. Work from a temporary directory so snapshots stay out of the repo.
3. Screenshots at 1440 × 900 and 390 × 844, light and dark (toggle with `playwright-cli click "#theme-toggle"`);
   look at them for overlaps, clipped labels, raw TeX, colours that vanish in one theme, and layout jumps.
4. Check the section against the template and its limits (section 3): one dropdown, at most two stat tiles and
   three primary controls per figure, no `h3`, callouts or side notes in argued sections, no "section N" anywhere
   (fragments and module strings).
5. Check every sentence against the caveat rule (section 3) and `docs/MATH.md` section 8.
