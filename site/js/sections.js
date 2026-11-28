// The essay's structure, in page order. This file is the single source of truth for it: main.js builds one
// <section id="<id>"> per entry of the current page (PAGES, named by <body data-page>), a part divider before the
// first section of each part, the grouped navigation, and the lazy loading of
//   content/<id>.html   (the fragment: question heading, answer lede, figures, prose)   and
//   js/sec_<id>.js      (the module: export async function init(root, ctx))
// To add, remove or reorder a section, edit this file only (DESIGN.md section 2). Section ids are one lower-case
// word (no hyphens), unique across every page: they are the prefix of every element id and data-slot inside the
// section ("dials-fig-norm"), so content/<id>.html needs no per-page folder.
//   nav:    short label for the navigation (<= ~20 characters, no badge: the navigation carries no dial badges)
//   part:   the id of the part it belongs to (PARTS); a part's sections are contiguous
//   js:     false if the section has no module (static fragment only)
// There are no section numbers on the page; `num` is only the index, for code that needs an order.

// The three parts and the reference shelf. label is the small-caps line of the divider ("" for none); blurb is the
// one line under the divider's title (omit for none). Wording: blueprint 3, section 2 (verbatim).
export const PARTS = [
  { id: "tmpl", label: "Part I", title: "The template", blurb: "No neurons yet: what a factorization is, what it is used for, and one common way to compute it." },
  { id: "circ", label: "Part II", title: "The circuit", blurb: "The same division of work between a fast step and a slow one, done by neurons with local rules, and the three settings that choose what they fit." },
  { id: "use", label: "Part III", title: "Recipes and readings", blurb: "Wiring recipes for five known factorizations and how far each works, why the learning rule is an algorithm and not an analogy, and reading the answer back from the weights." },
  { id: "ref", label: "", title: "Reference" },
];

// The three dials: the circuit's three settings. The numbering is defined here and everything else reads it.
// They have no sections of their own any more: all three live in `dials`, one figure each (`anchor`).
//   n:        the dial's number, shown in its badge (ui.dialBadge(n))
//   key:      the manifest's dial key (data/presets.json `dials` and `states[].dials`) and the hero catalog's
//   sec:      the section that explains it ("dials" for all three); anchor: its figure there
//   role:     the circuit object it acts on, whose role colour the badge takes (--c-dial-n aliases --c-<role>)
//   name:     the dial's one name, everywhere a reader sees the dial (always with its badge): normalization, factor
//             shape, the similarity table. No other names ("homeostasis", "nonlinearity", "the matrix", "input
//             statistics", "target similarity" are not names).
//   brain:    the physiological description, for the `dials` section only (once per card); never printed beside
//             the name elsewhere (the hero's dial labels show the name alone)
//   sym:      its TeX symbol
//   settings: the page's setting names, in order, each with the manifest value(s) it stands for
export const DIALS = [
  { n: 1, key: "penalty", sec: "dials", anchor: "dials-fig-norm", role: "M", name: "normalization", brain: "the lateral rule's homeostatic term", sym: "$S(M)$",
    settings: [{ name: "decay", value: "decay" }, { name: "whitening", value: "whiten" }, { name: "$p=1.5$", value: "p=1.5" }, { name: "$p=3$", value: "p=3" }] },
  { n: 2, key: "constraint", sec: "dials", anchor: "dials-fig-shape", role: "y", name: "factor shape", brain: "the neuron's response curve", sym: "$\\psi$",
    settings: [{ name: "linear", value: "signed" }, { name: "rectified", value: "nonneg" }, { name: "sparse", value: "l1" }, { name: "rectified sparse", value: "nonneg_l1" }] },
  { n: 3, key: "matrix", sec: "dials", anchor: "dials-fig-matrix", role: "x", name: "the similarity table", brain: "an adaptive threshold or different input features", sym: "$K$",
    settings: [{ name: "geometric", value: "geometric" }, { name: "shifted", value: "shifted" }, { name: "predictive", value: "predictive" }] },
];

export const SECTIONS = [
  { id: "why", nav: "Why factorize", part: "tmpl" },
  { id: "intro", nav: "Two tables", part: "tmpl" },
  { id: "alternate", nav: "Two steps", part: "tmpl" },
  { id: "hero", nav: "The circuit", part: "circ" },
  { id: "dials", nav: "Three dials", part: "circ" },
  { id: "cookbook", nav: "Cookbook", part: "use" },
  { id: "versus", nav: "Rule = algorithm", part: "use" },
  { id: "readout", nav: "Reading the weights", part: "use" },
  { id: "close", nav: "What it suggests", part: "use", js: false },
  { id: "more", nav: "Sources and trust", part: "ref", js: false },
].map((s, i) => ({ js: true, ...s, num: i }));

export const TITLE = "Neurons as Matrix Factorization Machines";

// The pages of the site. There is one now; a second page later adds an entry here (its own file, title, sections
// and parts; section ids stay unique across pages) and an HTML file whose <body data-page="<id>"> names it. The rail
// and the phone sheet list the pages above the parts once there are two or more.
//   case: the page's case in a few numbered points under the subtitle, each a link to the part that supports it
//         (DESIGN.md, decision E1: the case is stated up front and the sections are its evidence)
export const PAGES = [
  { id: "learning", file: "index.html", nav: "What the synapses learn", title: TITLE,
    subtitle: "Matrix factorization as the basic abstraction for what neurons learn.",
    case: [
      { href: "#why", text: "One viewpoint, approximating a table by a product of two, links compression, grouping, finding parts, unmixing and prediction." },
      { href: "#hero", text: "A circuit with only local rules divides the work the same way: settling activity infers the codes, synaptic change learns. No loss function is stored anywhere." },
      { href: "#cookbook", text: "Its physiological settings are an algorithm's parameters, and circuits compose into pipelines for several known factorizations." },
    ],
    byline: "Every example is small and synthetic; how far to trust them is said at the end.",
    sections: SECTIONS, parts: PARTS },
];

// Sections that existed on an earlier version of the page and where their content went. A hash naming an id with
// one of these prefixes, and not found in OLD_ANCHORS (main.js), lands on the successor section.
export const RETIRED = { rankone: "hero", homeo: "dials", nonlin: "dials", similarity: "dials", zoo: "cookbook" };
