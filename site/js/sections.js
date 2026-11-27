// The essay's structure, in page order. This file is the single source of truth for it: main.js builds one
// <section id="<id>"> per entry, a part divider before the first section of each part, the grouped navigation,
// the dial kickers, and the lazy loading of
//   content/<id>.html   (the fragment: heading, lead, figures, prose)   and
//   js/sec_<id>.js      (the module: export async function init(root, ctx))
// To add, remove or reorder a section, edit this file only (DESIGN.md section 2). Section ids are one lower-case
// word (no hyphens): they are the prefix of every element id and data-slot inside the section ("homeo-fig-pfamily").
//   nav:    short label for the navigation (<= ~20 characters, no badge character: the shell draws the badge)
//   part:   the id of the part it belongs to (PARTS); a part's sections are contiguous
//   dial:   1 | 2 | 3 for the three dial sections (DIALS); the shell writes their kicker
//   js:     false if the section has no module (static fragment only)
// There are no section numbers on the page; `num` is only the index, for code that needs an order.

// The three parts and the reference shelf. label is the small-caps line of the divider ("" for none); blurb is the
// one line under the divider's title (omit for none).
export const PARTS = [
  { id: "idea", label: "Part I", title: "The idea", blurb: "What the circuit is, and the identity everything else rests on." },
  { id: "dials", label: "Part II", title: "The three dials", blurb: "Each dial changes one term of the same objective. One section per dial, from the simplest." },
  { id: "back", label: "Part III", title: "Reading it back", blurb: "If the circuit is a factorization, two things follow: its learning rule is an algorithm with a name, and its weights can be read without running it." },
  { id: "ref", label: "", title: "Reference" },
];

// The three dials: the numbering is defined here and everything else reads it (blueprint section 2).
//   n:     the dial's number, shown in its badge (ui.dialBadge(n))
//   key:   the hero catalog's dial key (js/sec_hero_catalog.js; data/presets.json is unchanged)
//   sec:   the dial's section id
//   role:  the circuit object it acts on, whose role colour the badge takes (--c-dial-n aliases --c-<role>)
//   name:  its name in the factorization; brain: its name in the brain; sym: its TeX symbol
export const DIALS = [
  { n: 1, key: "penalty", sec: "homeo", role: "M", name: "normalization", brain: "homeostasis", sym: "$S(M)$" },
  { n: 2, key: "constraint", sec: "nonlin", role: "y", name: "factor shape", brain: "nonlinearity", sym: "$\\psi$" },
  { n: 3, key: "matrix", sec: "similarity", role: "x", name: "the matrix", brain: "input statistics", sym: "$K$" },
];

export const SECTIONS = [
  { id: "intro", nav: "Introduction", part: "idea" },
  { id: "rankone", nav: "Rank-one tiles", part: "idea" },
  { id: "hero", nav: "One circuit, three dials", part: "idea" },
  { id: "homeo", nav: "Normalization", part: "dials", dial: 1 },
  { id: "nonlin", nav: "Factor shape", part: "dials", dial: 2 },
  { id: "similarity", nav: "The matrix", part: "dials", dial: 3 },
  { id: "versus", nav: "Circuit as algorithm", part: "back" },
  { id: "readout", nav: "Reading the weights", part: "back" },
  { id: "zoo", nav: "Zoo", part: "ref" },
  { id: "more", nav: "Sources and trust", part: "ref", js: false },
].map((s, i) => ({ js: true, dial: null, ...s, num: i }));

export const TITLE = "Neurons as Matrix Factorization Machines";
