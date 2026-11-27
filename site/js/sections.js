// The essay's sections, in page order. This list is the single source of truth for the page structure: main.js
// builds one <section id="<id>"> per entry, the sticky navigation, and the lazy loading of
//   content/<id>.html   (the fragment: heading, lead, figures, prose)   and
//   js/sec_<id>.js      (the module: export async function init(root, ctx))
// To add, remove or reorder a section, edit this list only (DESIGN.md section 2). Section ids are one lower-case
// word (no hyphens): they are the prefix of every element id and data-slot inside the section ("homeo-fig-spectrum").
//   nav:    short label for the navigation (<= ~20 characters); the heading itself is in the fragment
//   js:     false if the section has no module (static fragment only)
export const SECTIONS = [
  { id: "intro", nav: "Introduction" },
  { id: "rankone", nav: "Rank-one factors" },
  { id: "hero", nav: "One circuit, three dials" },
  { id: "versus", nav: "Neuron vs algorithm" },
  { id: "homeo", nav: "Normalization" },
  { id: "nonlin", nav: "Factor shape" },
  { id: "similarity", nav: "What is similar" },
  { id: "readout", nav: "Reading the weights" },
  { id: "zoo", nav: "Zoo" },
  { id: "more", nav: "What else fits", js: false },
].map((s, i) => ({ js: true, ...s, num: i }));

export const TITLE = "Neurons as Matrix Factorization Machines";
