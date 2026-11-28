// Section "why": the beginner's field guide. The fragment holds five cards (static SVGs from lab/why_figures.py);
// this module turns them into tabs, one card at a time, and gives each card a link to the same problem solved on
// data in the intro gallery (event "gallery:show", handled by sec_intro.js). Without JS all five cards show.
// URL state: why.p = the card's gallery id (compression, grouping, parts, unmixing, dynamics).
import * as ui from "./ui.js";

const SHORT = { compression: "Compressing", grouping: "Grouping", parts: "Finding parts", unmixing: "Unmixing", dynamics: "Predicting" };

export async function init(root, ctx) {
  const cards = ctx.$$(".why-card");
  const grid = ctx.$(".why-grid");
  const items = cards.map(c => {
    const id = c.dataset.gal;
    const link = ui.h("button", { type: "button", class: "u-link why-go", text: "See it solved on data ↓" });
    link.addEventListener("click", () => { ctx.emit("gallery:show", id); ctx.go("intro-fig-gallery"); });
    c.append(link);
    const pic = c.querySelector("svg");
    const th = pic ? pic.cloneNode(true) : null;
    // the thumbnail drops its arrowhead marker: a second #why-ah inside a hidden tab strip (phones) would capture
    // url(#why-ah) and leave the full-size pictures without arrowheads
    if (th) { th.setAttribute("aria-label", ""); th.setAttribute("aria-hidden", "true"); th.querySelector("defs")?.remove(); th.querySelectorAll("[marker-end]").forEach(e => e.removeAttribute("marker-end")); }
    return { id, label: SHORT[id], panel: c, thumb: th };
  });
  grid.classList.add("tabbed");
  const t = ui.tabs({ items, label: "the five problems", value: ctx.param("p", "compression"), onChange: v => ctx.setParams({ p: v }, { keepAnchor: true }) });
  grid.before(t.el);
  ctx.onParams(p => t.set(p.p || "compression"));
}
