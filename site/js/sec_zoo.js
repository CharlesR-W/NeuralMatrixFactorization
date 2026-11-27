// Section "zoo" (A zoo of factorizations). Contract: DESIGN.md; maths: docs/MATH.md 4, 9.
// One grid of eight preset cards, in dial order. Each card has a thumbnail from the fixture (seed-0 converged state),
// the three dial settings with the changed ones marked, the objective and the rule (behind a "formulas" toggle on
// phones); its button opens the preset in the hero (#hero?hero.preset=<id>), and the card now in the hero is marked.
import * as ui from "./ui.js";
import { ringPlot } from "./ring.js";
import { catColor } from "./palette.js";
import { DIALS } from "./sections.js";
import * as E from "./engine/index.js";
import * as C from "./sec_hero_catalog.js";

const CARDS = [
  { id: "ring.geometric.signed.decay" },
  { id: "ring.geometric.signed.whiten" },
  { id: "ring.geometric.signed.p3", tag: "not local" },
  { id: "ring.geometric.nonneg.decay" },
  { id: "ring.geometric.l1.decay" },
  { id: "ring.geometric.nonneg_l1.decay", tag: "warm start" },
  { id: "ring.shifted.nonneg.decay" },
  { id: "rotation.predictive.nonneg.decay", tag: "features offline" },
];
const SHORT = { penalty: C.PENALTY_BY, constraint: C.CONSTRAINT_BY, matrix: C.MATRIX_BY };

export async function init(root, ctx) {
  const m = await E.loadManifest();
  const cards = new Map();   // state id -> {el, btn}

  // dial rows in dial order, keyed by the badge, with the settings that differ from the baseline marked
  const dialRows = d => {
    const moved = C.movedDials(d);
    return DIALS.map(D => {
      const v = SHORT[D.key][d[D.key]].short;
      return { k: ui.dialBadgeHtml(D.n), v: moved.includes(D.key) ? `<span class="hz-chg">${v}</span>` : v };
    });
  };

  // thumbnail: each neuron's response on a circle at the stimulus angle, or (rotation data) the mean over 10° bins of
  // the phase
  const thumbFor = id => async box => {
    box.append(ui.h("span", { class: "mute zoo-thumb-wait", text: "…" }));
    let D, Y;
    try { const e = m.state(id); D = await m.dataset(e.dataset); Y = E.Mat.from((await m.fixture(id)).batch.final.Y); }
    catch (err) { console.error(err); box.replaceChildren(ui.h("span", { class: "mute", text: "thumbnail unavailable" })); return; }
    box.replaceChildren();
    const e = m.state(id), k = e.k;
    let angles = Array.from(D.theta || D.phase, v => ((v % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI));
    let fields = Array.from({ length: k }, (_, a) => Y.row(a));
    if (D.phase) {
      const B = 36, sum = Array.from({ length: k }, () => new Float64Array(B)), cnt = new Float64Array(B);
      angles.forEach((t, i) => { const b = Math.min(B - 1, Math.floor(t / (2 * Math.PI) * B)); cnt[b]++; for (let a = 0; a < k; a++) sum[a][b] += Y.a[a * D.T + i]; });
      fields = sum.map(r => Array.from(r, (v, b) => (cnt[b] ? v / cnt[b] : 0)));
      angles = Array.from({ length: B }, (_, b) => (b + 0.5) / B * 2 * Math.PI);
    }
    let mx = 0; for (const f of fields) for (const v of f) mx = Math.max(mx, Math.abs(v));
    const nonneg = e.spec.psi === "nonneg" || e.spec.psi === "nonneg_l1";
    ringPlot(box, { angles, fields, range: mx || 1, size: 124, angleTicks: false, showData: false,
      colors: nonneg ? "angle" : Array.from({ length: k }, (_, a) => catColor(a)), signed: !nonneg });
  };

  const grid = ctx.slot("grid"); grid.replaceChildren();
  for (const { id, tag } of CARDS) {
    const info = C.describe(id);
    const c = ui.zooCard({ parent: grid, id: ctx.idOf(`card-${id.replace(/\./g, "-")}`), title: info.title, dials: dialRows(C.dialsOf(m, id)),
      objective: info.objective, rule: info.rule, status: tag || null,
      href: `#hero?hero.preset=${encodeURIComponent(id)}`, thumb: thumbFor(id) });
    // on phones the objective and the rule fold behind a small toggle (CSS shows it below 660 px only)
    const forms = c.el.querySelector(".zoo-forms");
    if (forms) {
      forms.id = ctx.idOf(`forms-${id.replace(/\./g, "-")}`);
      const tog = ui.h("button", { type: "button", class: "zoo-ftog", "aria-expanded": "false", "aria-controls": forms.id, text: "formulas" });
      tog.addEventListener("click", () => { const on = c.el.classList.toggle("zoo-fopen"); tog.setAttribute("aria-expanded", String(on)); });
      forms.before(tog);
    }
    cards.set(id, { el: c.el, btn: c.el.querySelector(".zoo-load") });
  }

  // mark the card of the preset in the hero
  const mark = id => cards.forEach((c, k) => {
    const on = k === id;
    c.el.classList.toggle("zoo-active", on);
    c.btn.textContent = on ? "In the circuit now" : "Open in the circuit";
  });
  C.heroState.on(mark);
  mark(C.heroState.get());
}
