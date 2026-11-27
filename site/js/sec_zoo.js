// Section "zoo" (A zoo of factorizations). Contract: DESIGN.md section 2; maths: docs/MATH.md 4, 7, 8, 9.
// Card grids of the certified presets, grouped by which dial moved from the baseline, plus a group of settings that
// failed or are not offered. Thumbnails come from the lab's fixtures (seed-0 converged state); every loadable card links
// into the hero (#hero?hero.preset=<id>), and the card of the preset now in the hero is marked.
import * as ui from "./ui.js";
import { lineChart } from "./charts.js";
import { ringPlot } from "./ring.js";
import { catColor } from "./palette.js";
import * as E from "./engine/index.js";
import * as C from "./sec_hero_catalog.js";

const GROUPS = {
  base: ["ring.geometric.signed.decay"],
  penalty: ["ring.geometric.signed.whiten", "ring.geometric.signed.p1_5", "ring.geometric.signed.p3", "gauss.signed.p1_0"],
  constraint: ["ring.geometric.nonneg.decay", "ring.geometric.l1.decay", "ring.geometric.nonneg_l1.decay"],
  matrix: ["ring.shifted.signed.decay", "rotation.predictive.signed.decay"],
  two: ["ring.shifted.nonneg.decay", "ring.shifted.nonneg_l1.decay", "rotation.predictive.nonneg.decay", "rotation.shuffled.nonneg.decay", "rotation.increments.nonneg.decay"],
};

export async function init(root, ctx) {
  const m = await E.loadManifest();
  const cards = new Map();   // state id -> {el, btn}

  // ---------------------------------------------------------------- dial rows with the moved dials marked
  const dialRows = d => {
    const mark = (k, html) => (C.movedDials(d).includes(k) ? `<span class="hz-chg">${html}</span>` : html);
    return [
      { k: "matrix", v: mark("matrix", C.MATRIX_BY[d.matrix].short) },
      { k: "activity", v: mark("constraint", C.CONSTRAINT_BY[d.constraint].short) },
      { k: "penalty", v: mark("penalty", d.penalty ? C.PENALTY_BY[d.penalty].short : "") },
    ];
  };
  const statusOf = id => {
    const e = m.state(id), out = [];
    if (e.status === "replay") out.push("replay");
    if (e.spec.p !== 1 && e.spec.p !== 2) out.push("not local");
    if (e.init.kind === "warm") out.push("warm start");
    if (e.dataset === "rotation_pred" || e.dataset === "rotation_shuf") out.push("features offline");
    return out.join(" · ");
  };

  // ---------------------------------------------------------------- thumbnails from the fixtures
  async function finalCode(id) {
    const e = m.state(id), D = await m.dataset(e.dataset);
    if (e.status === "replay") return { D, rp: await m.replay(id) };
    const fx = await m.fixture(id);
    return { D, Y: E.Mat.from(fx.batch.final.Y) };
  }
  function thumbFor(id) {
    return async box => {
      box.append(ui.h("span", { class: "mute zoo-thumb-wait", text: "…" }));
      let r;
      try { r = await finalCode(id); } catch (e) { console.error(e); box.replaceChildren(ui.h("span", { class: "mute", text: "thumbnail unavailable" })); return; }
      box.replaceChildren();
      const e = m.state(id), k = e.k, { D, Y, rp } = r;
      if (rp) {   // a failed run: its learning residual never reaches the criterion
        lineChart(box, { series: [{ name: "learning residual", x: rp.frames.map(f => f.step), y: rp.frames.map(f => f.learn_res), color: "--fg" }],
          ylog: true, yrange: [3e-5, 10], height: 140, legend: false, refs: [{ y: 1e-4, label: "criterion" }], xname: "step" });
        return;
      }
      if (D.theta || D.phase) {
        let angles = Array.from(D.theta || D.phase, v => ((v % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI));
        let fields = Array.from({ length: k }, (_, a) => Y.row(a));
        if (D.phase) {   // 400 noisy time steps: show the mean response in 36 bins of phase
          const B = 36, sum = Array.from({ length: k }, () => new Float64Array(B)), cnt = new Float64Array(B);
          angles.forEach((t, i) => { const b = Math.min(B - 1, Math.floor(t / (2 * Math.PI) * B)); cnt[b]++; for (let a = 0; a < k; a++) sum[a][b] += Y.a[a * D.T + i]; });
          fields = sum.map(r => Array.from(r, (v, b) => (cnt[b] ? v / cnt[b] : 0)));
          angles = Array.from({ length: B }, (_, b) => (b + 0.5) / B * 2 * Math.PI);
        }
        let mx = 0; for (const f of fields) for (const v of f) mx = Math.max(mx, Math.abs(v));
        const nonneg = e.spec.psi === "nonneg" || e.spec.psi === "nonneg_l1";
        ringPlot(box, { angles, fields, range: mx || 1, size: 150, angleTicks: false, showData: false,
          colors: nonneg ? "angle" : Array.from({ length: k }, (_, a) => catColor(a)), signed: !nonneg });
      } else {
        // the Gaussian set: learned output variances against the prediction gamma (sigma / beta)^(p - 1)
        const th = e.theory.output_variance, sp = E.readouts.outputSpectrum(Y).slice(0, th.length), idx = th.map((_, i) => i + 1);
        const lo = Math.min(...th, ...sp.filter(v => v > 0)), hi = Math.max(...th, ...sp);
        lineChart(box, { series: [{ name: "predicted", x: idx, y: th, dash: true, color: "--mute" }, { name: "learned", x: idx, y: sp, points: true, color: "--fg" }],
          ylog: true, yrange: [lo / 2, hi * 2], xrange: [0.5, th.length + 0.5], height: 140, legend: false, xfmt: v => (Number.isInteger(v) ? String(v) : ""), xname: "mode" });
      }
    };
  }

  // ---------------------------------------------------------------- one live / replay card
  function card(parent, id) {
    const d = C.dialsOf(m, id), info = C.describe(id);
    const c = ui.zooCard({ parent, id: ctx.idOf(`card-${id.replace(/\./g, "-")}`), title: info.title, dials: dialRows(d),
      objective: info.objective, rule: info.rule, readout: info.readout, status: statusOf(id) || null,
      href: `#hero?hero.preset=${encodeURIComponent(id)}`, thumb: thumbFor(id) });
    if (info.gist) c.el.querySelector(".zoo-dials").before(ui.h("p", { class: "zoo-gist", html: info.gist }));
    ui.renderMath(c.el);
    cards.set(id, { el: c.el, btn: c.el.querySelector(".zoo-load") });
    return c;
  }
  for (const [g, ids] of Object.entries(GROUPS)) { const box = ctx.slot(g); box.replaceChildren(); ids.forEach(id => card(box, id)); }
  // how to read a card, beside the baseline
  const how = ui.h("aside", { class: "zoo-how", html: `<p class="zoo-how-t">How to read a card</p>
    <p><b>Thumbnail.</b> Each neuron's response over the dataset, drawn on a circle at the stimulus angle (ring code) or the rotation phase (predictive presets: the mean over 10° bins). Rectified codes are coloured by each field's preferred angle, signed codes by neuron. For the Gaussian set: learned output variances (dots) against the prediction (dashed).</p>
    <p><b>Dials.</b> <span class="hz-chg">Marked</span> settings differ from this baseline; so do the marked terms of the objective and the rule. The rule lists the response curve, then the plasticity rules per sample (batch learning averages the products); shifted settings also learn the threshold $\\theta$. Groups follow the dial a card is mainly about.</p>
    <p><b>Tags.</b> <i>not local</i>: the lateral rule needs a matrix power of $M$. <i>warm start</i>: the run starts from a converged dense tiling, a chosen solution. <i>features offline</i>: the inputs $\\tilde x=Bp$ were computed outside the circuit.</p>
    <p><b>Readout.</b> What can be read off $W$ and $M$ at a fixed point, with $\\theta$ or the code's constant-sum vector $v$ where they appear; <a href="#readout">section 7</a> gives the conditions.</p>` });
  ctx.slot("base").append(how);
  ui.renderMath(how);

  // ---------------------------------------------------------------- what does not work, or is not offered
  const grid = m.json.hero_grid, nNa = grid.filter(c => !c.state).length;
  const reasonOf = (mt, cn, pn) => C.prettyReason(grid.find(c => c.matrix === mt && c.constraint === cn && c.penalty === pn)?.reason, true);
  const FAILS = [
    { key: "nnwhite", tag: "diverged", noload: "Greyed out in the circuit", title: "Nonnegative outputs with a whitening target", dials: { matrix: "geometric", constraint: "nonneg", penalty: "whiten" },
      stat: "16 / 16", statSub: "runs lost positive definiteness (k = 9)",
      objective: "$\\min\\,-\\tfrac12\\lVert C_{yx}\\rVert_F^2$ s.t. $C_{yy}\\preceq\\gamma I$, $Y\\ge0$",
      why: reasonOf("geometric", "nonneg", "whiten") },
    { key: "shiftl1", tag: "seed-dependent", noload: "Greyed out in the circuit", title: "Shifted signed sparse", dials: { matrix: "shifted", constraint: "l1", penalty: "decay" },
      stat: "3–4", statSub: "distinct final objective values in 5 seeds",
      objective: "$\\tfrac1{4T^2}\\lVert K_\\alpha-Y^\\top Y\\rVert_F^2+\\lambda\\langle\\lVert y\\rVert_1\\rangle$",
      why: reasonOf("shifted", "l1", "decay") },
    { key: "rho1", tag: "replay of a failure", id: "gauss.signed.whiten_rho1", title: "Whitening with equal rates", dials: { matrix: "gauss", constraint: "signed", penalty: "whiten" },
      objective: "$\\min\\,-\\tfrac12\\lVert C_{yx}\\rVert_F^2$ s.t. $C_{yy}\\preceq I$",
      why: "On this spectrum stability needs $\\rho=\\eta_M/\\eta_W>\\rho^*=1.27$; at $\\rho=1$ the principal fixed point is linearly unstable (proved). The lab ships the failed run as a replay; at $\\rho=2$ it converges (the Gaussian card above)." },
    { key: "p3slow", tag: "unstable", noload: "Shipped at ρ = 8 instead", title: "$p=3$ on the ring with $\\rho=1$ or $2$", dials: { matrix: "geometric", constraint: "signed", penalty: "p=3" },
      stat: "40 / 40", statSub: "runs failed at ρ = 1 or 2",
      objective: "$-\\tfrac12\\lVert C_{yx}\\rVert_F^2+\\tfrac13\\operatorname{tr}C_{yy}^{3/2}$",
      why: "Residual 0.3-0.7 after 30000 steps. Both ratios are below $\\rho^*=5.42$, so the principal fixed point of the continuous-time flow is linearly unstable there. With $\\rho=8$ it converges (the $p=3$ card above)." },
    { key: "k9", tag: "uneven", noload: "Not shipped: the site uses k = 7", title: "Positivity alone with nine neurons", dials: { matrix: "geometric", constraint: "nonneg", penalty: "decay" },
      stat: "CV 0.10–0.17", statSub: "spacing of the fields, k = 9",
      objective: "$\\tfrac1{4T^2}\\lVert K-Y^\\top Y\\rVert_F^2,\\ Y\\ge0$",
      why: "With $k=9$ and no shift, four seeds reach the same objective to six digits with unevenly spaced fields of about 260°, still drifting after 20000 steps. \"Positivity alone tiles evenly\" is not general, so the site ships $k=7$." },
    { key: "random", tag: "loses units", noload: "Not shipped: the nonnegative sparse presets start warm", title: "Sparse codes from random starts", dials: { matrix: "shifted", constraint: "nonneg_l1", penalty: "decay" },
      stat: "5–6 of 7", statSub: "units survive in most seeds",
      objective: "$\\tfrac1{4T^2}\\lVert K_\\alpha-Y^\\top Y\\rVert_F^2+\\lambda\\langle\\mathbf 1^\\top y\\rangle,\\ Y\\ge0$",
      why: "From random starts most seeds end with five or six live units, and some of these reach a lower objective than the seven-unit solution. The shipped sparse nonnegative presets start from the converged dense tiling: a chosen solution, not evidence of a global optimum." },
    { key: "rest", tag: "not certified", noload: "Greyed out in the circuit", title: "The rest of the dial grid", stat: `${nNa} of ${grid.length}`, statSub: "dial settings not offered",
      why: "The p-family and the whitening target are certified for signed outputs only; shifted and predictive signed outputs with $p\\ne2$ were not run; predictive sparse codes were not studied. The map beside the circuit's dials shows every cell with its reason." },
  ];
  const failBox = ctx.slot("fail"); failBox.replaceChildren();
  for (const f of FAILS) {
    const thumb = f.id ? thumbFor(f.id) : box => box.append(ui.h("div", { class: "zoo-stat" }, ui.h("b", { html: f.stat }), ui.h("span", { text: f.statSub })));
    const c = ui.zooCard({ parent: failBox, id: ctx.idOf(`fail-${f.key}`), title: f.title, dials: f.dials ? dialRows(f.dials) : [],
      objective: f.objective, status: f.tag,
      href: f.id ? `#hero?hero.preset=${encodeURIComponent(f.id)}` : undefined, thumb });
    c.el.classList.add("zoo-fail");
    const forms = c.el.querySelector(".zoo-forms");
    forms.append(ui.h("div", { class: "zoo-kv" }, ui.h("span", { class: "zoo-k", text: "why" }), ui.h("div", { class: "zoo-why", html: f.why })));
    if (!f.id) c.el.querySelector(".zoo-load")?.replaceWith(ui.h("span", { class: "zoo-noload", text: f.noload }));
    else cards.set(f.id, { el: c.el, btn: c.el.querySelector(".zoo-load") });
    ui.renderMath(c.el);
  }

  // ---------------------------------------------------------------- mark the card of the preset in the hero
  const mark = id => cards.forEach((c, k) => {
    const on = k === id;
    c.el.classList.toggle("zoo-active", on);
    if (c.btn) c.btn.textContent = on ? "In the circuit now" : "Load in the circuit";
  });
  C.heroState.on(mark);
  mark(C.heroState.get());
}
