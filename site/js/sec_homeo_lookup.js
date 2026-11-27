// Section "homeo", figure 4: the parameter <-> objective-term lookup (docs/MATH.md 2.4, with 2.1-2.3 for the equations).
// The circuit's equations and the objective are typeset once with \htmlClass{homeo-hx-<name>}{...} around each term;
// selecting a row lights up the terms it names in both, and a card states the relation, its scope tag and where the
// term can be seen working on the page. URL key: term.
import * as ui from "./ui.js";

const hx = (name, tex) => `\\htmlClass{homeo-hx-${name}}{${tex}}`;
// Hero preset links: the hero reads hero.preset (DESIGN.md section 2, URL state).
const HERO = id => `#hero?hero.preset=${id}`;

const ROWS = [
  { id: "beta", group: "Feedforward plasticity", name: "feedforward decay", sym: "\\beta", hl: ["beta"], rel: "the gradient of",
    acts: "\\Delta W\\propto C_{yx}-\\beta W", obj: "R(W)=\\tfrac\\beta2\\lVert W\\rVert_F^2,\\ \\text{conjugate}\\ -\\tfrac1{2\\beta}\\lVert C_{yx}\\rVert_F^2",
    effect: "At $p=2$ it sets the target similarity to $(\\gamma/\\beta)K_\\alpha$.", tag: "proved",
    links: [{ href: "#versus", label: "Decay against penalty gradient, beside the factorization iterate" }] },
  { id: "gammaM", group: "Lateral homeostasis", name: "lateral decay ($p=2$)", sym: "\\gamma M", hl: ["g"], rel: "the gradient of",
    acts: "\\Delta M\\propto C_{yy}-\\gamma M", obj: "S(M)=\\tfrac\\gamma4\\lVert M\\rVert_F^2,\\ \\text{conjugate}\\ \\tfrac1{4\\gamma}\\lVert C_{yy}\\rVert_F^2",
    effect: "Sets the output scale; the circuit fits $Y^\\top Y$ to $(\\gamma/\\beta)K_\\alpha$, a variance-preserving projection for signed neurons.", tag: "proved",
    links: [{ href: "#homeo-fig-cloud", label: "Projection against whitening (figure above)" }, { href: HERO("ring.geometric.signed.decay"), label: "Load it in the circuit" }] },
  { id: "gammaI", group: "Lateral homeostasis", name: "covariance target ($p=1$)", sym: "\\gamma I", hl: ["g"], rel: "the Lagrange multiplier of", jForm: "p1",
    acts: "\\Delta M\\propto C_{yy}-\\gamma I", obj: "C_{yy}\\preceq\\gamma I\\quad(\\text{or}\\ C_{yy}=\\gamma I\\ \\text{over all symmetric}\\ M)",
    effect: "Whitening: every retained output variance is $\\gamma$.", tag: "proved",
    links: [{ href: "#homeo-fig-cloud", label: "Projection against whitening (figure above)" }, { href: "#homeo-fig-stability", label: "Equal rates fail on the Gaussian set" }] },
  { id: "p", group: "Lateral homeostasis", name: "exponent", sym: "p", hl: ["p"], rel: "the exponent of",
    acts: "\\Delta M\\propto C_{yy}-\\gamma M^{p-1}", obj: "S_p(M)=\\tfrac{\\gamma}{2p}\\tr M^p,\\ \\text{conjugate}\\propto\\tr\\,(C_{yy}/\\gamma)^{p/(p-1)}",
    effect: "Signed, unshifted neurons: output variances $\\gamma(\\sigma_i/\\beta)^{p-1}$. Not a local rule for $p\\notin\\{1,2\\}$.", tag: "proved",
    links: [{ href: "#homeo-fig-pfamily", label: "The p slider (figure above)" }, { href: "#homeo-deriv-locality", label: "Why it is not local" }] },
  { id: "alpha", group: "Threshold and shift", name: "similarity shift", sym: "\\alpha", hl: ["alpha"], rel: "the weight of",
    acts: "\\Delta\\theta\\propto\\alpha\\bar y-\\beta\\theta", obj: "\\tfrac{\\alpha}{2\\beta}\\lVert\\bar y\\rVert^2,\\ \\text{that is}\\ K\\to K_\\alpha=K-\\alpha\\mathbf 1\\mathbf 1^\\top",
    effect: "Narrower fields on the ring, in these runs.", tag: "measured",
    links: [{ href: "#similarity", label: "Section 6: the matrix picks what is similar" }, { href: HERO("ring.shifted.nonneg.decay"), label: "Load the shifted tiling in the circuit" }] },
  { id: "theta", group: "Threshold and shift", name: "adaptive threshold", sym: "\\theta", hl: ["theta"], rel: "the dual variable of",
    acts: "u=Wx-\\theta", obj: "\\tfrac{\\alpha}{2\\beta}\\lVert\\bar y\\rVert^2=\\max_\\theta\\big[\\theta^\\top\\bar y-\\tfrac\\beta{2\\alpha}\\lVert\\theta\\rVert^2\\big]",
    effect: "At its optimum it tracks $(\\alpha/\\beta)\\bar y$, so it implements the shift without changing the input encoding.", tag: "proved",
    links: [{ href: "#similarity", label: "Section 6: shifted similarity" }, { href: "#readout", label: "Section 7: reading $\\alpha$ off $W$ and $\\theta$" }] },
  { id: "lam", group: "Activity", name: "fixed threshold", sym: "\\lambda", hl: ["lam"], rel: "the weight of",
    acts: "\\text{offset of the f–I curve}", obj: "\\lambda\\langle\\mathbf 1^\\top y\\rangle\\ (y\\ge0)\\quad\\text{or}\\quad\\lambda\\langle\\lVert y\\rVert_1\\rangle\\ (\\text{signed})",
    effect: "Sparser, narrower fields; units can fall silent, in these runs.", tag: "measured",
    links: [{ href: "#nonlin", label: "Section 5: the nonlinearity picks the factor shape" }] },
  { id: "rect", group: "Activity", name: "rectification", sym: "[\\cdot]_+", hl: ["rect"], rel: "the proximal map of",
    acts: "y=[\\,\\cdot\\,]_+", obj: "\\iota_{y\\ge0}(y)\\ \\ (0\\ \\text{if}\\ y\\ge0,\\ +\\infty\\ \\text{otherwise})",
    effect: "The response Gram matrices are completely positive, with cp-rank at most $k$.", tag: "proved",
    links: [{ href: "#nonlin", label: "Section 5: signed against nonnegative fields" }] },
  { id: "gain", group: "Activity", name: "gain", sym: "1/M_{aa}", hl: ["gain"], rel: "set by the self-term of",
    acts: "\\text{slope of the f–I curve on its active branch}", obj: "\\tfrac12y^\\top My\\ \\ (\\text{its diagonal part}\\ \\tfrac12\\textstyle\\sum_aM_{aa}y_a^2)",
    effect: "At a $p=2$ fixed point the gain is $\\gamma/\\langle y_a^2\\rangle$: a neuron with more power has lower gain.", tag: "proved",
    links: [{ href: "#nonlin", label: "Section 5: the f–I curve" }] },
  { id: "eta", group: "Speed", name: "learning rates $\\eta_W,\\eta_M,\\eta_\\theta$", sym: "\\eta", hl: ["eta"], rel: "absent from",
    acts: "\\text{step sizes of the three rules}", obj: "\\text{no term: they set speed and stability, not the fixed point}",
    effect: "The ratio $\\rho=\\eta_M/\\eta_W$ must exceed $\\rho^*$ for the principal fixed point to be stable, and $\\eta_W$ has its own discrete-step bound.", tag: "proved",
    links: [{ href: "#homeo-fig-stability", label: "The stability threshold (figure above)" }] },
  { id: "leak", group: "Not in any shipped preset", name: "leak", sym: "\\varepsilon", hl: [], rel: "the gradient of", unshipped: true,
    acts: "y_a=q_a/(M_{aa}+\\varepsilon)\\ \\ (\\text{signed})", obj: "\\tfrac\\varepsilon2\\langle\\lVert y\\rVert^2\\rangle;\\ \\text{at}\\ p=2\\ \\text{equivalent to}\\ K_\\alpha\\to K_\\alpha-\\beta\\varepsilon T I",
    effect: "Removes self-similarity from the target. Not part of the equations above, and not run on this page.", tag: "proved", links: [] },
  { id: "budget", group: "Not in any shipped preset", name: "activity budget $\\lVert y_t\\rVert^2\\le b$", sym: "b", hl: [], rel: "a per-sample constraint, from", unshipped: true,
    acts: "\\text{a per-sample multiplier: fast divisive inhibition}", obj: "\\text{the NSM-1 constraint of Sengupta et al. (2018)}",
    effect: "Not implemented here: not part of the equations above, and not run on this page.", tag: "not implemented", links: [] },
];

const CIRCUIT = [
  ["activity", `y_a=${hx("gain", "\\frac{1}{M_{aa}}")}\\,${hx("rect", "\\big[")}\\,q_a-${hx("lam", "\\lambda")}\\,${hx("rect", "\\big]_+")}`],
  ["drive", `q_a=(\\cW{W}\\cx{x})_a-${hx("theta", "\\theta_a")}-\\textstyle\\sum_{b\\ne a}\\cM{M}_{ab}\\,y_b`],
  ["feedforward", `\\Delta\\cW{W}=${hx("eta", "\\eta_W")}\\big(\\langle y x^\\top\\rangle-${hx("beta", "\\beta W")}\\big)`],
  ["lateral", `\\Delta\\cM{M}=${hx("eta", "\\eta_M")}\\big(\\langle yy^\\top\\rangle-${hx("g", `\\gamma M^{${hx("p", "p-1")}}`)}\\big)`],
  ["threshold", `\\Delta${hx("theta", "\\theta")}=${hx("eta", "\\eta_\\theta")}\\big(${hx("alpha", "\\alpha\\langle y\\rangle")}-\\beta${hx("theta", "\\theta")}\\big)`],
];
const SADDLE = `\\begin{aligned}\\mathcal L={}&${hx("beta", "\\tfrac\\beta2\\lVert W\\rVert_F^2")}-${hx("g", `\\tfrac{\\gamma}{2p}\\tr M^{${hx("p", "p")}}`)}-${hx("alpha", "\\tfrac{\\beta}{2\\alpha}\\lVert\\theta\\rVert^2")}\\\\&+\\Big\\langle ${hx("gain", "\\tfrac12y^\\top My")}-y^\\top Wx+${hx("theta", "\\theta^\\top y")}+${hx("rect", "\\iota_{y\\ge0}(y)")}+${hx("lam", "\\lambda\\mathbf 1^\\top y")}\\Big\\rangle\\end{aligned}`;
const J_SMOOTH = `-${hx("beta", "\\tfrac1{2\\beta}")}\\big(\\lVert C_{yx}\\rVert_F^2-${hx("alpha", "\\alpha\\lVert\\bar y\\rVert^2")}\\big)`;
const J_PSI = `\\big\\langle ${hx("rect", "\\iota_{y\\ge0}")}+${hx("lam", "\\lambda\\mathbf 1^\\top y")}\\big\\rangle`;
const J = {
  pgt1: `\\begin{aligned}J(Y)={}&${J_SMOOTH}\\\\&+${hx("g", `\\tfrac{\\gamma(p-1)}{2p}\\tr\\big[(C_{yy}/\\gamma)^{${hx("p", "p/(p-1)")}}\\big]`)}+${J_PSI}\\qquad(p>1)\\end{aligned}`,
  p1: `\\begin{aligned}J(Y)={}&${J_SMOOTH}+${J_PSI}\\\\&\\text{subject to}\\ ${hx("g", "C_{yy}\\preceq\\gamma I")}\\qquad(p=1)\\end{aligned}`,
};

export function buildLookup(ctx) {
  const slot = ctx.slot("lookup");
  const byId = new Map(ROWS.map(r => [r.id, r]));
  const DFLT = "gammaM";
  const st = { id: byId.has(ctx.param("term", DFLT)) ? ctx.param("term", DFLT) : DFLT };

  slot.replaceChildren();
  const wrap = ui.h("div", { class: "homeo-lk" });
  const list = ui.h("div", { class: "homeo-lk-list", role: "radiogroup", "aria-label": "circuit parameters" });
  const btns = new Map();
  let group = null;
  for (const r of ROWS) {
    if (r.group !== group) { group = r.group; list.append(ui.h("div", { class: "side-h homeo-lk-group", text: group })); }
    const b = ui.h("button", { type: "button", role: "radio", class: "homeo-lk-btn" + (r.unshipped ? " unshipped" : ""), html: `<span class="homeo-lk-sym">$${r.sym}$</span><span class="homeo-lk-name">${r.name}</span>` });
    b.addEventListener("click", () => pick(r.id));
    b.addEventListener("keydown", e => {
      const i = ROWS.indexOf(r), j = e.key === "ArrowDown" ? i + 1 : e.key === "ArrowUp" ? i - 1 : -1;
      if (j >= 0 && j < ROWS.length) { e.preventDefault(); pick(ROWS[j].id); btns.get(ROWS[j].id).focus(); }
    });
    btns.set(r.id, b); list.append(b);
  }
  const eqs = ui.h("div", { class: "homeo-lk-eqs" });
  const circ = ui.h("div", { class: "homeo-lk-card" }, ui.h("div", { class: "side-h", text: "The circuit (threshold-linear neuron)" }),
    ...CIRCUIT.map(([k, tex]) => ui.h("div", { class: "homeo-lk-eqrow" }, ui.h("span", { class: "homeo-lk-k", text: k }), ui.h("div", { class: "homeo-lk-tex", html: `$$${tex}$$` }))));
  const jBox = ui.h("div", { class: "homeo-lk-tex" });
  const obj = ui.h("div", { class: "homeo-lk-card" }, ui.h("div", { class: "side-h", text: "The objective" }),
    ui.h("div", { class: "homeo-lk-eqrow" }, ui.h("span", { class: "homeo-lk-k", text: "saddle" }), ui.h("div", { class: "homeo-lk-tex", html: `$$${SADDLE}$$` })),
    ui.h("div", { class: "homeo-lk-eqrow" }, ui.h("span", { class: "homeo-lk-k", text: "reduced" }), jBox));
  const card = ui.h("div", { class: "homeo-lk-detail", "aria-live": "polite" });
  eqs.append(circ, obj, card);
  wrap.append(list, eqs);
  slot.append(wrap);
  ctx.renderMath(list); ctx.renderMath(circ); ctx.renderMath(obj);

  let jForm = null;
  function draw() {
    const r = byId.get(st.id);
    btns.forEach((b, id) => b.setAttribute("aria-checked", String(id === st.id)));
    const want = r.jForm || "pgt1";
    if (want !== jForm) { jForm = want; jBox.innerHTML = `$$${J[want]}$$`; ui.renderMath(jBox); }
    eqs.querySelectorAll(".homeo-on").forEach(e => e.classList.remove("homeo-on"));
    for (const c of r.hl) eqs.querySelectorAll(`.homeo-hx-${c}`).forEach(e => e.classList.add("homeo-on"));
    const links = r.links.length ? ui.h("div", { class: "homeo-lk-links" }, ...r.links.map(l => ui.h("a", { class: "explore-link", href: l.href, html: l.label })))
      : ui.h("p", { class: "mute homeo-lk-nodemo", text: "No demo on this page: this term is not in any shipped preset." });
    card.replaceChildren(
      ui.h("div", { class: "homeo-lk-head" }, ui.h("span", { class: "homeo-lk-title", html: r.name.includes("$") ? cap(r.name) : `${cap(r.name)} $${r.sym}$` }), ui.h("span", { class: "homeo-tag", text: r.tag })),
      ui.h("p", { class: "homeo-lk-rel", html: `It is ${r.rel}:` }),
      ui.h("div", { class: "homeo-lk-kv" }, ui.h("span", { class: "homeo-lk-k", text: "objective" }), ui.h("div", { html: `$${r.obj}$` })),
      ui.h("div", { class: "homeo-lk-kv" }, ui.h("span", { class: "homeo-lk-k", text: "acts in" }), ui.h("div", { html: `$${r.acts}$` })),
      ui.h("p", { class: "homeo-lk-effect", html: r.effect }),
      links);
    ui.renderMath(card);
  }
  function pick(id, { url = true } = {}) {
    if (!byId.has(id)) id = DFLT;
    st.id = id; draw();
    if (url) ctx.setParams({ term: id === DFLT ? null : id });
  }
  ctx.onParams(q => { const id = q.get("term") ?? DFLT; if (id !== st.id) pick(id, { url: false }); });
  draw();
}
const cap = s => s.charAt(0).toUpperCase() + s.slice(1);
