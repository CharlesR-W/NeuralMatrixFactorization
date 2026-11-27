// Section "homeo", figure 4: the parameter <-> objective-term lookup (docs/MATH.md 2.4, with 2.1-2.3 for the equations).
// The circuit's equations and the objective are typeset once with \htmlClass{homeo-hx-<name>}{...} around each term;
// selecting a row lights up the terms it names in both, and a card states the relation, its scope tag and where the
// term can be seen working on the page. URL key: term.
import * as ui from "./ui.js";

const hx = (name, tex) => `\\htmlClass{homeo-hx-${name}}{${tex}}`;
// Hero preset links: the hero reads hero.preset (DESIGN.md section 2, URL state).
const HERO = id => `#hero?hero.preset=${id}`;

const ROWS = [
  { id: "beta", group: "Feedforward plasticity", name: "feedforward decay", sym: "\\beta", hl: ["beta"],
    how: "$\\beta$ weights the penalty $R(W)=\\tfrac\\beta2\\lVert W\\rVert_F^2$, and the decay term $\\beta W$ of the rule is its gradient. With $W$ at its optimum $C_{yx}/\\beta$, the penalty and the Hebbian term leave $-\\tfrac1{2\\beta}\\lVert C_{yx}\\rVert_F^2$ in the reduced objective.",
    acts: "\\Delta W\\propto C_{yx}-\\beta W", obj: "\\tfrac\\beta2\\lVert W\\rVert_F^2\\ \\to\\ -\\tfrac1{2\\beta}\\lVert C_{yx}\\rVert_F^2",
    effect: "At $p=2$ the circuit fits $Y^\\top Y$ to the target similarity $(\\gamma/\\beta)K_\\alpha$.", tag: "proved",
    links: [{ href: "#versus", label: "Section 3: the circuit beside the factorization iterate" }] },
  { id: "gammaM", group: "Lateral homeostasis", name: "lateral decay ($p=2$)", sym: "\\gamma M", hl: ["g"],
    how: "$\\gamma$ weights $S(M)=\\tfrac\\gamma4\\lVert M\\rVert_F^2$. The lateral rule ascends $\\tfrac12\\tr(MC_{yy})-S(M)$, whose gradient is $\\tfrac12(C_{yy}-\\gamma M)$, so the decay term $\\gamma M$ is twice the gradient of $S$. With $M$ at its optimum $C_{yy}/\\gamma$ this leaves $\\tfrac1{4\\gamma}\\lVert C_{yy}\\rVert_F^2$.",
    acts: "\\Delta M\\propto C_{yy}-\\gamma M", obj: "S(M)=\\tfrac\\gamma4\\lVert M\\rVert_F^2\\ \\to\\ \\tfrac1{4\\gamma}\\lVert C_{yy}\\rVert_F^2",
    effect: "It sets the output scale: the circuit fits $Y^\\top Y$ to $(\\gamma/\\beta)K_\\alpha$. At the principal optimum, for signed, unshifted neurons, the output second moment has the eigenvalues $(\\gamma/\\beta)\\sigma_i$: a scaled projection, which copies the input's eigenvalues when $\\gamma=\\beta$.", tag: "proved",
    links: [{ href: "#homeo-fig-cloud", label: "Projection against whitening (figure above)" }, { href: HERO("ring.geometric.signed.decay"), label: "Load it in the circuit" }] },
  { id: "gammaI", group: "Lateral homeostasis", name: "covariance target ($p=1$)", sym: "\\gamma I", hl: ["g"], jForm: "p1",
    how: "At $p=1$, $S(M)=\\tfrac\\gamma2\\tr M$ and the lateral terms become $\\tfrac12\\tr[M(C_{yy}-\\gamma I)]$. The target $\\gamma I$ is the bound of the constraint $C_{yy}\\preceq\\gamma I$; $M$ itself acts as its Lagrange multiplier (up to a factor $\\tfrac12$), and $C_{yy}-\\gamma I$ drives the multiplier's ascent.",
    acts: "\\Delta M\\propto C_{yy}-\\gamma I", obj: "C_{yy}\\preceq\\gamma I\\quad(C_{yy}=\\gamma I\\ \\text{if}\\ M\\ \\text{ranges over all symmetric matrices})",
    effect: "Whitening: at the principal optimum, for signed, unshifted neurons, every retained output eigenvalue is $\\gamma$.", tag: "proved",
    links: [{ href: "#homeo-fig-cloud", label: "Projection against whitening (figure above)" }, { href: "#homeo-fig-stability", label: "Equal rates on the Gaussian set (figure above)" }] },
  { id: "p", group: "Lateral homeostasis", name: "exponent", sym: "p", hl: ["p"],
    how: "$p$ is the exponent of $S_p(M)=\\tfrac{\\gamma}{2p}\\tr M^p$; for $p&gt;1$, eliminating $M$ leaves its conjugate, proportional to $\\tr(C_{yy}/\\gamma)^{p/(p-1)}$. At $p=1$ the term becomes the constraint of the previous row.",
    acts: "\\Delta M\\propto C_{yy}-\\gamma M^{p-1}", obj: "\\tfrac{\\gamma}{2p}\\tr M^p\\ \\to\\ \\tfrac{\\gamma(p-1)}{2p}\\tr\\big[(C_{yy}/\\gamma)^{p/(p-1)}\\big]\\quad(p>1)",
    effect: "At the principal optimum, for signed, unshifted neurons, the output eigenvalues are $\\gamma(\\sigma_i/\\beta)^{p-1}$. Not a local rule for $p\\notin\\{1,2\\}$.", tag: "proved",
    links: [{ href: "#homeo-fig-pfamily", label: "The p slider (figure above)" }, { href: "#homeo-deriv-locality", label: "Why it is not local" }] },
  { id: "alpha", group: "Threshold and shift", name: "similarity shift", sym: "\\alpha", hl: ["alpha"],
    how: "For $\\alpha&gt;0$, $\\alpha$ weights the term $\\tfrac{\\alpha}{2\\beta}\\lVert\\bar y\\rVert^2$ of the reduced objective, which replaces the target similarity $K$ by $K_\\alpha=K-\\alpha\\mathbf 1\\mathbf 1^\\top$. In the circuit it enters only the threshold rule. For $\\alpha=0$ the $\\theta$-terms are omitted from the saddle function; a leftover bias after a switch from a shifted state decays to zero.",
    acts: "\\Delta\\theta\\propto\\alpha\\bar y-\\beta\\theta", obj: "\\tfrac{\\alpha}{2\\beta}\\lVert\\bar y\\rVert^2,\\ \\text{so}\\ K\\to K_\\alpha",
    effect: "In these runs, narrower fields for the nonnegative tiling of the ring.", tag: "measured",
    links: [{ href: "#similarity-fig-shift", label: "Section 6: shifted similarity" }, { href: HERO("ring.shifted.nonneg.decay"), label: "Load the shifted tiling in the circuit" }] },
  { id: "theta", group: "Threshold and shift", name: "adaptive threshold", sym: "\\theta", hl: ["theta"],
    how: "For $\\alpha&gt;0$, $\\theta$ is the dual variable of the shift term: $\\tfrac{\\alpha}{2\\beta}\\lVert\\bar y\\rVert^2=\\max_\\theta[\\theta^\\top\\bar y-\\tfrac\\beta{2\\alpha}\\lVert\\theta\\rVert^2]$, and the threshold rule is ascent on that bracket.",
    acts: "u=Wx-\\theta", obj: "\\max_\\theta\\big[\\theta^\\top\\bar y-\\tfrac\\beta{2\\alpha}\\lVert\\theta\\rVert^2\\big]",
    effect: "At its optimum it equals $(\\alpha/\\beta)\\bar y$, so it implements the shift without changing the input encoding.", tag: "proved",
    links: [{ href: "#similarity-fig-shift", label: "Section 6: shifted similarity" }, { href: "#readout-fig-estimate", label: "Section 7: reading $\\alpha$ off $W$ and $\\theta$" }] },
  { id: "lam", group: "Activity", name: "fixed threshold", sym: "\\lambda", hl: ["lam"],
    how: "$\\lambda$ weights the activity penalty, $\\lambda\\mathbf 1^\\top y$ for nonnegative neurons or $\\lambda\\lVert y\\rVert_1$ for signed sparse ones; in the f–I curve it is the offset of the threshold, acting on the drive.",
    acts: "y_a=[q_a-\\lambda]_+/M_{aa}", obj: "\\lambda\\langle\\mathbf 1^\\top y\\rangle\\ (y\\ge0)\\quad\\text{or}\\quad\\lambda\\langle\\lVert y\\rVert_1\\rangle\\ (\\text{signed})",
    effect: "In these runs, sparser and narrower fields on the ring; units can fall silent.", tag: "measured",
    links: [{ href: "#nonlin-fig-tiling", label: "Section 5: how wide the tiles are" }] },
  { id: "rect", group: "Activity", name: "rectification", sym: "[\\cdot]_+", hl: ["rect"],
    how: "Rectification is the proximal map of the indicator $\\iota_{y\\ge0}$, which is $0$ for $y\\ge0$ and $+\\infty$ otherwise: the constraint that responses are nonnegative.",
    acts: "y_a=[q_a]_+/M_{aa}", obj: "\\iota_{y\\ge0}(y)",
    effect: "The response Gram matrix is completely positive, with cp-rank at most $k$.", tag: "proved",
    links: [{ href: "#nonlin-fig-grid", label: "Section 5: signed against nonnegative fields" }] },
  { id: "gain", group: "Activity", name: "gain", sym: "1/M_{aa}", hl: ["gain"],
    how: "The gain is set by the diagonal of the quadratic term $\\tfrac12y^\\top My$, that is $\\tfrac12\\sum_aM_{aa}y_a^2$: it is the slope of the f–I curve on its active branch.",
    acts: "\\text{slope of the f–I curve}", obj: "\\tfrac12\\textstyle\\sum_aM_{aa}y_a^2\\ \\text{inside}\\ \\tfrac12y^\\top My",
    effect: "At a $p=2$ fixed point the gain is $\\gamma/\\langle y_a^2\\rangle$: a neuron with more power has lower gain.", tag: "proved",
    links: [{ href: "#nonlin-fig-fi", label: "Section 5: the f–I curve" }] },
  { id: "eta", group: "Speed", name: "learning rates $\\eta_W,\\eta_M,\\eta_\\theta$", sym: "\\eta", hl: ["eta"],
    how: "The learning rates are the step sizes of the three rules and appear in no term of the objective: they change the dynamics and its stability, not the equations that define the fixed points.",
    acts: "\\text{step sizes of the three rules}", obj: "\\text{none}",
    effect: "For signed, unshifted neurons the principal fixed point of the continuous-time flow is stable only if $\\rho=\\eta_M/\\eta_W&gt;\\rho^*$; the discrete update also needs $\\eta_W$ below a local bound.", tag: "proved",
    links: [{ href: "#homeo-fig-stability", label: "The stability threshold (figure above)" }] },
  { id: "leak", group: "Not in any shipped preset", name: "leak", sym: "\\varepsilon", hl: [], unshipped: true,
    how: "$\\varepsilon$ weights the activity penalty $\\tfrac\\varepsilon2\\langle\\lVert y\\rVert^2\\rangle$, whose per-sample gradient is $\\varepsilon y$; for signed neurons it adds to the self-weight in the f–I curve. It is not part of the equations above.",
    acts: "y_a=q_a/(M_{aa}+\\varepsilon)\\ \\ (\\text{signed})", obj: "\\tfrac\\varepsilon2\\langle\\lVert y\\rVert^2\\rangle;\\ \\text{at}\\ p=2\\ \\text{equivalent to}\\ K_\\alpha\\to K_\\alpha-\\beta\\varepsilon T I",
    effect: "At $p=2$ it replaces $K_\\alpha$ by $K_\\alpha-\\beta\\varepsilon T I$ in the Gram-matching objective. Not run on this page.", tag: "proved", links: [] },
  { id: "budget", group: "Not in any shipped preset", name: "activity budget $\\lVert y_t\\rVert^2\\le b$", sym: "b", hl: [], unshipped: true,
    how: "$b$ is the bound of a per-sample constraint $\\lVert y_t\\rVert^2\\le b$, the NSM-1 constraint of Sengupta et al. (2018). Its multiplier would act within each sample, as fast divisive inhibition. It is not part of the equations above.",
    acts: "\\text{a per-sample multiplier}", obj: "\\lVert y_t\\rVert^2\\le b\\ \\text{for every sample}",
    effect: "Not implemented here and not run on this page.", tag: "not implemented", links: [] },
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
    ui.h("div", { class: "homeo-lk-eqrow" }, ui.h("span", { class: "homeo-lk-k", text: "reduced" }), jBox),
    ui.h("p", { class: "homeo-lk-foot", html: "The terms in $\\theta$ and $\\alpha$ are present only when $\\alpha>0$; the reduced form is shown for $p>1$, and for the covariance target ($p=1$) as a constraint." }));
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
      ui.h("div", { class: "homeo-lk-head" }, ui.h("span", { class: "homeo-lk-title", html: r.name.includes("$") ? cap(r.name) : `${cap(r.name)} $${r.sym}$` }), ui.h("span", { class: "homeo-tag", title: "MATH.md status of the stated effect", text: "effect: " + r.tag })),
      ui.h("p", { class: "homeo-lk-rel", html: r.how }),
      ui.h("div", { class: "homeo-lk-kv" }, ui.h("span", { class: "homeo-lk-k", text: "in the objective" }), ui.h("div", { html: `$${r.obj}$` })),
      ui.h("div", { class: "homeo-lk-kv" }, ui.h("span", { class: "homeo-lk-k", text: "in the circuit" }), ui.h("div", { html: `$${r.acts}$` })),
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
