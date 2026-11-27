"""V2.2 / C3 / C6 (V5): what one field looks like.

(A) One neuron of the response fit (N = 1; kappa plays no role) on the Cartesian ring, learned by the
    reference solver from the preference start (10 seeds), against the continuum isolated field of C3,
    y(t) = c [cos(t - t0) - cos psi]_+ with <y,y> = lambda, and against the exact discrete one-field
    solution (top eigenvector of A on a support interval; all KKT-valid support lengths listed).
(B) Ramps (C6 as scoped in V5): a frozen, grounded, symmetric conductance network with non-negative
    feedforward and lateral conductances and hard-rectifier on-site potentials (wall at 0 plus threshold
    tilt). Responses along a path on which every input rises together are non-decreasing; the same
    network's responses along the Cartesian ring are not monotone (C6 says nothing there). Randomised check
    over networks and non-decreasing paths, cross-checked with hebb.onsite (soft rectifier, an independent
    solver), and an inhibitory counterexample showing that inhibition removes the guarantee.

Run: uv run python -m hebb.beyond.onefield   -> site/data/beyond/onefield.json
"""
import hebb.beyond  # noqa: F401

import numpy as np

from hebb import onsite as o
from hebb.beyond import model as m
from hebb.beyond.common import dump, pool_map

ALPHAS = np.round(np.arange(0.0, 0.951, 0.05), 4)
TS = (120, 240)
SEEDS = list(range(10))


# ----------------------------------------------------------------------------- (A)
def one_unit(args):
    T, alpha, seed = args
    th, G = m.ring(T)
    Y0 = m.preference_init(T, 1, seed)[0]
    r = m.solve(G, alpha, 0.0, Y0)
    y = r["Y"][:, 0]
    d = m.describe(r["Y"], alpha)
    iso = m.isolated_field(alpha)
    out = dict(T=T, alpha=alpha, seed=seed, converged=r["converged"], residual=r["residual"], iters=r["iters"],
               f=r["f"], live=bool(d["live"][0]), resolved=bool(d["resolved"][0]),
               halfwidth=d["halfwidth"][0], amplitude=float(y.max()), power=float(d["power"][0]),
               centre=d["centre"][0], n_support=int((y > m.SUPPORT_REL * y.max()).sum()) if y.max() > 0 else 0)
    if d["resolved"][0]:
        yc = m.isolated_field_values(th, alpha, np.radians(d["centre"][0]))
        out["l2_rel_vs_continuum"] = float(np.linalg.norm(y - yc) / np.linalg.norm(yc))
        out["f_continuum_on_grid"] = m.objective(G, alpha, 0.0, yc[:, None])
    out["iso_psi_deg"] = float(np.degrees(iso["psi"]))
    out["iso_amplitude"] = iso["amplitude"]
    out["iso_power"] = iso["power"]
    return out


def discrete_reference(T, alpha):
    """All KKT-valid support lengths of the exact discrete one-field solution, and the best."""
    th, G = m.ring(T)
    valid = []
    for n in range(1, T):
        y, d = m.discrete_field(T, alpha, n)
        if d["lam"] > 0 and d["min_on"] > 0 and d["max_off_drive"] <= 1e-12:
            F = m.drive(G, alpha, 0.0, y[:, None])
            valid.append(dict(n=n, halfwidth=n * 180.0 / T, lam=d["lam"], gap=d["gap"],
                              max_off_drive=d["max_off_drive"], residual=m.proj_residual(y[:, None], F),
                              f=-d["lam"] ** 2, amplitude=float(y.max())))
    best = max(valid, key=lambda v: v["lam"]) if valid else None
    return dict(valid=valid, best=best)


def part_a():
    items = [(T, a, s) for T in TS for a in ALPHAS for s in SEEDS]
    runs = pool_map(one_unit, items)
    table = []
    for T in TS:
        for a in ALPHAS:
            rs = [r for r in runs if r["T"] == T and r["alpha"] == a]
            ref = discrete_reference(T, float(a))
            hw = np.array([r["halfwidth"] for r in rs if r["resolved"]])
            l2 = np.array([r["l2_rel_vs_continuum"] for r in rs if r["resolved"]])
            amp = np.array([r["amplitude"] for r in rs if r["resolved"]])
            fbest = ref["best"]["f"] if ref["best"] else np.nan
            table.append(dict(
                T=T, alpha=float(a), iso_psi_deg=rs[0]["iso_psi_deg"], iso_amplitude=rs[0]["iso_amplitude"],
                iso_power=rs[0]["iso_power"], n_converged=sum(r["converged"] for r in rs), n_seeds=len(rs),
                n_resolved=len(hw), max_residual=max(r["residual"] for r in rs),
                halfwidth_median=float(np.median(hw)) if hw.size else np.nan,
                halfwidth_min=float(hw.min()) if hw.size else np.nan, halfwidth_max=float(hw.max()) if hw.size else np.nan,
                halfwidth_minus_iso_max_abs=float(np.abs(hw - rs[0]["iso_psi_deg"]).max()) if hw.size else np.nan,
                amplitude_median=float(np.median(amp)) if amp.size else np.nan,
                amplitude_rel_err_max=float(np.abs(amp / rs[0]["iso_amplitude"] - 1).max()) if amp.size else np.nan,
                l2_rel_median=float(np.median(l2)) if l2.size else np.nan,
                l2_rel_max=float(l2.max()) if l2.size else np.nan,
                f_learned_minus_discrete_best_max=float(max(r["f"] for r in rs) - fbest),
                f_learned_minus_discrete_best_min=float(min(r["f"] for r in rs) - fbest),
                discrete_valid_halfwidths=[v["halfwidth"] for v in ref["valid"]],
                discrete_best_halfwidth=ref["best"]["halfwidth"] if ref["best"] else np.nan,
                discrete_best_residual=ref["best"]["residual"] if ref["best"] else np.nan,
                discrete_best_gap=ref["best"]["gap"] if ref["best"] else np.nan,
                discrete_best_max_off_drive=ref["best"]["max_off_drive"] if ref["best"] else np.nan,
                learned_halfwidths=[r["halfwidth"] for r in rs]))
    # curve for the figure: continuum psi(alpha) on a fine alpha grid
    af = np.linspace(0, 0.99, 100)
    curve = dict(alpha=af, psi_deg=[np.degrees(m.psi_of_alpha(a)) for a in af],
                 amplitude=[m.isolated_field(a)["amplitude"] for a in af],
                 power=[m.isolated_field(a)["power"] for a in af])
    # example fields for the figure (T = 120, seed 0): learned and continuum at alpha in {0.3, 0.5, 0.8}
    ex = {}
    th, G = m.ring(120)
    for a in (0.3, 0.5, 0.8):
        r = m.solve(G, a, 0.0, m.preference_init(120, 1, 0)[0])
        y = r["Y"][:, 0]
        c = m.describe(r["Y"], a)["centre"][0]
        ex[f"{a:g}"] = dict(theta_deg=np.degrees(th), learned=y,
                            continuum=m.isolated_field_values(th, a, np.radians(c)), centre_deg=c)
    return runs, table, curve, ex


# ----------------------------------------------------------------------------- (B) ramps
def ramp_net(N, B, seed, lateral_p=0.5):
    """Seeded (mulberry32 stream 4) excitatory network: Aff ~ U[0.2, 1] (N x B), lateral conductances
    w_ij ~ U[0, 0.6] with probability lateral_p (symmetric, zero diagonal), tilts ~ U[0.1, 0.8]."""
    r = m.rng(seed, 4)
    Aff = np.array([[0.2 + 0.8 * r.random() for _ in range(B)] for _ in range(N)])
    Wl = np.zeros((N, N))
    for i in range(N):
        for j in range(i + 1, N):
            if r.random() < lateral_p:
                Wl[i, j] = Wl[j, i] = 0.6 * r.random()
            else:
                r.random()
    tilt = np.array([0.1 + 0.7 * r.random() for _ in range(N)])
    return Wl, Aff, tilt


def monotone_stats(U):
    dU = np.diff(U, axis=0)
    return dict(max_decrease=float(max(0.0, -dU.min())), max_increase=float(max(0.0, dU.max())),
                n_units_rise_and_fall=int(((dU > 1e-9).any(0) & (dU < -1e-9).any(0)).sum()))


def random_check(seed):
    """One random network (N in 2..8, B in 2..5) and one random non-decreasing path of 200 points."""
    r = np.random.default_rng([seed, 7])
    N, B = int(r.integers(2, 9)), int(r.integers(2, 6))
    Aff = r.uniform(0, 1, (N, B)) * (r.random((N, B)) < 0.7)
    Aff[np.arange(N), r.integers(0, B, N)] += 0.1           # every unit grounded through some input
    Wl = np.triu(r.uniform(0, 1, (N, N)) * (r.random((N, N)) < 0.5), 1)
    Wl = Wl + Wl.T
    tilt = r.uniform(-0.5, 1.0, N)
    steps = r.exponential(1.0, (199, B)) * (r.random((199, B)) < 0.6)
    path = np.vstack([r.uniform(-2, 0, B), np.zeros((199, B))])
    path[1:] = path[0] + np.cumsum(steps, 0) * (3.0 / max(1e-9, np.cumsum(steps, 0)[-1].max()))
    U, info = m.conductance_equilibrium(Wl, Aff, tilt, path)
    st = monotone_stats(U)
    # independent solver: hebb.onsite soft rectifier, V = klo/2 (u - t)_-^2 (convex), linear-free inputs
    net = o.Net(A=Aff, t=r.uniform(-0.5, 1.0, N), klo=50.0, khi=0.0, W=Wl.copy())
    Uo = o.equilibrate(net, path, tol=1e-12)
    st_o = monotone_stats(Uo)
    return dict(seed=seed, N=N, B=B, residual=info["residual"], max_decrease=st["max_decrease"],
                onsite_max_decrease=st_o["max_decrease"], max_increase=st["max_increase"])


def part_b():
    N, B = 6, 2
    Wl, Aff, tilt = ramp_net(N, B, 0)
    s = np.linspace(-1.0, 2.0, 301)
    path = np.stack([s, s], 1)                          # every input rises together
    Up, ip = m.conductance_equilibrium(Wl, Aff, tilt, path)
    thr = np.linspace(0, 2 * np.pi, 361)
    ringG = np.stack([np.cos(thr), np.sin(thr)], 1)
    Ur, ir = m.conductance_equilibrium(Wl, Aff, tilt, ringG)
    knees = [float(s[np.argmax(Up[:, i] > 1e-9)]) if (Up[:, i] > 1e-9).any() else None for i in range(N)]
    rnd = pool_map(random_check, list(range(400)))
    # inhibitory counterexample: K = [[1, k], [k, 1]] (positive definite, not an M-matrix)
    K = np.array([[1.0, 0.9], [0.9, 1.0]])
    Aff2 = np.array([[1.0, 1.0], [0.3, 0.3]])
    tilt2 = np.array([0.5, 0.0])
    Ui, ii = m.lateral_equilibrium(K, Aff2, tilt2, path)
    return dict(
        network=dict(N=N, B=B, Wl=Wl, Aff=Aff, tilt=tilt, seed=0, stream=4),
        path_s=s, path_responses=Up.T, path_residual=ip["residual"], path_stats=monotone_stats(Up), knees_s=knees,
        ring_theta_deg=np.degrees(thr), ring_responses=Ur.T, ring_residual=ir["residual"], ring_stats=monotone_stats(Ur),
        ring_peak_deg=[float(np.degrees(thr[np.argmax(Ur[:, i])])) for i in range(N)],
        random_check=dict(n_networks=len(rnd), max_decrease=max(x["max_decrease"] for x in rnd),
                          onsite_max_decrease=max(x["onsite_max_decrease"] for x in rnd),
                          max_residual=max(x["residual"] for x in rnd),
                          min_total_rise=min(x["max_increase"] for x in rnd)),
        inhibitory=dict(K=K, Aff=Aff2, tilt=tilt2, responses=Ui.T, residual=ii["residual"], stats=monotone_stats(Ui)))


def main():
    runs, table, curve, ex = part_a()
    ramps = part_b()
    meta = dict(
        script="hebb/beyond/onefield.py",
        description="(A) one-neuron response fit on the Cartesian ring vs the continuum isolated field of C3 "
                    "and the exact discrete one-field solution; (B) C6 ramps in a hard-rectifier conductance "
                    "network, with a randomised monotonicity check, the ring counter-check and an inhibitory "
                    "counterexample.",
        config=dict(alphas=ALPHAS, T=TS, solver="model.solve, method apg, tol 1e-9 (drive units), cap 1e5",
                    init="preference start, N = 1", halfwidth="n_support * 180 / T degrees",
                    l2="||y - y_cont||/||y_cont|| with y_cont the continuum field centred at the learned field's "
                       "circular mean, sampled on the same grid",
                    ramp_path="g(s) = (s, s), s in [-1, 2] (301 points)", ring="g = (cos t, sin t), 361 points",
                    random_check="400 networks (numpy default_rng([seed, 7])), 200-point non-decreasing paths; "
                                 "cross-check hebb.onsite.equilibrate with klo = 50, khi = 0 (soft rectifier)"),
        seeds=dict(part_a=SEEDS, part_b_network="mulberry32 stream 4, seed 0", random_check="0..399"),
        fields=dict(
            table="per (T, alpha): continuum psi (deg), amplitude, power; learned half-width median/min/max over "
                  "seeds (deg), max |half-width - psi|, amplitude rel. error max, L2 rel. error median/max, "
                  "objective learned minus exact discrete best (min/max over seeds), all KKT-valid discrete "
                  "support half-widths, n_converged of n_seeds",
            runs="every run: T, alpha, seed, converged, residual, iters, f, halfwidth, amplitude, power, centre (deg)",
            curve="continuum psi(alpha) (deg), amplitude c (1 - cos psi), power lambda on a fine alpha grid",
            examples="T = 120, seed 0: learned field and continuum field at alpha 0.3, 0.5, 0.8 (theta in deg)",
            ramps="network (Wl lateral, Aff feedforward, tilt thresholds); path_responses[i][k] = u_i(s_k) along "
                  "g = (s, s); ring_responses[i][k] = u_i(theta_k); *_stats: max decrease, max increase, number "
                  "of units that both rise and fall (tolerance 1e-9); knees_s: first s with u_i > 1e-9; "
                  "random_check: max decrease over 400 random networks/paths for the exact solver and for "
                  "hebb.onsite; inhibitory: a two-unit network with positive (inhibitory) coupling 0.9 whose "
                  "second unit falls along the same path"),
    )
    dump("onefield", meta, dict(table=table, runs=[{k: v for k, v in r.items() if k not in ("iso_power",)} for r in runs],
                                curve=curve, examples=ex, ramps=ramps))
    for row in table:
        print(f"T={row['T']} a={row['alpha']:.2f} psi={row['iso_psi_deg']:.2f} hw={row['halfwidth_median']:.2f} "
              f"[{row['halfwidth_min']:.2f},{row['halfwidth_max']:.2f}] amp_err={row['amplitude_rel_err_max']:.3g} "
              f"l2={row['l2_rel_max']:.3g} conv={row['n_converged']}/{row['n_seeds']} "
              f"df=[{row['f_learned_minus_discrete_best_min']:.2g},{row['f_learned_minus_discrete_best_max']:.2g}] "
              f"disc={row['discrete_valid_halfwidths']}")
    print("ramp path", ramps["path_stats"], "ring", ramps["ring_stats"], "random", ramps["random_check"],
          "inhib", ramps["inhibitory"]["stats"])


if __name__ == "__main__":
    main()
