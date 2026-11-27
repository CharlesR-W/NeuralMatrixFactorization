"""V2.5 / W1 / C5 and the learning gate (V4 as replaced by W5 and amended by X2).

(i)   The algebraic identity (T/4) grad_Y f = Y M_kappa - A Y = row-wise grad_u E(u; g_t) at u = y_t, with
      W = <y g^T>, M = <y y^T>, b = alpha <y>; and two self-consistent non-minimisers (Y = 0 and identical
      units) with their objective values against the best offline fit.
(ii)  Frozen inference. "Measured" here means: the response of the frozen circuit (weights W, M, b of a
      converged fit on the T training angles) to a stimulus is the circuit's prediction. Targets: (a) the
      training responses themselves (reproduction); (b) for one cell, the continuum isolated field of C3; (c)
      for the population, an independent fit of the same model on a grid of 2T angles (independent start),
      aligned to the training fit by a rotation of its grid, a reflection and a relabelling chosen on the
      training angles only, and scored on the T withheld angles. Preferred angle: angle of W_a against the
      field's circular mean (an identity) and against the circular mean of the predicted tuning.
(iii) The learning gate, algorithm fixed in model.LEARN before the scored seeds: per seed self-consistent
      (fast residual < 1e-8 and weights equal to the moments of the final responses to 1e-6) and competitive
      (f <= f_best + 0.01 |f_best|, f_best = best of 20 preference-start offline fits), the geometry criterion
      of X2, and the per-kappa cross-tabulation. Variations of the rates, if any, run on tuning seeds only.

Run: uv run python -m hebb.beyond.circuit   -> site/data/beyond/circuit.json
"""
import hebb.beyond  # noqa: F401

import time

import numpy as np
from scipy.optimize import linear_sum_assignment

from hebb.beyond import model as m
from hebb.beyond.common import dump, pool_map
from hebb.beyond.presets import CROWDED

SCORED_SEEDS = tuple(range(10))
TUNING_SEEDS = tuple(range(100, 110))
MULTISTART = tuple(range(20))
FINE_SEED = 1000            # independent start of the fine-grid fit
# Variations of the rates (W5: at most two, tuning seeds only). Added AFTER the scored gate failed at
# kappa = 1 (6/10 seeds hit the 5000-iteration cap with self-consistency error 2-4e-6 while their objective
# was within 1e-8 of f_best, i.e. slow rather than wrong): the same algorithm with all rates x2 and x3
# (eta_W < eta_M kept). Reported as variations, never as the gate.
VARIATIONS = [dict(eta_W=0.2, eta_M=0.6, eta_b=0.6), dict(eta_W=0.3, eta_M=0.9, eta_b=0.9)]
# Diagnostic (not the gate): the scored seeds that hit the cap, rerun with the predeclared rates and a
# 20000-iteration cap, to tell slow convergence from a stall.
EXTENDED_CAP = 20000


# ----------------------------------------------------------------------------- (i)
def identity_checks():
    out = []
    rng = np.random.default_rng(0)
    for T, N, kappa, alpha in ((40, 3, 0.0, 0.5), (60, 5, 0.3, 0.3), (120, 12, 1.0, 0.8), (90, 4, -0.2, 0.5)):
        th, G = m.ring(T)
        Y = rng.random((T, N)) * (rng.random((T, N)) < 0.6)
        W, M, b = m.weights_from(G, alpha, Y)
        g = m.grad(G, alpha, kappa, Y)
        rowgrad = Y @ m.M_kappa(M, kappa) - (G @ W.T - b[None, :])
        dense = Y @ m.M_kappa(M, kappa) - m.A_matrix(G, alpha) @ Y
        # finite differences on 10 entries
        h, fd_err = 1e-6, 0.0
        for _ in range(10):
            t, a = rng.integers(T), rng.integers(N)
            E = np.zeros_like(Y)
            E[t, a] = h
            fd = (m.objective(G, alpha, kappa, Y + E) - m.objective(G, alpha, kappa, Y - E)) / (2 * h)
            fd_err = max(fd_err, abs(fd - g[t, a]) / max(1.0, abs(g[t, a])))
        out.append(dict(T=T, N=N, kappa=kappa, alpha=alpha,
                        rowgrad_vs_scaled_grad=float(np.abs(T / 4 * g - rowgrad).max()),
                        dense_A_vs_scaled_grad=float(np.abs(T / 4 * g - dense).max()), fd_rel_err=fd_err))
    return out


def offline_best(T, alpha, N, kappa, seeds=MULTISTART):
    th, G = m.ring(T)
    runs = []
    for s in seeds:
        r = m.solve(G, alpha, kappa, m.preference_init(T, N, s)[0])
        runs.append((r["f"], s, r))
    conv = [x for x in runs if x[2]["converged"]]
    f, s, r = min(conv, key=lambda x: x[0])
    d = m.describe(r["Y"], alpha)
    return dict(f_best=f, seed=s, Y=r["Y"], n_converged=len(conv), fs=[x[0] for x in runs],
                covered=d["covered_fraction"], gap_cv=d["gap_cv"], n_live=d["n_live"], n_resolved=d["n_resolved"],
                evenly=d["evenly_spaced"])


def non_minimisers(T, alpha, N, kappas, best):
    th, G = m.ring(T)
    y, dd = m.best_discrete_field(T, alpha)
    out = {}
    for k in kappas:
        Z = np.zeros((T, N))
        Wz, Mz, bz = m.weights_from(G, alpha, Z)
        Uz, iz = m.infer(Wz, Mz, bz, k, G)
        Yi = np.tile(y[:, None] / np.sqrt(1 + k * (N - 1)), (1, N))
        Wi, Mi, bi = m.weights_from(G, alpha, Yi)
        Ui, ii = m.infer(Wi, Mi, bi, k, G)
        Mk = m.M_kappa(Mi, k)
        ev = np.linalg.eigvalsh(Mk)
        out[f"{k:g}"] = dict(
            zero=dict(f=m.objective(G, alpha, k, Z), residual=m.proj_residual(Z, m.drive(G, alpha, k, Z)),
                      inferred_max=float(np.abs(Uz).max()), dead_units=iz["dead"]),
            identical=dict(f=m.objective(G, alpha, k, Yi), f_formula=-N * dd["lam"] ** 2 / (1 + k * (N - 1)),
                           residual=m.proj_residual(Yi, m.drive(G, alpha, k, Yi)),
                           inferred_minus_Y_max=float(np.abs(Ui - Yi).max()),
                           inferred_sum_minus_Y_sum_max=float(np.abs(Ui.sum(1) - Yi.sum(1)).max()),
                           M_kappa_eigs_min_max=[float(ev.min()), float(ev.max())],
                           inference_residual=ii["residual"],
                           # at kappa = 0 the units are independent, so N copies of the best field ARE a
                           # global minimum (f = -N lambda^2); they are a non-minimiser only for kappa > 0
                           is_global_minimum=bool(k == 0)),
            f_best=best[k]["f_best"] if k in best else None)
    return out


# ----------------------------------------------------------------------------- (ii)
def circ_mean_deg(Y, th):
    z = (Y * np.exp(1j * th)[:, None]).sum(0)
    return np.degrees(np.angle(z)) % 360


def align(Yc, Yf):
    """Rotation s (fine grid steps), reflection r and permutation of the fine fit's units that best match
    the coarse fit at the training angles (fine index 2t). Returns the transformed fine fit."""
    T = len(Yc)
    Tf = len(Yf)
    best = None
    idx = np.arange(Tf)
    for r in (1, -1):
        for s in range(Tf):
            Yt = Yf[(r * idx + s) % Tf]
            C = ((Yc[:, :, None] - Yt[::2][:, None, :]) ** 2).sum(0)
            ri, ci = linear_sum_assignment(C)
            cost = C[ri, ci].sum()
            if best is None or cost < best[0]:
                best = (cost, r, s, ci)
    cost, r, s, ci = best
    return Yf[(r * idx + s) % Tf][:, ci], dict(cost=float(cost), reflect=r, shift=s, perm=ci.tolist())


def frozen_population(T, alpha, N, kappa, seed=0):
    th, G = m.ring(T)
    r = m.solve(G, alpha, kappa, m.preference_init(T, N, seed)[0])
    Y = r["Y"]
    d = m.describe(Y, alpha)
    W, M, b = m.weights_from(G, alpha, Y)
    Mk = m.M_kappa(M, kappa)
    live = d["live"]
    ev = np.linalg.eigvalsh(Mk[np.ix_(live, live)])
    U, iu = m.infer(W, M, b, kappa, G)
    thf, Gf = m.ring(2 * T)
    P, ip = m.infer(W, M, b, kappa, Gf)
    rf = m.solve(Gf, alpha, kappa, m.preference_init(2 * T, N, FINE_SEED)[0])
    Yf, al = align(Y, rf["Y"])
    held = np.arange(1, 2 * T, 2)
    train = np.arange(0, 2 * T, 2)
    nrm = np.linalg.norm(Yf[held])
    out = dict(T=T, alpha=alpha, N=N, kappa=kappa, seed=seed, fit_converged=r["converged"], fit_residual=r["residual"],
               fit_f=r["f"], n_live=d["n_live"], n_resolved=d["n_resolved"],
               M_kappa_pd=bool(ev.min() > 0), M_kappa_cond=float(ev.max() / ev.min()) if ev.min() > 0 else np.inf,
               M_kappa_eig_min=float(ev.min()),
               train_reproduction_max_abs=float(np.abs(U - Y).max()), train_inference_residual=iu["residual"],
               heldout_inference_residual=ip["residual"], prediction_on_training_angles_max_abs=float(np.abs(P[train] - Y).max()),
               fine_fit_converged=rf["converged"], fine_fit_residual=rf["residual"], fine_fit_f=rf["f"],
               fine_fit_n_live=m.describe(rf["Y"], alpha)["n_live"], alignment=al,
               heldout_max_abs=float(np.abs(P[held] - Yf[held]).max()),
               heldout_rel_l2=float(np.linalg.norm(P[held] - Yf[held]) / nrm) if nrm > 0 else np.nan,
               training_angles_fine_vs_coarse_max_abs=float(np.abs(Yf[train] - Y).max()),
               peak_response=float(Y.max()),
               pref_angle_W=np.degrees(np.arctan2(W[:, 1], W[:, 0])) % 360,
               pref_angle_field=circ_mean_deg(Y, th), pref_angle_prediction=circ_mean_deg(P, thf),
               pref_angle_fine_fit=circ_mean_deg(Yf, thf))
    dW = np.abs(((out["pref_angle_W"] - out["pref_angle_field"] + 180) % 360) - 180)
    dP = np.abs(((out["pref_angle_W"] - out["pref_angle_prediction"] + 180) % 360) - 180)
    out["pref_W_vs_field_max_deg"] = float(dW[live].max())
    out["pref_W_vs_prediction_max_deg"] = float(dP[live].max())
    out["curves"] = dict(theta_deg=np.degrees(thf), prediction=P.T, fine_fit=Yf.T, train_theta_deg=np.degrees(th), fit=Y.T)
    return out


def frozen_one_cell(T, alpha, seed=0, n_fine=3600):
    th, G = m.ring(T)
    r = m.solve(G, alpha, 0.0, m.preference_init(T, 1, seed)[0])
    Y = r["Y"]
    W, M, b = m.weights_from(G, alpha, Y)
    thf = 2 * np.pi * np.arange(n_fine) / n_fine
    Gf = np.stack([np.cos(thf), np.sin(thf)], 1)
    P, ip = m.infer(W, M, b, 0.0, Gf)
    centre = np.radians(circ_mean_deg(Y, th)[0])           # training angles only
    ref = m.isolated_field_values(thf, alpha, centre)
    held = (np.arange(n_fine) % (n_fine // T)) != 0       # fine angles that are not training angles
    iso = m.isolated_field(alpha)
    return dict(T=T, alpha=alpha, converged=r["converged"], residual=r["residual"], n_fine=n_fine,
                heldout_max_abs=float(np.abs(P[held, 0] - ref[held]).max()),
                heldout_rel_l2=float(np.linalg.norm(P[held, 0] - ref[held]) / np.linalg.norm(ref[held])),
                peak=float(ref.max()), predicted_cutoff_cos=float(b[0] / np.linalg.norm(W[0])),
                iso_cutoff_cos=float(np.cos(iso["psi"])),
                predicted_halfwidth_deg=float(np.degrees(np.arccos(min(1.0, b[0] / np.linalg.norm(W[0]))))),
                iso_psi_deg=float(np.degrees(iso["psi"])),
                train_reproduction_max_abs=float(np.abs(m.infer(W, M, b, 0.0, G)[0] - Y).max()),
                pref_W_deg=float(np.degrees(np.arctan2(W[0, 1], W[0, 0])) % 360),
                pref_field_deg=float(np.degrees(centre) % 360))


# ----------------------------------------------------------------------------- (iii)
def gate_unit(args):
    T, alpha, N, kappa, seed, rates, ref = args
    th, G = m.ring(T)
    t0 = time.time()
    L = m.learn(G, alpha, kappa, N, seed, trace_every=0, **rates)
    d = m.describe(L["U"], alpha)
    comp = L["f"] <= ref["f_best"] + 0.01 * abs(ref["f_best"])
    geom = bool(d["n_live"] == N and d["n_resolved"] == N and abs(d["covered_fraction"] - ref["covered"]) <= 0.02
                and np.isfinite(d["gap_cv"]) and np.isfinite(ref["gap_cv"]) and abs(d["gap_cv"] - ref["gap_cv"]) <= 0.05)
    return dict(seed=seed, kappa=kappa, rates=rates, outer=L["outer"], sc_err=L["sc_err"], fast_residual=L["fast_residual"],
                self_consistent=L["self_consistent"], f=L["f"], f_best=ref["f_best"],
                f_gap_rel=(L["f"] - ref["f_best"]) / abs(ref["f_best"]), competitive=bool(comp), geometry=geom,
                n_live=d["n_live"], n_resolved=d["n_resolved"], covered=d["covered_fraction"], gap_cv=d["gap_cv"],
                gaps=np.sort(d["gaps"]), hw_median=d["halfwidth_median"], secs=time.time() - t0,
                infer_sweeps_last=L["infer_sweeps_last"])


def crosstab(rows):
    ct = {"sc&comp": 0, "sc&!comp": 0, "!sc&comp": 0, "!sc&!comp": 0}
    for r in rows:
        ct[("sc" if r["self_consistent"] else "!sc") + "&" + ("comp" if r["competitive"] else "!comp")] += 1
    return ct


def verdict(rows):
    """W5 sentence by which outcome holds in >= 8 of the 10 scored seeds; X2: 'comparable tilings' needs the
    same seeds to be self-consistent, competitive and geometric. W5 names no sentence for 'competitive but not
    self-consistent'; that case (and every other failure) is stated in the narrower observed terms (X2)."""
    n = len(rows)
    n_both_geom = sum(r["self_consistent"] and r["competitive"] and r["geometry"] for r in rows)
    n_sc = sum(r["self_consistent"] for r in rows)
    n_comp = sum(r["competitive"] for r in rows)
    n_both = sum(r["self_consistent"] and r["competitive"] for r in rows)
    n_cap = sum(r["outer"] >= m.LEARN["max_outer"] for r in rows)
    if n_both_geom >= 8:
        return "local rules reach comparable tilings", n_both_geom
    if n_sc >= 8:
        gaps = [r["f_gap_rel"] for r in rows if r["self_consistent"]]
        return (f"local rules converge (self-consistent in {n_sc}/{n}); comparable tilings in {n_both_geom}/{n} "
                f"(self-consistent and competitive in {n_both}/{n}); median objective gap {100 * np.median(gaps):.2f}% "
                f"of |f_best|"), n_both_geom
    if n_comp >= 8:
        return (f"not shown to converge under the predeclared protocol: self-consistent in only {n_sc}/{n} "
                f"({n_cap} hit the {m.LEARN['max_outer']}-iteration cap), although competitive in {n_comp}/{n} "
                f"and comparable tilings in {n_both_geom}/{n}"), n_both_geom
    return "not found to converge here", n_both_geom


def learning_trace(T, alpha, N, kappa, seed, snaps=(0, 5, 20, 50, 100, 200, 400)):
    th, G = m.ring(T)
    W, M, b = m.learning_start(N, seed)
    p = m.LEARN
    out = []
    k = 0
    while True:
        U, info = m.infer(W, M, b, kappa, G, tol=p["infer_tol"])
        Wm, Mm, bm = m.weights_from(G, alpha, U)
        if k in snaps:
            out.append(dict(outer=k, U=U.T, W=W, f=m.objective(G, alpha, kappa, U)))
        if k >= max(snaps):
            break
        W = (1 - p["eta_W"]) * W + p["eta_W"] * Wm
        M = (1 - p["eta_M"]) * M + p["eta_M"] * Mm
        b = (1 - p["eta_b"]) * b + p["eta_b"] * bm
        k += 1
    return out


def main():
    T, alpha, N = CROWDED["T"], CROWDED["alpha"], CROWDED["N"]
    kg = CROWDED["kappas_gate"]
    t0 = time.time()
    ident = identity_checks()
    best = {k: offline_best(T, alpha, N, k) for k in sorted(set(kg) | {0.0})}
    print(f"offline multistart done {time.time() - t0:.0f} s:",
          {k: (v["f_best"], v["n_converged"], v["covered"], v["gap_cv"], v["n_resolved"]) for k, v in best.items()})
    nonmin = non_minimisers(T, alpha, N, sorted(set(kg) | {0.0}), best)
    frozen = [frozen_population(T, alpha, N, k) for k in kg]
    one = [frozen_one_cell(T, a) for a in (0.3, 0.5, 0.8)]
    print(f"frozen done {time.time() - t0:.0f} s")
    refs = {k: {kk: best[k][kk] for kk in ("f_best", "covered", "gap_cv")} for k in kg}
    items = [(T, alpha, N, k, s, {}, refs[k]) for k in kg for s in SCORED_SEEDS]
    for v in VARIATIONS:
        items += [(T, alpha, N, k, s, v, refs[k]) for k in kg for s in TUNING_SEEDS]
    rows = pool_map(gate_unit, items)
    print(f"gate done {time.time() - t0:.0f} s")
    gate = {}
    for k in kg:
        rs = [r for r in rows if r["kappa"] == k and not r["rates"]]
        sent, n = verdict(rs)
        gate[f"{k:g}"] = dict(rows=rs, crosstab=crosstab(rs), n_geometry=sum(r["geometry"] for r in rs),
                              n_comparable=n, sentence=sent, passed=sent == "local rules reach comparable tilings",
                              offline_reference=refs[k],
                              offline_reference_n_resolved=best[k]["n_resolved"], offline_reference_n_live=best[k]["n_live"])
    variations = []
    for v in VARIATIONS:
        for k in kg:
            rs = [r for r in rows if r["kappa"] == k and r["rates"] == v]
            variations.append(dict(rates=v, kappa=k, seeds=TUNING_SEEDS, rows=rs, crosstab=crosstab(rs),
                                   n_geometry=sum(r["geometry"] for r in rs),
                                   n_comparable=sum(r["self_consistent"] and r["competitive"] and r["geometry"]
                                                    for r in rs)))
    ext_items = [(T, alpha, N, k, r["seed"], dict(max_outer=EXTENDED_CAP), refs[k]) for k in kg
                 for r in gate[f"{k:g}"]["rows"] if r["outer"] >= m.LEARN["max_outer"]]
    extended = pool_map(gate_unit, ext_items) if ext_items else []
    trace = learning_trace(T, alpha, N, kg[0], 0)
    meta = dict(
        script="hebb/beyond/circuit.py",
        description="Circuit reading of the response fit: algebraic identity, self-consistent non-minimisers, "
                    "frozen inference (reproduction, held-out angles against independent targets, preferred "
                    "angle), and the predeclared learning gate.",
        config=dict(preset=CROWDED, learn=m.LEARN, infer=dict(method="projected Gauss-Seidel from 0, units in order",
                    tol=m.INFER_TOL, dead=f"M_kappa[a,a] <= {m.DEAD_DIAG} -> u_a = 0"),
                    gate=dict(self_consistent="fast residual < 1e-8 and max|weights - moments(final U)| / max|moment| < 1e-6",
                              competitive="f <= f_best + 0.01 |f_best|, f_best best of 20 preference-start offline fits",
                              geometry="all N live and resolved, |covered - ref| <= 0.02, |gap CV - ref| <= 0.05 "
                                       "(ref = the best offline fit)",
                              pass_rule="'comparable tilings' iff >= 8/10 scored seeds self-consistent, competitive "
                                        "and geometry"),
                    variations=VARIATIONS, extended_cap=EXTENDED_CAP, fine_seed=FINE_SEED),
        seeds=dict(scored=SCORED_SEEDS, tuning=TUNING_SEEDS, multistart=MULTISTART, frozen_fit=0, fine_fit=FINE_SEED,
                   learning_start="mulberry32 stream 3"),
        fields=dict(
            identity="per random Y: max |(T/4) grad f - row-wise grad E| and against the dense-A formula (rounding), "
                     "finite-difference relative error of grad f",
            non_minimisers="per kappa: Y = 0 (objective, residual, inferred response, dead units) and identical units "
                           "y*/sqrt(1 + kappa (N-1)) (objective vs formula, residual, max |inferred - Y|, max |sum "
                           "inferred - sum Y|, eigenvalues of M_kappa; is_global_minimum true at kappa = 0 only), "
                           "against f_best",
            offline="per kappa: f_best, its seed, objectives of all 20 multistart fits, geometry of the best",
            frozen_population="per kappa: fit diagnostics, M_kappa definiteness and condition number over live units, "
                              "max |inferred - fit| at training angles, the fine fit and its alignment, held-out max "
                              "abs error and relative L2 of prediction vs aligned fine fit, preferred angles (deg) of W, "
                              "field, prediction, fine fit; curves (prediction and aligned fine fit on 2T angles)",
            frozen_one_cell="per alpha: prediction of the frozen one-cell circuit on 3600 angles vs the continuum C3 "
                            "field centred at the training circular mean, scored off the training grid; predicted vs "
                            "isolated cutoff",
            gate="per kappa: per-seed rows (outer iterations, self-consistency error, fast residual, f, relative "
                 "objective gap to f_best, competitive, geometry, readouts), the cross-tabulation, sentence, passed",
            variations="rate variations on tuning seeds (reported as variations, not as the gate): rows, "
                       "cross-tabulation, geometry and comparable counts",
            diagnostic_extended_cap="NOT the gate: scored seeds that hit the 5000 cap, rerun with the predeclared "
                                    "rates and a 20000 cap (same per-seed readouts)",
            learning_trace="kappa = first gate kappa, seed 0: responses U[a][t] and W at selected outer iterations"),
    )
    dump("circuit", meta, dict(identity=ident, non_minimisers=nonmin,
                               offline={f"{k:g}": {kk: v for kk, v in b.items() if kk != "Y"} for k, b in best.items()},
                               frozen_population=frozen, frozen_one_cell=one, gate=gate, variations=variations,
                               diagnostic_extended_cap=extended,
                               learning_trace=trace))
    print("identity", ident)
    print("nonmin", nonmin)
    for f in frozen:
        print("frozen", {k: v for k, v in f.items() if k not in ("curves", "pref_angle_W", "pref_angle_field",
                                                               "pref_angle_prediction", "pref_angle_fine_fit")})
    for o in one:
        print("one", o)
    for v in variations:
        print("variation", v["rates"], v["kappa"], v["crosstab"], "geom", v["n_geometry"], "comparable", v["n_comparable"],
              "outer", [r["outer"] for r in v["rows"]])
    for r in extended:
        print("extended", r["kappa"], r["seed"], r["outer"], r["sc_err"], r["self_consistent"], r["competitive"], r["geometry"])
    for k, g in gate.items():
        print("gate", k, g["crosstab"], g["n_geometry"], g["sentence"])
        for r in g["rows"]:
            print("   ", {kk: r[kk] for kk in ("seed", "outer", "sc_err", "fast_residual", "self_consistent", "f",
                                               "f_gap_rel", "competitive", "geometry", "n_live", "n_resolved",
                                               "covered", "gap_cv", "secs")})


if __name__ == "__main__":
    main()
