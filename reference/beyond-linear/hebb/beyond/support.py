"""C1 on the converged pilot solutions: each live unit is a non-negative top eigenvector of the
similarity the others leave unexplained, restricted to its support.

For every live unit of every converged pilot run (population.pilot_items(), re-solved deterministically):
stationarity residual on the support |R_a y_a - <y_a,y_a> y_a|, largest off-support drive max (R_a y_a)
(KKT requires <= 0), top eigenvalue of R_a on the support minus the unit's power (second-order necessary
condition: >= 0 is impossible beyond rounding if P is the top; > 0 means a saddle), the eigen-gap, and the
cosine between y_a and the top eigenvector (eigenspace when tied within 1e-9). Worst cases are reported per
(kappa, init) and overall, with the run that attains them. For the page: the crowded preset's solution in
full, with the residual similarity of one chosen unit.

Run: uv run python -m hebb.beyond.support   -> site/data/beyond/support.json
"""
import hebb.beyond  # noqa: F401

import time

import numpy as np

from hebb.beyond import model as m
from hebb.beyond import population as pop
from hebb.beyond.common import dump, pool_map
from hebb.beyond.presets import CROWDED

TIE = 1e-9


def check_run(args):
    rec = pop.run_unit(tuple(args) + (True,))
    if not rec["converged"]:
        return dict(rec={k: v for k, v in rec.items() if k != "Y"}, units=[])
    T, alpha, N, kappa = rec["T"], rec["alpha"], rec["N"], rec["kappa"]
    th, G = m.ring(T)
    Y = rec["Y"]
    d = m.describe(Y, alpha)
    units = []
    for a in np.nonzero(d["live"])[0]:
        sc = m.support_check(G, alpha, kappa, Y, a, tie_tol=TIE)
        sc["unit"] = int(a)
        sc["resolved"] = bool(d["resolved"][a])
        sc["lobes"] = int(d["lobes"][a])
        sc["peaks"] = int(d["peaks"][a])
        units.append(sc)
    return dict(rec={k: v for k, v in rec.items() if k != "Y"}, units=units)


STATS = ("stat_on", "off_drive_max", "top_minus_power", "gap", "cosine")


def worst(results, sel=lambda r: True):
    """Worst case of each diagnostic over the selected runs (and where it occurs)."""
    out = dict(n_runs=0, n_units=0, n_tied=0, n_saddle=0, n_off_positive=0, saddles=[])
    best = {"stat_on": (-1, None), "off_drive_max": (-np.inf, None), "top_minus_power": (-np.inf, None),
            "gap": (np.inf, None), "cosine": (np.inf, None)}
    for res in results:
        r = res["rec"]
        if not res["units"] or not sel(r):
            continue
        out["n_runs"] += 1
        for u in res["units"]:
            out["n_units"] += 1
            out["n_tied"] += u["tied"] > 1
            out["n_saddle"] += u["top_minus_power"] > 1e-8
            out["n_off_positive"] += u["off_drive_max"] > 1e-9
            where = dict(T=r["T"], alpha=r["alpha"], N=r["N"], kappa=r["kappa"], init=r["init"], seed=r["seed"],
                         unit=u["unit"], power=u["power"], n_support=u["n_support"])
            if u["top_minus_power"] > 1e-8:
                out["saddles"].append(dict(where, top_minus_power=u["top_minus_power"], cosine=u["cosine"],
                                           lobes=u["lobes"], peaks=u["peaks"], run_f=r["f"]))
            for k in ("stat_on", "off_drive_max", "top_minus_power"):
                if u[k] > best[k][0]:
                    best[k] = (u[k], where)
            for k in ("gap", "cosine"):
                if u[k] < best[k][0]:
                    best[k] = (u[k], where)
    for k, (v, w) in best.items():
        out[f"worst_{k}"] = v
        out[f"worst_{k}_at"] = w
    return out


def distribution(results, key, sel=lambda r: True):
    v = np.array([u[key] for res in results if sel(res["rec"]) for u in res["units"]])
    return dict(q=[0, 0.5, 0.9, 0.99, 1.0], values=np.quantile(v, [0, 0.5, 0.9, 0.99, 1.0]) if v.size else [])


def page_example():
    """The crowded preset (seed 0, preference start) in full, and unit 0's residual similarity."""
    T, alpha, N, kappa = CROWDED["T"], CROWDED["alpha"], CROWDED["N"], CROWDED["kappa"]
    th, G = m.ring(T)
    r = m.solve(G, alpha, kappa, m.preference_init(T, N, 0)[0])
    Y = r["Y"]
    d = m.describe(Y, alpha)
    a = 0
    R = m.residual_similarity(G, alpha, kappa, Y, a)
    y = Y[:, a]
    S = y > m.SUPPORT_REL * y.max()
    lam, V = np.linalg.eigh(R[np.ix_(S, S)])
    v = V[:, -1] * np.sign(V[:, -1].sum())
    vfull = np.zeros(T)
    vfull[S] = v * np.linalg.norm(y[S])
    sc = m.support_check(G, alpha, kappa, Y, a)
    return dict(T=T, alpha=alpha, N=N, kappa=kappa, seed=0, init="pref", converged=r["converged"],
                residual=r["residual"], theta_deg=np.degrees(th), Y=Y.T, unit=a, R=R, support=S.astype(int),
                top_eigvec_scaled=vfull, drive_Ry=R @ y, power=float(y @ y / T), restricted_eigs_top5=lam[::-1][:5],
                check=sc, centres=d["centre"], halfwidths=d["halfwidth"])


def main():
    t0 = time.time()
    results = pool_map(check_run, pop.pilot_items())
    print(f"{len(results)} runs in {time.time() - t0:.0f} s")
    by = {}
    for k in pop.KAPPAS:
        for i in pop.INITS:
            by[f"{k:g}/{i}"] = worst(results, lambda r, k=k, i=i: r["kappa"] == k and r["init"] == i)
    overall = worst(results)
    dists = {key: distribution(results, key) for key in STATS}
    ex = page_example()
    meta = dict(
        script="hebb/beyond/support.py",
        description="Numerical check of C1 (a necessary condition at a local minimum) on every live unit of "
                    "every converged pilot run, worst cases reported; and one crowded solution in full.",
        config=dict(pilot="population.pilot_items() (same seeds and solver)", tie_tol=TIE,
                    support=f"y > {m.SUPPORT_REL} max(y)", saddle="top restricted eigenvalue - power > 1e-8",
                    off_positive="largest off-support drive > 1e-9", example=CROWDED),
        seeds=dict(pilot=pop.SEEDS, example=0),
        fields=dict(
            overall="worst cases over all converged runs: largest on-support stationarity residual |R y - P y| "
                    "(drive units), largest off-support drive, largest (top eigenvalue - power), smallest eigen-gap "
                    "lambda_1 - lambda_2 on the support, smallest cosine with the top eigenvector/eigenspace, and "
                    "where each occurs; counts of units, tied top eigenvalues, saddles, positive outside drive; "
                    "saddles = every unit whose top restricted eigenvalue exceeds its power by > 1e-8 (a converged "
                    "stationary point that is not a local minimum), with its run, lobes, peaks and the run's f",
            by_kappa_init="the same per 'kappa/init'",
            distributions="quantiles (0, 0.5, 0.9, 0.99, 1) of each diagnostic over all live units",
            example="crowded preset solution: Y[a][t] (unit a, angle theta_deg[t]); unit `unit`'s residual similarity "
                    "R (T x T, R[t][s]), support indicator, top eigenvector of R on the support scaled to |y|, "
                    "drive R y (its off-support entries are the outside drive), power, top-5 restricted eigenvalues"),
    )
    dump("support", meta, dict(overall=overall, by_kappa_init=by, distributions=dists, example=ex))
    print("overall", {k: v for k, v in overall.items() if not k.endswith("_at")})
    for k, v in by.items():
        print(k, {kk: (f"{vv:.2e}" if isinstance(vv, float) else vv) for kk, vv in v.items() if not kk.endswith("_at")})
    print("worst at", {k: v for k, v in overall.items() if k.endswith("_at")})
    print("example check", ex["check"])


if __name__ == "__main__":
    main()
