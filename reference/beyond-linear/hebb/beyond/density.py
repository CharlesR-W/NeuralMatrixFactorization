"""Optional section: who gets the neurons under a non-uniform stimulus density?

Stimuli on the ring with a von Mises density p(theta) ∝ exp(c cos theta) at three concentrations c. The
training measure is weighted consistently: every mean over stimuli becomes a p-weighted mean on a uniform
grid of T angles, w_t = p(theta_t) / sum_s p(theta_s), so
    <y, z> = sum_t w_t y_t z_t,   A = G G^T - alpha 1 1^T applied in that inner product,
and the fields y_a(theta) are read on the same uniform angular grid. Solved by the substitution
yhat = sqrt(T w) * y (non-negativity is preserved), which turns the weighted problem into the uniform one
with G -> diag(sqrt(T w)) G and the constant vector 1 -> d = sqrt(T w); the solver is model.solve's
accelerated projected gradient with the same restart rule and the step 1 / (1 + |alpha| + 3 mu) (the
quadratic part's curvature is at most 1 + alpha here instead of 0.5 + alpha).

Readouts per run (conventions of model.describe applied to y on the uniform grid; the live floor uses the
uniform-ring isolated power, as documented): centres, half-widths (deg), covered probability mass
(sum of w over covered angles) and covered arc (fraction of angles). Relationships tested across all
resolved units of all seeds: log half-width against log p(centre), and log local centre spacing (gap
between neighbouring centres) against log p at the gap's midpoint; least-squares slope and R^2.

Run: uv run python -m hebb.beyond.density   -> site/data/beyond/density.json
"""
import hebb.beyond  # noqa: F401

import math
import time

import numpy as np

from hebb.beyond import model as m
from hebb.beyond.common import dump, pool_map

T = 240
ALPHA = 0.5
N = 12
KAPPAS = (0.3, 1.0)
CONC = (0.5, 1.0, 2.0)
SEEDS = tuple(range(10))
MAX_ITER = 100000


def weights(c):
    th = 2 * np.pi * np.arange(T) / T
    p = np.exp(c * np.cos(th))
    return th, p / p.sum()


def _eval_w(Gh, d, alpha, kappa, Yh):
    Tn = len(Gh)
    W = Yh.T @ Gh / Tn
    mh = d @ Yh / Tn
    M = Yh.T @ Yh / Tn
    dg = np.diag(M)
    f = float(-2 * ((W ** 2).sum() - alpha * (mh ** 2).sum()) + (1 - kappa) * (dg ** 2).sum() + kappa * (M ** 2).sum())
    F = Gh @ W.T - alpha * np.outer(d, mh) - Yh @ m.M_kappa(M, kappa)
    return f, F, M


def step_w(alpha, kappa, M):
    dg = np.diag(M)
    mu = (1 - kappa) * dg.max() + kappa * np.abs(M).sum(1).max()
    return 1.0 / (1.0 + abs(alpha) + 3.0 * mu)


def solve_w(Gh, d, alpha, kappa, Y0, tol=m.RES_TOL, max_iter=MAX_ITER):
    """model.solve (method apg) for the weighted problem in the variable yhat."""
    Y = m._proj(np.array(Y0, float))
    Yprev = Y.copy()
    s = 1.0
    it = 0
    while True:
        s_new = (1 + math.sqrt(1 + 4 * s * s)) / 2
        beta = (s - 1) / s_new
        X = m._proj(Y + beta * (Y - Yprev)) if beta > 0 else Y
        f, F, M = _eval_w(Gh, d, alpha, kappa, X)
        res = m.proj_residual(X, F)
        if res < tol or it >= max_iter:
            break
        Ynew = m._proj(X + step_w(alpha, kappa, M) * F)
        if float((F * (Ynew - Y)).sum()) < 0:
            s_new = 1.0
        Yprev, Y, s = Y, Ynew, s_new
        it += 1
    return dict(Y=X, f=f, residual=res, converged=bool(res < tol), iters=it)


def run(args):
    c, kappa, seed = args
    th, w = weights(c)
    _, G = m.ring(T)
    d = np.sqrt(T * w)
    Gh = d[:, None] * G
    # the preference start of the pilot, expressed in yhat
    Y0 = m.preference_init(T, N, seed)[0] * d[:, None]
    r = solve_w(Gh, d, ALPHA, kappa, Y0)
    Y = r["Y"] / d[:, None]                       # fields on the uniform angular grid
    desc = m.describe(Y, ALPHA)
    # describe's power is the uniform mean; liveness with the weighted power instead
    Pw = (w[:, None] * Y ** 2).sum(0)
    peak = Y.max()
    cov = Y.max(1) > m.COVER_REL * peak if peak > 0 else np.zeros(T, bool)
    res = desc["resolved"]
    cen = desc["centre"][res]
    hw = desc["halfwidth"][res]
    p_dens = w * T / (2 * np.pi)                  # probability density per radian at the grid angles
    pc = np.interp(np.radians(cen), th, p_dens, period=2 * np.pi)
    cs = np.sort(cen)
    gaps, mids = np.array([]), np.array([])
    if cs.size >= 2:
        nxt = np.r_[cs[1:], cs[0] + 360.0]
        gaps = nxt - cs
        mids = ((cs + nxt) / 2) % 360
    pg = np.interp(np.radians(mids), th, p_dens, period=2 * np.pi) if mids.size else np.array([])
    return dict(c=c, kappa=kappa, seed=seed, converged=r["converged"], residual=r["residual"], iters=r["iters"],
                f=r["f"], n_live=int(desc["n_live"]), n_resolved=int(res.sum()), n_multi=int(desc["n_multilobed"]),
                covered_mass=float(w[cov].sum()), covered_arc=float(cov.mean()),
                centres=cen, halfwidths=hw, p_at_centre=pc, gaps=gaps, p_at_gap=pg,
                power_weighted_min=float(Pw.min()), Y=Y if seed == 0 else None)


def fit(x, y):
    """Least-squares slope, intercept and R^2 of log y on log x."""
    ok = (x > 0) & (y > 0)
    if ok.sum() < 3:
        return dict(slope=np.nan, intercept=np.nan, r2=np.nan, n=int(ok.sum()))
    lx, ly = np.log(x[ok]), np.log(y[ok])
    A = np.stack([lx, np.ones_like(lx)], 1)
    coef, *_ = np.linalg.lstsq(A, ly, rcond=None)
    pred = A @ coef
    r2 = 1 - ((ly - pred) ** 2).sum() / max(((ly - ly.mean()) ** 2).sum(), 1e-300)
    return dict(slope=float(coef[0]), intercept=float(coef[1]), r2=float(r2), n=int(ok.sum()))


def uniform_check(kappa=0.3, seed=0):
    """c = 0 must reproduce the uniform problem: weighted solver vs model.solve from the same start."""
    th, w = weights(0.0)
    _, G = m.ring(T)
    d = np.sqrt(T * w)
    Y0 = m.preference_init(T, N, seed)[0]
    a = solve_w(d[:, None] * G, d, ALPHA, kappa, Y0 * d[:, None])
    b = m.solve(G, ALPHA, kappa, Y0)
    return dict(kappa=kappa, seed=seed, f_weighted=a["f"], f_uniform=b["f"], f_diff=abs(a["f"] - b["f"]),
                Y_max_abs_diff=float(np.abs(a["Y"] / d[:, None] - b["Y"]).max()),
                both_converged=bool(a["converged"] and b["converged"]))


def main():
    t0 = time.time()
    ucheck = uniform_check()
    print("uniform check", ucheck)
    items = [(c, k, s) for c in CONC for k in KAPPAS for s in SEEDS]
    runs = pool_map(run, items)
    print(f"{len(runs)} runs in {time.time() - t0:.0f} s; cap exits {sum(not r['converged'] for r in runs)}")
    summary, examples = [], {}
    for c in CONC:
        th, w = weights(c)
        for k in KAPPAS:
            rs = [r for r in runs if r["c"] == c and r["kappa"] == k]
            conv = [r for r in rs if r["converged"]]
            cat = lambda key: np.concatenate([r[key] for r in conv]) if conv else np.array([])
            hwf = fit(cat("p_at_centre"), cat("halfwidths"))
            gpf = fit(cat("p_at_gap"), cat("gaps"))
            summary.append(dict(
                c=c, kappa=k, n_seeds=len(rs), n_converged=len(conv), density_max_over_min=float(w.max() / w.min()),
                n_all_resolved=sum(r["n_resolved"] == N for r in conv), n_dead_units=sum(N - r["n_live"] for r in conv),
                covered_mass=[float(np.median([r["covered_mass"] for r in conv])),
                              float(min(r["covered_mass"] for r in conv)), float(max(r["covered_mass"] for r in conv))],
                covered_arc=[float(np.median([r["covered_arc"] for r in conv])),
                             float(min(r["covered_arc"] for r in conv)), float(max(r["covered_arc"] for r in conv))],
                halfwidth_vs_density=hwf, spacing_vs_density=gpf,
                halfwidth_range=[float(cat("halfwidths").min()), float(cat("halfwidths").max())] if conv else [np.nan] * 2,
                # centres per unit angle in 6 bins (each 60 deg, centred on 0, 60, ...) vs the probability mass
                centre_fraction_per_bin=np.histogram((cat("centres") + 30) % 360, bins=6, range=(0, 360))[0]
                / max(1, cat("centres").size),
                mass_per_bin=[float(w[((np.degrees(th) + 30) % 360 >= 60 * b) & ((np.degrees(th) + 30) % 360 < 60 * (b + 1))].sum())
                              for b in range(6)]))
            ex = next((r for r in rs if r["seed"] == 0), None)
            if ex is not None:
                examples[f"{c:g}/{k:g}"] = dict(Y=ex["Y"].T, centres=ex["centres"], halfwidths=ex["halfwidths"],
                                                 converged=ex["converged"], residual=ex["residual"])
    th, _ = weights(1.0)
    dens = {f"{c:g}": weights(c)[1] * T / (2 * np.pi) for c in CONC}
    meta = dict(
        script="hebb/beyond/density.py",
        description="Response fit under a von Mises stimulus density (weighted training measure, fields on a "
                    "uniform angular grid): coverage, field width and centre spacing against local density.",
        config=dict(T=T, alpha=ALPHA, N=N, kappas=KAPPAS, concentrations=CONC, max_iter=MAX_ITER, tol=m.RES_TOL,
                    init="preference start (model.preference_init, mulberry32 stream 1), in yhat = sqrt(T w) y",
                    solver="weighted APG, step 1/(1 + alpha + 3 mu), same restart and residual rule as model.solve",
                    live="model.describe (uniform-mean power vs uniform-ring isolated power; documented approximation)",
                    covered=f"max_a y_a(theta) > {m.COVER_REL} max y; covered mass = sum of w over covered angles"),
        seeds=dict(runs=SEEDS),
        fields=dict(
            theta_deg="uniform grid angles (deg)",
            density="per concentration: probability density per radian at theta_deg",
            summary="per (c, kappa): counts, covered probability mass and covered arc [median, min, max], log-log "
                    "fits (slope, intercept, R^2, n) of half-width vs density at the centre and of neighbouring "
                    "centre gap vs density at the gap midpoint, half-width range, fraction of centres and "
                    "probability mass in six 60-degree bins centred on 0, 60, ..., 300 deg",
            runs="per run: c, kappa, seed, converged, residual, iterations, f, live / resolved / multi-peaked counts, "
                 "covered mass and arc, centres (deg), half-widths (deg), density at centres",
            examples="seed 0 per 'c/kappa': fields Y[a][t] on theta_deg",
            uniform_check="c = 0: weighted solver against model.solve from the same start (objective and max "
                          "|Y| difference; different step rules, so agreement is to the solver tolerance)"),
    )
    keep = ("c", "kappa", "seed", "converged", "residual", "iters", "f", "n_live", "n_resolved", "n_multi",
            "covered_mass", "covered_arc", "centres", "halfwidths", "p_at_centre")
    dump("density", meta, dict(theta_deg=np.degrees(th), density=dens, summary=summary, uniform_check=ucheck,
                               runs=[{k: r[k] for k in keep} for r in runs], examples=examples))
    for s in summary:
        print(f"c={s['c']} k={s['kappa']} conv={s['n_converged']} allres={s['n_all_resolved']} dead={s['n_dead_units']} "
              f"mass={s['covered_mass']} arc={s['covered_arc']} hw~p^{s['halfwidth_vs_density']['slope']:.3f} "
              f"(R2 {s['halfwidth_vs_density']['r2']:.2f}) gap~p^{s['spacing_vs_density']['slope']:.3f} "
              f"(R2 {s['spacing_vs_density']['r2']:.2f}) hw range {s['halfwidth_range']} "
              f"centres/bin {np.round(s['centre_fraction_per_bin'], 3)} mass/bin {np.round(s['mass_per_bin'], 3)}")


if __name__ == "__main__":
    main()
