"""V3 / C4: what a population does. The decision pilot.

Pilot table: kappa in {0, 0.1, 0.3, 1}, alpha in {0.3, 0.5, 0.8}, N in {4, 6, 12}, preference and dense
starts (W2), 10 paired seeds (the same initial state for every kappa), T in {120, 240}. Every record of
V3 with the conventions of W4 as amended by X1 (model.describe). References: the exact discrete one-field
solution and prepared disjoint multi-field solutions (stationary for every kappa, strict local minima when
each field's top restricted eigenvalue is simple and its outside drive strictly negative; W3). Crowding:
half-width against N at fixed alpha for kappa in {0.3, 1}. Preset candidates are ranked and printed; the
choice is made in docs/findings_beyond.md, not here.

Run: uv run python -m hebb.beyond.population   -> site/data/beyond/population.json
"""
import hebb.beyond  # noqa: F401

import time

import numpy as np

from hebb.beyond import model as m
from hebb.beyond.common import dump, pool_map

KAPPAS = (0.0, 0.1, 0.3, 1.0)
ALPHAS = (0.3, 0.5, 0.8)
NS = (4, 6, 12)
INITS = ("pref", "dense")
SEEDS = tuple(range(10))
TS = (120, 240)
CROWD_NS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24)
CROWD_KAPPAS = (0.3, 1.0)
CROWD_T = 240
MAX_ITER = 100000


def run_unit(args):
    """One pilot run; returns the record and (optionally) Y."""
    T, alpha, N, kappa, init, seed = args[:6]
    keep_Y = len(args) > 6 and args[6]
    th, G = m.ring(T)
    Y0 = m.init_state(init, T, N, seed)
    t0 = time.time()
    r = m.solve(G, alpha, kappa, Y0, max_iter=MAX_ITER)
    d = m.describe(r["Y"], alpha)
    iso = m.isolated_field(alpha)
    psi_deg = np.degrees(iso["psi"])
    hw = d["halfwidth"][d["resolved"]]
    # how far each resolved unit's centre moved from its initial circular mean (degrees)
    c0 = np.degrees(np.angle((Y0 * np.exp(1j * th)[:, None]).mean(0))) % 360
    shift = np.abs((d["centre"] - c0 + 180) % 360 - 180)[d["resolved"]]
    # supplementary (proposed, NOT the predeclared convention): a unit is "interval-resolved" if it is
    # live, its centre is resolved and its support is one circular interval, whatever its number of
    # local maxima (flat-topped / horned fields at kappa = 1 count). Half-width as in W4.
    ivl = d["live"] & np.isfinite(d["centre"]) & (d["lobes"] == 1)
    S = r["Y"] > m.SUPPORT_REL * r["Y"].max(0, keepdims=True)
    hw_ivl = S.sum(0)[ivl] * d["step_deg"] / 2
    c_ivl = np.sort(d["centre"][ivl])
    g_ivl = np.diff(np.r_[c_ivl, c_ivl[0] + 360.0]) if c_ivl.size >= 2 else np.array([])
    cv_ivl = float(g_ivl.std() / g_ivl.mean()) if g_ivl.size else np.nan
    rec = dict(T=T, alpha=alpha, N=N, kappa=kappa, init=init, seed=seed,
               f=r["f"], residual=r["residual"], converged=r["converged"], cap_hit=r["cap_hit"], iters=r["iters"],
               n_restart=r["n_restart"], n_increase=r["n_increase"], secs=time.time() - t0,
               n_live=d["n_live"], n_resolved=d["n_resolved"], n_multilobed=d["n_multilobed"], inactive=d["inactive"],
               gaps=np.sort(d["gaps"]), gap_cv=d["gap_cv"], evenly_spaced=d["evenly_spaced"],
               covered=d["covered_fraction"], hw_median=d["halfwidth_median"], hw_min=d["halfwidth_min"],
               hw_max=d["halfwidth_max"], n_narrower=int((hw < psi_deg - d["step_deg"]).sum()),
               narrower=bool(hw.size and np.median(hw) < psi_deg - d["step_deg"]),
               support_on_margin_min=float(np.nanmin(d["support_on_margin"][d["live"]])) if d["n_live"] else np.nan,
               support_off_max=float(np.nanmax(d["support_off_max"][d["live"]])) if d["n_live"] else np.nan,
               power_min=float(d["power"].min()), power_max=float(d["power"].max()),
               shift_median=float(np.median(shift)) if shift.size else np.nan,
               shift_max=float(shift.max()) if shift.size else np.nan,
               n_ivl=int(ivl.sum()), ivl_gap_cv=cv_ivl,
               ivl_evenly=bool(ivl.sum() == N and N >= 2 and cv_ivl < m.EVEN_CV),
               ivl_hw_median=float(np.median(hw_ivl)) if hw_ivl.size else np.nan)
    if keep_Y:
        rec["Y"] = r["Y"]
    return rec


def pilot_items():
    return [(T, a, N, k, i, s) for T in TS for a in ALPHAS for N in NS for k in KAPPAS for i in INITS for s in SEEDS]


def initial_rayleigh():
    """Per (T, alpha, N) and start: Rayleigh quotient <y, A y>/<y, y> of every unit of the 10 seeds'
    initial states, summarised as [min, median, max] and the number of units with a negative quotient."""
    out = {}
    for T in TS:
        th, G = m.ring(T)
        for a in ALPHAS:
            for N in NS:
                rq = dict(dense=[], pref=[])
                for s in SEEDS:
                    rq["dense"] += list(m.rayleigh(G, a, m.dense_init(T, N, s)))
                    rq["pref"] += list(m.rayleigh(G, a, m.preference_init(T, N, s)[0]))
                out[f"{T}/{a:g}/{N}"] = {k: dict(min_med_max=[float(np.min(v)), float(np.median(v)), float(np.max(v))],
                                                 n_negative=int(np.sum(np.array(v) < 0)), n_units=len(v))
                                         for k, v in rq.items()}
    return out


def summarize(recs):
    """Aggregate over seeds per (T, alpha, N, kappa, init)."""
    keys = sorted({(r["T"], r["alpha"], r["N"], r["kappa"], r["init"]) for r in recs})
    rows = []
    for k in keys:
        rs = [r for r in recs if (r["T"], r["alpha"], r["N"], r["kappa"], r["init"]) == k]
        conv = [r for r in rs if r["converged"]]

        def med(name, src=conv):
            v = np.array([r[name] for r in src], float)
            v = v[np.isfinite(v)]
            return [float(np.median(v)), float(v.min()), float(v.max())] if v.size else [np.nan] * 3
        rows.append(dict(
            T=k[0], alpha=k[1], N=k[2], kappa=k[3], init=k[4], n_seeds=len(rs), n_converged=len(conv),
            n_cap=sum(r["cap_hit"] for r in rs),
            n_evenly=sum(r["evenly_spaced"] for r in conv),
            n_full_cover=sum(r["covered"] == 1.0 for r in conv),
            n_all_live=sum(r["n_live"] == r["N"] for r in conv),
            n_all_resolved=sum(r["n_resolved"] == r["N"] for r in conv),
            n_inactive=sum(r["inactive"] for r in conv),
            n_narrower=sum(r["narrower"] for r in conv),
            n_any_multilobed=sum(r["n_multilobed"] > 0 for r in conv),
            covered=med("covered"), gap_cv=med("gap_cv"), n_live=med("n_live"), n_resolved=med("n_resolved"),
            hw_median=med("hw_median"), f=med("f"), iters=med("iters", rs),
            shift_median=med("shift_median"), shift_max=med("shift_max"),
            n_dead_units=int(sum(r["N"] - r["n_live"] for r in conv)),
            n_ivl_evenly=sum(r["ivl_evenly"] for r in conv), ivl_hw_median=med("ivl_hw_median"),
            max_gap=[
                float(np.median([r["gaps"].max() for r in conv if r["gaps"].size])) if any(r["gaps"].size for r in conv) else np.nan]))
    return rows


# ----------------------------------------------------------------------------- references
def reference_one_field():
    out = []
    for T in TS:
        th, G = m.ring(T)
        for a in ALPHAS:
            y, d = m.best_discrete_field(T, a)
            Y = y[:, None]
            res = {f"{k:g}": m.proj_residual(Y, m.drive(G, a, k, Y)) for k in KAPPAS}
            out.append(dict(T=T, alpha=a, n_support=d["n"], halfwidth=d["n"] * 180 / T, lam=d["lam"], gap=d["gap"],
                            max_off_drive=d["max_off_drive"], residual_by_kappa=res, f=m.objective(G, a, 0.0, Y),
                            iso_psi_deg=float(np.degrees(m.psi_of_alpha(a))), iso_power=m.isolated_field(a)["power"]))
    return out


def prepared_disjoint(T, alpha, starts):
    """Disjoint copies of the best discrete field with supports starting at `starts` (grid indices)."""
    y, d = m.best_discrete_field(T, alpha)
    Y = np.stack([np.roll(y, s) for s in starts], 1)
    return Y, d


def strict_local_min_test(G, alpha, kappa, Y, n_dir=200, eps=1e-4, seed=0):
    """Feasible random perturbations: min over directions of [f(Y + eps D) - f(Y)] / eps^2 (D >= 0 off the
    supports, arbitrary on them, |D|_F = 1). Positive -> no descent direction found at this scale."""
    r = np.random.default_rng([seed, 11])
    f0 = m.objective(G, alpha, kappa, Y)
    worst = np.inf
    S = Y > 0
    for _ in range(n_dir):
        D = r.standard_normal(Y.shape)
        D[~S] = np.abs(D[~S]) * (r.random((~S).sum()) < 0.05)
        D /= np.linalg.norm(D)
        worst = min(worst, (m.objective(G, alpha, kappa, np.maximum(Y + eps * D, 0)) - f0) / eps ** 2)
    return float(worst)


def reference_disjoint():
    """Prepared disjoint multi-field solutions: stationary for every kappa (overlaps vanish), with gaps."""
    cases = []
    for T in TS:
        th, G = m.ring(T)
        for a, N in ((0.8, 3), (0.8, 4), (0.5, 3)):
            y, d = m.best_discrete_field(T, a)
            n = d["n"]
            free = T - N * n
            if free < 0:
                continue
            # uneven placement: the free room is split into gaps in proportion 1 : 2 : ... : N after the
            # fields (floors; the rounding remainder goes to the last gap), so the supports never overlap
            w = np.arange(1, N + 1)
            gaps = [int(free * wj / w.sum()) for wj in w]
            starts, pos = [], 0
            for g_ in gaps:
                starts.append(pos)
                pos += n + g_
            assert pos <= T
            Y, _ = prepared_disjoint(T, a, starts)
            M = Y.T @ Y / T
            rec = dict(T=T, alpha=a, N=N, n_support=n, starts=starts,
                       max_overlap=float(np.abs(M - np.diag(np.diag(M))).max()), by_kappa={})
            for k in KAPPAS:
                F = m.drive(G, a, k, Y)
                desc = m.describe(Y, a)
                sc = [m.support_check(G, a, k, Y, j) for j in range(N)]
                res = m.proj_residual(Y, F)
                rec["by_kappa"][f"{k:g}"] = dict(
                    residual=res, f=m.objective(G, a, k, Y),
                    uncovered_fraction=1 - desc["covered_fraction"], covered_fraction=desc["covered_fraction"],
                    gap_cv=desc["gap_cv"], gaps=np.sort(desc["gaps"]),
                    min_gap_eig=min(s["gap"] for s in sc), max_top_minus_power=max(abs(s["top_minus_power"]) for s in sc),
                    max_off_drive=max(s["off_drive_max"] for s in sc),
                    # W3: stationary, supports disjoint, every field's top restricted eigenvalue simple and
                    # its outside drive strictly negative
                    strict_local_min=bool(res < 1e-12 and rec["max_overlap"] == 0.0
                                          and min(s["gap"] for s in sc) > 0
                                          and max(s["off_drive_max"] for s in sc) < 0),
                    perturb_min_curv=strict_local_min_test(G, a, k, Y),
                    resolve_from_here=m.solve(G, a, k, Y)["iters"])
            cases.append(rec)
    return cases


# ----------------------------------------------------------------------------- crowding
def crowd_items():
    return [(CROWD_T, a, N, k, "pref", s) for a in ALPHAS for N in CROWD_NS for k in CROWD_KAPPAS + (0.0,) for s in SEEDS]


def crowd_summary(recs):
    out = []
    for a in ALPHAS:
        psi = float(np.degrees(m.psi_of_alpha(a)))
        for k in CROWD_KAPPAS + (0.0,):
            for N in CROWD_NS:
                rs = [r for r in recs if r["alpha"] == a and r["kappa"] == k and r["N"] == N and r["converged"]]
                hw = np.array([r["hw_median"] for r in rs if np.isfinite(r["hw_median"])])
                hmin = np.array([r["hw_min"] for r in rs if np.isfinite(r["hw_min"])])
                hmax = np.array([r["hw_max"] for r in rs if np.isfinite(r["hw_max"])])
                out.append(dict(alpha=a, kappa=k, N=N, iso_psi_deg=psi, n_converged=len(rs),
                                n_all_resolved=sum(r["n_resolved"] == N for r in rs),
                                n_evenly=sum(r["evenly_spaced"] for r in rs),
                                n_narrower=sum(r["narrower"] for r in rs),
                                hw_median=float(np.median(hw)) if hw.size else np.nan,
                                hw_seed_range=[float(hw.min()), float(hw.max())] if hw.size else [np.nan, np.nan],
                                hw_unit_range=[float(hmin.min()), float(hmax.max())] if hw.size else [np.nan, np.nan],
                                n_dead_units=int(sum(r["N"] - r["n_live"] for r in rs)),
                                n_any_multipeak=sum(r["n_multilobed"] > 0 for r in rs),
                                n_ivl_evenly=sum(r["ivl_evenly"] for r in rs),
                                ivl_hw_median=float(np.nanmedian([r["ivl_hw_median"] for r in rs]))
                                if any(np.isfinite(r["ivl_hw_median"]) for r in rs) else np.nan,
                                n_live_median=float(np.median([r["n_live"] for r in rs])) if rs else np.nan,
                                covered_median=float(np.median([r["covered"] for r in rs])) if rs else np.nan,
                                f_median=float(np.median([r["f"] for r in rs])) if rs else np.nan))
    return out


# ----------------------------------------------------------------------------- attraction (kappa < 0)
ATTRACT = dict(T=120, alpha=0.5, Ns=(4, 6), kappas=(-0.1,), inits=("pref", "dense"))


def attraction_check():
    """kappa < 0 (not on the page's slider). Derived: for -1/(N-1) < kappa < 0 the global minimum is
    f* = -N lambda^2 / (1 + kappa (N - 1)), attained by N identical copies of a best one-field solution
    scaled by 1/sqrt(1 + kappa (N - 1)). Empirical: what the solver reaches from the pilot's starts."""
    T, a = ATTRACT["T"], ATTRACT["alpha"]
    th, G = m.ring(T)
    y, d = m.best_discrete_field(T, a)
    out = []
    for N in ATTRACT["Ns"]:
        for k in ATTRACT["kappas"]:
            f_star = -N * d["lam"] ** 2 / (1 + k * (N - 1))
            for init in ATTRACT["inits"]:
                for s in SEEDS:
                    r = m.solve(G, a, k, m.init_state(init, T, N, s), max_iter=MAX_ITER)
                    Y = r["Y"]
                    dd = m.describe(Y, a)
                    # distinct fields: cluster columns whose max-abs difference is below 1e-6 of max Y
                    reps = []
                    for j in range(N):
                        if not any(np.abs(Y[:, j] - Y[:, i]).max() <= 1e-6 * Y.max() for i in reps):
                            reps.append(j)
                    out.append(dict(N=N, kappa=k, init=init, seed=s, converged=r["converged"], f=r["f"],
                                    f_star=f_star, f_minus_f_star=r["f"] - f_star, n_distinct=len(reps),
                                    n_live=dd["n_live"], covered=dd["covered_fraction"]))
    return out


# ----------------------------------------------------------------------------- preset candidates
def preset_candidates(rows):
    """Crowded: kappa > 0 evenly spaced and fully covered in most seeds while kappa = 0 (same starts) is not.
    Sparse: N * 2 psi < 360 deg, and with kappa > 0 the coverage stays below 1 in most seeds (gaps persist)."""
    crowded, sparse = [], []
    for T in TS:
        for a in ALPHAS:
            psi = float(np.degrees(m.psi_of_alpha(a)))
            for N in NS:
                for init in INITS:
                    sel = {r["kappa"]: r for r in rows if (r["T"], r["alpha"], r["N"], r["init"]) == (T, a, N, init)}
                    z = sel[0.0]
                    for k in (0.1, 0.3, 1.0):
                        c = sel[k]
                        entry = dict(T=T, alpha=a, N=N, init=init, kappa=k, total_width_deg=2 * psi * N,
                                     evenly=c["n_evenly"], full_cover=c["n_full_cover"], converged=c["n_converged"],
                                     kappa0_evenly=z["n_evenly"], kappa0_full_cover=z["n_full_cover"],
                                     covered_median=c["covered"][0], kappa0_covered_median=z["covered"][0],
                                     gap_cv_median=c["gap_cv"][0], kappa0_gap_cv_median=z["gap_cv"][0],
                                     n_narrower=c["n_narrower"], multilobed=c["n_any_multilobed"])
                        if 2 * psi * N > 360:
                            entry["score"] = (c["n_evenly"] + c["n_full_cover"]) - (z["n_evenly"] + z["n_full_cover"])
                            crowded.append(entry)
                        else:
                            entry["score"] = c["n_converged"] - c["n_full_cover"]
                            sparse.append(entry)
    crowded.sort(key=lambda e: -e["score"])
    sparse.sort(key=lambda e: -e["score"])
    return dict(crowded=crowded[:12], sparse=sparse[:12])


COLUMNS = ["T", "alpha", "N", "kappa", "init", "seed", "f", "residual", "converged", "cap_hit", "iters", "n_live",
           "n_resolved", "n_multilobed", "inactive", "gap_cv", "evenly_spaced", "covered", "hw_median", "narrower",
           "support_on_margin_min", "support_off_max", "power_min", "shift_max", "ivl_evenly", "gaps"]


def columnar(rows):
    """List of dicts with the same keys -> {columns, rows} (keeps the JSON small)."""
    cols = list(rows[0].keys()) if rows else []
    return dict(columns=cols, rows=[[_cell(r[c]) for c in cols] for r in rows])


def _cell(v):
    """Compact record cells: booleans as 0/1, gaps to 0.1 deg."""
    if isinstance(v, (bool, np.bool_)):
        return int(v)
    if isinstance(v, np.ndarray):
        return np.round(v, 1)
    return v


def main():
    t0 = time.time()
    recs = pool_map(run_unit, pilot_items())
    print(f"pilot: {len(recs)} runs in {time.time() - t0:.0f} s; cap exits {sum(r['cap_hit'] for r in recs)}")
    rows = summarize(recs)
    t1 = time.time()
    crecs = pool_map(run_unit, crowd_items())
    print(f"crowding: {len(crecs)} runs in {time.time() - t1:.0f} s; cap exits {sum(r['cap_hit'] for r in crecs)}")
    crowd = crowd_summary(crecs)
    ref1 = reference_one_field()
    refd = reference_disjoint()
    cands = preset_candidates(rows)
    ray = initial_rayleigh()
    attract = attraction_check()
    meta = dict(
        script="hebb/beyond/population.py",
        description="Decision pilot for the population section: f_kappa minimised by model.solve (apg) from "
                    "paired preference and dense starts; every V3 record per run; aggregated table; references; "
                    "crowding; ranked preset candidates (the choice is argued in docs/findings_beyond.md).",
        config=dict(kappas=KAPPAS, alphas=ALPHAS, Ns=NS, inits=INITS, T=TS, max_iter=MAX_ITER,
                    tol=m.RES_TOL, solver="model.solve method apg (accelerated projected gradient with gradient "
                    "restart, step 1/(0.5 + alpha + 3 mu))",
                    conventions=dict(support=f"y > {m.SUPPORT_REL} max(y)", live=f"power > {m.LIVE_REL} max power and > "
                                     f"{m.LIVE_ISO} isolated power", cover=f"max_a Y[t,a] > {m.COVER_REL} max Y",
                                     resolved="live, circular resultant >= 1e-3 mean, support one circular interval, "
                                              "one local maximum (ties within 1e-9 max)",
                                     evenly=f"all N resolved and gap CV < {m.EVEN_CV}",
                                     narrower="median resolved half-width < psi(alpha) - 360/T deg",
                                     halfwidth="n_support * 180 / T deg"),
                    init=dict(pref="0.4 [cos(theta - phi_a) - 0.3]_+ (1 + 0.2 u), mulberry32 stream 1",
                              dense="0.5 u i.i.d., mulberry32 stream 2"),
                    crowding=dict(T=CROWD_T, Ns=CROWD_NS, kappas=CROWD_KAPPAS + (0.0,), init="pref"),
                    attraction=ATTRACT,
                    supplementary_interval_convention="PROPOSED after seeing the data, not predeclared: "
                    "'interval-resolved' = live, resolved centre, support one circular interval, any number of local "
                    "maxima; ivl_* fields use it. All verdicts use the predeclared convention."),
        seeds=dict(pilot=SEEDS, crowding=SEEDS, paired="the same initial state for every kappa (and alpha)"),
        fields=dict(
            columns="names of the entries of each row of records",
            records="one row per run (columns as named): config, objective f, projected residual (drive units), "
                    "converged, cap_hit, iterations, live / resolved / multi-peaked-or-multi-lobed counts, inactive, "
                    "centre-gap CV, evenly_spaced, covered fraction, median resolved half-width (deg), narrower, "
                    "support margin (min on-support y / max y over live units), largest sub-threshold value / max y, "
                    "smallest unit power, largest centre shift of a resolved unit from its initial circular mean "
                    "(deg; meaningful for the preference start), supplementary interval-resolved evenly (see "
                    "config), sorted centre gaps of resolved units (deg, 0.1). Booleans are 0/1. The JSON keeps a "
                    "subset of each run's readouts (size); population.run_unit regenerates all of them.",
            table="{columns, rows}; per (T, alpha, N, kappa, init): counts over seeds (converged, cap exits, evenly spaced, fully "
                  "covered, all live, all resolved, inactive, narrower, any multi-lobed) and [median, min, max] "
                  "over converged seeds of covered fraction, gap CV, n_live, n_resolved, half-width median, f, "
                  "iterations, centre shift median/max; total dead (not live) units over converged seeds; supplementary "
                  "interval-resolved evenly count and half-width; max_gap = median over seeds of the largest centre "
                  "gap (deg)",
            crowding="{columns, rows}; per (alpha, kappa, N) at T = 240, preference start: half-width median over seeds of the "
                     "per-run median, its seed range and the unit range, counts evenly / all resolved / narrower / any "
                     "multi-peaked unit, dead units, supplementary interval-resolved evenly count and half-width",
            reference_one_field="exact discrete one-field solution: support, half-width, eigenvalue, eigen-gap, "
                                "largest off-support drive, projected residual for every kappa",
            reference_disjoint="prepared disjoint multi-field solutions: overlap, and per kappa the residual, "
                               "objective, uncovered fraction, gaps, smallest eigen-gap, largest off-support drive, "
                               "strict-local-minimum test (stationary to 1e-12, supports disjoint, simple top eigenvalue and "
                               "negative outside drive), the "
                               "smallest second difference of f over 200 random feasible directions (eps 1e-4), and "
                               "solver iterations when restarted from the prepared solution",
            preset_candidates="ranked crowded (N 2 psi > 360 deg) and sparse (N 2 psi <= 360 deg) candidates with "
                              "the counts that justify them",
            initial_rayleigh="per 'T/alpha/N' and start: [min, median, max] over the 10 seeds' units of the "
                             "initial Rayleigh quotient <y, A y>/<y, y>, and the number of units with a negative one",
            attraction="kappa = -0.1 runs (not on the slider): f, the derived global minimum f* = -N lambda^2/(1 + "
                       "kappa (N-1)), number of distinct fields (columns equal to 1e-6 of max Y), live, covered"),
    )
    data = dict(columns=COLUMNS, records=[[_cell(r[c]) for c in COLUMNS] for r in recs], table=columnar(rows),
                crowding=columnar(crowd), reference_one_field=ref1, reference_disjoint=refd, preset_candidates=cands,
                initial_rayleigh=ray, attraction=attract)
    dump("population", meta, data)
    print_table(rows)
    print("crowded candidates:")
    for e in cands["crowded"][:8]:
        print("  ", e)
    print("sparse candidates:")
    for e in cands["sparse"][:8]:
        print("  ", e)
    for c in crowd:
        print(f"crowd a={c['alpha']} k={c['kappa']} N={c['N']:2d} hw={c['hw_median']:.2f} {c['hw_unit_range']} "
              f"psi={c['iso_psi_deg']:.2f} even={c['n_evenly']} res={c['n_all_resolved']} narrower={c['n_narrower']} "
              f"live={c['n_live_median']} cov={c['covered_median']:.3f}")
    for N in ATTRACT["Ns"]:
        for i in ATTRACT["inits"]:
            rs = [x for x in attract if x["N"] == N and x["init"] == i]
            print(f"attract N={N} {i}: conv {sum(x['converged'] for x in rs)} distinct {[x['n_distinct'] for x in rs]} "
                  f"f-f* {[round(x['f_minus_f_star'], 6) for x in rs]}")
    for c in refd:
        print("disjoint", c["T"], c["alpha"], c["N"], c["starts"],
              {k: (f"{v['residual']:.1e}", round(v["uncovered_fraction"], 3), v["strict_local_min"],
                   round(v["perturb_min_curv"], 4)) for k, v in c["by_kappa"].items()})


def print_table(rows):
    for r in rows:
        print(f"T={r['T']} a={r['alpha']} N={r['N']:2d} k={r['kappa']:<4g} {r['init']:5s} conv={r['n_converged']:2d} "
              f"even={r['n_evenly']:2d} cover1={r['n_full_cover']:2d} alllive={r['n_all_live']:2d} "
              f"allres={r['n_all_resolved']:2d} narrow={r['n_narrower']:2d} multi={r['n_any_multilobed']:2d} "
              f"cov={r['covered'][0]:.3f} cv={r['gap_cv'][0]:.3f} hw={r['hw_median'][0]:.2f} "
              f"live={r['n_live'][0]:.0f} f={r['f'][0]:.5f} [{r['f'][1]:.5f},{r['f'][2]:.5f}] it={r['iters'][0]:.0f}")


if __name__ == "__main__":
    main()
