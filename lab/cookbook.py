"""The cookbook (MATH.md section 12): each known factorization solved by its textbook algorithm and by a
circuit (or a composition of circuit blocks), on one small dataset that also serves as the page's
picture. Writes compact results to lab/results/cookbook_<name>.json and the site fixtures to
site/data/cookbook/<name>.json (schema: site/data/cookbook/README.md).

    OPENBLAS_NUM_THREADS=1 uv run python lab/cookbook.py pca clustering nmf ica dynamics lstsq

Run sequentially; the slowest (dynamics: two 98-neuron whitening circuits per seed) takes about 7
minutes. Every criterion below was fixed before the corresponding final run; the exploratory runs
that chose datasets and rates are described in MATH.md 12 under "tuning".
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from nmf import circuit as c, cookbook as cb, theory

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "lab" / "results"
FIXTURES = ROOT / "site" / "data" / "cookbook"

CRITERIA = {
    "pca": "largest principal-angle sine between the circuit's filter rows F = M^-1 W and the top-2 PCA "
           "components < 1e-4 (learning residual < 1e-8)",
    "clustering": "adjusted Rand index of the hard assignment (largest response) >= 0.95 against the true "
                  "groups and against k-means",
    "nmf": "each of the 10 bars matched (Hungarian) to one neuron whose response correlates with the bar's "
           "presence at r >= 0.9",
    "ica": "after Hungarian matching, the smallest correlation of an output with its source >= 0.95 "
           "(signed correlation for nonnegative outputs, |r| for signed ones)",
    "dynamics": "(a) smallest canonical correlation between the circuit's 2 outputs and the reference CCA's "
                "top-2 past canonical variates >= 0.99; (b) in-sample R^2 of cos and sin of the orbit phase "
                "from the 2 outputs >= 0.9 each",
    "lstsq": "relative error of the regression weights against numpy.linalg.lstsq <= 1e-6, and of F'F "
             "against C^-1 <= 1e-6 (learning residual < 1e-10)",
}


# ----------------------------------------------------------------------------- utilities
def _r(a, nd=4):
    """Round for JSON (nested lists)."""
    if a is None:
        return None
    a = np.asarray(a, float)
    return np.round(a, nd).tolist()


def _git():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return None


def _ok(*rs):
    """The pass gate shared by every job: no block stopped because M lost positive definiteness or went
    non-finite. Runs that reach the step cap are not failures; their residual is recorded."""
    return all(r.reason not in ("M_not_pd", "nonfinite") for r in rs)


def _run_info(r):
    return dict(steps=int(r.steps), reason=r.reason, converged=bool(r.converged))


def _stats(v):
    v = np.asarray(v, float)
    return dict(min=float(v.min()), max=float(v.max()), all=[float(x) for x in v])


def _log_steps(n, m=30):
    s = np.unique(np.r_[0, np.round(np.logspace(0, np.log10(max(n, 1)), m)).astype(int)])
    return tuple(int(v) for v in s if v <= n)


def _snapshot_frames(r, f):
    """[(step, f(state, Y)), ...] from run_batch snapshots, in step order, plus the final state."""
    snaps = r.trace.get("snapshots", {})
    out = [dict(step=int(n), **f(st, Y)) for n, (st, Y) in sorted(snaps.items())]
    if not out or out[-1]["step"] != r.steps:
        out.append(dict(step=int(r.steps), **f(r.state, r.Y)))
    return out


def _write(name, result, fixture):
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIXTURES.mkdir(parents=True, exist_ok=True)
    meta = dict(generated=dict(command=f"uv run python lab/cookbook.py {name}", git=_git(),
                               date=time.strftime("%Y-%m-%d")))
    (RESULTS / f"cookbook_{name}.json").write_text(json.dumps({**meta, **result}, indent=1))
    (FIXTURES / f"{name}.json").write_text(json.dumps({**meta, **fixture}, separators=(",", ":")))
    kb = (FIXTURES / f"{name}.json").stat().st_size / 1024
    print(f"wrote cookbook_{name}.json and site/data/cookbook/{name}.json ({kb:.0f} kB)", flush=True)


# ----------------------------------------------------------------------------- 1. PCA
def job_pca():
    from sklearn.decomposition import PCA
    spec = c.Spec()                 # signed, p = 2, alpha = 0
    cfg = dict(k=2, eta=0.05, rho=1.0, w_scale=0.1, n_steps=5000, tol=1e-8)
    runs = []
    keep = None
    for data_seed, seed in [(0, s) for s in range(5)] + [(1, 0), (2, 0)]:
        D = cb.pca_cloud(seed=data_seed)
        X = D["X"]
        pca = PCA(2).fit(X.T)
        snaps = _log_steps(400, 30) if (data_seed, seed) == (0, 0) else ()
        r = cb.train(X, cfg["k"], spec, cfg["eta"], cfg["rho"], cfg["n_steps"], seed=seed,
                     w_scale=cfg["w_scale"], tol=cfg["tol"], snapshots=snaps)
        F = np.linalg.solve(r.state.M, r.state.W)
        sines = cb.subspace_sines(F, pca.components_)
        Y = r.Y
        scores = pca.transform(X.T).T
        Q = Y @ np.linalg.pinv(scores)                   # Y = Q scores, Q orthogonal
        out_var = np.sort(np.linalg.eigvalsh(Y @ Y.T / X.shape[1]))[::-1]
        run = dict(data_seed=data_seed, seed=seed, **_run_info(r), learn_res=c.learn_residual(r.state, Y, X, spec),
                   max_sine=float(sines.max()), output_variances=out_var.tolist(),
                   pca_variances=pca.explained_variance_.tolist(),
                   Q_det=float(np.linalg.det(Q)),
                   rotation_deg=float(np.degrees(np.arctan2(Q[1, 0], Q[0, 0]))),
                   Q_orthogonality=float(np.abs(Q @ Q.T - np.eye(2)).max()))
        run["pass"] = bool(_ok(r) and run["max_sine"] < 1e-4 and run["learn_res"] < 1e-8)
        runs.append(run)
        if keep is None:
            keep = (D, pca, r, F, scores, Q)
    D, pca, r, F, scores, Q = keep
    X = D["X"]
    traj = _snapshot_frames(r, lambda st, Y: dict(
        F=_r(np.linalg.solve(st.M, st.W)),
        max_sine=float(cb.subspace_sines(np.linalg.solve(st.M, st.W), pca.components_).max())))
    n_pass = sum(x["pass"] for x in runs)
    status = "reproduced"
    result = dict(application="compression (PCA)", criterion=CRITERIA["pca"], circuit=dict(spec=spec.__dict__, **cfg),
                  runs=runs, n_pass=n_pass, n_runs=len(runs), status=status,
                  steps=_stats([x["steps"] for x in runs]), max_sine=_stats([x["max_sine"] for x in runs]))
    fixture = dict(
        application="compression", algorithm="PCA (principal subspace)", status=status,
        status_text="reproduced by a circuit: linear neurons, lateral decay (signed, p = 2)",
        caveat="The circuit finds the principal plane exactly, but its two neurons are an arbitrary orthogonal "
               "mix (a rotation, or a rotation with a reflection) of the two principal components, which depends on "
               "the initial weights.",
        data=dict(X=_r(X), lams=list(D["lams"]), note="3 x 300 points, exact zero mean; covariance "
                  "eigenvalues 2.0, 0.8, 0.05"),
        reference=dict(algorithm="sklearn.decomposition.PCA(2)", components=_r(pca.components_),
                       variances=_r(pca.explained_variance_), scores=_r(scores)),
        circuit=dict(k=2, spec=spec.__dict__, rates=dict(eta_W=cfg["eta"], eta_M=cfg["eta"] * cfg["rho"]),
                     W=_r(r.state.W), M=_r(r.state.M), F=_r(F), Y=_r(r.Y), steps=int(r.steps),
                     rotation_Q=_r(Q), Q_det=runs[0]["Q_det"],
                     Q_note="Y = Q scores; Q is orthogonal; Q_det = -1 means it includes a reflection: draw with "
                            "the full matrix"),
        scores=dict(max_principal_sine=runs[0]["max_sine"], n_pass=n_pass, n_runs=len(runs),
                    max_sine_all_runs=result["max_sine"]["max"]),
        trajectory=traj)
    _write("pca", result, fixture)


# ----------------------------------------------------------------------------- 2. clustering
def _ari(a, b):
    from sklearn.metrics import adjusted_rand_score
    return float(adjusted_rand_score(a, b))


def job_clustering():
    from sklearn.cluster import KMeans
    K = 5
    spec = c.Spec(psi="nonneg")
    variants = {
        "raw": dict(encoding="raw 2-d coordinates (centred)", w_scale=0.5, nonneg_w=False),
        "place": dict(encoding="place code, 6 x 6 centres, width = spacing", width_factor=1.0, w_scale=0.1,
                      nonneg_w=True),
        "place_wide": dict(encoding="place code, width = 1.5 x spacing", width_factor=1.5, w_scale=0.1,
                           nonneg_w=True),
    }
    cfg = dict(k=K, eta=0.3, rho=1.0, n_steps=10000, tol=1e-8)
    out = {}
    keep = {}
    for name, v in variants.items():
        runs = []
        cells = [(0, s) for s in range(5)] + ([(1, 0), (2, 0)] if name != "place_wide" else [])
        for data_seed, seed in cells:
            D = cb.blobs(seed=data_seed)
            km = KMeans(K, n_init=10, random_state=0).fit(D["P"].T)
            X = D["P"] if name == "raw" else cb.place_code(D["P"], width_factor=v["width_factor"])["X"]
            snaps = _log_steps(3000, 30) if (data_seed, seed) == (0, 0) else ()
            r = cb.train(X, K, spec, cfg["eta"], cfg["rho"], cfg["n_steps"], seed=seed, w_scale=v["w_scale"],
                         nonneg_w=v["nonneg_w"], tol=cfg["tol"], snapshots=snaps)
            a = r.Y.argmax(0)
            silent = int((r.Y.max(0) <= 0).sum())
            run = dict(data_seed=data_seed, seed=seed, **_run_info(r),
                       learn_res=c.learn_residual(r.state, r.Y, X, spec),
                       live=int((r.Y.max(1) > 1e-6 * r.Y.max()).sum()), silent_points=silent,
                       ari_truth=_ari(D["labels"], a), ari_kmeans=_ari(km.labels_, a),
                       kmeans_ari_truth=_ari(D["labels"], km.labels_))
            run["pass"] = bool(_ok(r) and run["ari_truth"] >= 0.95 and run["ari_kmeans"] >= 0.95)
            runs.append(run)
            if (data_seed, seed) == (0, 0):
                keep[name] = (D, km, X, r)
        out[name] = dict(variant=v, runs=runs, n_pass=sum(x["pass"] for x in runs), n_runs=len(runs),
                         ari_truth=_stats([x["ari_truth"] for x in runs]),
                         steps=_stats([x["steps"] for x in runs]))
    status = "one_extra_block"
    result = dict(application="grouping (clustering)", criterion=CRITERIA["clustering"],
                  circuit=dict(spec=spec.__dict__, **cfg), variants=out, status=status)
    D, km, _, r_raw = keep["raw"]
    _, _, Xp, r_pl = keep["place"]
    pc = cb.place_code(D["P"], width_factor=1.0)
    traj = _snapshot_frames(r_pl, lambda st, Y: dict(assign=Y.argmax(0).tolist(),
                                                    ari_truth=round(_ari(D["labels"], Y.argmax(0)), 4)))
    fixture = dict(
        application="grouping", algorithm="clustering (k-means)", status=status,
        status_text="reproduced with one extra block: a fixed place code of the points feeding rectified "
                    "neurons with lateral decay (nonnegative similarity matching)",
        caveat="On raw coordinates the rectified circuit groups points by direction from the centre of the "
               "data, not by distance, and mixes groups; fed a local (place) code it clusters, at the code width "
               "shown (a code 1.5 times wider passed in 1 of 5 runs).",
        data=dict(P=_r(D["P"]), labels=D["labels"].tolist(), centres=_r(D["centres"]),
                  note="5 groups of 50 points, sd 0.12, centred"),
        reference=dict(algorithm="sklearn.cluster.KMeans(5, n_init=10)", labels=km.labels_.tolist(),
                       centres=_r(km.cluster_centers_.T), ari_truth=_ari(D["labels"], km.labels_)),
        circuit_raw=dict(input="raw 2-d coordinates", k=K, assign=r_raw.Y.argmax(0).tolist(), Y=_r(r_raw.Y, 3),
                         W=_r(r_raw.state.W), ari_truth=out["raw"]["runs"][0]["ari_truth"],
                         ari_kmeans=out["raw"]["runs"][0]["ari_kmeans"], steps=int(r_raw.steps)),
        circuit=dict(input="place code: 36 Gaussian bumps on a 6 x 6 grid over [-1.4, 1.4]^2, sd = spacing "
                           "0.56; x rescaled to <|x|^2> = 1", k=K, spec=spec.__dict__,
                     rates=dict(eta_W=cfg["eta"], eta_M=cfg["eta"]), place_centres=_r(pc["centres"]),
                     assign=r_pl.Y.argmax(0).tolist(), Y=_r(r_pl.Y, 3), W=_r(r_pl.state.W),
                     W_note="each W row is a map over the 36 place-code centres (6 x 6 grid, x fastest)",
                     ari_truth=out["place"]["runs"][0]["ari_truth"], ari_kmeans=out["place"]["runs"][0]["ari_kmeans"],
                     steps=int(r_pl.steps), reason=r_pl.reason),
        scores=dict(raw=dict(ari_truth=out["raw"]["ari_truth"], n_pass=out["raw"]["n_pass"], n_runs=out["raw"]["n_runs"]),
                    place=dict(ari_truth=out["place"]["ari_truth"], n_pass=out["place"]["n_pass"],
                               n_runs=out["place"]["n_runs"]),
                    place_wide=dict(ari_truth=out["place_wide"]["ari_truth"], n_pass=out["place_wide"]["n_pass"],
                                    n_runs=out["place_wide"]["n_runs"])),
        trajectory=traj)
    _write("clustering", result, fixture)


# ----------------------------------------------------------------------------- 3. NMF (bars)
def _bar_scores(R, H):
    return cb.matched_corr(R, H)


def job_nmf():
    from sklearn.decomposition import NMF
    variants = {
        "dense": c.Spec(psi="nonneg"),
        "sparse": c.Spec(psi="nonneg_l1", lam=0.002),
    }
    cfg = dict(k=10, eta=0.3, rho=1.0, n_steps=10000, tol=1e-8, w_scale=0.1, nonneg_w=True)
    out = {}
    keep = {}
    ref_runs = []
    for data_seed in (0, 1, 2):
        D = cb.bars(seed=data_seed)
        for rs in range(5 if data_seed == 0 else 1):
            nmf = NMF(10, init="nndsvda" if rs == 0 else "random", random_state=rs, max_iter=5000, tol=1e-6)
            Hn = nmf.fit_transform(D["X"].T).T
            m = _bar_scores(Hn, D["H"])
            ref_runs.append(dict(data_seed=data_seed, init=("nndsvda" if rs == 0 else f"random {rs}"),
                                 min_corr=float(m["corr"].min()),
                                 n_bars=int((m["corr"] >= 0.9).sum()), iterations=int(nmf.n_iter_)))
            if data_seed == 0 and rs == 0:
                keep["ref"] = (nmf, Hn, m)
    for name, spec in variants.items():
        runs = []
        cells = [(0, s) for s in range(5)] + [(1, 0), (2, 0)]
        for data_seed, seed in cells:
            D = cb.bars(seed=data_seed)
            X = D["X"]
            snaps = _log_steps(3000, 30) if (data_seed, seed) == (0, 0) and name == "dense" else ()
            t0 = time.time()
            r = cb.train(X, cfg["k"], spec, cfg["eta"], cfg["rho"], cfg["n_steps"], seed=seed, w_scale=cfg["w_scale"],
                         nonneg_w=cfg["nonneg_w"], tol=cfg["tol"], snapshots=snaps)
            m = _bar_scores(r.Y, D["H"])
            W = r.state.W
            # how much of each matched W row lies on its bar's pixels (1 = an exact bar)
            on_bar = [float(W[m["match"][b]] @ D["A"][:, b] / max(W[m["match"][b]].sum(), 1e-300))
                      for b in range(10)]
            # contrast of the weight image: mean weight on the bar's pixels / mean weight off them
            contrast = [float((W[m["match"][b]] @ D["A"][:, b] / 5) /
                              max(W[m["match"][b]] @ (1 - D["A"][:, b]) / 20, 1e-300)) for b in range(10)]
            run = dict(data_seed=data_seed, seed=seed, **_run_info(r), seconds=round(time.time() - t0, 1),
                       learn_res=c.learn_residual(r.state, r.Y, X, spec),
                       live=int((r.Y.max(1) > 1e-6 * r.Y.max()).sum()), corr=m["corr"].tolist(),
                       min_corr=float(m["corr"].min()), n_bars=int((m["corr"] >= 0.9).sum()),
                       w_mass_on_bar=_stats(on_bar), w_contrast=_stats(contrast))
            run["pass"] = bool(_ok(r) and run["n_bars"] == 10)
            runs.append(run)
            if (data_seed, seed) == (0, 0):
                keep[name] = (D, r, m)
            print(name, data_seed, seed, run["reason"], run["steps"], run["n_bars"], round(run["min_corr"], 3),
                  flush=True)
        out[name] = dict(spec=spec.__dict__, runs=runs, n_pass=sum(x["pass"] for x in runs), n_runs=len(runs),
                         min_corr=_stats([x["min_corr"] for x in runs]), steps=_stats([x["steps"] for x in runs]))
    # the criterion is on the responses (the coefficient factor H); the other factor, the parts, is not
    # reproduced by the feedforward weights (see the caveat), hence "partly" even when every run passes
    status = "partly"
    result = dict(application="parts (NMF)", criterion=CRITERIA["nmf"], circuit=cfg, variants=out,
                  reference=dict(algorithm="sklearn.decomposition.NMF(10)", runs=ref_runs), status=status)
    D, r, m = keep["dense"]
    nmf, Hn, mref = keep["ref"]
    order = m["match"]                                   # neuron index for each bar, bar order
    traj = _snapshot_frames(r, lambda st, Y: dict(W=_r(st.W[order], 3),
                                                  min_corr=round(float(_bar_scores(Y, D["H"])["corr"].min()), 4)))
    nT = 60
    fixture = dict(
        application="parts", algorithm="NMF (nonnegative matrix factorization)", status=status,
        status_text="partly reproduced by a circuit: rectified neurons with lateral decay (nonnegative similarity "
                    "matching); each neuron responds to one bar, but its weights are not the bar",
        caveat=f"The circuit fits the similarity of the images, not the images: each neuron tracks one bar "
               f"(r >= {out['dense']['min_corr']['min']:.2f}; NMF {min(x['min_corr'] for x in ref_runs):.3f}), and its "
               f"feedforward weights are the average image when it fires: its bar on a background of the bars "
               f"that co-occur with it, where NMF's parts are exact bars.",
        data=dict(size=5, parts=_r(D["A"].T), H=D["H"][:, :nT].astype(int).tolist(),
                  images=_r(D["X"][:, :nT].T / D["scale"], 3),
                  note=f"10 bars (rows 0-4 horizontal, 5-9 vertical), each on with probability 0.2; image = sum "
                       f"of its bars; T = 300 (first {nT} shown); pixel index = 5 row + column"),
        reference=dict(algorithm="sklearn.decomposition.NMF(10, init='nndsvda')",
                       components=_r(nmf.components_[mref["match"]]), corr=_r(mref["corr"]),
                       H=_r(Hn[mref["match"]][:, :nT], 3)),
        circuit=dict(k=10, spec=variants["dense"].__dict__, rates=dict(eta_W=cfg["eta"], eta_M=cfg["eta"]),
                     W=_r(r.state.W[order]), Y=_r(r.Y[order][:, :nT], 3), corr=_r(m["corr"]),
                     note="rows reordered so that row b is the neuron matched to bar b", steps=int(r.steps),
                     reason=r.reason),
        scores=dict(dense=dict(min_corr=out["dense"]["min_corr"], n_pass=out["dense"]["n_pass"],
                               n_runs=out["dense"]["n_runs"]),
                    sparse=dict(lam=0.002, min_corr=out["sparse"]["min_corr"], n_pass=out["sparse"]["n_pass"],
                                n_runs=out["sparse"]["n_runs"]),
                    nmf_min_corr=float(min(x["min_corr"] for x in ref_runs))),
        trajectory=traj)
    _write("nmf", result, fixture)


# ----------------------------------------------------------------------------- 4. ICA by composition
ICA_STAGE1 = dict(eta=0.01, rho=6.0, w_scale=0.3, n_steps=40000, tol=1e-9)
ICA_STAGE2 = dict(eta=0.3, rho=1.0, w_scale=0.1, nonneg_w=True, n_steps=5000, tol=1e-8)


def ica_pipeline(X, seed=0, stage1=ICA_STAGE1, stage2=ICA_STAGE2, centre_moments=True, snapshots=()):
    """Stage 1: whitening block on the mixtures (covariance rule if centre_moments), applied to the
    uncentred mixtures, H = F X. Stage 2: rectified circuit with lateral decay on H."""
    wb = cb.whitening_block(X, eta=stage1["eta"], rho=stage1["rho"], n_steps=stage1["n_steps"], seed=seed,
                            w_scale=stage1["w_scale"], centre_moments=centre_moments, tol=stage1["tol"])
    H = wb["F"] @ X
    r2 = cb.train(H, X.shape[0], c.Spec(psi="nonneg"), stage2["eta"], stage2["rho"], stage2["n_steps"], seed=seed,
                  w_scale=stage2["w_scale"], nonneg_w=stage2["nonneg_w"], tol=stage2["tol"], snapshots=snapshots)
    return wb, H, r2


def job_ica():
    from sklearn.decomposition import FastICA
    runs, controls, fast = [], [], []
    keep = None
    for data_seed in range(5):
        D = cb.nica_mixtures(seed=data_seed)
        X, S = D["X"], D["S"]
        sig = np.sort(np.linalg.eigvalsh(np.cov(X, bias=True)))[::-1]
        for rs in range(5):
            ica = FastICA(3, whiten="unit-variance", random_state=rs, max_iter=5000, tol=1e-6)
            fast.append(dict(data_seed=data_seed, seed=rs,
                             min_corr=float(cb.matched_corr(ica.fit_transform(X.T).T, S, absolute=True)["corr"].min())))
        wb = None
        for seed in range(5):
            snaps = _log_steps(800, 30) if (data_seed, seed) == (0, 0) else ()
            wb, H, r2 = ica_pipeline(X, seed=seed, snapshots=snaps)
            Chh = np.cov(H, bias=True)
            m1 = cb.matched_corr(H, S, absolute=True)
            m2 = cb.matched_corr(r2.Y, S)
            run = dict(data_seed=data_seed, seed=seed, stage1=_run_info(wb["run"]),
                       stage1_cov_err=float(np.abs(Chh - np.eye(3)).max()),
                       stage2=_run_info(r2), stage2_learn_res=c.learn_residual(r2.state, r2.Y, H, c.Spec(psi="nonneg")),
                       stage1_alone_min_corr=float(m1["corr"].min()), corr=m2["corr"].tolist(),
                       min_corr=float(m2["corr"].min()),
                       source_corr_max=float(np.abs(np.corrcoef(S)[np.triu_indices(3, 1)]).max()),
                       rho_star_stage1=float(theory.rho_star(sig, 3, 1.0)))
            run["pass"] = bool(wb["run"].converged and _ok(r2) and run["min_corr"] >= 0.95)
            if not wb["run"].converged:
                # recorded failure of stage 1 (M lost positive definiteness); retry once at half the rate
                wb_h, H_h, r2_h = ica_pipeline(X, seed=seed, stage1={**ICA_STAGE1, "eta": ICA_STAGE1["eta"] / 2})
                mh = cb.matched_corr(r2_h.Y, S)
                run["retry_half_rate"] = dict(stage1=_run_info(wb_h["run"]), stage2=_run_info(r2_h),
                                              min_corr=float(mh["corr"].min()),
                                              **{"pass": bool(wb_h["run"].converged and _ok(r2_h)
                                                              and mh["corr"].min() >= 0.95)})
            runs.append(run)
            if keep is None:
                keep = (D, wb, H, r2, m2)
        # controls, circuit seed 0
        Xs = X * np.sqrt(np.mean((H ** 2).sum(0)) / np.mean((X ** 2).sum(0)))     # same mean power as H
        r_alone = cb.train(Xs, 3, c.Spec(psi="nonneg"), ICA_STAGE2["eta"], 1.0, ICA_STAGE2["n_steps"], seed=0,
                           w_scale=0.1, nonneg_w=True, tol=1e-8)
        sig_u = np.sort(np.linalg.eigvalsh(X @ X.T / X.shape[1]))[::-1]
        rho_u = max(ICA_STAGE1["rho"], 2 * theory.rho_star(sig_u, 3, 1.0))
        wb_u, H_u, r2_u = ica_pipeline(X, seed=0, stage1={**ICA_STAGE1, "rho": rho_u, "eta": 0.005,
                                                            "n_steps": 100000},
                                       centre_moments=False)
        Ssg = S - S.mean(1, keepdims=True)                                         # signed (centred) sources
        wb_s, H_s, r2_s = ica_pipeline(D["A"] @ Ssg, seed=0)
        ica_s = FastICA(3, whiten="unit-variance", random_state=0, max_iter=5000, tol=1e-6)
        controls.append(dict(
            data_seed=data_seed,
            stage2_alone=dict(**_run_info(r_alone), min_corr=float(cb.matched_corr(r_alone.Y, S)["corr"].min())),
            uncentred_whitening=dict(stage1=_run_info(wb_u["run"]), rho=rho_u,
                                     stage1_second_moment_err=float(np.abs(H_u @ H_u.T / X.shape[1] - np.eye(3)).max()),
                                     stage2=_run_info(r2_u), min_corr=float(cb.matched_corr(r2_u.Y, S)["corr"].min())),
            signed_sources=dict(stage1=_run_info(wb_s["run"]), stage2=_run_info(r2_s),
                                min_corr=float(cb.matched_corr(r2_s.Y, Ssg)["corr"].min()),
                                fastica_min_corr=float(cb.matched_corr(ica_s.fit_transform((D["A"] @ Ssg).T).T, Ssg,
                                                                       absolute=True)["corr"].min()))))
        print("ica data seed", data_seed, [round(x["min_corr"], 4) for x in runs[-5:]], controls[-1], flush=True)
    # disclosure: the stage-2 initialisation (signed random W, w_scale 0.3) used in exploration
    init_var = []
    D0 = cb.nica_mixtures(seed=0)
    for seed in range(5):
        _, H, r2 = ica_pipeline(D0["X"], seed=seed, stage2={**ICA_STAGE2, "w_scale": 0.3, "nonneg_w": False})
        init_var.append(dict(seed=seed, **_run_info(r2), min_corr=float(cb.matched_corr(r2.Y, D0["S"])["corr"].min()),
                             live=int((r2.Y.max(1) > 0).sum())))
    n_pass = sum(x["pass"] for x in runs)
    s1_fail = [x for x in runs if not x["stage1"]["converged"]]
    status = "one_extra_block"
    result = dict(application="unmixing (nonnegative ICA by composition)", criterion=CRITERIA["ica"],
                  stage1=ICA_STAGE1, stage2=ICA_STAGE2, runs=runs, n_pass=n_pass, n_runs=len(runs),
                  n_stage1_failed=len(s1_fail),
                  n_pass_given_stage1_converged=sum(x["pass"] for x in runs if x["stage1"]["converged"]),
                  n_retry_pass=sum(x["retry_half_rate"]["pass"] for x in s1_fail),
                  min_corr=_stats([x["min_corr"] for x in runs]),
                  stage1_alone_min_corr=_stats([x["stage1_alone_min_corr"] for x in runs]),
                  stage1_steps=_stats([x["stage1"]["steps"] for x in runs]),
                  stage2_steps=_stats([x["stage2"]["steps"] for x in runs]),
                  fastica=dict(runs=fast, min_corr=_stats([x["min_corr"] for x in fast])),
                  controls=controls, stage2_signed_init=init_var, status=status)
    D, wb, H, r2, m2 = keep
    X, S = D["X"], D["S"]
    ica = FastICA(3, whiten="unit-variance", random_state=0, max_iter=5000, tol=1e-6)
    Si = ica.fit_transform(X.T).T
    mi = cb.matched_corr(Si, S, absolute=True)
    Si = (Si[mi["match"]] * mi["sign"][:, None])
    Si = (Si - Si.mean(1, keepdims=True)) / Si.std(1, keepdims=True)
    m1 = cb.matched_corr(H, S, absolute=True)
    c0 = controls[0]
    order = m2["match"]
    nshow = 300
    traj = _snapshot_frames(r2, lambda st, Y: dict(Y=_r(Y[order][:, :nshow], 3),
                                                   min_corr=round(float(cb.matched_corr(Y, S)["corr"].min()), 4)))
    fixture = dict(
        application="unmixing", algorithm="ICA (nonnegative independent component analysis)", status=status,
        status_text="reproduced by composing two blocks: a whitening circuit (linear neurons, lateral target, with "
                    "mean-subtracted plasticity) feeding a rectified circuit with lateral decay",
        caveat="Works because the sources are nonnegative and often near zero; the whitening block must learn "
               "from mean-subtracted activity but pass the mean through. With signed sources this pipeline "
               "fails; signed ICA needs other circuits (not run here).",
        data=dict(names=D["names"], S=_r(S[:, :nshow], 3), X=_r(X[:, :nshow], 3), A=_r(D["A"]),
                  note=f"3 nonnegative sources, unit variance, T = 1500 (first {nshow} samples stored); X = A S"),
        reference=dict(algorithm="sklearn.decomposition.FastICA(3, whiten='unit-variance')",
                       Y=_r(Si[:, :nshow], 3), corr=_r(mi["corr"]),
                       note="rows matched to the sources, sign-corrected, standardised"),
        stage1=dict(block="whitening circuit: signed, p = 1 (lateral rule <(y-ybar)(y-ybar)'> - I), k = 3",
                    rates=dict(eta_W=ICA_STAGE1["eta"], eta_M=ICA_STAGE1["eta"] * ICA_STAGE1["rho"]),
                    F=_r(wb["F"]), H=_r(H[m1["match"]][:, :nshow], 3), corr_with_sources=_r(m1["corr"]),
                    steps=int(wb["run"].steps),
                    note="H = F X on the uncentred mixtures; rows ordered by best |r| match; each is still a mixture"),
        stage2=dict(block="rectified circuit with lateral decay: nonneg, p = 2, k = 3", rates=dict(
                    eta_W=ICA_STAGE2["eta"], eta_M=ICA_STAGE2["eta"]), W=_r(r2.state.W[order]), M=_r(r2.state.M[np.ix_(order, order)]),
                    Y=_r(r2.Y[order][:, :nshow], 3), corr=_r(m2["corr"]), steps=int(r2.steps),
                    note="rows reordered to source order"),
        scores=dict(composition=dict(min_corr=result["min_corr"], n_pass=n_pass, n_runs=len(runs),
                                     n_stage1_failed=len(s1_fail),
                                     n_pass_given_stage1_converged=result["n_pass_given_stage1_converged"],
                                     n_retry_pass=result["n_retry_pass"],
                                     note="stage-1 failures: M lost positive definiteness; retried at half the rate"),
                    stage1_alone=result["stage1_alone_min_corr"],
                    stage2_alone=_stats([x["stage2_alone"]["min_corr"] for x in controls]),
                    uncentred_whitening_then_stage2=_stats([x["uncentred_whitening"]["min_corr"] for x in controls]),
                    signed_sources=_stats([x["signed_sources"]["min_corr"] for x in controls]),
                    fastica=result["fastica"]["min_corr"]),
        controls_seed0=dict(stage2_alone_min_corr=c0["stage2_alone"]["min_corr"],
                            uncentred_whitening_min_corr=c0["uncentred_whitening"]["min_corr"]),
        trajectory=traj)
    _write("ica", result, fixture)


# ----------------------------------------------------------------------------- 5. dynamics from a movie
DYN_WHITEN = dict(eta=0.004, rho=2.0, w_scale=0.3, n_steps=40000, tol=1e-8)
DYN_PCA = dict(eta=0.05, rho=1.0, w_scale=0.1, n_steps=20000, tol=1e-8)


def dynamics_pipeline(P, F, seed=0, snapshots=(), whiten=None):
    """Delay lines give the windows P (past) and F (future). Blocks: whitening circuit on each centred window
    (k = d), associator V = <z_f z_p'> (Hebbian, future clamped as the post-synaptic signal), PCA circuit
    (signed, p = 2, k = 2) on the features u = V z_p."""
    wh = whiten or DYN_WHITEN
    Pc, Fc = cb.centre(P), cb.centre(F)
    wp = cb.whitening_block(Pc, eta=wh["eta"], rho=wh["rho"], n_steps=wh["n_steps"],
                            seed=seed, w_scale=wh["w_scale"], centre_moments=False, tol=wh["tol"])
    wf = cb.whitening_block(Fc, eta=wh["eta"], rho=wh["rho"], n_steps=wh["n_steps"],
                            seed=seed + 100, w_scale=wh["w_scale"], centre_moments=False, tol=wh["tol"])
    Zp, Zf = wp["F"] @ Pc, wf["F"] @ Fc
    V, nV = cb.associator(Zf, Zp)
    U = V @ Zp
    r = cb.train(U, 2, c.Spec(), DYN_PCA["eta"], DYN_PCA["rho"], DYN_PCA["n_steps"], seed=seed,
                 w_scale=DYN_PCA["w_scale"], tol=DYN_PCA["tol"], snapshots=snapshots)
    return dict(wp=wp, wf=wf, Zp=Zp, Zf=Zf, V=V, nV=nV, U=U, pca=r)


def job_dynamics():
    from sklearn.cross_decomposition import CCA
    runs = []
    keep = None
    for seed in range(5):
        t0 = time.time()
        D = cb.orbit_movie(seed=seed)
        P, F, ph = D["P"], D["F"], D["phase"]
        T = P.shape[1]
        cca = CCA(2, max_iter=5000, tol=1e-10).fit(P.T, F.T)
        ref = cca.transform(P.T).T
        cf = cb.cca_closed_form(P, F, 2)
        out = dynamics_pipeline(P, F, seed=seed, snapshots=_log_steps(2000, 30) if seed == 0 else ())
        Y = out["pca"].Y
        Zp, Zf = out["Zp"], out["Zf"]
        B_circ = out["V"] @ out["wp"]["F"]       # = Q_f B for the future block's arbitrary rotation Q_f
        BtB = cf["B"].T @ cf["B"]
        run = dict(
            seed=seed, seconds=round(time.time() - t0, 1),
            whiten_past=_run_info(out["wp"]["run"]), whiten_future=_run_info(out["wf"]["run"]),
            whiten_cov_err=float(max(np.abs(Zp @ Zp.T / T - np.eye(len(Zp))).max(),
                                     np.abs(Zf @ Zf.T / T - np.eye(len(Zf))).max())),
            associator_steps=int(out["nV"]), pca=_run_info(out["pca"]),
            pca_learn_res=c.learn_residual(out["pca"].state, Y, out["U"], c.Spec()),
            BtB_rel_err=float(np.linalg.norm(B_circ.T @ B_circ - BtB) / np.linalg.norm(BtB)),
            canonical_corrs=cf["rho"][:6].tolist(),
            sklearn_vs_closed_form=cb.min_canonical_corr(ref, cf["past"]),
            agreement=cb.min_canonical_corr(Y, ref),
            r2_circuit=cb.phase_r2(Y, ph), r2_reference=cb.phase_r2(ref, ph))
        blocks_ok = out["wp"]["run"].converged and out["wf"]["run"].converged and out["pca"].converged
        run["blocks_converged"] = bool(blocks_ok)
        run["pass"] = bool(blocks_ok and run["agreement"] >= 0.99 and min(run["r2_circuit"]) >= 0.9)
        if not blocks_ok:
            # recorded failure of a block; retry once with the whitening rate halved
            o2 = dynamics_pipeline(P, F, seed=seed, whiten={**DYN_WHITEN, "eta": DYN_WHITEN["eta"] / 2,
                                                             "n_steps": 2 * DYN_WHITEN["n_steps"]})
            ok2 = o2["wp"]["run"].converged and o2["wf"]["run"].converged and o2["pca"].converged
            run["retry_half_rate"] = dict(whiten_past=_run_info(o2["wp"]["run"]), whiten_future=_run_info(o2["wf"]["run"]),
                                          pca=_run_info(o2["pca"]), agreement=cb.min_canonical_corr(o2["pca"].Y, ref),
                                          r2_circuit=cb.phase_r2(o2["pca"].Y, ph))
            run["retry_half_rate"]["pass"] = bool(ok2 and run["retry_half_rate"]["agreement"] >= 0.99 and
                                                  min(run["retry_half_rate"]["r2_circuit"]) >= 0.9)
        runs.append(run)
        print("dynamics", seed, run["seconds"], run["whiten_past"], run["agreement"], run["r2_circuit"], flush=True)
        if keep is None:
            keep = (D, ref, cf, out)
    # the recorded negative: a ball on a spring (1-d strip), reference CCA only
    spring = []
    for seed in range(5):
        Ds = cb.spring_movie(seed=seed)
        cf2 = cb.cca_closed_form(Ds["P"], Ds["F"], 6)
        z = cf2["past"]
        harm = {f"{nm}{m}": [round(float(abs(np.corrcoef(z[i], f(m * Ds["phase"]))[0, 1])), 3) for i in range(2)]
                for m in (1, 2) for nm, f in (("cos", np.cos), ("sin", np.sin))}
        spring.append(dict(seed=seed, r2_top2=cb.phase_r2(z[:2], Ds["phase"]), r2_top6=cb.phase_r2(z, Ds["phase"]),
                           canonical_corrs=cf2["rho"][:6].tolist(), top2_vs_harmonics=harm))
    n_pass = sum(x["pass"] for x in runs)
    n_block_fail = sum(not x["blocks_converged"] for x in runs)
    n_retry_pass = sum(x["retry_half_rate"]["pass"] for x in runs if "retry_half_rate" in x)
    status = "one_extra_block"
    result = dict(n_block_failed=n_block_fail, n_retry_pass=n_retry_pass, application="dynamics from a movie (CCA of past and future windows)", criterion=CRITERIA["dynamics"],
                  whitening=DYN_WHITEN, pca=DYN_PCA, runs=runs, n_pass=n_pass, n_runs=len(runs),
                  agreement=_stats([x["agreement"] for x in runs]),
                  r2_circuit_min=_stats([min(x["r2_circuit"]) for x in runs]),
                  r2_reference_min=_stats([min(x["r2_reference"]) for x in runs]),
                  whiten_steps=_stats([x["whiten_past"]["steps"] for x in runs] + [x["whiten_future"]["steps"] for x in runs]),
                  spring_negative=spring, status=status)
    D, ref, cf, out = keep
    Y = out["pca"].Y
    g = D["g"]
    nF = 150
    # express the circuit's 2 outputs in the reference's basis for drawing (least-squares 2 x 2 map)
    Q = ref @ np.linalg.pinv(Y)
    traj = _snapshot_frames(out["pca"], lambda st, Yt: dict(Y=_r((Q @ Yt)[:, :200], 3),
                                                           agreement=round(cb.min_canonical_corr(Yt, ref), 5)))
    fixture = dict(
        application="dynamics", algorithm="CCA of past and future windows (time-delay / Hankel, as in "
                                           "subspace identification, DMD and data-driven Koopman)",
        status=status,
        status_text="reproduced by composing blocks: delay lines, a whitening circuit on each window, a Hebbian "
                    "associator from the whitened past to the whitened future, and a PCA circuit",
        caveat="The delay lines that build the past and future windows are wiring, not learned, and the associator "
               "needs the future and the delayed past at the same synapse; the windows were centred with their "
               "exact means. The circuit recovers the ball's orbit phase despite the pixel noise (which is "
               "attenuated, not removed).",
        data=dict(g=g, frames=_r(D["frames"][:, :nF], 3), clean=_r(D["clean"][:, :nF], 3),
                  phase=_r(D["phase"], 4), position=_r(D["position"], 3), first_past_frame=int(D["t"][0]),
                  note=f"{g} x {g} frames (pixel index = {g} row + column), ball sd 1 px on a circle of radius 2.1 px, "
                       f"phase step 2 pi/25 + N(0, 0.05^2), pixel noise sd 0.3; first {nF} frames stored. past_t = "
                       f"frames (t, t-1), future_t = frames (t+1, t+2), T = 800; phase[i] is the phase at frame "
                       f"first_past_frame + i"),
        reference=dict(algorithm="sklearn.cross_decomposition.CCA(2) on (past, future)", past_variates=_r(ref, 4),
                       canonical_corrs=_r(cf["rho"][:6]), r2=runs[0]["r2_reference"]),
        circuit=dict(blocks=["whitening circuit on the past window (signed, p = 1, k = 98)",
                             "whitening circuit on the future window (same)",
                             "associator V: Delta V = eta (<z_f z_p'> - V)",
                             "PCA circuit on u = V z_p (signed, p = 2, k = 2)"],
                     Y=_r(Y, 4), Y_in_reference_basis=_r(Q @ Y, 4), map_to_reference=_r(Q),
                     agreement=runs[0]["agreement"], r2=runs[0]["r2_circuit"], BtB_rel_err=runs[0]["BtB_rel_err"],
                     steps=dict(whiten_past=int(out["wp"]["run"].steps), whiten_future=int(out["wf"]["run"].steps),
                                associator=int(out["nV"]), pca=int(out["pca"].steps))),
        scores=dict(agreement=result["agreement"], r2_circuit_min=result["r2_circuit_min"],
                    r2_reference_min=result["r2_reference_min"], n_pass=n_pass, n_runs=len(runs),
                    n_block_failed=n_block_fail, n_retry_pass=n_retry_pass,
                    spring_r2_sin_top2=_stats([x["r2_top2"][1] for x in spring]),
                    spring_r2_cos_top2=_stats([x["r2_top2"][0] for x in spring])),
        trajectory=traj)
    _write("dynamics", result, fixture)


# ----------------------------------------------------------------------------- 6. least squares
LS_WHITEN = dict(eta=0.005, rho=3.0, w_scale=0.3, n_steps=60000, tol=1e-10)
LS_FAST_ETA = 0.02          # recorded: from some initial weights M loses positive definiteness


def job_lstsq():
    runs = []
    keep = None
    for data_seed, seed in [(0, s) for s in range(5)] + [(1, 0), (2, 0)]:
        D = cb.rbf_regression(seed=data_seed)
        X, z = D["X"], D["z"]
        T, d = X.shape[1], X.shape[0]
        C = X @ X.T / T
        Ci = np.linalg.inv(C)
        b_ls = np.linalg.lstsq(X.T, z, rcond=None)[0]
        wb = cb.whitening_block(X, eta=LS_WHITEN["eta"], rho=LS_WHITEN["rho"], n_steps=LS_WHITEN["n_steps"], seed=seed,
                                w_scale=LS_WHITEN["w_scale"], centre_moments=False, tol=LS_WHITEN["tol"])
        F = wb["F"]
        Y = F @ X
        V, nV = cb.associator(z[None, :], Y)
        b_c = (V @ F)[0]
        st = wb["run"].state
        Ys, n_settle = cb.settle(st.M, st.W @ X) if wb["run"].converged else (np.full_like(Y, np.nan), -1)
        lam = np.linalg.eigvalsh(st.M)
        # truncated: k = 3 neurons give the pseudo-inverse of C on its top-3 eigenspace (principal-components
        # regression)
        wb3 = cb.whitening_block(X, k=3, eta=LS_WHITEN["eta"], rho=LS_WHITEN["rho"], n_steps=LS_WHITEN["n_steps"],
                                 seed=seed, w_scale=LS_WHITEN["w_scale"], centre_moments=False, tol=LS_WHITEN["tol"])
        w, Vc = np.linalg.eigh(C)
        V3 = Vc[:, np.argsort(w)[::-1][:3]]
        pinv3 = V3 @ np.diag(1 / np.sort(w)[::-1][:3]) @ V3.T
        F3 = wb3["F"]
        run = dict(data_seed=data_seed, seed=seed, whitening=_run_info(wb["run"]),
                   learn_res=c.learn_residual(st, Y, X, c.Spec(p=1.0)),
                   rho_star=float(theory.rho_star(np.sort(w)[::-1], d, 1.0)), cond_C=float(w.max() / w.min()),
                   FtF_vs_Cinv=float(np.abs(F.T @ F - Ci).max() / np.abs(Ci).max()),
                   beta_rel_err=float(np.linalg.norm(b_c - b_ls) / np.linalg.norm(b_ls)),
                   associator_steps=int(nV),
                   settle_iterations=int(n_settle), settle_cond_M=float(lam.max() / lam.min()),
                   settle_rel_err=float(np.linalg.norm(Ys - np.linalg.solve(st.M, st.W @ X)) /
                                        np.linalg.norm(np.linalg.solve(st.M, st.W @ X))),
                   truncated_k3=dict(**_run_info(wb3["run"]),
                                     FtF_vs_pinv3=float(np.abs(F3.T @ F3 - pinv3).max() / np.abs(pinv3).max())))
        run["pass"] = bool(wb["run"].converged and run["learn_res"] < 1e-10 and run["beta_rel_err"] <= 1e-6
                           and run["FtF_vs_Cinv"] <= 1e-6)
        runs.append(run)
        if keep is None:
            keep = (D, b_ls, b_c, F, wb, V, n_settle)
    fast = []
    D0 = cb.rbf_regression(seed=0)
    for seed in range(5):
        wbf = cb.whitening_block(D0["X"], eta=LS_FAST_ETA, rho=LS_WHITEN["rho"], n_steps=LS_WHITEN["n_steps"],
                                 seed=seed, w_scale=LS_WHITEN["w_scale"], centre_moments=False, tol=LS_WHITEN["tol"])
        fast.append(dict(seed=seed, eta=LS_FAST_ETA, **_run_info(wbf["run"])))
    n_pass = sum(x["pass"] for x in runs)
    status = "one_extra_block"
    result = dict(application="least squares / pseudo-inverse", criterion=CRITERIA["lstsq"], whitening=LS_WHITEN,
                  fast_rate_runs=fast, runs=runs, n_pass=n_pass, n_runs=len(runs), beta_rel_err=_stats([x["beta_rel_err"] for x in runs]),
                  FtF_vs_Cinv=_stats([x["FtF_vs_Cinv"] for x in runs]),
                  whitening_steps=_stats([x["whitening"]["steps"] for x in runs]), status=status)
    D, b_ls, b_c, F, wb, V, n_settle = keep
    ug = np.linspace(0, 1, 101)
    # features on a grid, with the data's scale factor (recovered from the first sample)
    sc = D["X"][:, 0] / np.exp(-(D["u"][0] - D["centres"]) ** 2 / (2 * D["width"] ** 2))
    Xg = np.exp(-(ug[None, :] - D["centres"][:, None]) ** 2 / (2 * D["width"] ** 2)) * sc[:, None]
    fixture = dict(
        application="least squares", algorithm="least squares (regression through the pseudo-inverse)",
        status=status,
        status_text="reproduced by composing a whitening circuit (k = d, unit gains) with a Hebbian associator",
        caveat="The whitening block learns F with F'F = C^-1, so the associator's Hebbian weights times F are the "
               "least-squares weights; the target must reach the associator as a second input, and whitening is "
               "slow when the features are strongly correlated.",
        data=dict(u=_r(D["u"]), z=_r(D["z"]), centres=_r(D["centres"]), width=D["width"], X=_r(D["X"]),
                  note="z = sin(2 pi u) + u/2 + N(0, 0.15^2) at 200 points; 5 Gaussian-bump features"),
        reference=dict(algorithm="numpy.linalg.lstsq", weights=_r(b_ls, 8), curve_u=_r(ug), curve=_r(b_ls @ Xg)),
        circuit=dict(blocks=["whitening circuit (signed, p = 1, k = 5) on the features",
                             "associator V: Delta V = eta (<z y'> - V) from the whitened features to the target"],
                     F=_r(F, 6), FtF=_r(F.T @ F, 4), Cinv=_r(np.linalg.inv(D["X"] @ D["X"].T / D["X"].shape[1]), 4),
                     V=_r(V, 6), weights=_r(b_c, 8), curve=_r(b_c @ Xg), steps=int(wb["run"].steps)),
        scores=dict(beta_rel_err=result["beta_rel_err"], FtF_vs_Cinv=result["FtF_vs_Cinv"], n_pass=n_pass,
                    n_runs=len(runs), settle_iterations=_stats([x["settle_iterations"] for x in runs])))
    _write("lstsq", result, fixture)


JOBS = dict(pca=job_pca, clustering=job_clustering, nmf=job_nmf, ica=job_ica, dynamics=job_dynamics, lstsq=job_lstsq)

if __name__ == "__main__":
    for name in sys.argv[1:] or list(JOBS):
        t0 = time.time()
        JOBS[name]()
        print(f"{name}: {time.time() - t0:.0f} s", flush=True)
