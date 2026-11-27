"""Assemble site/data/presets.json and site/data/fixtures/ from the validation, fixture and transition
results produced by the preset jobs (lab/jobs.py preset_*; run on Modal with lab/modal_job.py and
fetched into one directory)."""
import datetime
import json
from pathlib import Path

import numpy as np

from . import analysis, circuit as c, data, presets, prng, theory

LIVE_BUDGET = 3000          # batch steps a live state may need to reach its criterion (max over seeds)


def _load(results_dir):
    out = {}
    for f in Path(results_dir).glob("*.json"):
        if f.name == "MANIFEST.json":
            continue
        j = json.loads(f.read_text())
        out[j["unit"]["name"]] = j["result"]
    return out


def _range(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return dict(min=float(min(vals)), max=float(max(vals)))


def _expected(state, val):
    """Expected values from the 5 validation seeds (seed 0 is the fixture)."""
    B = val["batch"]
    ex = {}
    keys = ["J", "gram_err", "learn_res", "steps_to_1e-04", "steps_to_1e-06", "n_live", "spacing_cv",
            "width_median", "width_min", "width_max", "major_lobes_max", "frac_negative", "coverage",
            "phase_lock_mean", "decode_err_deg", "phase_r2_mean", "dormant"]
    for key in keys:
        if key in B[0]:
            vals = [b.get(key) for b in B]
            ex[key] = dict(seed0=vals[0], **(_range(vals) or {}), all=vals)
    if "spectrum" in B[0]:
        ex["spectrum"] = dict(seed0=B[0]["spectrum"], all=[b["spectrum"] for b in B])
        ex["M_eigs"] = dict(seed0=B[0]["M_eigs"])
    ex["reasons"] = [b["reason"] for b in B]
    ex["steps"] = [b["steps"] for b in B]
    J = [b["J"] for b in B]
    ex["J_tol"] = float(max(1e-7 * abs(np.mean(J)), np.ptp(J)))
    if all("at_criterion" in b for b in B):
        AC = [b["at_criterion"] for b in B]
        ex["at_criterion"] = {key: dict(seed0=AC[0][key], **_range([a[key] for a in AC]), all=[a[key] for a in AC])
                              for key in AC[0] if key not in ("spectrum", "M_eigs")}
        if "spectrum" in AC[0]:
            ex["at_criterion"]["spectrum"] = dict(all=[a["spectrum"] for a in AC])
        Jc = [a["J"] for a in AC]
        delta = max(abs(a - b) for a, b in zip(Jc, J)) + 1e-6 * abs(float(np.mean(J)))
        ex["J_window"] = [float(min(min(Jc), min(J)) - delta), float(max(max(Jc), max(J)) + delta)]
    if val.get("online"):
        O = val["online"]
        ex["online"] = {key: dict(all=[o.get(key) for o in O], **(_range([o.get(key) for o in O]) or {}))
                        for key in ("J", "gram_err", "n_live", "spacing_cv", "width_median", "phase_lock_mean",
                                    "decode_err_deg") if key in O[0]}
        if "spectrum" in O[0]:
            ex["online"]["spectrum"] = dict(all=[o["spectrum"] for o in O])
    return ex


def _theory(state):
    """Closed-form predictions for signed states without shift (MATH.md section 4)."""
    if state["spec"]["psi"] != "signed" or state["spec"]["alpha"] != 0:
        return None
    D = presets.load_dataset(state["dataset"])
    X = D["X"]
    sig = np.sort(np.linalg.eigvalsh(X @ X.T / X.shape[1]))[::-1]
    sp = state["spec"]
    k = state["k"]
    fp = theory.spectral_fixed_point(sig, k, sp["p"], sp["beta"], sp["gamma"])
    rho = state["rates"]["eta_M"] / state["rates"]["eta_W"]
    return dict(input_eigs=sig[:k + 2].tolist(), output_variance=fp["s"].tolist(), M_eigs=fp["mu"].tolist(),
                rho=rho, rho_star=theory.rho_star(sig, k, sp["p"], sp["beta"], sp["gamma"]),
                gap_ok=bool(sig[k - 1] > sig[k] * (1 + 1e-9)))


def _prng_fixture():
    out = dict(uint32={}, random={}, normal={}, permutation={})
    for seed, stream in [(0, 1), (1, 1), (7, 3), (123, 4)]:
        r = prng.Rng(seed, stream)
        out["uint32"][f"{seed},{stream}"] = [r.uint32() for _ in range(5)]
        r = prng.Rng(seed, stream)
        out["random"][f"{seed},{stream}"] = [r.random() for _ in range(5)]
        r = prng.Rng(seed, stream)
        out["normal"][f"{seed},{stream}"] = r.normal(5).tolist()
        out["permutation"][f"{seed},{stream}"] = prng.Rng(seed, stream).permutation(10).tolist()
    st = c.init_state(3, 4, seed=5, w_scale=0.1)
    out["init_state_k3_d4_seed5_wscale0.1"] = dict(W=st.W.tolist(), M=st.M.tolist(), theta=st.theta.tolist())
    return out


def _inference_fixture():
    """Small activity-solve cases for every psi (random M > 0, drives), solved to 1e-13."""
    cases = []
    rng = prng.Rng(11, 6)
    for psi, lam in (("signed", 0.0), ("nonneg", 0.0), ("l1", 0.15), ("nonneg_l1", 0.15)):
        k, T = 5, 6
        A = rng.normal(k * k).reshape(k, k)
        M = A @ A.T / k + 0.2 * np.eye(k)
        U = rng.normal(k * T).reshape(k, T)
        spec = c.Spec(psi=psi, lam=lam)
        Y, info = c.solve_activity(M, U, spec, tol=1e-13)
        cases.append(dict(psi=psi, lam=lam, M=M.tolist(), U=U.tolist(), Y=Y.tolist(), residual=info["residual"]))
    return cases


def build(results_dir, out_dir=None):
    R = _load(results_dir)
    out_dir = Path(out_dir) if out_dir else presets.SITE_DATA
    fx_dir = out_dir / "fixtures"
    fx_dir.mkdir(parents=True, exist_ok=True)
    # datasets
    ds = {}
    for name in presets.DATASETS:
        dfx = presets.dataset_fixture(name)
        (fx_dir / f"dataset_{name}.json").write_text(json.dumps(dfx, separators=(",", ":")))
        X = np.array(dfx["X"])
        ds[name] = dict(label=presets.DATASETS[name]["label"], builder=presets.DATASETS[name]["builder"],
                        params=presets.DATASETS[name]["params"], d=int(X.shape[0]), T=int(X.shape[1]),
                        fixture=f"fixtures/dataset_{name}.json")
    states = []
    for st in presets.STATES:
        sid = st["id"]
        val = R.get(f"validate__{sid}")
        fxr = R.get(f"fixture__{sid}")
        entry = dict(st)
        if val is None or fxr is None:
            entry.update(status="unvalidated", note=(st["note"] + " (validation missing)").strip())
            states.append(entry)
            continue
        ex = _expected(st, val)
        entry["expected"] = ex
        th = _theory(st)
        if th:
            entry["theory"] = th
            ac = ex.get("at_criterion", {}).get("spectrum")
            if ac:
                tv = np.array(th["output_variance"])
                dev = max(float(np.abs(np.array(sp[:len(tv)]) / tv - 1).max()) for sp in ac["all"])
                ex["at_criterion"]["spectrum_rel_dev_max"] = dev
                ex["spectrum_tol_at_criterion"] = max(1e-3, 2 * dev)
        steps_crit = [s for s in ex.get("steps_to_1e-04", {}).get("all", []) if s is not None]
        failing = st["criterion"].get("expect_failure", False)
        if failing:
            entry["status"] = "replay"
        elif steps_crit and all(s >= 0 for s in steps_crit) and max(steps_crit) <= LIVE_BUDGET:
            entry["status"] = "live"
        else:
            entry["status"] = "replay"
        entry["live_budget_steps"] = int(1.5 * max(steps_crit)) if steps_crit and min(steps_crit) >= 0 else None
        (fx_dir / f"{sid}.json").write_text(json.dumps(fxr["fixture"], separators=(",", ":")))
        entry["fixture"] = f"fixtures/{sid}.json"
        if entry["status"] == "replay":
            rep = fxr.get("replay") or presets.make_replay(st)
            (fx_dir / f"{sid}.replay.json").write_text(json.dumps(rep, separators=(",", ":")))
            entry["replay"] = f"fixtures/{sid}.replay.json"
        else:
            entry["replay"] = None
        states.append(entry)
    trans = []
    for i, tr in enumerate(presets.TRANSITIONS["warm"]):
        r = R.get(f"transition__{i:02d}")
        t = dict(**{"from": tr["frm"], "to": tr["to"]})
        if r:
            runs = r["runs"]
            t["validated"] = dict(seeds=[x["seed"] for x in runs], reasons=[x["reason"] for x in runs],
                                  J=[x["J"] for x in runs], steps_to_1e_04=[x.get("steps_to_1e-04") for x in runs],
                                  J_at_criterion=[x.get("at_criterion", {}).get("J") for x in runs],
                                  n_live=[x.get("n_live") for x in runs] if "n_live" in runs[0] else None,
                                  spectrum=[x.get("spectrum") for x in runs] if "spectrum" in runs[0] else None)
        tf = R.get(f"transitionfx__{i:02d}")
        if tf:
            path = fx_dir / f"transition_{i:02d}.json"
            path.write_text(json.dumps(tf, separators=(",", ":")))
            t["fixture"] = f"fixtures/transition_{i:02d}.json"
        trans.append(t)
    (fx_dir / "prng.json").write_text(json.dumps(_prng_fixture(), indent=0))
    (fx_dir / "inference.json").write_text(json.dumps(presets._r(_inference_fixture(), 15), separators=(",", ":")))
    hashes = sorted({r.get("source_sha256") for name, r in R.items()
                     if name.startswith(("validate__", "transition__")) and isinstance(r, dict)} - {None})
    local = presets.source_sha256()
    manifest = dict(
        schema_version=presets.SCHEMA_VERSION,
        generated=dict(by="uv run python -m nmf.presets build <results_dir>",
                       git_at_build=presets.git_rev(), git_dirty_at_build=presets.git_dirty(),
                       nmf_source_sha256_of_runs=hashes, nmf_source_sha256_at_build=local,
                       consistent=(hashes == [local]),
                       date=datetime.date.today().isoformat(), results_dir=str(results_dir),
                       note="nmf_source_sha256 hashes nmf/*.py (presets.source_sha256); the runs and the build "
                            "used the same code iff `consistent`. git_at_build is the commit checked out when "
                            "the manifest was assembled (the outputs are committed afterwards)."),
        conventions=_conventions(),
        datasets=ds,
        dials=_dials(),
        states=states,
        unavailable=presets.UNAVAILABLE,
        hero_grid=presets.hero_grid(),
        transitions=dict(default=presets.TRANSITIONS["default"], warm=trans),
    )
    (out_dir / "presets.json").write_text(json.dumps(presets._r(manifest, 10), indent=1))
    return manifest


def _conventions():
    return dict(
        notation="docs/MATH.md section 1; columns of X (d x T) and Y (k x T) are samples; <.> = mean over columns",
        objective="L = beta/2 |W|^2 - S(M) - beta/(2 alpha) |theta|^2 + < 1/2 y'My - y'Wx + theta'y + psi(y) >",
        inference=dict(
            problem="y = argmin 1/2 y'My - y'u + psi(y), u = W x - theta",
            solver="cyclic coordinate descent a = 0..k-1 with the f-I curve y_a = prox(h_a)/M_aa, "
                   "h_a = u_a - sum_{b != a} M_ab y_b (any convergent solver gives the same unique optimum)",
            residual="max_{a,t} |y - prox_psi(y - (M y - u))| (prox with unit step); stop below tol",
            fixture_tol=presets.FIXTURE_INFER_TOL, recommended_browser_tol=1e-10,
            warm_start="batch mode warm-starts from the previous step's Y; online mode starts each sample from y = 0",
            dormant=f"units with M_aa <= {c.DORMANT_REL:g} * max_b M_bb are held at y = 0 (constrained psi only)"),
        prox=dict(signed="v", nonneg="max(v, 0)", l1="sign(v) max(|v| - lam, 0)", nonneg_l1="max(v - lam, 0)"),
        batch_update="each step: Y = infer(state, X); then simultaneously W += eta_W (Y X'/T - beta W), "
                     "M += eta_M (Y Y'/T - g(M)), theta += eta_theta (alpha mean(Y) - beta theta); "
                     "M is re-symmetrised (M + M')/2; g(M) = gamma M^(p-1) (gamma I at p = 1, gamma M at p = 2, "
                     "eigendecomposition otherwise)",
        online_update="each epoch draws a Fisher-Yates permutation of 0..T-1 from stream 3 (one Rng per run, "
                      "seeded with the run seed); for each sample t: y = infer from 0; W += eta_W (y x' - beta W); "
                      "M += eta_M (y y' - g(M)); theta += eta_theta (alpha y - beta theta)",
        learn_residual="max over (W, M, theta) of |update term|_F / |beta W|_F, |g(M)|_F, |beta theta|_F "
                       "(denominators floored at 1e-12). When alpha = 0 and theta != 0 (a warm start from a shifted "
                       "state), the theta term is |beta theta|_F / |beta W|_F instead (theta must decay to 0); when "
                       "alpha = 0 and theta = 0 it is absent. nmf/circuit.py::learn_residual",
        prng=dict(algorithm="mulberry32 on uint32, initial state 16*seed + stream",
                  streams=dict(W=prng.STREAM_W, M=prng.STREAM_M, order=prng.STREAM_ORDER, data=prng.STREAM_DATA,
                               shuffle=prng.STREAM_SHUFFLE),
                  uniform="uint32 / 2^32", normal="sqrt(-2 ln(1 - u1)) cos(2 pi u2), two uniforms per normal",
                  permutation="Fisher-Yates from the top: for i = n-1..1, j = floor(u (i+1)), swap(i, j)",
                  fixture="fixtures/prng.json"),
        init="random: W0 = w_scale * normal(k*d) reshaped row-major (stream 1), M0 = m0 I, theta0 = 0; "
             "warm: the converged reference weights of the source state for the same seed",
        field_stats=dict(live_rel=analysis.LIVE_REL, support_rel=analysis.SUPPORT_REL, cover_rel=analysis.COVER_REL,
                         lobe_rel=analysis.LOBE_REL, doc="nmf/analysis.py module docstring"),
        status=dict(live=f"every validation seed reaches learn_res < 1e-4 within {LIVE_BUDGET} batch steps",
                    replay="precomputed trace (frames of W, M, theta); the browser recomputes Y by inference",
                    unvalidated="validation missing: do not offer"),
        tolerances="see site/data/README.md",
    )


def _dials():
    return dict(
        matrix=[
            dict(id="geometric", label="Geometric similarity  K = X'X", alpha=0.0, datasets=["ring"]),
            dict(id="shifted", label="Shifted similarity  K - alpha 1 1'", alpha=presets.ALPHA_SHIFT, datasets=["ring"]),
            dict(id="predictive", label="Predictive similarity  G G' (fixed predictive features)",
                 datasets=["rotation_pred"]),
            dict(id="predictive_shuffled", label="Control: pairing shuffled", control=True, datasets=["rotation_shuf"]),
            dict(id="increments_geometric", label="Control: raw increments (geometry only)", control=True,
                 datasets=["rotation_geom"]),
            dict(id="gauss", label="Gaussian cloud (section 4 spectrum figure)", datasets=["gauss"]),
        ],
        constraint=[
            dict(id="signed", psi="signed", label="signed (linear)"),
            dict(id="nonneg", psi="nonneg", label="nonnegative (rectified)"),
            dict(id="l1", psi="l1", label="signed sparse (soft threshold)"),
            dict(id="nonneg_l1", psi="nonneg_l1", label="nonnegative sparse (threshold-linear)"),
        ],
        penalty=[
            dict(id="decay", p=2.0, label="lateral decay  dM ~ yy' - M"),
            dict(id="whiten", p=1.0, label="covariance target  dM ~ yy' - I"),
            dict(id="p=1.5", p=1.5, label="power  dM ~ yy' - M^(p-1), p = 1.5"),
            dict(id="p=3", p=3.0, label="power  dM ~ yy' - M^(p-1), p = 3 (needs rho = eta_M/eta_W > rho*)"),
        ],
        p_slider=dict(dataset="gauss", values=[1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0],
                      states=[f"gauss.signed.p{str(v).replace('.', '_')}" for v in
                              (1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0)],
                      endpoint="p = 1 is computed with g(M) = gamma I exactly (the whitening target); "
                               "M^(p-1) -> I as p -> 1+ for M > 0, so the slider is continuous there. "
                               "Values between grid points are not validated; snap the slider to the grid.",
                      theory="output variance s_i = gamma (sigma_i / beta)^(p-1) (MATH.md 4.2.1)"),
    )
