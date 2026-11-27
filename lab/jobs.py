"""Job functions (pure: cfg dict -> JSON-able dict), run locally or fanned out by lab/modal_job.py."""
import time

import numpy as np

from nmf import analysis, circuit as c, data


def _spec(cfg):
    keys = ("psi", "lam", "alpha", "p", "beta", "gamma")
    return c.Spec(**{k: cfg[k] for k in keys if k in cfg})


def _log_steps(n, m=60):
    s = np.unique(np.r_[0, np.round(np.logspace(0, np.log10(max(n, 1)), m)).astype(int)])
    return set(int(v) for v in s if v <= n)


def learn(cfg):
    """Run one circuit learning trajectory and summarise it."""
    t0 = time.time()
    D = data.build(cfg["dataset"], **cfg.get("data", {}))
    X = D["X"]
    spec = _spec(cfg)
    k = cfg["k"]
    if cfg.get("warm_from"):
        w = learn({**cfg["warm_from"], "keep_state": True})
        st = c.State(np.array(w["state"]["W"]), np.array(w["state"]["M"]), np.array(w["state"]["theta"]))
    else:
        st = c.init_state(k, X.shape[0], seed=cfg["seed"], w_scale=cfg.get("w_scale", 0.1),
                          m0=cfg.get("m0", 1.0), nonneg_w=cfg.get("nonneg_w", False))
    eta = cfg["eta"]
    rho = cfg.get("rho", 1.0)
    rates = c.Rates(eta, eta * rho, eta * cfg.get("rho_theta", rho))
    mode = cfg.get("mode", "batch")
    out = dict(cfg=cfg)
    if mode == "batch":
        n = cfg.get("n_steps", 5000)
        r = c.run_batch(st, X, spec, rates, n, tol=cfg.get("tol", 1e-9), record_every=cfg.get("record_every", 10),
                        infer_tol=cfg.get("infer_tol", 1e-10))
        lr = np.array(r.trace.get("learn_res", []))
        steps = np.array(r.trace.get("step", []))
        hits = {}
        for tol in (1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8):
            i = np.nonzero(lr < tol)[0]
            hits[f"{tol:.0e}"] = int(steps[i[0]]) if len(i) else -1
        out.update(reason=r.reason, steps=r.steps, hits=hits,
                   trace=dict(step=steps.tolist(), J=r.trace.get("J", []), learn_res=lr.tolist(),
                              gram_err=r.trace.get("gram_err", [])))
    else:
        ne = cfg.get("n_epochs", 100)
        sched = None
        if cfg.get("anneal"):
            e0 = cfg["anneal"]
            sched = lambda ep: e0 / (e0 + ep)  # noqa: E731
        r = c.run_online(st, X, spec, rates, ne, seed=cfg.get("order_seed", cfg["seed"]),
                         record_every_epoch=cfg.get("record_every_epoch", 5), rate_schedule=sched)
        out.update(reason=r.reason, steps=r.steps,
                   trace=dict(step=r.trace["step"], J=r.trace["J"], learn_res=r.trace["learn_res"],
                              gram_err=r.trace["gram_err"]))
    Y = r.Y
    out["J"] = c.J_value(Y, X, spec)
    out["gram_err"] = c.gram_error(Y, X, spec)
    out["learn_res"] = c.learn_residual(r.state, Y, X, spec)
    if "theta" in D:
        fs = analysis.field_stats(Y, D["theta"])
        out["fields"] = dict(n_live=fs["n_live"], spacing_cv=fs["spacing_cv"], coverage=fs["coverage"],
                             width=fs["width"].tolist(), lobes=fs["lobes"].tolist(),
                             major_lobes=fs["major_lobes"].tolist(),
                             centre_deg=np.degrees(fs["centre"]).tolist(), frac_negative=fs["frac_negative"])
    if "phase" in D:
        out["phase_lock"] = analysis.phase_lock(np.abs(Y), D["phase"]).tolist()
        out["decode_err_deg"], out["decode_cov"] = analysis.phase_decode_error(np.abs(Y), D["phase"])
    out["spectrum"] = analysis.output_spectrum(Y).tolist()
    out["dormant"] = int(c.dormant_mask(r.state.M).sum()) if spec.psi != "signed" else 0
    if cfg.get("keep_state"):
        out["state"] = dict(W=r.state.W.tolist(), M=r.state.M.tolist(), theta=r.state.theta.tolist())
    out["seconds"] = time.time() - t0
    return out


JOBS = dict(learn=learn)


def run(cfg):
    return JOBS[cfg.get("job", "learn")](cfg)


# ----------------------------------------------------------------------------- section 3 correspondence
def _gram_dist(A, B, ref):
    return float(np.linalg.norm(A.T @ A - B.T @ B) / ref)


def _circuit_codes(X, spec, k, eta, n, seed, w_scale, rho=1.0, mode="batch", order_seed=None):
    st = c.init_state(k, X.shape[0], seed=seed, w_scale=w_scale)
    if mode == "batch":
        codes = []
        c.run_batch(st, X, spec, c.Rates(eta, eta * rho, eta * rho), n, tol=0, record_every=0,
                    infer_tol=1e-11, callback=lambda m, s, Y: codes.append(Y.copy()))
        return st, codes
    # online: code (frozen-weight batch inference) at the start of each epoch and at the end
    codes = []
    c.run_online(st, X, spec, c.Rates(eta, eta * rho, eta * rho), n,
                 seed=order_seed if order_seed is not None else seed, record_every_epoch=0,
                 epoch_callback=lambda ep, s: codes.append(c.infer(s, X, spec, tol=1e-11)[0]))
    return st, codes


def _pad(codes, n):
    """Pad a trajectory that stopped early (divergence) with its last code; returns (codes, stopped)."""
    stopped = len(codes) < n + 1
    while len(codes) < n + 1:
        codes.append(codes[-1])
    return codes, stopped


def _traj_misfit(cc, ic, checkpoints):
    ref = np.linalg.norm(cc[-1].T @ cc[-1])
    d = [_gram_dist(cc[n], ic[n], ref) for n in checkpoints]
    return float(np.mean(d)), float(np.max(d))


def correspond(cfg):
    """Fit and score the factorization iterate against the circuit (MATH.md section 3).
    cfg: dataset, k, psi/lam/alpha, eta (designated), n (steps), seeds_heldout, eta_factors, w_scale."""
    from scipy.optimize import minimize_scalar
    from nmf import iterate as it
    t0 = time.time()
    D = data.build(cfg["dataset"], **cfg.get("data", {}))
    X = D["X"]
    spec = _spec(cfg)
    k, eta, n = cfg["k"], cfg["eta"], cfg["n"]
    ws = cfg.get("w_scale", 0.1)
    chk = sorted(set(np.linspace(0, n, 41).astype(int).tolist()))
    out = dict(cfg=cfg, checkpoints=chk)

    def iter_codes(Y0, s, precond, P0=None):
        r = it.run(Y0, X, spec, s, n, precond=precond, P0=P0, eta_P=eta if precond.startswith("ema") else None,
                   record_every=0, keep_codes=True)
        cs = r["codes"]
        while len(cs) < n + 1:          # a diverged iterate keeps its last finite code
            cs.append(cs[-1])
        return cs

    st, cc = _circuit_codes(X, spec, k, eta, n, cfg.get("seed", 0), ws)
    cc, _ = _pad(cc, n)
    # analytic: EMA-preconditioned (memoryless) iterate with s = eta, P0 = M0
    ema = iter_codes(cc[0], eta, "ema", P0=st.M)
    out["ema_designated"] = _traj_misfit(cc, ema, chk)
    # fitted: plain proximal gradient with s = c * eta
    def f(logc):
        return _traj_misfit(cc, iter_codes(cc[0], eta * np.exp(logc), "none"), chk)[0]
    res = minimize_scalar(f, bounds=(np.log(0.05), np.log(50.0)), method="bounded", options=dict(xatol=1e-3))
    cfit = float(np.exp(res.x))
    out["plain_fit"] = dict(c=cfit, misfit_designated=_traj_misfit(cc, iter_codes(cc[0], eta * cfit, "none"), chk),
                            misfit_c1=_traj_misfit(cc, iter_codes(cc[0], eta, "none"), chk))
    held = []
    for s in cfg.get("seeds_heldout", [1, 2, 3, 4]):
        st2, cc2 = _circuit_codes(X, spec, k, eta, n, s, ws)
        cc2, _ = _pad(cc2, n)
        held.append(dict(seed=s, eta=eta,
                         plain=_traj_misfit(cc2, iter_codes(cc2[0], eta * cfit, "none"), chk),
                         ema=_traj_misfit(cc2, iter_codes(cc2[0], eta, "ema", P0=st2.M), chk)))
    for fct in cfg.get("eta_factors", [0.5, 2.0]):
        e2 = eta * fct
        st2, cc2 = _circuit_codes(X, spec, k, e2, n, cfg.get("seed", 0), ws)
        cc2, stopped = _pad(cc2, n)
        r_none = it.run(cc2[0], X, spec, e2 * cfit, n, precond="none", record_every=0, keep_codes=True)["codes"]
        while len(r_none) < n + 1:
            r_none.append(r_none[-1])
        r_ema = it.run(cc2[0], X, spec, e2, n, precond="ema", P0=st2.M, eta_P=e2, record_every=0, keep_codes=True)["codes"]
        while len(r_ema) < n + 1:
            r_ema.append(r_ema[-1])
        held.append(dict(seed=cfg.get("seed", 0), eta=e2, circuit_stopped=stopped,
                         plain=_traj_misfit(cc2, r_none, chk), ema=_traj_misfit(cc2, r_ema, chk)))
    out["heldout"] = held
    # objective curves on the designated run (for the figure)
    out["J_circuit"] = [c.J_value(cc[m], X, spec) for m in chk]
    out["J_plain"] = [c.J_value(y, X, spec) for y in [iter_codes(cc[0], eta * cfit, "none")[m] for m in chk]]
    out["J_ema"] = [c.J_value(ema[m], X, spec) for m in chk]
    out["seconds"] = time.time() - t0
    return out


def online_vs_batch(cfg):
    """Online circuit (per-sample rate eta_o) against the batch circuit at eta_b = c (1 - (1 - eta_o)^T),
    x-axis = epochs = batch steps ((1 - (1-eta_o)^T) is the weight one epoch of exponential averaging
    gives to that epoch's statistics; ~ T eta_o for small T eta_o). Fits c on the designated seed;
    scores held-out seeds."""
    from scipy.optimize import minimize_scalar
    t0 = time.time()
    D = data.build(cfg["dataset"], **cfg.get("data", {}))
    X = D["X"]
    T = X.shape[1]
    spec = _spec(cfg)
    k, eo, n = cfg["k"], cfg["eta_o"], cfg["n_epochs"]
    ws = cfg.get("w_scale", 0.1)
    chk = sorted(set(np.linspace(0, n, 31).astype(int).tolist()))
    st, oc = _circuit_codes(X, spec, k, eo, n, cfg.get("seed", 0), ws, mode="online")
    oc, _ = _pad(oc, n)

    eb0 = 1.0 - (1.0 - eo) ** T

    def batch_codes(eb, seed):
        cs = _circuit_codes(X, spec, k, eb, n, seed, ws)[1]
        while len(cs) < n + 1:          # a diverged run keeps its last code (and scores badly)
            cs.append(cs[-1])
        return cs
    def f(logc):
        return _traj_misfit(oc, batch_codes(eb0 * np.exp(logc), cfg.get("seed", 0)), chk)[0]
    res = minimize_scalar(f, bounds=(np.log(0.2), np.log(min(5.0, 0.95 / eb0))), method="bounded",
                          options=dict(xatol=2e-3))
    cfit = float(np.exp(res.x))
    out = dict(cfg=cfg, eta_b0=eb0, c=cfit,
               misfit_designated=_traj_misfit(oc, batch_codes(eb0 * cfit, cfg.get("seed", 0)), chk),
               misfit_c1=_traj_misfit(oc, batch_codes(eb0, cfg.get("seed", 0)), chk))
    held = []
    for s in cfg.get("seeds_heldout", [1, 2]):
        _, oc2 = _circuit_codes(X, spec, k, eo, n, s, ws, mode="online")
        oc2, _ = _pad(oc2, n)
        held.append(dict(seed=s, misfit=_traj_misfit(oc2, batch_codes(eb0 * cfit, s), chk),
                         misfit_c1=_traj_misfit(oc2, batch_codes(eb0, s), chk)))
    out["heldout"] = held
    out["seconds"] = time.time() - t0
    return out


JOBS.update(correspond=correspond, online_vs_batch=online_vs_batch)


# ----------------------------------------------------------------------------- preset manifest jobs
def preset_validate(cfg):
    from nmf import presets
    return presets._r(presets.validate(presets.STATE_BY_ID[cfg["state"]]), 12)


def preset_fixture(cfg):
    from nmf import presets
    st = presets.STATE_BY_ID[cfg["state"]]
    out = dict(fixture=presets.make_fixture(st))
    if st["status"] == "replay":
        out["replay"] = presets.make_replay(st)
    return out


def preset_transition(cfg):
    from nmf import presets
    return presets._r(presets.validate_transition(presets.TRANSITIONS["warm"][cfg["index"]]), 12)


def preset_transition_fixture(cfg):
    from nmf import presets
    return presets.make_transition_fixture(presets.TRANSITIONS["warm"][cfg["index"]])


JOBS.update(preset_validate=preset_validate, preset_fixture=preset_fixture, preset_transition=preset_transition,
            preset_transition_fixture=preset_transition_fixture)
