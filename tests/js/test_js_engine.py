"""Runs the JS engine's parity tests (tests/js/*.test.mjs) under Node, so `uv run pytest` covers them.

Before running Node it writes a reference from the Python package for what the fixtures do not hold:
factorization-iterate trajectories (every preconditioner, the whitening iterate) and the section-7 weight
readouts and code readouts at every fixture's final state. Node is required: the test fails, not skips,
without it."""
import json
import math
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

from nmf import analysis, circuit as c, iterate as it, presets, readout as ro

ROOT = Path(__file__).resolve().parents[2]
SITE = ROOT / "site" / "data"
MANIFEST = json.loads((SITE / "presets.json").read_text())
STATES = {s["id"]: s for s in MANIFEST["states"]}

# (state, preconditioner, step s, steps, spec override)
ITERATE_CASES = [
    ("gauss.signed.p2_0", "none", 0.05 * 2.19, 60, None),
    ("gauss.signed.p2_0", "full", 0.05, 60, None),
    ("gauss.signed.p2_0", "ema", 0.05, 60, None),
    ("gauss.signed.p3_0", "none", 0.05, 60, None),
    ("gauss.signed.p1_5", "diag", 0.05, 60, None),
    ("gauss.signed.p1_0", "none", 0.01, 60, None),
    ("ring.shifted.signed.decay", "none", 0.01, 40, dict(p=1.0)),
    ("ring.shifted.nonneg.decay", "none", 0.3 * 14.0, 60, None),
    ("ring.shifted.nonneg.decay", "ema", 0.3, 60, None),
    ("ring.shifted.nonneg.decay", "ema_memory", 0.3, 60, None),
    ("ring.geometric.l1.decay", "none", 0.2 * 9.5, 60, None),
    ("ring.geometric.l1.decay", "ema_memory", 0.2, 40, None),
    ("ring.shifted.nonneg_l1.decay", "diag", 0.5, 40, None),
    ("rotation.predictive.nonneg.decay", "none", 0.3 * 8.2, 60, None),
]
RECORD_AT = (1, 2, 5, 10, 20, 40, 60)


def _clean(x):
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return _clean(x.tolist())
    if isinstance(x, (np.floating, float)):
        x = float(x)
        return x if math.isfinite(x) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def _dataset(name):
    j = json.loads((SITE / MANIFEST["datasets"][name]["fixture"]).read_text())
    D = {k: np.array(j[k]) for k in ("X", "theta", "phi", "phase") if k in j}
    if "total" in j:
        D["total"] = j["total"]
    return D


def _fixture_state(sid, which="init"):
    fx = json.loads((SITE / STATES[sid]["fixture"]).read_text())
    s = fx["init"] if which == "init" else fx["batch"]["final"]
    return c.State(np.array(s["W"], float), np.array(s["M"], float), np.array(s["theta"], float))


def iterate_reference():
    out = []
    for sid, precond, s, n, override in ITERATE_CASES:
        st = STATES[sid]
        spec = c.Spec(**{**st["spec"], **(override or {})})
        X = _dataset(st["dataset"])["X"]
        s0 = _fixture_state(sid)
        Y0, _ = c.infer(s0, X, spec, tol=1e-12)
        P0 = None
        if precond == "ema":
            P0 = s0.M
        elif precond == "ema_memory":
            P0 = (s0.M, c.drive(s0, X) - s0.M @ Y0)
        r = it.run(Y0, X, spec, s, n, precond=precond, P0=P0, eta_P=s if precond.startswith("ema") else None,
                   keep_codes=True)
        codes = r["codes"]
        out.append(dict(state=sid, precond=precond, s=s, n=n, spec=override, J=r["trace"]["J"], res=r["trace"]["res"],
                        codes={str(m): codes[m] for m in RECORD_AT if m < len(codes)}))
    return out


def readout_reference():
    out = {}
    for sid, st in STATES.items():
        spec = presets.spec_of(st)
        D = _dataset(st["dataset"])
        X = D["X"]
        s = _fixture_state(sid, "final")
        Y, info = c.infer(s, X, spec, tol=1e-12)
        r = dict(J=c.J_value(Y, X, spec), gram_err=c.gram_error(Y, X, spec), learn_res=c.learn_residual(s, Y, X, spec),
                 kkt_gap=ro.kkt_gap(s.W, s.M, spec), coactivation=ro.coactivation(s.M), Y=Y)
        r.update(presets.readouts(Y, s.M, X, D, spec))
        if spec.p == 1:
            r["whiten_viol"] = c.whitening_violation(Y, spec)
        if spec.psi == "signed":
            r["filters"] = ro.filters(s.W, s.M)
            r["output_cov"] = ro.output_cov(s.W, s.M, spec.beta)
            r["retained_cov"] = ro.retained_cov(s.W, s.M, spec.beta)
            r["commutator"] = ro.commutator(s.W, s.M)
            mu, om = ro.spectral_pairs(s.W, s.M)
            r["spectral_pairs"] = dict(mu=mu, omega=om)
            if spec.alpha == 0:
                e1 = ro.estimate_p(s.W, s.M, beta=spec.beta, gamma=spec.gamma)
                e2 = ro.estimate_p(s.W, s.M, beta=spec.beta)
                r["estimate_p_known"] = dict(p=e1["p"], per_mode=e1["per_mode"], identifiable=e1["identifiable"])
                r["estimate_p_free"] = dict(p=e2["p"], log_gain=e2["log_gain"], identifiable=e2["identifiable"])
        if "theta" in D:
            fs = analysis.field_stats(Y, D["theta"])
            r["field_stats"] = dict(live=fs["live"], centre=fs["centre"], resultant=fs["resultant"], peak=fs["peak"],
                                    width=fs["width"], lobes=fs["lobes"], major_lobes=fs["major_lobes"])
            wc, wr = ro.w_row_centre(s.W, D["phi"])
            r["w_row_centre"] = dict(centre=wc, resultant=wr)
            cm, pk = ro.field_centre(Y, D["theta"])
            r["field_centre"] = dict(centre=cm, peak=pk)
            v = np.full(X.shape[0], 1.0 / D["total"])
            r["mean_rate_code"] = ro.mean_rate_from_code(s.W, v, spec)
            if spec.alpha > 0:
                r["mean_rate_theta"] = ro.mean_rate_from_theta(s.theta, spec)
                r["estimate_alpha"] = ro.estimate_alpha(s.W, s.theta, v)
                r["lifetime_sparseness"] = ro.lifetime_sparseness(s.theta, s.M, spec)
            if spec.psi == "nonneg_l1":
                r["estimate_lam"] = ro.estimate_lam(s.W, s.M, s.theta, spec, ro.mean_rate_from_code(s.W, v, spec))
        if "phase" in D:
            r["phase_lock"] = analysis.phase_lock(Y, D["phase"])
            r["phase_r2"] = analysis.phase_r2(Y, D["phase"])
            err, frac = analysis.phase_decode_error(Y, D["phase"])
            r["decode"] = dict(err=err, frac=frac)
        out[sid] = r
    return out


def test_js_engine(tmp_path):
    node = shutil.which("node")
    assert node, "Node.js is required for the JS engine parity tests (tests/js); install it, do not skip"
    ref = tmp_path / "pyref.json"
    ref.write_text(json.dumps(_clean(dict(iterate=iterate_reference(), readouts=readout_reference()))))
    files = sorted(str(p) for p in (ROOT / "tests" / "js").glob("*.test.mjs"))
    assert files
    env = dict(os.environ, NMF_PYREF=str(ref))
    r = subprocess.run([node, "--test", "--test-reporter=dot", *files], cwd=ROOT, env=env, capture_output=True,
                       text=True, timeout=1800)
    assert r.returncode == 0, (r.stdout[-6000:] + "\n" + r.stderr[-4000:])
