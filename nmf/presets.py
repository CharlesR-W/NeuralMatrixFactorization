"""The preset manifest: every hero state the site may offer, how it is run, and how it was validated.

    uv run python -m nmf.presets validate-local <state_id> [--seeds 0,1,2,3,4]   # one state, local
    uv run python -m nmf.presets units > units.json                             # Modal units (lab/modal_job.py)
    uv run python -m nmf.presets build <results_dir>                            # write site/data/presets.json + fixtures

A state is fully specified by: dataset, k, Spec (psi, lam, alpha, p, beta, gamma), learning rates,
initial condition (random seed recipe, or a warm start from another state's converged weights), the
batch step budget with its stopping rule, and optionally an online recipe. Validation runs every
state from seeds 0-4 (batch) and 0-2 (online) and records the spread of every expected value.
"""
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from . import analysis, circuit as c, data, iterate as it

ROOT = Path(__file__).resolve().parents[1]
SITE_DATA = ROOT / "site" / "data"
SCHEMA_VERSION = 1
FIXTURE_INFER_TOL = 1e-12
CHECKPOINTS = (0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000)
VALIDATION_SEEDS = (0, 1, 2, 3, 4)
ONLINE_SEEDS = (0, 1, 2)

# ----------------------------------------------------------------------------- datasets
ROTATION_PARAMS = dict(data.ROTATION_DEFAULT)
DATASETS = {
    "ring": dict(builder="ring", params=dict(data.RING_DEFAULT),
                 label="Population code on a ring (16 inputs, 120 stimuli)"),
    "gauss": dict(builder="gauss", params=dict(data.GAUSS_DEFAULT),
                  label="Gaussian cloud, 8 dimensions, exact sample spectrum"),
    "rotation_pred": dict(builder="rotation_pred", params=ROTATION_PARAMS,
                          label="Noisy rotation + nuisance: predictive features B p_t"),
    "rotation_shuf": dict(builder="rotation_shuf", params=ROTATION_PARAMS,
                          label="Control: same past increments, future pairing shuffled"),
    "rotation_geom": dict(builder="rotation_geom", params=ROTATION_PARAMS,
                          label="Control: raw past increments p_t (geometric similarity)"),
}


def load_dataset(name):
    d = DATASETS[name]
    return data.build(d["builder"], **d["params"])


# ----------------------------------------------------------------------------- states
def _state(sid, dataset, dials, k, spec, eta, rho=1.0, init=None, max_steps=20000, stop=1e-8,
           online=None, status="live", note="", criterion=None):
    return dict(id=sid, dataset=dataset, dials=dials, k=k, spec=spec,
                rates=dict(eta_W=eta, eta_M=eta * rho, eta_theta=eta * rho),
                init=init or dict(kind="random", w_scale=0.1, m0=1.0),
                batch=dict(max_steps=max_steps, stop_learn_res=stop), online=online, status=status,
                note=note, criterion=criterion or dict(learn_res=1e-4))


def _sp(psi="signed", lam=0.0, alpha=0.0, p=2.0, beta=1.0, gamma=1.0):
    return dict(psi=psi, lam=lam, alpha=alpha, p=p, beta=beta, gamma=gamma)


def _d(matrix, constraint, penalty):
    return dict(matrix=matrix, constraint=constraint, penalty=penalty)


ALPHA_SHIFT = 0.2
STATES = [
    # ---- ring, geometric similarity K = X'X
    _state("ring.geometric.signed.decay", "ring", _d("geometric", "signed", "decay"), 7, _sp(), 0.05,
           online=dict(eta=0.01, epochs=300)),
    _state("ring.geometric.signed.whiten", "ring", _d("geometric", "signed", "whiten"), 7, _sp(p=1.0), 0.005,
           note="Whitening the 7 retained modes (variances 0.30 down to 0.026) is stiff: eta_W above ~0.01 "
                "loses positive-definiteness of M."),
    _state("ring.geometric.signed.p1_5", "ring", _d("geometric", "signed", "p=1.5"), 7, _sp(p=1.5), 0.05),
    _state("ring.geometric.signed.p3", "ring", _d("geometric", "signed", "p=3"), 7, _sp(p=3.0), 0.02, rho=8.0,
           note="Needs rho = eta_M/eta_W above rho* = 5.42 for this spectrum: at rho = 1 or 2 the principal fixed "
                "point is linearly unstable and 40 of 40 runs failed (MATH.md 4.2.3)."),
    _state("ring.geometric.nonneg.decay", "ring", _d("geometric", "nonneg", "decay"), 7, _sp("nonneg"), 0.3,
           online=dict(eta=0.01, epochs=300)),
    _state("ring.geometric.l1.decay", "ring", _d("geometric", "l1", "decay"), 7, _sp("l1", lam=0.002), 0.2,
           init=dict(kind="random", w_scale=0.5, m0=1.0), online=dict(eta=0.01, epochs=300),
           note="A unit can fall silent and stay silent under the l1 penalty (1 of 5 validation seeds ends "
                "with 6 live units)."),
    _state("ring.geometric.nonneg_l1.decay", "ring", _d("geometric", "nonneg_l1", "decay"), 7,
           _sp("nonneg_l1", lam=0.005), 0.2, init=dict(kind="warm", source="ring.geometric.nonneg.decay"),
           online=dict(eta=0.01, epochs=300)),
    # ---- ring, shifted similarity K - alpha 1 1'
    _state("ring.shifted.signed.decay", "ring", _d("shifted", "signed", "decay"), 7, _sp(alpha=ALPHA_SHIFT), 0.05),
    _state("ring.shifted.nonneg.decay", "ring", _d("shifted", "nonneg", "decay"), 7, _sp("nonneg", alpha=ALPHA_SHIFT),
           0.3, online=dict(eta=0.01, epochs=300)),
    _state("ring.shifted.nonneg_l1.decay", "ring", _d("shifted", "nonneg_l1", "decay"), 7,
           _sp("nonneg_l1", lam=0.01, alpha=ALPHA_SHIFT), 0.2,
           init=dict(kind="warm", source="ring.shifted.nonneg.decay"),
           online=dict(eta=0.01, epochs=300)),
    # ---- predictive similarity G G' (fixed predictive features)
    _state("rotation.predictive.nonneg.decay", "rotation_pred", _d("predictive", "nonneg", "decay"), 6, _sp("nonneg"),
           0.3, online=dict(eta=0.005, epochs=200)),
    _state("rotation.predictive.signed.decay", "rotation_pred", _d("predictive", "signed", "decay"), 2, _sp(), 0.05,
           note="Signed factors of G G' span the canonical (CCA) subspace; k = 2 = number of predictive dimensions."),
    _state("rotation.shuffled.nonneg.decay", "rotation_shuf", _d("predictive_shuffled", "nonneg", "decay"), 6,
           _sp("nonneg"), 0.3),
    _state("rotation.increments.nonneg.decay", "rotation_geom", _d("increments_geometric", "nonneg", "decay"), 6,
           _sp("nonneg"), 0.3),
    # ---- Gaussian cloud: the p-family (section 4)
] + [
    _state(f"gauss.signed.p{str(p).replace('.', '_')}", "gauss", _d("gauss", "signed", f"p={p}" if p not in (1.0, 2.0)
                                                                   else ("whiten" if p == 1.0 else "decay")),
           4, _sp(p=p), 0.05, rho=2.0, init=dict(kind="random", w_scale=0.3, m0=1.0),
           online=dict(eta=0.002, epochs=100) if p in (1.0, 2.0, 3.0) else None)
    for p in (1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0)
] + [
    _state("gauss.signed.whiten_rho1", "gauss", _d("gauss", "signed", "whiten"), 4, _sp(p=1.0), 0.05, rho=1.0,
           init=dict(kind="random", w_scale=0.3, m0=1.0), max_steps=3000, status="replay",
           criterion=dict(expect_failure=True),
           note="Deliberately unstable: rho = 1 < rho* = 1.27 for this spectrum. Shipped as a replay of the "
                "failure."),
]
STATE_BY_ID = {s["id"]: s for s in STATES}

UNAVAILABLE = [
    dict(dials=_d("geometric", "nonneg", "whiten"), dataset="ring",
         reason="Nonnegative outputs with a whitening target (which would force disjoint supports) diverged "
                "in 16 of 16 runs (k = 9, two gains, two rate ratios): units below the target power drive "
                "M_aa negative."),
    dict(dials=_d("shifted", "l1", "decay"), dataset="ring",
         reason="Converges, but to seed-dependent solutions (at lam = 0.002-0.01, 5 seeds give 3-4 distinct "
                "objective values and spacing CV 0.14-0.30); no single answer to show."),
    dict(dials=_d("predictive", "l1", "decay"), dataset="rotation_pred", reason="Not studied."),
    dict(dials=_d("predictive", "nonneg_l1", "decay"), dataset="rotation_pred", reason="Not studied."),
    dict(dials=_d("shifted", "signed", "whiten|p=1.5|p=3"), dataset="ring", reason="Not certified (not run)."),
    dict(dials=_d("predictive", "signed", "whiten|p=1.5|p=3"), dataset="rotation_pred", reason="Not certified (not run)."),
    dict(dials=_d("*", "nonneg|l1|nonneg_l1", "whiten|p=1.5|p=3"), dataset="*",
         reason="The p-family and the whitening target are certified for signed outputs only."),
]


def hero_grid():
    """Every hero dial combination -> the state id that realises it, or the reason it is greyed out."""
    out = []
    for m in ("geometric", "shifted", "predictive"):
        for cn in ("signed", "nonneg", "l1", "nonneg_l1"):
            for pe in ("decay", "whiten", "p=1.5", "p=3"):
                hit = [s["id"] for s in STATES if s["dials"] == _d(m, cn, pe)]
                if hit:
                    out.append(dict(matrix=m, constraint=cn, penalty=pe, state=hit[0]))
                    continue
                reason = None
                for u in UNAVAILABLE:
                    d = u["dials"]
                    if d["matrix"] in (m, "*") and cn in d["constraint"].split("|") and pe in d["penalty"].split("|"):
                        reason = u["reason"]
                        break
                out.append(dict(matrix=m, constraint=cn, penalty=pe, state=None,
                                reason=reason or "Not certified (not run)."))
    return out

# transitions: which dial changes warm-start (keep W, M, theta) and which reset
TRANSITIONS = dict(
    default="reset",
    warm=[
        dict(frm="ring.geometric.nonneg.decay", to="ring.geometric.nonneg_l1.decay"),
        dict(frm="ring.shifted.nonneg.decay", to="ring.shifted.nonneg_l1.decay"),
        dict(frm="ring.geometric.nonneg.decay", to="ring.shifted.nonneg.decay"),
        dict(frm="ring.shifted.nonneg.decay", to="ring.geometric.nonneg.decay"),
        dict(frm="ring.geometric.nonneg_l1.decay", to="ring.geometric.nonneg.decay"),
        dict(frm="ring.shifted.nonneg_l1.decay", to="ring.shifted.nonneg.decay"),
        dict(frm="ring.geometric.signed.decay", to="ring.geometric.signed.whiten"),
        dict(frm="ring.geometric.signed.whiten", to="ring.geometric.signed.decay"),
        dict(frm="ring.geometric.signed.decay", to="ring.geometric.signed.p1_5"),
        dict(frm="ring.geometric.signed.p1_5", to="ring.geometric.signed.decay"),
        dict(frm="ring.geometric.signed.decay", to="ring.geometric.signed.p3"),
        dict(frm="ring.geometric.signed.p3", to="ring.geometric.signed.decay"),
        dict(frm="ring.geometric.signed.decay", to="ring.shifted.signed.decay"),
        dict(frm="ring.shifted.signed.decay", to="ring.geometric.signed.decay"),
    ] + [dict(frm=f"gauss.signed.p{str(a).replace('.', '_')}", to=f"gauss.signed.p{str(b).replace('.', '_')}")
         for a, b in [(2.0, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 2.0), (2.0, 1.5), (1.5, 1.0), (1.0, 1.5)]],
)


# ----------------------------------------------------------------------------- running a state
def spec_of(state):
    return c.Spec(**state["spec"])


def rates_of(state, scale=1.0):
    r = state["rates"]
    return c.Rates(r["eta_W"] * scale, r["eta_M"] * scale, r["eta_theta"] * scale)


def initial_state(state, seed, X, cache=None):
    init = state["init"]
    if init["kind"] == "random":
        return c.init_state(state["k"], X.shape[0], seed=seed, w_scale=init["w_scale"], m0=init["m0"])
    src = STATE_BY_ID[init["source"]]
    key = (src["id"], seed)
    if cache is not None and key in cache:
        return cache[key].copy()
    st = source_endpoint(src, seed)
    if cache is not None:
        cache[key] = st.copy()
    return st.copy()


def source_endpoint(src, seed):
    """The weights a browser has when it may warm-start from `src`: the source run from its own seed-s
    initial state, stopped at the first step where its learning residual meets the browser criterion."""
    return run_batch_state(src, seed, stop=src["criterion"].get("learn_res", 1e-4))["result"].state.copy()


def source_sha256():
    """Hash of the nmf/*.py sources that produced a result (recorded in the manifest)."""
    import hashlib
    h = hashlib.sha256()
    for f in sorted((ROOT / "nmf").glob("*.py")):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def run_batch_state(state, seed, keep_checkpoints=False, start=None, n_steps=None, stop=None):
    D = load_dataset(state["dataset"])
    X = D["X"]
    spec = spec_of(state)
    st0 = start.copy() if start is not None else initial_state(state, seed, X)
    ck = {}
    crit = state["criterion"].get("learn_res", 1e-4)
    first = {}

    def cb(n, s, Y):
        if keep_checkpoints and n in CHECKPOINTS:
            ck[n] = dict(W=s.W.copy(), M=s.M.copy(), theta=s.theta.copy(), J=c.J_value(Y, X, spec),
                         learn_res=c.learn_residual(s, Y, X, spec), gram_err=c.gram_error(Y, X, spec))
        if not first and c.learn_residual(s, Y, X, spec) < crit:
            first.update(step=n, Y=Y.copy(), M=s.M.copy())
    n = n_steps or state["batch"]["max_steps"]
    r = c.run_batch(st0, X, spec, rates_of(state), n,
                    tol=state["batch"]["stop_learn_res"] if stop is None else stop,
                    record_every=10, infer_tol=FIXTURE_INFER_TOL, callback=cb)
    return dict(result=r, X=X, D=D, spec=spec, init=st0, checkpoints=ck, first_crossing=first)


def readouts(Y, M, X, D, spec):
    """The scalar readouts recorded for a code Y (field statistics on the ring, phase statistics on the
    rotation data, spectrum for signed codes)."""
    s = dict(J=c.J_value(Y, X, spec), gram_err=c.gram_error(Y, X, spec))
    if spec.psi != "signed":
        s["dormant"] = int(c.dormant_mask(M).sum())
    if "theta" in D:
        fs = analysis.field_stats(Y, D["theta"])
        s.update(n_live=fs["n_live"], spacing_cv=fs["spacing_cv"], width_median=float(np.median(fs["width"][fs["live"]])),
                 width_min=float(fs["width"][fs["live"]].min()), width_max=float(fs["width"][fs["live"]].max()),
                 major_lobes_max=int(fs["major_lobes"][fs["live"]].max()), frac_negative=fs["frac_negative"],
                 coverage=fs["coverage"])
    if "phase" in D:
        if spec.psi == "signed":
            s["phase_r2_mean"] = float(np.mean(analysis.phase_r2(Y, D["phase"])))
        else:
            s["phase_lock_mean"] = float(np.mean(analysis.phase_lock(Y, D["phase"])))
            s["decode_err_deg"], _ = analysis.phase_decode_error(Y, D["phase"])
    if spec.psi == "signed":
        s["spectrum"] = analysis.output_spectrum(Y).tolist()
        s["M_eigs"] = np.sort(np.linalg.eigvalsh(M))[::-1].tolist()
    return s


def run_online_state(state, seed, start=None, keep_checkpoints=False):
    D = load_dataset(state["dataset"])
    X = D["X"]
    spec = spec_of(state)
    st0 = start.copy() if start is not None else initial_state(state, seed, X)
    on = state["online"]
    rates = c.Rates(on["eta"], on["eta"] * state["rates"]["eta_M"] / state["rates"]["eta_W"],
                    on["eta"] * state["rates"]["eta_theta"] / state["rates"]["eta_W"])
    ck = {}

    def cb(ep, s):
        if keep_checkpoints and ep in CHECKPOINTS:
            ck[ep] = dict(W=s.W.copy(), M=s.M.copy(), theta=s.theta.copy())
    r = c.run_online(st0, X, spec, rates, on["epochs"], seed=seed, infer_tol=FIXTURE_INFER_TOL,
                     record_every_epoch=10, epoch_callback=cb)
    return dict(result=r, X=X, D=D, spec=spec, init=st0, checkpoints=ck, rates=rates)


def summarise(state, out):
    """Expected-value summary of one run: readouts of the final (reference) state, steps to the residual
    thresholds, and readouts at the exact first step where the browser criterion was met."""
    r, X, D, spec = out["result"], out["X"], out["D"], out["spec"]
    Y = r.Y
    s = dict(reason=r.reason, steps=int(r.steps), J=c.J_value(Y, X, spec), gram_err=c.gram_error(Y, X, spec),
             learn_res=c.learn_residual(r.state, Y, X, spec))
    fc = out.get("first_crossing")
    if fc:
        s["criterion_step"] = int(fc["step"])
        s["at_criterion"] = readouts(fc["Y"], fc["M"], X, D, spec)
    tr = r.trace
    if "learn_res" in tr and len(tr["learn_res"]):
        lr = np.array(tr["learn_res"])
        steps = np.array(tr["step"])
        for tol in (1e-3, 1e-6):   # sampled every 10 steps
            i = np.nonzero(lr < tol)[0]
            s[f"steps_to_{tol:.0e}"] = int(steps[i[0]]) if len(i) else -1
    s["steps_to_1e-04"] = s.get("criterion_step", -1)   # exact
    if spec.psi != "signed":
        s["dormant"] = int(c.dormant_mask(r.state.M).sum())
    if "theta" in D:
        fs = analysis.field_stats(Y, D["theta"])
        s.update(n_live=fs["n_live"], spacing_cv=fs["spacing_cv"], width_median=float(np.median(fs["width"][fs["live"]])),
                 width_min=float(fs["width"][fs["live"]].min()), width_max=float(fs["width"][fs["live"]].max()),
                 major_lobes_max=int(fs["major_lobes"][fs["live"]].max()), frac_negative=fs["frac_negative"],
                 coverage=fs["coverage"])
    if "phase" in D:
        if spec.psi == "signed":
            s["phase_r2_mean"] = float(np.mean(analysis.phase_r2(Y, D["phase"])))
        else:
            s["phase_lock_mean"] = float(np.mean(analysis.phase_lock(Y, D["phase"])))
            s["decode_err_deg"], _ = analysis.phase_decode_error(Y, D["phase"])
    if spec.psi == "signed":
        s["spectrum"] = analysis.output_spectrum(Y).tolist()
        s["M_eigs"] = np.sort(np.linalg.eigvalsh(r.state.M))[::-1].tolist()
    return s


def validate(state, seeds=VALIDATION_SEEDS, online_seeds=ONLINE_SEEDS):
    t0 = time.time()
    res = dict(id=state["id"], batch=[], online=[])
    for sd in seeds:
        res["batch"].append(dict(seed=sd, **summarise(state, run_batch_state(state, sd))))
    if state.get("online"):
        for sd in online_seeds:
            res["online"].append(dict(seed=sd, **summarise(state, run_online_state(state, sd))))
    res["seconds"] = time.time() - t0
    res["source_sha256"] = source_sha256()
    return res


def validate_transition(tr, seeds=(0, 1, 2)):
    """Warm start: learn `frm` from its own seed-s start until it meets its browser criterion, then run `to`
    from those weights (the only switching point the manifest certifies)."""
    frm, to = STATE_BY_ID[tr["frm"]], STATE_BY_ID[tr["to"]]
    out = []
    for sd in seeds:
        b = run_batch_state(to, sd, start=source_endpoint(frm, sd))
        out.append(dict(seed=sd, **summarise(to, b)))
    return dict(frm=tr["frm"], to=tr["to"], runs=out, source_sha256=source_sha256())


# ----------------------------------------------------------------------------- fixtures
def _r(x, sig=10):
    """Round floats to `sig` significant digits for compact JSON (nested lists ok)."""
    if isinstance(x, (list, tuple)):
        return [_r(v, sig) for v in x]
    if isinstance(x, np.ndarray):
        return _r(x.tolist(), sig)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        if x == 0 or not math.isfinite(x):
            return x if math.isfinite(x) else None
        return float(f"{x:.{sig}g}")
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, dict):
        return {k: _r(v, sig) for k, v in x.items()}
    return x


def _state_json(s):
    return dict(W=_r(s.W), M=_r(s.M), theta=_r(s.theta))


def make_fixture(state, seed=0):
    """Seed-0 trajectory with checkpoints (batch, and online if certified) for the JS parity tests."""
    out = run_batch_state(state, seed, keep_checkpoints=True)
    r = out["result"]
    fx = dict(id=state["id"], seed=seed, infer_tol=FIXTURE_INFER_TOL,
              init=_state_json(out["init"]),
              batch=dict(checkpoints={str(n): _r(v) for n, v in sorted(out["checkpoints"].items())},
                         trace=_r(dict(step=r.trace["step"], J=r.trace["J"], learn_res=r.trace["learn_res"],
                                       gram_err=r.trace["gram_err"]), 8),
                         final=dict(step=int(r.steps), reason=r.reason, **_state_json(r.state), Y=_r(r.Y, 8))))
    if state.get("online"):
        o = run_online_state(state, seed, keep_checkpoints=True)
        ro = o["result"]
        fx["online"] = dict(rates=dict(eta_W=o["rates"].eta_W, eta_M=o["rates"].eta_M, eta_theta=o["rates"].eta_theta),
                            epochs=state["online"]["epochs"],
                            checkpoints={str(n): _r(dict(W=v["W"], M=v["M"], theta=v["theta"]))
                                         for n, v in sorted(o["checkpoints"].items())},
                            trace=_r(dict(epoch=ro.trace["step"], J=ro.trace["J"], gram_err=ro.trace["gram_err"]), 8),
                            final=dict(**_state_json(ro.state)))
    return fx


def make_transition_fixture(tr, seed=0):
    """Warm transition parity fixture: the source state's seed-0 weights at its browser criterion (init) and
    the target state's batch checkpoints from there."""
    frm, to = STATE_BY_ID[tr["frm"]], STATE_BY_ID[tr["to"]]
    b = run_batch_state(to, seed, start=source_endpoint(frm, seed), keep_checkpoints=True)
    r = b["result"]
    return dict(frm=tr["frm"], to=tr["to"], seed=seed, infer_tol=FIXTURE_INFER_TOL, init=_state_json(b["init"]),
                batch=dict(checkpoints={str(n): _r(v) for n, v in sorted(b["checkpoints"].items())},
                           criterion_step=b["first_crossing"].get("step"),
                           final=dict(step=int(r.steps), reason=r.reason, **_state_json(r.state))))


def make_replay(state, seed=0, n_frames=60):
    """Replay for states that are not learned live: frames of (W, M, theta) at log-spaced steps."""
    n = state["batch"]["max_steps"]
    frames_at = sorted(set([0] + np.unique(np.round(np.logspace(0, np.log10(n), n_frames)).astype(int)).tolist()))
    frames = []
    D = load_dataset(state["dataset"])
    X = D["X"]
    spec = spec_of(state)

    def cb(m, s, Y):
        if m in frames_at:
            frames.append(dict(step=m, J=_r(c.J_value(Y, X, spec), 8), learn_res=_r(c.learn_residual(s, Y, X, spec), 4),
                               **_state_json(s)))
    st0 = initial_state(state, seed, X)
    r = c.run_batch(st0, X, spec, rates_of(state), n, tol=state["batch"]["stop_learn_res"], record_every=0,
                    infer_tol=FIXTURE_INFER_TOL, callback=cb)
    return dict(id=state["id"], seed=seed, frames=frames, final_reason=r.reason, final_step=int(r.steps))


def dataset_fixture(name):
    D = load_dataset(name)
    out = dict(name=name, label=DATASETS[name]["label"], builder=DATASETS[name]["builder"],
               params=_r(DATASETS[name]["params"]), X=_r(D["X"], 12))
    for key in ("theta", "phi", "phase", "rho", "lams"):
        if key in D and D[key] is not None:
            out[key] = _r(np.asarray(D[key]), 12)
    if "total" in D:
        out["total"] = D["total"]
    return out


def git_dirty():
    try:
        out = subprocess.run(["git", "status", "--porcelain", "nmf"], capture_output=True, text=True, cwd=ROOT).stdout
        return bool(out.strip())
    except Exception:
        return None


def git_rev():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=ROOT).stdout.strip()
    except Exception:
        return "unknown"


# ----------------------------------------------------------------------------- CLI
def units():
    """Modal units: one validation per state, one per transition, one fixture per state."""
    U = []
    for s in STATES:
        U.append(dict(name=f"validate__{s['id']}", job="preset_validate", state=s["id"]))
        U.append(dict(name=f"fixture__{s['id']}", job="preset_fixture", state=s["id"]))
    for i, tr in enumerate(TRANSITIONS["warm"]):
        U.append(dict(name=f"transition__{i:02d}", job="preset_transition", index=i))
        U.append(dict(name=f"transitionfx__{i:02d}", job="preset_transition_fixture", index=i))
    return U


def main(argv):
    cmd = argv[0]
    if cmd == "units":
        json.dump({"units": units()}, sys.stdout)
    elif cmd == "validate-local":
        seeds = VALIDATION_SEEDS
        if "--seeds" in argv:
            seeds = tuple(int(v) for v in argv[argv.index("--seeds") + 1].split(","))
        print(json.dumps(_r(validate(STATE_BY_ID[argv[1]], seeds=seeds), 6), indent=1))
    elif cmd == "build":
        from .manifest import build
        build(Path(argv[1]))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
