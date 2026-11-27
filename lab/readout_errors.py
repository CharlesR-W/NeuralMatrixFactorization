"""Measured error of every weights-only readout (MATH.md section 7) at the shipped fixtures' final
states (seed 0 only): the batch reference (learn_res <= 1e-8 or the step cap) and the online final state
(constant per-sample rate, so the weights fluctuate around the fixed point). Relative errors are
max-entry differences divided by the max entry of the reference quantity.

    uv run python lab/readout_errors.py      -> lab/results/readout_errors.json
"""
import json
from pathlib import Path

import numpy as np

from nmf import analysis, circuit as c, presets, readout as ro

ROOT = Path(__file__).resolve().parents[1]
FX = ROOT / "site" / "data" / "fixtures"


def _state(d):
    return c.State(np.array(d["W"]), np.array(d["M"]), np.array(d["theta"]))


def errors(state_def, st):
    D = presets.load_dataset(state_def["dataset"])
    X = D["X"]
    spec = presets.spec_of(state_def)
    Y, _ = c.infer(st, X, spec, tol=1e-13)
    T = X.shape[1]
    W, M, th = st.W, st.M, st.theta
    out = dict(learn_res=c.learn_residual(st, Y, X, spec))
    if spec.psi == "signed" and spec.alpha == 0:
        Cyy = Y @ Y.T / T
        out["output_cov_rel"] = float(np.abs(ro.output_cov(W, M, spec.beta) - Cyy).max() / np.abs(Cyy).max())
        C = X @ X.T / T
        w, V = np.linalg.eigh(C)
        Vk = V[:, np.argsort(w)[::-1][:state_def["k"]]]
        P = Vk @ Vk.T
        Rc = ro.retained_cov(W, M, spec.beta)
        # vs the true principal block (what the site claims is recovered) and vs the block of the learned
        # row space P_W C P_W (the identity itself); max entry / max |C|
        out["retained_cov_vs_principal_rel"] = float(np.abs(Rc - P @ C @ P).max() / np.abs(C).max())
        Q, _ = np.linalg.qr(W.T)
        PW = Q @ Q.T
        out["retained_cov_vs_learned_rel"] = float(np.abs(Rc - PW @ C @ PW).max() / np.abs(C).max())
        out["commutator"] = ro.commutator(W, M)
        e = ro.estimate_p(W, M, beta=spec.beta, gamma=spec.gamma)
        out["p_hat_known_gain"] = e["p"]
        e2 = ro.estimate_p(W, M, beta=spec.beta)
        out["p_hat_free_gain"] = e2["p"]
        out["gain_hat_free"] = float(np.exp(e2["log_gain"])) if e2["identifiable"] else None
    if spec.psi != "signed":
        Dg = np.diag(ro.kkt_gap(W, M, spec))
        yb = Y.mean(1)
        if spec.psi == "nonneg":
            pred = th * yb
        elif spec.psi == "nonneg_l1":
            pred = (th + spec.lam) * yb
        else:
            pred = th * yb + spec.lam * np.abs(Y).mean(1)
        out["kkt_gap_rel"] = float(np.abs(Dg - pred).max() / np.abs(np.diag(W @ W.T)).max())
        if "total" in D:
            v = np.full(X.shape[0], 1.0 / D["total"])
            live = yb > 1e-6 * yb.max()
            out["mean_rate_from_code_rel"] = float(np.abs(ro.mean_rate_from_code(W, v, spec) - yb).max() / yb.max())
            if spec.alpha > 0:
                out["mean_rate_from_theta_rel"] = float(np.abs(ro.mean_rate_from_theta(th, spec) - yb).max() / yb.max())
                a = ro.estimate_alpha(W, th, v)[live]
                out["alpha_hat"] = dict(min=float(a.min()), max=float(a.max()), true=spec.alpha)
            if spec.psi == "nonneg_l1":
                lam = ro.estimate_lam(W, M, th, spec, ro.mean_rate_from_code(W, v, spec))[live]
                out["lam_hat"] = dict(min=float(lam.min()), max=float(lam.max()), true=spec.lam)
        if "phi" in D:
            # sign convention for single-sign (l1) units: flip a negative unit's W row and field together
            sgn = np.where(Y.mean(1) < 0, -1.0, 1.0)
            wc, _ = ro.w_row_centre(sgn[:, None] * W, D["phi"])
            fc, peak = ro.field_centre(sgn[:, None] * Y, D["theta"])
            live = np.abs(Y).max(1) > 1e-3 * np.abs(Y).max()
            out["w_centre_vs_circmean_deg"] = float(np.degrees(np.abs(np.angle(np.exp(1j * (wc - fc))))[live].max()))
            out["peak_vs_circmean_deg"] = float(np.degrees(np.abs(np.angle(np.exp(1j * (peak - fc))))[live].max()))
            fs = analysis.field_stats(Y, D["theta"])
            Cn = ro.coactivation(sgn[:, None] * M * sgn[None, :])   # S M S
            ok = []
            idx = np.nonzero(live)[0]
            for a in idx:
                dist = np.abs(np.angle(np.exp(1j * (fs["centre"][idx] - fs["centre"][a]))))
                nn_true = set(idx[np.argsort(dist)[1:3]])
                nn_M = set(idx[np.argsort(-Cn[a, idx])[1:3]])
                ok.append(nn_true == nn_M)
            out["neighbour_order_from_M"] = float(np.mean(ok)) if ok else None
        Yf = ro.frozen_fields(W, M, th, spec, X)
        out["frozen_inference_abs"] = float(np.abs(Yf - Y).max())
    return out


if __name__ == "__main__":
    res = {}
    for s in presets.STATES:
        f = FX / f"{s['id']}.json"
        if not f.exists():
            continue
        fx = json.loads(f.read_text())
        rec = dict(batch=errors(s, _state(fx["batch"]["final"])))
        if "online" in fx:
            rec["online"] = errors(s, _state(fx["online"]["final"]))
        res[s["id"]] = rec
        print(s["id"], json.dumps(presets._r(rec, 3)))
    (ROOT / "lab" / "results" / "readout_errors.json").write_text(json.dumps(presets._r(res, 6), indent=1))
