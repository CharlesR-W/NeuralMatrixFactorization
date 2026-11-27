"""MATH.md sections 3.3-3.4, 4.3-4.4 and 8: online versus batch, the fitted iterate correspondence,
discrete-time step limits, and the documented failures."""
import json
from pathlib import Path

import numpy as np
import pytest

from lab import discrete_stability, jobs
from nmf import circuit as c, data, presets, readout as ro

ROOT = Path(__file__).resolve().parents[1]


def test_alpha_readout_holds_along_any_trajectory():
    """[7.3] with eta_theta = eta_W and a constant-sum code, theta - alpha W v shrinks by (1 - eta beta) per
    update whatever the activity, so theta = alpha W v holds after a transient, online or batch."""
    st = presets.STATE_BY_ID["ring.shifted.nonneg.decay"]
    D = presets.load_dataset("ring")
    X = D["X"]
    v = np.full(X.shape[0], 1.0 / D["total"])
    spec = presets.spec_of(st)
    s0 = presets.initial_state(st, 0, X)
    e0 = np.abs(s0.theta - spec.alpha * s0.W @ v).max()
    eta = 0.01
    r = c.run_online(s0, X, spec, c.Rates(eta, eta, eta), 2, seed=0, record_every_epoch=0)
    n = 2 * X.shape[1]
    e = np.abs(r.state.theta - spec.alpha * r.state.W @ v).max()
    assert abs(e - e0 * (1 - eta) ** n) < 1e-12 + 1e-9 * e0


def test_online_reaches_batch_optimum():
    """[3.3] constant per-sample rate (0.01 ring, 0.005 predictive): online final objective within 5e-4
    (relative) of the batch objective of the same seed and the same number of live units (manifest)."""
    m = json.loads((ROOT / "site" / "data" / "presets.json").read_text())
    for s in m["states"]:
        on = s["expected"].get("online")
        if not on or s["spec"]["psi"] == "signed" and s["dataset"] == "gauss":
            continue
        for Jb, Jo in zip(s["expected"]["J"]["all"], on["J"]["all"]):   # same seeds 0, 1, 2
            assert abs(Jo - Jb) <= 5e-4 * abs(Jb), s["id"]
        if "n_live" in on:
            assert on["n_live"]["all"] == s["expected"]["n_live"]["all"][:len(on["n_live"]["all"])], s["id"]


def test_online_epoch_matches_batch_step_small_rate():
    """[3.3] one online epoch ~ one batch step with eta_b = 1 - (1 - eta_o)^T (fitted factor ~1, misfit < 2%
    at eta_o = 0.002)."""
    r = jobs.online_vs_batch(dict(dataset="ring", k=7, psi="nonneg", alpha=0.2, eta_o=0.002, n_epochs=40,
                                  seeds_heldout=[1]))
    assert 0.9 < r["c"] < 1.1
    assert r["misfit_designated"][0] < 0.02 and r["heldout"][0]["misfit"][0] < 0.03


def test_plain_iterate_fit_gauss():
    """[3.4] the plain proximal-gradient iterate with s = c eta, c fitted on seed 0: held-out mean Gram
    misfit < 5%; the EMA iterate (no fit) is exact."""
    r = jobs.correspond(dict(dataset="gauss", k=4, psi="signed", eta=0.05, n=200, w_scale=0.3,
                             seeds_heldout=[1, 2], eta_factors=[2.0]))
    assert 1.5 < r["plain_fit"]["c"] < 3.0
    for h in r["heldout"]:
        assert h["plain"][0] < 0.05
        assert h["ema"][1] < 1e-12


def test_plain_iterate_fit_ring_tiling():
    r = jobs.correspond(dict(dataset="ring", k=7, psi="nonneg", alpha=0.2, eta=0.3, n=300, seeds_heldout=[2],
                             eta_factors=[0.5]))
    assert 8 < r["plain_fit"]["c"] < 20
    assert r["plain_fit"]["misfit_designated"][0] < 0.03
    assert r["ema_designated"][0] < 0.02


def test_shipped_rates_inside_discrete_stability():
    """[4.4] the shipped eta_W is below the local discrete-time bound -2 Re(lam)/|lam|^2 for every signed
    state; whitening the ring is the stiff case (bound ~0.026)."""
    for sid in ("ring.geometric.signed.decay", "ring.geometric.signed.whiten", "ring.geometric.signed.p1_5",
                "gauss.signed.p1_0", "gauss.signed.p3_0"):
        o = discrete_stability.eta_max(sid)
        assert o["eta_shipped"] < o["eta_max"], sid
    o = discrete_stability.eta_max("ring.geometric.signed.whiten")
    assert 0.015 < o["eta_max"] < 0.04


def test_ring_whitening_large_rate_fails():
    """[4.4] ring whitening at eta = 0.05 loses positive definiteness of M from a random start."""
    st = presets.STATE_BY_ID["ring.geometric.signed.whiten"]
    X = presets.load_dataset("ring")["X"]
    r = c.run_batch(presets.initial_state(st, 0, X), X, presets.spec_of(st), c.Rates(0.05, 0.05, 0.05), 3000,
                    tol=1e-8, record_every=0)
    assert r.reason == "M_not_pd"


def test_ring_p3_needs_rho_above_threshold():
    """[4.2.3] [8] p = 3 on the ring (k = 7): rho* = 5.42, so at rho = 1 the principal fixed point has a growing
    mode and 30000 steps leave the learning residual above 0.1; at rho = 8 (eta_W = 0.02) it converges."""
    from nmf import theory
    X = presets.load_dataset("ring")["X"]
    spec = c.Spec(p=3.0)
    sig = np.sort(np.linalg.eigvalsh(X @ X.T / X.shape[1]))[::-1]
    assert 5.3 < theory.rho_star(sig, 7, 3.0) < 5.5
    fp, _ = theory.principal_fixed_point(X, 7, spec)
    assert np.linalg.eigvals(theory.jacobian(fp, X, spec, 1.0)).real.max() > 1e-3
    r = c.run_batch(c.init_state(7, 16, seed=0, w_scale=0.1), X, spec, c.Rates(0.02, 0.02, 0.02), 30000, tol=1e-8,
                    record_every=0)
    assert r.reason == "cap" and c.learn_residual(r.state, r.Y, X, spec) > 0.1
    r = c.run_batch(c.init_state(7, 16, seed=0, w_scale=0.1), X, spec, c.Rates(0.02, 0.16, 0.16), 30000, tol=1e-8,
                    record_every=0)
    assert r.reason == "converged"


def test_nonneg_whitening_diverges_k7():
    """[8] nonnegative outputs with the whitening target (gamma = 0.1) lose positive definiteness of M."""
    X = presets.load_dataset("ring")["X"]
    fails = 0
    for seed in (0, 1):
        r = c.run_batch(c.init_state(7, 16, seed=seed, w_scale=0.1), X, c.Spec(psi="nonneg", p=1.0, gamma=0.1),
                        c.Rates(0.02, 0.02, 0.02), 20000, tol=1e-9, record_every=0)
        fails += r.reason == "M_not_pd"
    assert fails == 2


@pytest.mark.parametrize("shuffle_seed", [1, 2])
def test_shuffled_control_is_weaker_but_not_chance(shuffle_seed):
    """[6.3] shuffled pairing: phase lock well below the predictive 0.88 but above the raw-increment 0.05
    (8 shuffles x 2 data seeds gave 0.27-0.59, lab/results/predictive_controls.json; here two shuffles)."""
    p = dict(presets.ROTATION_PARAMS, shuffle_seed=shuffle_seed)
    D = data.build("rotation_shuf", **p)
    X = D["X"]
    r = c.run_batch(c.init_state(6, X.shape[0], seed=0, w_scale=0.1), X, c.Spec(psi="nonneg"), c.Rates(0.3, 0.3, 0.3),
                    4000, tol=1e-7, record_every=0)
    from nmf import analysis
    lock = float(np.mean(analysis.phase_lock(r.Y, D["phase"])))
    assert 0.15 < lock < 0.85
