"""MATH.md section 3: the circuit as a factor-space algorithm.

[3.2] With eta_W = eta_M = eta_theta = eta, beta = gamma = 1, p = 2 and exact inference, the batch circuit's code
satisfies, for every psi,
    M_{n+1}(Y_{n+1} - Y_n) + eta G(Y_n) + H_{n+1} - (1 - eta) H_n = 0,   M_{n+1} = (1-eta) M_n + eta <yy'>(Y_n),
with G = T dJ_smooth/dY and H_n = W_n X - theta_n 1' - M_n Y_n the selected subgradients of psi.
Signed psi: H = 0, so Y_{n+1} = Y_n - eta M_{n+1}^-1 G(Y_n) exactly.
"""
import numpy as np
import pytest

from nmf import circuit as c, data, iterate as it


def _codes(X, spec, k, eta, n, seed=3, w_scale=0.2):
    st = c.init_state(k, X.shape[0], seed=seed, w_scale=w_scale)
    codes, states = [], []
    c.run_batch(st, X, spec, c.Rates(eta, eta, eta), n, tol=0, record_every=0, infer_tol=1e-13,
                callback=lambda m, s, Y: (codes.append(Y.copy()), states.append(s.copy())))
    return st, codes, states


@pytest.mark.parametrize("eta", [0.05, 0.4])
def test_signed_circuit_is_ema_preconditioned_gradient_descent(eta):
    X = data.build("gauss")["X"]
    spec = c.Spec()
    st, codes, _ = _codes(X, spec, 4, eta, 120)
    r = it.run(codes[0], X, spec, eta, 120, precond="ema", P0=st.M, eta_P=eta, keep_codes=True)
    scale = max(np.abs(a).max() for a in codes)
    assert max(np.abs(a - b).max() for a, b in zip(codes, r["codes"])) / scale < 1e-11


def test_signed_shifted_identity():
    X = data.build("ring")["X"]
    spec = c.Spec(alpha=0.25)
    st, codes, _ = _codes(X, spec, 7, 0.05, 150)
    r = it.run(codes[0], X, spec, 0.05, 150, precond="ema", P0=st.M, eta_P=0.05, keep_codes=True)
    scale = max(np.abs(a).max() for a in codes)
    assert max(np.abs(a - b).max() for a, b in zip(codes, r["codes"])) / scale < 1e-11


@pytest.mark.parametrize("psi,lam,alpha", [("nonneg", 0.0, 0.2), ("nonneg_l1", 0.005, 0.2), ("l1", 0.003, 0.0)])
def test_constrained_identity_with_memory(psi, lam, alpha):
    """Exact for constrained psi once the previous subgradient is carried; dropping it (plain EMA
    proximal step) changes the trajectory by O(1) on silent units."""
    X = data.build("ring")["X"]
    spec = c.Spec(psi=psi, lam=lam, alpha=alpha)
    eta = 0.2
    st, codes, states = _codes(X, spec, 7, eta, 150)
    U0 = c.drive(st, X)
    r = it.run(codes[0], X, spec, eta, 150, precond="ema_memory", P0=(st.M, U0 - st.M @ codes[0]), eta_P=eta,
               keep_codes=True)
    scale = max(np.abs(a).max() for a in codes)
    assert max(np.abs(a - b).max() for a, b in zip(codes, r["codes"])) / scale < 1e-9
    r2 = it.run(codes[0], X, spec, eta, 150, precond="ema", P0=st.M, eta_P=eta, keep_codes=True)
    assert max(np.abs(a - b).max() for a, b in zip(codes, r2["codes"])) / scale > 1e-2
    # the inclusion form, checked directly on consecutive circuit states
    T = X.shape[1]
    for n in (0, 10, 100):
        Yn, Yn1 = codes[n], codes[n + 1]
        Mn1 = states[n + 1].M
        Hn = c.drive(states[n], X) - states[n].M @ Yn
        Hn1 = c.drive(states[n + 1], X) - Mn1 @ Yn1
        G = (Yn @ Yn.T / T) @ Yn - (Yn @ X.T / T) @ X + (alpha * Yn.mean(1))[:, None]
        resid = Mn1 @ (Yn1 - Yn) + eta * G + Hn1 - (1 - eta) * Hn
        assert np.abs(resid).max() < 1e-10


def test_first_order_identity_unequal_gains_fails():
    """The identity needs beta = gamma: with gamma = 2 the plain EMA iterate no longer matches."""
    X = data.build("gauss")["X"]
    spec = c.Spec(gamma=2.0)
    st, codes, _ = _codes(X, spec, 4, 0.05, 60)
    T = X.shape[1]
    P = st.M.copy()
    Y = codes[0].copy()
    errs = []
    for n in range(60):
        Cyy = Y @ Y.T / T
        Pn = 0.95 * P + 0.05 * Cyy
        G = Cyy @ Y - (Y @ X.T / T) @ X
        Y = Y - 0.05 * np.linalg.solve(Pn, G)
        P = Pn
        errs.append(np.abs(Y - codes[n + 1]).max())
    assert max(errs) > 1e-3
