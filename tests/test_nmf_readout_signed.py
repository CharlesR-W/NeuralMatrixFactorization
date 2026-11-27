"""MATH.md section 7.1: exact weights-only readouts for the signed linear circuit, and the conditional
estimate of p with its identifiability condition."""
import numpy as np
import pytest

from nmf import circuit as c, data, readout as ro, theory as th

LAMS = [3.0, 2.0, 1.3, 0.8, 0.4, 0.2, 0.1, 0.05]
K = 4


@pytest.fixture(scope="module")
def learned():
    D = data.build("gauss")
    X = D["X"]
    out = {}
    for p in (1.0, 1.5, 2.0, 3.0):
        spec = c.Spec(p=p)
        r = c.run_batch(c.init_state(K, 8, seed=1, w_scale=0.3), X, spec, c.Rates(0.05, 0.1, 0.1), 20000,
                        tol=1e-11, record_every=0)
        assert r.reason == "converged"
        out[p] = (r, spec)
    return D, out


@pytest.mark.parametrize("p", [1.0, 1.5, 2.0, 3.0])
def test_exact_readouts(learned, p):
    D, runs = learned
    X, V = D["X"], D["V"]
    r, spec = runs[p]
    W, M = r.state.W, r.state.M
    T = X.shape[1]
    Cyy = r.Y @ r.Y.T / T
    assert np.abs(ro.output_cov(W, M) - Cyy).max() < 1e-9 * np.abs(Cyy).max()
    P = V[:, :K] @ V[:, :K].T
    C = X @ X.T / T
    assert np.abs(ro.retained_cov(W, M) - P @ C @ P).max() < 1e-9
    assert ro.commutator(W, M) < 1e-10
    F = ro.filters(W, M)
    assert np.abs(F @ X - r.Y).max() < 1e-12


@pytest.mark.parametrize("p", [1.0, 1.5, 2.0, 3.0])
def test_estimate_p(learned, p):
    _, runs = learned
    r, _ = runs[p]
    W, M = r.state.W, r.state.M
    assert abs(ro.estimate_p(W, M, gamma=1.0)["p"] - p) < 1e-8
    est = ro.estimate_p(W, M)
    assert est["identifiable"] and abs(est["p"] - p) < 1e-8 and abs(est["log_gain"]) < 1e-8


def test_single_neuron_not_identifiable_with_free_gain():
    """k = 1 on the top eigenvector (sigma = 3): the same (w, m) is a fixed point for every p and for
    the whitening target once the gain gamma = |w|^2 / m^p is refit; with gamma fixed it is a fixed point
    of exactly one p (unless m = 1)."""
    X = data.build("gauss")["X"]
    st, sig = th.principal_fixed_point(X, 1, c.Spec(p=2.0))
    mu, om = ro.spectral_pairs(st.W, st.M)
    assert not ro.estimate_p(st.W, st.M)["identifiable"]
    for p in (1.0, 1.5, 2.0, 3.0):
        spec = c.Spec(p=p, gamma=float(om[0] / mu[0] ** p))
        Y, _ = c.infer(st, X, spec)
        assert c.learn_residual(st, Y, X, spec) < 1e-12
    for p in (1.0, 1.5, 3.0):  # unit gain: not a fixed point
        spec = c.Spec(p=p)
        Y, _ = c.infer(st, X, spec)
        assert c.learn_residual(st, Y, X, spec) > 1e-2
    assert abs(ro.estimate_p(st.W, st.M, gamma=1.0)["p"] - 2.0) < 1e-10


def test_isotropic_spectrum_not_identifiable():
    """k = 2 on a two-dimensional eigenspace with equal variances: M = sigma I, so only
    log(gamma/beta) + p log sigma is identified."""
    lams = [2.0, 2.0, 0.5, 0.2]
    X = data.gauss_spectrum(lams, T=200, seed=4)["X"]
    st, _ = th.principal_fixed_point(X, 2, c.Spec(p=2.0))
    assert not ro.estimate_p(st.W, st.M)["identifiable"]
