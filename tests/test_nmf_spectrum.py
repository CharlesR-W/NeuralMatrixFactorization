"""MATH.md section 4: the p-family spectrum s = gamma (sigma/beta)^(p-1), the fixed-point structure, and
the stability threshold rho*."""
import numpy as np
import pytest

from nmf import analysis, circuit as c, data, prng, theory as th

LAMS = [3.0, 2.0, 1.3, 0.8, 0.4, 0.2, 0.1, 0.05]
K = 4


@pytest.fixture(scope="module")
def gauss():
    return data.build("gauss")


def test_sample_spectrum_is_exact(gauss):
    """[4.0] the gauss dataset's sample second moment is exactly V diag(lams) V'."""
    X = gauss["X"]
    C = X @ X.T / X.shape[1]
    assert np.abs(C - gauss["V"] @ np.diag(LAMS) @ gauss["V"].T).max() < 1e-12


@pytest.mark.parametrize("p,beta,gamma", [(1.0, 1.0, 1.0), (1.5, 1.0, 1.0), (2.0, 1.0, 1.0), (3.0, 1.0, 1.0),
                                          (2.0, 0.7, 1.6), (1.5, 0.7, 1.6)])
def test_learned_spectrum_matches_prediction(gauss, p, beta, gamma):
    """[4.1, 4.2] batch learning from a random start (rho = 2 > rho*) converges to the principal subspace
    with output variances gamma (sigma_i/beta)^(p-1), eig(M) = sigma_i/beta, WW' = (gamma/beta) M^p."""
    X = gauss["X"]
    spec = c.Spec(p=p, beta=beta, gamma=gamma)
    assert th.rho_star(LAMS, K, p, beta, gamma) < 2.0
    st = c.init_state(K, 8, seed=1, w_scale=0.3)
    r = c.run_batch(st, X, spec, c.Rates(0.05, 0.1, 0.1), 20000, tol=1e-11, record_every=0)
    assert r.reason == "converged"
    pred = th.spectral_fixed_point(LAMS, K, p, beta, gamma)
    s = analysis.output_spectrum(r.Y)
    assert np.abs(s / pred["s"] - 1).max() < 1e-8
    mu = np.sort(np.linalg.eigvalsh(r.state.M))[::-1]
    assert np.abs(mu / pred["mu"] - 1).max() < 1e-8
    W, M = r.state.W, r.state.M
    assert np.abs(W @ W.T - gamma / beta * c.mat_pow(M, p)).max() < 1e-8 * np.abs(W @ W.T).max()
    F = np.linalg.solve(M, W)
    assert analysis.subspace_error(F, gauss["V"][:, :K]) < 1e-7


def test_p_family_minimises_reduced_objective(gauss):
    """[4.1] the predicted spectrum is the minimiser of J restricted to the principal modes: J at the
    prediction equals -sum_i gamma^(..) closed form and perturbing any variance raises J."""
    X = gauss["X"]
    T = X.shape[1]
    V = gauss["V"][:, :K]
    for p in (1.5, 2.0, 3.0):
        spec = c.Spec(p=p)
        s = th.spectral_fixed_point(LAMS, K, p)["s"]
        def Jof(svec):
            D = np.sqrt(np.asarray(svec) / np.asarray(LAMS[:K]))
            Y = (D[:, None] * V.T) @ X
            return c.J_value(Y, X, spec)
        J0 = Jof(s)
        assert abs(J0 - (-sum(l ** p for l in LAMS[:K]) / (2 * p))) < 1e-10
        for i in range(K):
            for f in (0.97, 1.03):
                s2 = s.copy()
                s2[i] *= f
                assert Jof(s2) > J0


@pytest.mark.parametrize("p,beta,gamma", [(1.0, 1.0, 1.0), (1.5, 1.0, 1.0), (2.0, 1.0, 1.0), (3.0, 1.0, 1.0),
                                          (2.0, 0.7, 1.6), (1.0, 0.7, 1.6)])
def test_stability_threshold(gauss, p, beta, gamma):
    """[4.3] the continuous-time Jacobian at the principal fixed point (random rotation Q) has exactly
    k(k-1)/2 neutral modes and its other eigenvalues have negative real part iff rho > rho*."""
    X = gauss["X"]
    spec = c.Spec(p=p, beta=beta, gamma=gamma)
    Q = data.random_orthogonal(K, prng.Rng(3, 0))
    st, sig = th.principal_fixed_point(X, K, spec, Q=Q)
    rs = th.rho_star(sig, K, p, beta, gamma)
    n0 = K * (K - 1) // 2
    for f, stable in ((0.9, False), (1.1, True)):
        ev = np.linalg.eigvals(th.jacobian(st, X, spec, rs * f))
        re = np.sort(ev.real)[::-1]
        if stable:
            assert np.all(np.abs(re[:n0]) < 1e-6) and re[n0] < -1e-6
        else:
            assert re[0] > 1e-6


def test_non_principal_fixed_point_unstable(gauss):
    """[4.3] a fixed point on a non-principal eigenspace (modes 1,2,3,5) is linearly unstable for any rho."""
    X = gauss["X"]
    spec = c.Spec(p=2.0)
    C = X @ X.T / X.shape[1]
    w, V = np.linalg.eigh(C)
    order = np.argsort(w)[::-1]
    idx = order[[0, 1, 2, 4]]
    sig, Vk = w[idx], V[:, idx]
    M = np.diag(sig)
    F = Vk.T  # p = 2, beta = gamma = 1: D = I
    st = c.State(M @ F, M, np.zeros(K))
    for rho in (0.5, 1.0, 5.0):
        ev = np.linalg.eigvals(th.jacobian(st, X, spec, rho))
        assert ev.real.max() > 1e-3


def test_psc_translation():
    """[4.3] rho* at p = 2 and p = 1 equals the Pehlevan-Sengupta-Chklovskii thresholds with
    rho = 1/(2 tau): tau < 1/(2 - 4/gamma_ij) (PSP) and tau < (s_i + s_j)/(2 (s_i - s_j)^2) (PSW)."""
    s = np.array(LAMS[:K])
    tau_psp = min(1 / (2 - 4 / (2 + (s[i] - s[j]) ** 2 / (s[i] * s[j]))) for i in range(K) for j in range(K) if i != j)
    tau_psw = min((s[i] + s[j]) / (2 * (s[i] - s[j]) ** 2) for i in range(K) for j in range(K) if i != j)
    assert abs(th.rho_star(s, K, 2.0) - 1 / (2 * tau_psp)) < 1e-12
    assert abs(th.rho_star(s, K, 1.0) - 1 / (2 * tau_psw)) < 1e-12


def test_whitening_equal_rates_fails_on_spread_spectrum(gauss):
    """[4.3] at p = 1 with rho = 1 < rho* = 1.27 the batch circuit does not converge (20000 steps)."""
    X = gauss["X"]
    spec = c.Spec(p=1.0)
    assert th.rho_star(LAMS, K, 1.0) > 1.2
    r = c.run_batch(c.init_state(K, 8, seed=1, w_scale=0.3), X, spec, c.Rates(0.05, 0.05, 0.05), 6000,
                    tol=1e-10, record_every=0)
    assert r.reason != "converged"
