"""MATH.md section 2: the saddle function, the reduced objective, the f-I curves, the activity solver,
and the predictive-feature identity (section 6)."""
import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from nmf import circuit as c, data, iterate as it

RNG = np.random.default_rng(0)


def _rand_problem(k=4, d=6, T=50, nonneg=False):
    X = RNG.normal(size=(d, T))
    Y = RNG.normal(size=(k, T))
    if nonneg:
        Y = np.abs(Y)
    return X, Y


@pytest.mark.parametrize("p", [1.5, 2.0, 3.0])
@pytest.mark.parametrize("alpha", [0.0, 0.3])
def test_reduced_objective_is_saddle_value(p, alpha):
    """[2.1] L(W*, M*, theta*; Y) = J(Y): the inner optima of L reproduce the reduced objective,
    and they are stationary points of L in W, M, theta (min in W, max in M and theta)."""
    spec = c.Spec(p=p, alpha=alpha, beta=0.7, gamma=1.3)
    X, Y = _rand_problem()
    W, M, th = c.optimal_synapses(Y, X, spec)
    st = c.State(W, M, th)
    assert abs(c.lagrangian(st, Y, X, spec) - c.J_value(Y, X, spec)) < 1e-12
    # perturbing W raises L; perturbing M or theta lowers it
    for _ in range(5):
        E = RNG.normal(size=W.shape) * 1e-3
        assert c.lagrangian(c.State(W + E, M, th), Y, X, spec) > c.lagrangian(st, Y, X, spec)
        S = RNG.normal(size=M.shape) * 1e-3
        S = (S + S.T) / 2
        assert c.lagrangian(c.State(W, M + S, th), Y, X, spec) < c.lagrangian(st, Y, X, spec)
        if alpha:
            e = RNG.normal(size=th.shape) * 1e-3
            assert c.lagrangian(c.State(W, M, th + e), Y, X, spec) < c.lagrangian(st, Y, X, spec)


@pytest.mark.parametrize("alpha", [0.0, 0.25])
def test_quadratic_objective_is_gram_mismatch(alpha):
    """[2.1] p = 2: J(Y) = |(gamma/beta) K_alpha - Y'Y|^2 / (4 gamma T^2) + const (const depends on X only)."""
    spec = c.Spec(alpha=alpha, beta=0.8, gamma=1.7)
    X, _ = _rand_problem()
    T = X.shape[1]
    Kt = c.target_gram(X, spec)
    vals = []
    for _ in range(4):
        Y = RNG.normal(size=(4, T))
        vals.append(c.J_value(Y, X, spec) - np.linalg.norm(Kt - Y.T @ Y) ** 2 / (4 * spec.gamma * T ** 2))
    assert np.ptp(vals) < 1e-12


def test_whitening_multiplier_gives_constraint():
    """[2.1] p = 1: sup over M >= 0 of tr(M (C_yy - gamma I))/2 is 0 iff C_yy <= gamma I (else +inf), so the
    whitening rule enforces the Loewner constraint; over all symmetric M it enforces equality."""
    spec = c.Spec(p=1.0, gamma=1.0)
    X, Y = _rand_problem()
    T = Y.shape[1]
    Cyy = Y @ Y.T / T
    w, V = np.linalg.eigh(Cyy - spec.gamma * np.eye(4))
    assert w.max() > 0  # this random Y violates the constraint
    Mdir = np.outer(V[:, -1], V[:, -1])  # M >= 0 along the violating direction
    vals = [0.5 * np.trace(t * Mdir @ (Cyy - spec.gamma * np.eye(4))) for t in (1, 10, 100)]
    assert vals[0] < vals[1] < vals[2] and vals[2] > 10 * vals[0] - 1e-12


@pytest.mark.parametrize("psi", ["signed", "nonneg", "l1", "nonneg_l1"])
def test_coordinate_response_is_argmin(psi):
    """[2.3] the f-I curve: coordinate minimiser of 1/2 m v^2 - h v + psi(v)."""
    spec = c.Spec(psi=psi, lam=0.3 if psi in ("l1", "nonneg_l1") else 0.0)
    for h in (-1.2, -0.25, 0.1, 0.29, 0.31, 0.9):
        for m in (0.5, 2.0):
            def f(v):
                pen = 0.0
                if psi in ("l1",):
                    pen = spec.lam * abs(v)
                if psi == "nonneg_l1":
                    pen = spec.lam * v
                return 0.5 * m * v * v - h * v + pen
            lo = 0.0 if spec.nonneg else -10.0
            r = minimize_scalar(f, bounds=(lo, 10.0), method="bounded", options=dict(xatol=1e-12))
            assert abs(float(c.coord_response(np.array([h]), m, spec)[0]) - r.x) < 1e-6


@pytest.mark.parametrize("psi", ["nonneg", "l1", "nonneg_l1"])
def test_activity_solver_meets_kkt(psi):
    """[2.3] the activity solver returns the unique optimum: inference residual below tolerance, and
    both the plain coordinate descent and the polished solver agree."""
    k, d, T = 6, 5, 40
    A = RNG.normal(size=(k, k))
    M = A @ A.T / k + 0.3 * np.eye(k)
    W = RNG.normal(size=(k, d))
    X = RNG.normal(size=(d, T))
    spec = c.Spec(psi=psi, lam=0.2 if psi != "nonneg" else 0.0)
    st = c.State(W, M, np.zeros(k))
    Y1, i1 = c.infer(st, X, spec, tol=1e-12, polish=True)
    Y2, i2 = c.infer(st, X, spec, tol=1e-12, polish=False)
    assert i1["residual"] < 1e-12 and i2["residual"] < 1e-12
    assert np.abs(Y1 - Y2).max() < 1e-9


def test_factor_gradient_is_drive_at_optimal_synapses():
    """[3.1] T dJ/dY = M* Y - W* X + theta* 1' (finite differences on J)."""
    spec = c.Spec(p=1.5, alpha=0.2, beta=0.9, gamma=1.1)
    X, Y = _rand_problem(T=30)
    G, _ = it.factor_gradient(Y, X, spec)
    T = X.shape[1]
    h = 1e-6
    num = np.zeros_like(Y)
    for a in range(Y.shape[0]):
        for t in range(T):
            E = np.zeros_like(Y)
            E[a, t] = h
            num[a, t] = (c.J_value(Y + E, X, spec) - c.J_value(Y - E, X, spec)) / (2 * h)
    assert np.abs(T * num - G).max() / np.abs(G).max() < 1e-6


def test_predictive_features_factorise_GG():
    """[6.1] G G' = T (B P)'(B P) with B = Cff^-1/2 Cfp Cpp^-1, and eig<x~x~'> = squared canonical
    correlations."""
    D = data.rotation_toy(T=200, seed=1)
    pf = data.predictive_features(D["P"], D["F"])
    G, Xt = pf["G"], pf["Xt"]
    T = Xt.shape[1]
    assert np.abs(G @ G.T - T * Xt.T @ Xt).max() / np.abs(G @ G.T).max() < 1e-12
    ev = np.sort(np.linalg.eigvalsh(Xt @ Xt.T / T))[::-1]
    assert np.allclose(ev, np.sort(pf["rho"] ** 2)[::-1], atol=1e-12)


@pytest.mark.parametrize("p", [1.0, 1.5, 3.0])
def test_factor_space_iterate_reaches_p_family_spectrum(p):
    """[3.1] the factor-space iterate converges to the same fixed point as the circuit: plain proximal
    gradient (p > 1) or gradient + polar projection onto <yy'> = gamma I (p = 1) reaches the predicted
    output variances sigma^(p-1) on the principal subspace."""
    from nmf import analysis, theory
    D = data.build("gauss")
    X = D["X"]
    spec = c.Spec(p=p)
    st = c.init_state(4, 8, seed=1, w_scale=0.3)
    Y0, _ = c.infer(st, X, spec)
    r = it.run(Y0, X, spec, 0.05, 6000, precond="none", record_every=0, tol=1e-10)
    s = analysis.output_spectrum(r["Y"])
    pred = theory.spectral_fixed_point(D["lams"], 4, p)["s"]
    assert np.abs(s / pred - 1).max() < 1e-6
    F = r["Y"] @ np.linalg.pinv(X)
    assert analysis.subspace_error(F, D["V"][:, :4]) < 1e-6


def test_whitening_iterate_with_shift_decreases_objective():
    """[3.1] the p = 1 iterate keeps <yy'> = gamma I and, for a small step, lowers the shifted objective
    (regression: the threshold term must enter the ascent direction)."""
    X = np.array([[1.0, 1.0, 1.0], [1.0, -1.0, 0.0]])
    spec = c.Spec(p=1.0, alpha=2.0)
    Y = np.array([[1.0, 0.5, -1.2]])
    T = X.shape[1]
    Y = Y / np.sqrt((Y @ Y.T / T)[0, 0])
    J0 = c.J_value(Y, X, spec)
    Y1, _ = it.step(Y, X, spec, 0.01)
    assert abs((Y1 @ Y1.T / T)[0, 0] - 1.0) < 1e-12
    assert c.J_value(Y1, X, spec) < J0
