"""Fast checks of hebb/beyond/model.py (run: uv run --with pytest pytest -q tests/test_beyond_model.py)."""
import numpy as np
import pytest

from hebb.beyond import model as m


def test_mulberry32_matches_js():
    # values printed by the JavaScript one-liner (node) for seeds 12345 and 2^32 - 1
    r = m.Mulberry32(12345)
    assert [r.random() for _ in range(3)] == [0.9797282677609473, 0.3067522644996643, 0.484205421525985]
    s = m.Mulberry32(4294967295)
    assert [s.random() for _ in range(2)] == [0.8964226141106337, 0.189478256739676]


def test_apply_A_matches_matrix():
    th, G = m.ring(36)
    Y = np.random.default_rng(0).random((36, 4))
    assert np.allclose(m.apply_A(G, 0.4, Y), m.A_matrix(G, 0.4) @ Y, atol=1e-15)


@pytest.mark.parametrize("kappa", [0.0, 0.3, 1.0, -0.1])
def test_gradient_finite_difference(kappa):
    T, N, alpha = 24, 3, 0.5
    th, G = m.ring(T)
    Y = np.random.default_rng(1).random((T, N))
    g = m.grad(G, alpha, kappa, Y)
    h = 1e-6
    rng = np.random.default_rng(2)
    for _ in range(12):
        t, a = rng.integers(T), rng.integers(N)
        E = np.zeros_like(Y)
        E[t, a] = h
        fd = (m.objective(G, alpha, kappa, Y + E) - m.objective(G, alpha, kappa, Y - E)) / (2 * h)
        assert abs(fd - g[t, a]) <= 1e-7 * max(1.0, abs(g[t, a]))
    # the scaled identity (T/4) grad = Y M_kappa - A Y
    _, M, _ = m.moments(G, Y)
    assert np.allclose(T / 4 * g, Y @ m.M_kappa(M, kappa) - m.A_matrix(G, alpha) @ Y, atol=1e-14)


def test_objective_is_nsm_at_kappa_one():
    # f_1(Y) = ||A - Y Y^T/T||_F^2 - ||A||_F^2 (Frobenius in the mean scaling: entries of A and YY^T/T)
    T, N, alpha = 30, 4, 0.3
    th, G = m.ring(T)
    Y = np.random.default_rng(3).random((T, N))
    A = m.A_matrix(G, alpha)
    lhs = m.objective(G, alpha, 1.0, Y)
    rhs = ((A - Y @ Y.T / T ** 2 * T) ** 2).sum() - (A ** 2).sum()
    assert abs(lhs - rhs) < 1e-12


@pytest.mark.parametrize("alpha", [0.3, 0.5, 0.8])
def test_isolated_field_formula(alpha):
    psi = m.psi_of_alpha(alpha)
    assert abs(m.alpha_of_psi(psi) - alpha) < 1e-12
    if alpha == 0.5:
        assert abs(np.degrees(psi) - 56.5725) < 1e-3
    # continuum stationarity by quadrature on a fine grid: (A y)(t) = lambda y(t) on the support
    T = 20000
    th, G = m.ring(T)
    y = m.isolated_field_values(th, alpha)
    iso = m.isolated_field(alpha)
    Ay = m.apply_A(G, alpha, y[:, None])[:, 0]
    S = y > 0
    assert abs((y ** 2).mean() - iso["power"]) < 1e-4
    assert np.abs(Ay[S] - iso["power"] * y[S]).max() < 1e-4
    assert Ay[~S].max() < 1e-4


@pytest.mark.parametrize("T,alpha", [(120, 0.5), (240, 0.8)])
def test_one_field_solution_is_stationary(T, alpha):
    th, G = m.ring(T)
    y, d = m.best_discrete_field(T, alpha)
    Y = y[:, None]
    for kappa in (0.0, 0.3, 1.0):
        assert m.proj_residual(Y, m.drive(G, alpha, kappa, Y)) < 1e-12
    assert d["max_off_drive"] < 0 and d["gap"] > 0
    # the solver from a preference start reaches the same objective (-lambda^2)
    r = m.solve(G, alpha, 0.0, m.preference_init(T, 1, 0)[0])
    assert r["converged"]
    assert abs(r["f"] + d["lam"] ** 2) < 1e-12


@pytest.mark.parametrize("kappa", [0.3, 1.0])
def test_disjoint_fields_are_stationary_with_gaps(kappa):
    # the reviewer's construction: three disjoint copies of the alpha = 0.8 field on T = 180 at 0, 40, 95
    T, alpha = 180, 0.8
    th, G = m.ring(T)
    y, d = m.best_discrete_field(T, alpha)
    Y = np.stack([np.roll(y, s) for s in (0, 40, 95)], 1)
    M = Y.T @ Y / T
    assert np.abs(M - np.diag(np.diag(M))).max() == 0.0          # supports disjoint
    assert m.proj_residual(Y, m.drive(G, alpha, kappa, Y)) < 1e-12
    desc = m.describe(Y, alpha)
    support_cover = (Y > 0).any(1).mean()
    assert support_cover == pytest.approx(3 * d["n"] / T)
    assert 1 - desc["covered_fraction"] > 0.4                    # more than 40% of the ring uncovered
    for a in range(3):
        sc = m.support_check(G, alpha, kappa, Y, a)
        assert sc["gap"] > 0 and sc["off_drive_max"] < 0 and abs(sc["top_minus_power"]) < 1e-12


def test_four_point_moments():
    for deg in (0, 10, 30, 45, 60, 89.5):
        phi = np.radians(deg)
        lin = m.four_point_moments(phi, "linear")
        rec = m.four_point_moments(phi, "rect")
        cl = m.four_point_closed(phi)
        assert np.allclose(lin["C"], np.eye(2), atol=1e-15)
        assert abs(lin["E12"]) < 1e-15
        assert abs(rec["E12"] - cl["E12"]) < 1e-15
        assert abs(rec["E11"] - 0.5) < 1e-15 and abs(rec["E22"] - 0.5) < 1e-15
        assert abs(rec["m1"] - cl["m"]) < 1e-15
    assert m.four_point_moments(np.pi / 4, "rect")["E12"] == pytest.approx(0.25, abs=1e-15)


@pytest.mark.parametrize("kappa", [0.0, 0.3, 1.0])
def test_circuit_identity(kappa):
    # row t of (T/4) grad f equals grad_u E(u; g_t) at u = y_t, with W, M, b the Hebbian averages of Y
    T, N, alpha = 40, 3, 0.5
    th, G = m.ring(T)
    Y = np.random.default_rng(4).random((T, N))
    W, M, b = m.weights_from(G, alpha, Y)
    rowgrad = Y @ m.M_kappa(M, kappa) - (G @ W.T - b[None, :])
    assert np.abs(T / 4 * m.grad(G, alpha, kappa, Y) - rowgrad).max() < 1e-14


def test_frozen_inference_reproduces_a_stationary_fit():
    T, N, alpha, kappa = 60, 3, 0.5, 0.3
    th, G = m.ring(T)
    r = m.solve(G, alpha, kappa, m.preference_init(T, N, 0)[0])
    assert r["converged"]
    W, M, b = m.weights_from(G, alpha, r["Y"])
    U, info = m.infer(W, M, b, kappa, G)
    assert info["converged"]
    # the fit is stationary only to its residual (< 1e-9 in drive units), so the frozen circuit reproduces
    # it to about residual / lambda_min(M_kappa) per entry (plus the inference tolerance)
    lam_min = np.linalg.eigvalsh(m.M_kappa(M, kappa)).min()
    assert lam_min > 0
    assert np.abs(U - r["Y"]).max() < 2 * (r["residual"] + m.INFER_TOL) / lam_min


def test_identical_units_are_self_consistent():
    T, N, alpha, kappa = 120, 4, 0.5, 0.3
    th, G = m.ring(T)
    y, d = m.best_discrete_field(T, alpha)
    Y = np.tile(y[:, None] / np.sqrt(1 + kappa * (N - 1)), (1, N))
    assert m.proj_residual(Y, m.drive(G, alpha, kappa, Y)) < 1e-12
    assert m.objective(G, alpha, kappa, Y) == pytest.approx(-N * d["lam"] ** 2 / (1 + kappa * (N - 1)), abs=1e-14)


def test_conductance_monotone_along_increasing_path():
    rng = np.random.default_rng(5)
    N, B = 5, 3
    Aff = rng.uniform(0.1, 1, (N, B))
    Wl = np.triu(rng.uniform(0, 1, (N, N)), 1)
    Wl = Wl + Wl.T
    tilt = rng.uniform(0, 1, N)
    s = np.linspace(-1, 3, 200)
    U, info = m.conductance_equilibrium(Wl, Aff, tilt, s[:, None] * np.array([1.0, 0.5, 2.0]))
    assert info["residual"] < 1e-12
    assert np.diff(U, axis=0).min() >= -1e-12
