"""MATH.md section 0: matrix factorization before any neurons (the template, alternating minimization, the
inference step, the decoder held by the synapses, least squares by settling, the gallery's reference methods,
CCA and the predictive features). Checks for the items marked [proved]; a few seconds in all."""
import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.linalg import expm, sqrtm
from scipy.optimize import nnls

from nmf import circuit as c, data, presets as pr

RNG = np.random.default_rng(0)


def _inv_sqrt(C):
    return np.linalg.inv(np.real(sqrtm(C)))


def _proj(A):
    Q, _ = np.linalg.qr(A)
    return Q @ Q.T


def test_free_offset_is_mean_residual():
    """[0.1] with a free offset X ~ b 1' + AY, the optimal offset at fixed A, Y is b = xbar - A ybar."""
    X, A, Y = RNG.normal(size=(6, 40)), RNG.normal(size=(6, 3)), RNG.normal(size=(3, 40))
    b = X.mean(1) - A @ Y.mean(1)
    loss = lambda b_: np.sum((X - b_[:, None] - A @ Y) ** 2)
    grad = -2 * (X - b[:, None] - A @ Y).sum(1)
    assert np.abs(grad).max() < 1e-10
    assert all(loss(b + 0.01 * RNG.normal(size=6)) > loss(b) for _ in range(20))


def test_signed_similarity_fit_is_pca_codes_up_to_rotation():
    """[0.1, 0.4] on the ring (k=7, nu_7 > nu_8): the codes of the best rank-k approximation of K = X'X are the
    uncentred PCA codes U_k' X times an orthogonal Q, and A = U_k Q' reconstructs X as well as PCA does."""
    X = data.build("ring")["X"]
    k = 7
    U, S, _ = np.linalg.svd(X, full_matrices=False)
    assert S[k - 1] / S[k] > 2
    Y_pca = U[:, :k].T @ X
    ev, V = np.linalg.eigh(X.T @ X)
    idx = np.argsort(ev)[::-1][:k]
    Y_sim = (V[:, idx] * np.sqrt(ev[idx])).T
    Q = Y_sim @ np.linalg.pinv(Y_pca)
    assert np.linalg.norm(Q @ Y_pca - Y_sim) / np.linalg.norm(Y_sim) < 1e-12
    assert np.abs(Q.T @ Q - np.eye(k)).max() < 1e-12
    A = U[:, :k] @ Q.T
    assert abs(np.linalg.norm(X - A @ Y_sim) - np.linalg.norm(X - U[:, :k] @ Y_pca)) < 1e-10


def _lloyd(P, C0, max_rounds=200):
    """Lloyd's algorithm with the page's conventions: ties to the lower index, an empty group keeps its centre,
    stop when no point changes group. Returns centres, assignment, objective after each round, rounds."""
    C, a, phis = C0.copy(), None, []
    for n in range(max_rounds):
        d2 = ((P[:, :, None] - C[:, None, :]) ** 2).sum(0)
        new = d2.argmin(1)                                   # argmin returns the lowest index on ties
        if a is not None and np.array_equal(new, a):
            return C, a, phis, n
        a = new
        phis.append(0.5 * d2[np.arange(len(a)), a].mean())  # after inference
        for j in range(C.shape[1]):
            if np.any(a == j):
                C[:, j] = P[:, a == j].mean(1)
        phis.append(0.5 * ((P - C[:, a]) ** 2).sum(0).mean())  # after learning
    raise AssertionError("Lloyd did not stop")


def _pca_als_step(A, X):
    Y = np.linalg.solve(A.T @ A, A.T @ X)
    return (X @ Y.T) @ np.linalg.inv(Y @ Y.T), Y


def test_alternating_minimization_never_increases_the_objective():
    """[0.2.1] each block step is an exact minimisation, so Phi never increases: PCA alternation on the
    Gaussian set and Lloyd's algorithm on random points."""
    X = data.build("gauss")["X"]
    A = RNG.normal(size=(8, 3))
    phis = []
    for _ in range(30):
        Y = np.linalg.solve(A.T @ A, A.T @ X)
        phis.append(0.5 * np.mean(np.sum((X - A @ Y) ** 2, 0)))
        A, _ = _pca_als_step(A, X)
        phis.append(0.5 * np.mean(np.sum((X - A @ Y) ** 2, 0)))
    assert np.all(np.diff(phis) <= 1e-12 * phis[0])
    for seed in range(5):
        r = np.random.default_rng(seed)
        P = r.normal(size=(2, 60))
        _, _, phis, _ = _lloyd(P, P[:, r.choice(60, 4, replace=False)].copy())
        assert np.all(np.diff(phis) <= 1e-12)


def test_least_squares_learning_needs_two_averages():
    """[0.2.2] unconstrained learning solves A <yy'> = <xy'>; with <yy'> singular, A = <xy'><yy'>^+ is a
    solution of least Frobenius norm and A + Z (Z <yy'> = 0) is another. [0.2.3] for k-means the solution is
    each centre = the mean of its points; the pseudo-inverse sets an empty group's centre to 0."""
    X = RNG.normal(size=(5, 30))
    Y = RNG.normal(size=(2, 30))
    Y = np.vstack([Y, Y[0] + Y[1]])                          # rank-deficient codes
    T = X.shape[1]
    Cxy, Cyy = X @ Y.T / T, Y @ Y.T / T
    A0 = Cxy @ np.linalg.pinv(Cyy)
    assert np.abs(A0 @ Cyy - Cxy).max() < 1e-12
    n = np.array([1.0, 1.0, -1.0]) / np.sqrt(3)              # null vector of Cyy
    A1 = A0 + RNG.normal(size=(5, 1)) * n[None, :]
    assert np.abs(A1 @ Cyy - Cxy).max() < 1e-12
    assert np.isclose(np.sum((X - A1 @ Y) ** 2), np.sum((X - A0 @ Y) ** 2))
    assert np.linalg.norm(A0) < np.linalg.norm(A1)
    # k-means learning
    Xk = RNG.normal(size=(2, 30))
    lab = RNG.integers(0, 2, 30)                             # group 3 is empty
    Yk = np.zeros((3, 30))
    Yk[lab, np.arange(30)] = 1
    A_pinv = (Xk @ Yk.T) @ np.linalg.pinv(Yk @ Yk.T)
    means = np.stack([Xk[:, lab == j].mean(1) for j in range(2)], 1)
    assert np.abs(A_pinv[:, :2] - means).max() < 1e-12
    assert np.abs(A_pinv[:, 2]).max() == 0


def test_pca_alternation_is_subspace_iteration():
    """[0.2.3] col A_{n+1} = col(C A_n); from a generic start the column space converges to the top-k
    eigenspace of C; a start on another invariant subspace (eigenvectors 1, 2, 5) does not move."""
    X = data.build("gauss")["X"]
    C = X @ X.T / X.shape[1]
    _, U = np.linalg.eigh(C)
    U = U[:, ::-1]
    A0 = RNG.normal(size=(8, 3))
    A1, _ = _pca_als_step(A0, X)
    assert np.abs(_proj(A1) - _proj(C @ A0)).max() < 1e-12
    An = A0
    for _ in range(200):
        An, _ = _pca_als_step(An, X)
    assert np.abs(_proj(An) - _proj(U[:, :3])).max() < 1e-12
    Abad = U[:, [0, 1, 4]]
    assert np.abs(_proj(_pca_als_step(Abad, X)[0]) - _proj(Abad)).max() < 1e-12


def test_nonnegative_least_squares_is_not_clipping():
    """[0.2.3] with <yy'> = [[1, .9], [.9, 1]] and <x_i y> = (1, .5): the unconstrained row (2.89, -2.11)
    clipped at zero has objective +1.30; the NNLS row is (1, 0) with objective -0.50 and KKT gradient 0.4."""
    G, b = np.array([[1.0, 0.9], [0.9, 1.0]]), np.array([1.0, 0.5])
    f = lambda a: 0.5 * a @ G @ a - a @ b
    a_unc = np.linalg.solve(G, b)
    a_clip = np.maximum(a_unc, 0)
    L = np.linalg.cholesky(G)
    a_nnls, _ = nnls(L.T, np.linalg.solve(L, b))
    assert np.allclose(a_unc, [2.8947, -2.1053], atol=1e-4)
    assert np.allclose(a_nnls, [1, 0], atol=1e-12)
    assert np.isclose(f(a_clip), 1.2950, atol=1e-4) and np.isclose(f(a_nnls), -0.5)
    g = G @ a_nnls - b
    assert abs(g[0]) < 1e-12 and np.isclose(g[1], 0.4)
    # with a diagonal Gram the problem separates and clipping is exact
    Gd = np.diag([1.0, 2.0])
    ad, _ = nnls(np.sqrt(Gd), np.linalg.solve(np.sqrt(Gd), b * [1, -1]))
    assert np.allclose(ad, np.maximum(np.linalg.solve(Gd, b * [1, -1]), 0))


def test_lloyd_stops_at_a_partial_optimum():
    """[0.2.3] with the page's conventions Lloyd's loop stops after finitely many rounds at assignments that are
    optimal for the centres and centres optimal for the assignments; the end need not be a local minimum of the
    centre objective: points -2, 0, 1 with centres -1, 1 are stable, yet moving the right centre left lowers it."""
    for seed in range(10):
        r = np.random.default_rng(seed)
        P = np.round(r.normal(size=(2, 80)), 1)              # a coarse grid makes ties likely
        C, a, _, n = _lloyd(P, P[:, r.choice(80, 5, replace=False)].copy())
        assert n < 200
        d2 = ((P[:, :, None] - C[:, None, :]) ** 2).sum(0)
        assert np.all(d2[np.arange(80), a] <= d2.min(1) + 1e-12)
        for j in set(a):
            assert np.allclose(C[:, j], P[:, a == j].mean(1))
    P = np.array([[-2.0, 0.0, 1.0]])
    C, a, _, _ = _lloyd(P, np.array([[-1.0, 1.0]]))
    assert np.allclose(C, [[-1.0, 1.0]]) and list(a) == [0, 0, 1]
    obj = lambda C_: ((P[:, :, None] - C_[:, None, :]) ** 2).sum(0).min(1).sum()
    assert obj(np.array([[-1.0, 0.99]])) < obj(C)


def test_inference_step_is_a_quadratic_problem():
    """[0.3.1] 1/2 |x - Ay|^2 = 1/2 y'(A'A)y - y'A'x + 1/2 |x|^2 for every A, x, y; for k-means it gives the
    nearest centre as argmin_j 1/2 |a_j|^2 - a_j'x."""
    A, x = RNG.normal(size=(16, 7)), RNG.normal(size=16)
    for _ in range(100):
        y = RNG.normal(size=7)
        lhs = 0.5 * np.sum((x - A @ y) ** 2)
        rhs = 0.5 * y @ A.T @ A @ y - y @ A.T @ x + 0.5 * x @ x
        assert abs(lhs - rhs) <= 1e-12 * lhs
    P = RNG.normal(size=(2, 50))
    Cen = RNG.normal(size=(2, 4))
    near = ((P[:, :, None] - Cen[:, None, :]) ** 2).sum(0).argmin(1)
    lin = (0.5 * np.sum(Cen ** 2, 0)[None, :] - P.T @ Cen).argmin(1)
    assert np.array_equal(near, lin)


def _ring_end(sid, stop):
    r = pr.run_batch_state(pr.STATE_BY_ID[sid], 0, n_steps=20000, stop=stop)
    s, X, spec = r["result"].state, r["X"], r["spec"]
    Y, _ = c.infer(s, X, spec, tol=1e-13)
    return s, X, Y, spec


@pytest.mark.parametrize("sid, stop, tol", [("ring.geometric.signed.decay", 1e-11, 1e-9),
                                            ("ring.shifted.nonneg.decay", 1e-7, 1e-5)])
def test_decoder_fitted_to_the_codes_is_held_by_the_synapses(sid, stop, tol):
    """[0.3.3] at a batch fixed point with lateral decay (p=2), W = <yx'>/beta and M = <yy'>/gamma, so the
    least-squares decoder of X from the circuit's own codes is W'M^-1 (unit gains), and it is not W'.
    [0.3.2] the learned (W, M) is not (A', A'A) for one A: M != WW'."""
    s, X, Y, spec = _ring_end(sid, stop)
    assert c.learn_residual(s, Y, X, spec) < stop * 1.01
    T = X.shape[1]
    Cxy, Cyy = X @ Y.T / T, Y @ Y.T / T
    assert np.linalg.norm(s.W - Cxy.T / spec.beta) / np.linalg.norm(s.W) < tol
    assert np.linalg.norm(s.M - Cyy / spec.gamma) / np.linalg.norm(s.M) < tol
    D_ls = Cxy @ np.linalg.inv(Cyy)
    D_c = s.W.T @ np.linalg.inv(s.M)
    assert np.linalg.norm(D_ls - D_c) / np.linalg.norm(D_ls) < tol
    assert np.linalg.norm(s.W.T - D_c) / np.linalg.norm(D_c) > 0.5
    assert np.linalg.norm(s.M - s.W @ s.W.T) / np.linalg.norm(s.M) > 0.5


def test_decoder_carries_the_gain_ratio():
    """[0.3.3] with gains beta=2, gamma=0.5 (Gaussian set, linear, k=4) the decoder is (beta/gamma) W'M^-1."""
    X = data.build("gauss")["X"]
    spec = c.Spec(psi="signed", beta=2.0, gamma=0.5)
    r = c.run_batch(c.init_state(4, X.shape[0], seed=0, w_scale=0.3), X, spec, c.Rates(0.02, 0.08, 0.02),
                    40000, tol=1e-9)
    assert r.reason == "converged"
    s = r.state
    Y, _ = c.infer(s, X, spec)
    T = X.shape[1]
    D_ls = (X @ Y.T / T) @ np.linalg.inv(Y @ Y.T / T)
    D_c = (spec.beta / spec.gamma) * s.W.T @ np.linalg.inv(s.M)
    assert np.linalg.norm(D_ls - D_c) / np.linalg.norm(D_ls) < 1e-7


@pytest.mark.parametrize("delta", [0.1, 0.0])
def test_settling_solves_damped_least_squares(delta):
    """[0.5.1] with W = A', M = A'A + delta I > 0: y(t) = y* + e^{-Mt}(y(0) - y*), y* = (A'A + delta I)^-1 A'x
    (= A^+ x at delta = 0), with |y(t) - y*| <= e^{-mu t}|y(0) - y*|, mu = lambda_min(M); the Euler iteration
    converges iff 0 < s < 2/lambda_max(M)."""
    r = np.random.default_rng(1)
    A, x, y0 = r.normal(size=(16, 7)), r.normal(size=16), r.normal(size=7)
    M = A.T @ A + delta * np.eye(7)
    ys = np.linalg.solve(M, A.T @ x)
    if delta == 0:
        assert np.abs(ys - np.linalg.pinv(A) @ x).max() < 1e-12
    sol = solve_ivp(lambda t, y: A.T @ x - M @ y, (0, 10), y0, rtol=1e-12, atol=1e-13, dense_output=True)
    for t in (0.5, 2.0, 10.0):
        assert np.linalg.norm(sol.sol(t) - (ys + expm(-M * t) @ (y0 - ys))) < 1e-10
    worst = 0.0
    for _ in range(100):
        A3 = r.normal(size=(16, 7))
        M3, e0 = A3.T @ A3 + delta * np.eye(7), r.normal(size=7)
        mu = np.linalg.eigvalsh(M3).min()
        for t in (0.05, 0.5, 2.0):
            worst = max(worst, np.linalg.norm(expm(-M3 * t) @ e0) / (np.exp(-mu * t) * np.linalg.norm(e0)))
    assert worst <= 1 + 1e-9
    lmax = np.linalg.eigvalsh(M).max()
    for s_, conv in ((1.9 / lmax, True), (2.05 / lmax, False)):
        y = y0.copy()
        for _ in range(3000):
            y = y + s_ * (A.T @ x - M @ y)
        assert (np.linalg.norm(y - ys) < 1e-6) == conv


def test_settling_with_rank_deficient_patterns():
    """[0.5.2] M = A'A singular (rank 4 of 7): y(t) -> A^+ x + (I - A^+ A) y(0), the least-squares solution
    nearest y(0)."""
    r = np.random.default_rng(2)
    A = r.normal(size=(16, 4)) @ r.normal(size=(4, 7))
    x, y0 = r.normal(size=16), r.normal(size=7)
    M = A.T @ A
    sol = solve_ivp(lambda t, y: A.T @ x - M @ y, (0, 40), y0, rtol=1e-12, atol=1e-13)
    Ap = np.linalg.pinv(A)
    assert np.linalg.norm(sol.y[:, -1] - (Ap @ x + (np.eye(7) - Ap @ A) @ y0)) < 1e-9


def test_nmf_is_not_unique():
    """[0.7] (A, Y) -> (AG, G^-1 Y) keeps AY; for strictly positive factors of full rank a G near I that is not a
    scaled permutation keeps both nonnegative: a second nonnegative factorization, not related by order and scale."""
    A, Y = RNG.uniform(0.5, 1.5, size=(6, 3)), RNG.uniform(0.5, 1.5, size=(3, 20))
    G = np.eye(3) + 0.05 * (np.ones((3, 3)) - np.eye(3))
    A2, Y2 = A @ G, np.linalg.solve(G, Y)
    assert np.linalg.matrix_rank(A) == 3 and np.linalg.matrix_rank(Y) == 3
    assert np.abs(A2 @ Y2 - A @ Y).max() < 1e-12
    assert A2.min() >= 0 and Y2.min() >= 0
    # G is not a positive scaling of a permutation: some row has two nonzero entries
    assert (np.abs(G) > 1e-12).sum(1).max() > 1


def _unit_cov_nonneg_sources(T=500, seed=0):
    r = np.random.default_rng(seed)
    S = r.exponential(size=(3, T))
    S = S - S.mean(1, keepdims=True)
    S = np.linalg.solve(np.linalg.cholesky(np.cov(S, bias=True)), S)   # exact unit sample covariance
    return S - S.min(1, keepdims=True), r                               # nonnegative, covariance still I


def test_whitening_conventions_for_nonnegative_sources():
    """[0.7] sources with exact unit sample covariance, square mixing: covariance whitening V_w (mean removed to
    compute it) gives V_w A_mix orthogonal, and applied to the uncentred mixtures H'H = S'S, so Y = PS has zero
    Gram misfit; whitening the uncentred second moment instead gives V'A_mix <ss'>^{1/2} orthogonal and V'A_mix
    not orthogonal (the sources have nonzero means)."""
    S, r = _unit_cov_nonneg_sources()
    Am = r.normal(size=(3, 3))
    X = Am @ S
    Vw = _inv_sqrt(np.cov(X, bias=True))
    O = Vw @ Am
    assert np.abs(O @ O.T - np.eye(3)).max() < 1e-10
    H = Vw @ X
    assert np.linalg.norm(H.T @ H - S.T @ S) / np.linalg.norm(S.T @ S) < 1e-12
    T = X.shape[1]
    Vu = _inv_sqrt(X @ X.T / T)
    R = Vu @ Am @ np.real(sqrtm(S @ S.T / T))
    assert np.abs(R @ R.T - np.eye(3)).max() < 1e-10
    Ou = Vu @ Am
    assert np.linalg.norm(Ou @ Ou.T - np.eye(3)) > 0.1


@pytest.fixture(scope="module")
def toy():
    D = data.rotation_toy(n_nuisance=6)
    P, F = D["P"], D["F"]
    T = P.shape[1]
    Cpp, Cff, Cpf = P @ P.T / T, F @ F.T / T, P @ F.T / T
    R = _inv_sqrt(Cpp) @ Cpf @ _inv_sqrt(Cff)
    U, rho, Vt = np.linalg.svd(R)
    xi = U.T @ _inv_sqrt(Cpp) @ P
    zeta = Vt @ _inv_sqrt(Cff) @ F
    return dict(P=P, F=F, T=T, Cpp=Cpp, Cff=Cff, Cpf=Cpf, U=U, rho=rho, V=Vt.T, xi=xi, zeta=zeta)


def test_canonical_scores_are_white_and_paired(toy):
    """[0.8.1] (uncentred moments, the rotation toy) <xi xi'> = <zeta zeta'> = I and <xi zeta'> = diag(rho)."""
    T, xi, zeta, rho = toy["T"], toy["xi"], toy["zeta"], toy["rho"]
    assert np.abs(xi @ xi.T / T - np.eye(len(rho))).max() < 1e-12
    assert np.abs(zeta @ zeta.T / T - np.eye(len(rho))).max() < 1e-12
    assert np.abs(xi @ zeta.T / T - np.diag(rho)).max() < 1e-12
    assert np.allclose(np.round(rho, 3), [0.966, 0.959, 0.290, 0.256, 0.164, 0.074, 0.061, 0.026])


def test_reduced_rank_regression_with_whitened_future_error_is_cca(toy):
    """[0.8.2] for the error metric C_ff^-1 the rank-2 reduced-rank regression has the CCA past directions as its
    row space and minimum n_f - rho_1^2 - rho_2^2; for the plain squared error the directions differ."""
    P, F, Cpp, Cpf, Cff, U, rho = (toy[k] for k in ("P", "F", "Cpp", "Cpf", "Cff", "U", "rho"))
    k = 2

    def rrr(Om):
        Oh = np.real(sqrtm(Om))
        u, s_, vt = np.linalg.svd(Oh @ Cpf.T @ _inv_sqrt(Cpp))
        return np.linalg.inv(Oh) @ (u[:, :k] * s_[:k]) @ vt[:k] @ _inv_sqrt(Cpp)

    def angle(Gam):
        Q1, _ = np.linalg.qr(Gam.T)
        Q2, _ = np.linalg.qr(_inv_sqrt(Cpp) @ U[:, :k])
        return np.degrees(np.arccos(np.clip(np.linalg.svd(Q1[:, :k].T @ Q2)[1].min(), -1, 1)))

    Omw = np.linalg.inv(Cff)
    Gw, Gu = rrr(Omw), rrr(np.eye(F.shape[0]))
    E = F - Gw @ P
    assert angle(Gw) < 1e-4
    assert np.isclose(np.mean(np.sum(E * (Omw @ E), 0)), F.shape[0] - np.sum(rho[:k] ** 2), rtol=1e-10)
    assert angle(Gu) > 10


def test_predictive_features_are_weighted_past_scores(toy):
    """[0.8.3] B p = V diag(rho) xi, GG'/T = Xi' diag(rho^2) Xi, and the eigenvalues of <x~x~'> are rho^2,
    for the shipped predictive features of 4.7.1."""
    P, F, T, V, rho, xi = (toy[k] for k in ("P", "F", "T", "V", "rho", "xi"))
    pf = data.predictive_features(P, F)
    Xt = V @ np.diag(rho) @ xi
    assert np.linalg.norm(pf["Xt"] - Xt) / np.linalg.norm(pf["Xt"]) < 1e-12
    GG = pf["G"] @ pf["G"].T / T
    assert np.linalg.norm(GG - xi.T @ np.diag(rho ** 2) @ xi) / np.linalg.norm(GG) < 1e-12
    ev = np.sort(np.linalg.eigvalsh(pf["Xt"] @ pf["Xt"].T / T))[::-1]
    assert np.abs(ev - rho ** 2).max() < 1e-12
