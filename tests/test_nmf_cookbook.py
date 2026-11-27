"""MATH.md section 12, the cookbook: known factorizations computed by the circuit or by a composition of
its blocks. Fast checks on one seed each; the 5-seed numbers are in lab/results/cookbook_*.json."""
import json
from pathlib import Path

import numpy as np
import pytest

from lab import cookbook as job
from nmf import circuit as c, cookbook as cb

ROOT = Path(__file__).resolve().parents[1]
sklearn = pytest.importorskip("sklearn")


def test_pca_circuit_finds_principal_plane_up_to_rotation():
    """[12.1] linear neurons with lateral decay: filter rows span the PCA plane (sine < 1e-4); outputs are an
    orthogonal rotation of the PCA scores."""
    from sklearn.decomposition import PCA
    X = cb.pca_cloud(seed=0)["X"]
    pca = PCA(2).fit(X.T)
    r = cb.train(X, 2, c.Spec(), 0.05, 1.0, 5000, seed=0, w_scale=0.1, tol=1e-8)
    assert r.converged
    F = np.linalg.solve(r.state.M, r.state.W)
    assert cb.subspace_sines(F, pca.components_).max() < 1e-4
    Q = r.Y @ np.linalg.pinv(pca.transform(X.T).T)
    assert np.abs(Q @ Q.T - np.eye(2)).max() < 1e-6


def test_clustering_needs_a_local_code():
    """[12.2] rectified circuit (nonneg, decay): on raw centred coordinates the hard assignment disagrees with
    the groups (ARI < 0.9); fed a place code of the same points it matches k-means and the truth (ARI >= 0.95)."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score as ari
    D = cb.blobs(seed=0)
    km = KMeans(5, n_init=10, random_state=0).fit(D["P"].T).labels_
    r_raw = cb.train(D["P"], 5, c.Spec(psi="nonneg"), 0.3, 1.0, 1500, seed=0, w_scale=0.5)
    assert ari(D["labels"], r_raw.Y.argmax(0)) < 0.9
    X = cb.place_code(D["P"])["X"]
    r = cb.train(X, 5, c.Spec(psi="nonneg"), 0.3, 1.0, 1500, seed=0, w_scale=0.1, nonneg_w=True)
    a = r.Y.argmax(0)
    assert ari(D["labels"], a) >= 0.95 and ari(km, a) >= 0.95


def test_bars_one_neuron_per_bar():
    """[12.3] rectified circuit on the bars: every bar is matched to a neuron with response-presence r >= 0.9,
    but below NMF's exact recovery (r < 0.99 for some bar)."""
    D = cb.bars(seed=0)
    r = cb.train(D["X"], 10, c.Spec(psi="nonneg"), 0.3, 1.0, 1500, seed=0, w_scale=0.1, nonneg_w=True)
    corr = cb.matched_corr(r.Y, D["H"])["corr"]
    assert corr.min() >= 0.9 and corr.min() < 0.99


def test_nonnegative_ica_by_composition():
    """[12.4] whitening block (covariance rule, applied to the uncentred mixtures) then a rectified circuit:
    each output matches one source at r >= 0.95. Each stage alone does not (stage 1 < 0.95); whitening the
    uncentred second moment instead (exact matrix) degrades stage 2 below the criterion (< 0.95)."""
    D = cb.nica_mixtures(seed=0)
    X, S = D["X"], D["S"]
    wb, H, r2 = job.ica_pipeline(X, seed=0)
    assert wb["run"].converged and np.abs(np.cov(H, bias=True) - np.eye(3)).max() < 1e-6
    assert cb.matched_corr(r2.Y, S)["corr"].min() >= 0.95
    assert cb.matched_corr(H, S, absolute=True)["corr"].min() < 0.95
    Hu = cb._inv_sqrt_psd(X @ X.T / X.shape[1]) @ X
    ru = cb.train(Hu, 3, c.Spec(psi="nonneg"), 0.3, 1.0, 5000, seed=0, w_scale=0.1, nonneg_w=True)
    assert cb.matched_corr(ru.Y, S)["corr"].min() < 0.95


def test_predictive_map_is_whitening_then_association():
    """[12.5, proved] with z_p = Cpp^-1/2 p_c and z_f = Cff^-1/2 f_c, the associator's fixed point
    V = <z_f z_p'> gives V Cpp^-1/2 = B (MATH.md 4.7.1, centred): the offline map is a composition of
    blocks."""
    D = cb.orbit_movie(T=300, g=5, radius=1.4, L=1, seed=0)
    Pc, Fc = cb.centre(D["P"]), cb.centre(D["F"])
    T = Pc.shape[1]
    Wp, Wf = cb._inv_sqrt_psd(Pc @ Pc.T / T), cb._inv_sqrt_psd(Fc @ Fc.T / T)
    V, _ = cb.associator(Wf @ Fc, Wp @ Pc)
    B = cb.cca_closed_form(D["P"], D["F"], 2)["B"]
    assert np.linalg.norm(V @ Wp - B) / np.linalg.norm(B) < 1e-9


def test_movie_cca_recovers_orbit_phase_and_spring_misses_velocity():
    """[12.5] reference CCA of 2-frame windows: on the circling ball the top two past variates decode cos and
    sin of the phase (R^2 >= 0.9); on the ball on a spring they decode the position but not the velocity
    (R^2 of sin < 0.2)."""
    D = cb.orbit_movie(seed=0)
    assert min(cb.phase_r2(cb.cca_closed_form(D["P"], D["F"], 2)["past"], D["phase"])) >= 0.9
    Ds = cb.spring_movie(seed=0)
    r2 = cb.phase_r2(cb.cca_closed_form(Ds["P"], Ds["F"], 2)["past"], Ds["phase"])
    assert r2[0] >= 0.8 and r2[1] < 0.2


def test_least_squares_from_whitening_and_associator():
    """[12.6] k = d whitening block: F'F = C^-1; the associator from whitened features to the target, times F,
    gives the least-squares weights (relative error < 1e-6); settling dy/dt = u - My reaches M^-1 u."""
    D = cb.rbf_regression(seed=0)
    X, z = D["X"], D["z"]
    wb = cb.whitening_block(X, eta=0.005, rho=3.0, n_steps=60000, seed=0, w_scale=0.3, centre_moments=False,
                            tol=1e-10)
    assert wb["run"].converged
    F = wb["F"]
    Ci = np.linalg.inv(X @ X.T / X.shape[1])
    assert np.abs(F.T @ F - Ci).max() / np.abs(Ci).max() < 1e-6
    V, _ = cb.associator(z[None, :], F @ X)
    b = np.linalg.lstsq(X.T, z, rcond=None)[0]
    assert np.linalg.norm((V @ F)[0] - b) / np.linalg.norm(b) < 1e-6
    st = wb["run"].state
    Ys, n = cb.settle(st.M, st.W @ X)
    assert n < 1000 and np.allclose(Ys, np.linalg.solve(st.M, st.W @ X), rtol=0, atol=1e-8)


def test_cookbook_results_match_fixture_status():
    """[12] every fixture states a status from the vocabulary and agrees with its results file."""
    for name in ("pca", "clustering", "nmf", "ica", "dynamics", "lstsq"):
        fx = json.loads((ROOT / "site" / "data" / "cookbook" / f"{name}.json").read_text())
        res = json.loads((ROOT / "lab" / "results" / f"cookbook_{name}.json").read_text())
        assert fx["status"] in ("reproduced", "one_extra_block", "partly", "not_reproduced")
        assert fx["status"] == res["status"], name
        assert (ROOT / "site" / "data" / "cookbook" / f"{name}.json").stat().st_size < 300_000


def test_rectified_assignment_depends_only_on_direction():
    """[12.2, proved] with alpha = 0 the rectified response is positively homogeneous, y(cx) = c y(x), so the
    largest-response assignment of raw coordinates depends only on a point's direction."""
    D = cb.blobs(seed=0)
    r = cb.train(D["P"], 5, c.Spec(psi="nonneg"), 0.3, 1.0, 200, seed=0, w_scale=0.5)
    Y1, _ = c.infer(r.state, D["P"], c.Spec(psi="nonneg"))
    Y3, _ = c.infer(r.state, 3.0 * D["P"], c.Spec(psi="nonneg"))
    assert np.allclose(Y3, 3.0 * Y1, atol=1e-9)


def test_pass_gate_rejects_failed_blocks():
    """[12, protocol] a block that stopped with M_not_pd fails the run whatever its score; a capped run does not."""
    class R:
        def __init__(self, reason):
            self.reason = reason
    assert job._ok(R("converged"), R("cap"))
    assert not job._ok(R("converged"), R("M_not_pd"))
