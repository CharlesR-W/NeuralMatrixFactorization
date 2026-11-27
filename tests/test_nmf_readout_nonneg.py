"""MATH.md section 7.2-7.3: weights-only readouts for constrained activities at learned fixed points."""
import numpy as np
import pytest

from nmf import analysis, circuit as c, presets, readout as ro


@pytest.fixture(scope="module")
def tiling():
    out = {}
    for sid in ("ring.shifted.nonneg.decay", "ring.shifted.nonneg_l1.decay", "ring.geometric.l1.decay",
                "ring.geometric.nonneg.decay"):
        st = presets.STATE_BY_ID[sid]
        r = presets.run_batch_state(st, 0)
        lr = c.learn_residual(r["result"].state, r["result"].Y, r["X"], r["spec"])
        assert lr < 1e-7, sid
        r["learn_res"] = lr
        out[sid] = r
    return out


def _parts(r):
    res = r["result"]
    return res.state.W, res.state.M, res.state.theta, res.Y, r["X"], r["spec"], r["D"]


@pytest.mark.parametrize("sid", ["ring.shifted.nonneg.decay", "ring.shifted.nonneg_l1.decay",
                                 "ring.geometric.l1.decay", "ring.geometric.nonneg.decay"])
def test_kkt_gap_diagonal(tiling, sid):
    """[7.2] diag(beta W W' - g(M) M) = <y_a (theta_a + h_a)>: (theta_a + lam) <y_a> for nonneg_l1,
    theta_a <y_a> for nonneg, lam <|y_a|> (+ theta_a <y_a>) for l1."""
    W, M, th, Y, X, spec, _ = _parts(tiling[sid])
    D = np.diag(ro.kkt_gap(W, M, spec))
    yb = Y.mean(1)
    if spec.psi == "nonneg":
        pred = th * yb
    elif spec.psi == "nonneg_l1":
        pred = (th + spec.lam) * yb
    else:
        pred = th * yb + spec.lam * np.abs(Y).mean(1)
    scale = np.abs(np.diag(W @ W.T)).max()
    tol = max(1e-6, 100 * tiling[sid]["learn_res"])
    assert np.abs(D - pred).max() < tol * scale
    if spec.alpha == 0 and spec.psi == "nonneg":
        assert np.abs(D).max() < 1e-6 * scale


def test_mean_rate_alpha_and_lambda_readouts(tiling):
    """[7.2] <y> = beta theta/alpha; with the constant-sum ring code (v'x = 1, v = 1/total), theta = alpha W v
    so alpha = theta_a/(Wv)_a for every live unit; and lam = D_aa/<y_a> - theta_a (nonneg_l1)."""
    for sid in ("ring.shifted.nonneg.decay", "ring.shifted.nonneg_l1.decay"):
        W, M, th, Y, X, spec, D = _parts(tiling[sid])
        v = np.full(X.shape[0], 1.0 / D["total"])
        assert np.abs(X.T @ v - 1).max() < 1e-12
        yb = Y.mean(1)
        assert np.abs(ro.mean_rate_from_theta(th, spec) - yb).max() < 1e-6 * yb.max()
        assert np.abs(ro.mean_rate_from_code(W, v, spec) - yb).max() < 1e-6 * yb.max()
        a_hat = ro.estimate_alpha(W, th, v)
        assert np.abs(a_hat - spec.alpha).max() < 1e-5
        if spec.psi == "nonneg_l1":
            lam_hat = ro.estimate_lam(W, M, th, spec, ro.mean_rate_from_code(W, v, spec))
            assert np.abs(lam_hat - spec.lam).max() < 1e-5


def test_w_row_centre_is_field_circular_mean(tiling):
    """[7.2] the W-row centre (circular mean over input preferences) equals the response-weighted circular
    mean of the field over stimulus angle, up to the code's aliasing; it is a mean, not the peak."""
    for sid in ("ring.shifted.nonneg.decay", "ring.geometric.nonneg.decay"):
        W, M, th, Y, X, spec, D = _parts(tiling[sid])
        wc, _ = ro.w_row_centre(W, D["phi"])
        fc, peak = ro.field_centre(Y, D["theta"])
        d = np.abs(np.angle(np.exp(1j * (wc - fc))))
        assert d.max() < 1e-6
        # peak and circular mean agree here only to the stimulus grid (3 deg), because these fields are symmetric
        assert np.degrees(np.abs(np.angle(np.exp(1j * (peak - fc))))).max() <= 1.5 + 1e-9


def test_w_row_centre_differs_from_peak_for_skewed_field():
    """[7.2] worked case: for a skewed response the W-row centre reads the circular mean, not the peak."""
    from nmf import data
    R = data.build("ring")
    th, X = R["theta"], R["X"]
    y = np.where(th < np.pi / 2, th / (np.pi / 2), 0.0) ** 3  # ramp up to a peak at 90 deg, then silent
    W = (y[None, :] @ X.T) / X.shape[1]
    wc, _ = ro.w_row_centre(W, R["phi"])
    fc, peak = ro.field_centre(y[None, :], th)
    assert abs(np.angle(np.exp(1j * (wc[0] - fc[0])))) < 1e-6
    assert np.degrees(abs(np.angle(np.exp(1j * (peak[0] - fc[0]))))) > 15


def test_coactivation_orders_neighbours(tiling):
    """[7.2] for an even tiling of identically shaped fields, normalised co-activation M_ab/sqrt(M_aa M_bb)
    decreases with the circular distance between centres, so M alone recovers the neighbour order."""
    W, M, th, Y, X, spec, D = _parts(tiling["ring.shifted.nonneg.decay"])
    fs = analysis.field_stats(Y, D["theta"])
    cen = fs["centre"]
    Cn = ro.coactivation(M)
    k = len(cen)
    for a in range(k):
        dist = np.abs(np.angle(np.exp(1j * (cen - cen[a]))))
        order_true = np.argsort(dist)[1:3]          # two nearest neighbours
        order_M = np.argsort(-Cn[a])[1:3]
        assert set(order_true) == set(order_M)


def test_frozen_inference_needs_the_bias(tiling):
    """[7.2] frozen-weight inference reproduces the training responses from W, M, theta; dropping theta
    (the bias) widens every field."""
    W, M, th, Y, X, spec, D = _parts(tiling["ring.shifted.nonneg.decay"])
    Yf = ro.frozen_fields(W, M, th, spec, X)
    assert np.abs(Yf - Y).max() < 1e-8
    Y0 = ro.frozen_fields(W, M, 0 * th, spec, X)
    w_with = analysis.field_stats(Y, D["theta"])["width"]
    w_without = analysis.field_stats(Y0, D["theta"])["width"]
    assert np.all(w_without > w_with)


def test_lifetime_sparseness_readout(tiling):
    W, M, th, Y, X, spec, D = _parts(tiling["ring.shifted.nonneg.decay"])
    ls = ro.lifetime_sparseness(th, M, spec)
    true = Y.mean(1) ** 2 / (Y ** 2).mean(1)
    assert np.abs(ls - true).max() < 1e-6


@pytest.mark.parametrize("sid", ["ring.geometric.nonneg.decay", "ring.shifted.nonneg.decay", "ring.shifted.nonneg_l1.decay"])
def test_kkt_gap_full_matrix_and_suppression_sign(tiling_full, sid):
    """[7.2] the full matrix identity beta W W' - g(M) M = <y theta'> + <y h'> (h = u - M y, the selected
    subgradient), and its off-diagonal sign: <y_a h_b> <= lam <y_a> (<= 0 for nonneg): unit b is held at or
    below threshold, on average, while a fires."""
    W, M, th, Y, X, spec, _ = _parts(tiling_full[sid])
    T = X.shape[1]
    st = c.State(W, M, th)
    H = c.drive(st, X) - M @ Y
    D = ro.kkt_gap(W, M, spec)
    yb = Y.mean(1)
    assert np.abs(D - (np.outer(yb, th) + Y @ H.T / T)).max() < 1e-7 * np.abs(np.diag(W @ W.T)).max()
    G = Y @ H.T / T - spec.lam * yb[:, None]
    off = G - np.diag(np.diag(G))
    assert off.max() < 1e-9


@pytest.fixture(scope="module")
def tiling_full(tiling):
    out = dict(tiling)
    st = presets.STATE_BY_ID["ring.shifted.nonneg_l1.decay"]
    if "ring.shifted.nonneg_l1.decay" not in out:
        out["ring.shifted.nonneg_l1.decay"] = presets.run_batch_state(st, 0)
    return out
