"""Reading the computation from the weights (MATH.md section 7).

Exact readouts are identities that hold at any fixed point of the stated rule with exact inference;
`*_error` helpers measure how far a given state is from satisfying them. Conditional estimates
assume a rule family and return the parameter that family implies. Every function lists the
inputs it needs; nothing uses the data X unless its name says so (probe stimuli are inputs where
stated: they are the stimulus encoding, not the data distribution).
"""
import numpy as np

from . import circuit as c


# ----------------------------------------------------------------------------- signed linear family
def filters(W, M):
    """F = M^-1 W: the map y = F x of the signed linear circuit (any state, exact)."""
    return np.linalg.solve(M, W)


def output_cov(W, M, beta=1.0):
    """<yy'> = beta W W' M^-1 at a fixed point of dW ~ <yx'> - beta W with y = M^-1 W x
    (any lateral rule). Needs beta."""
    return beta * W @ W.T @ np.linalg.inv(M)


def retained_cov(W, M, beta=1.0):
    """P C P with P the projector onto the row space of W: beta W'(WW')^-1 M W (fixed point of the W
    rule, signed linear inference, any lateral rule, W of full row rank). Needs beta."""
    return beta * W.T @ np.linalg.solve(W @ W.T, M @ W)


def commutator(W, M):
    """|[WW', M]|_F / (|WW'|_F |M|_F). Zero at every fixed point of the W rule with exact signed
    linear inference, whatever the lateral rule: <yy'> = beta W W' M^-1 is symmetric, so WW' and M
    commute. A nonzero value certifies that (W, M) is not such a fixed point."""
    A = W @ W.T
    return float(np.linalg.norm(A @ M - M @ A) / (np.linalg.norm(A) * np.linalg.norm(M)))


def spectral_pairs(W, M):
    """Eigenvalues mu_i of M and omega_i = (v_i' W W' v_i) in M's eigenbasis v_i (WW' is diagonal in
    that basis at a spectral-family fixed point)."""
    mu, V = np.linalg.eigh(M)
    om = np.einsum("ia,ij,ja->a", V, W @ W.T, V)
    order = np.argsort(mu)[::-1]
    return mu[order], om[order]


def estimate_p(W, M, beta=1.0, gamma=None):
    """Conditional estimate in the family dM ~ <yy'> - gamma M^(p-1), dW ~ <yx'> - beta W, whose
    fixed points satisfy omega_i = (gamma/beta) mu_i^p.
    gamma known (default None = unknown):
        known:   p_i = log(beta omega_i / gamma) / log mu_i per mode (identified iff mu_i != 1);
                 returns the mean over modes with |log mu_i| > 1e-3 and the per-mode values.
        unknown: least-squares line log omega = log(gamma/beta) + p log mu (identified iff M has at
                 least two distinct eigenvalues).
    Returns dict(p, log_gain, identifiable, per_mode)."""
    mu, om = spectral_pairs(W, M)
    lm, lo = np.log(mu), np.log(om)
    if gamma is not None:
        ok = np.abs(lm) > 1e-3
        per = np.full(len(mu), np.nan)
        per[ok] = (np.log(beta / gamma) + lo[ok]) / lm[ok]
        return dict(p=float(np.nanmean(per)) if ok.any() else np.nan, log_gain=np.log(gamma / beta),
                    identifiable=bool(ok.any()), per_mode=per)
    spread = lm.max() - lm.min()
    if spread < 1e-6:
        return dict(p=np.nan, log_gain=np.nan, identifiable=False, per_mode=None)
    A = np.stack([np.ones_like(lm), lm], 1)
    (lg, p), *_ = np.linalg.lstsq(A, lo, rcond=None)
    return dict(p=float(p), log_gain=float(lg), identifiable=True, per_mode=None)


# ----------------------------------------------------------------------------- any psi
def kkt_gap(W, M, spec):
    """Weights-only matrix D = beta W W' - g(M) M. At any fixed point with exact inference
        D = <y (theta + d psi(y))'> ,
    whose diagonal is D_aa = theta_a <y_a> + lam <|y_a|>  (l1)  or  (theta_a + lam) <y_a>  (nonneg_l1),
    theta_a <y_a> (nonneg) and 0 for signed psi without shift. Needs beta, gamma, p."""
    return spec.beta * W @ W.T - c.g_target(M, spec) @ M


def mean_rate_from_theta(theta, spec):
    """<y_a> = beta theta_a / alpha (fixed point of dtheta ~ alpha <y> - beta theta, alpha > 0)."""
    return spec.beta * theta / spec.alpha


def mean_rate_from_code(W, v, spec):
    """<y_a> = beta (W v)_a for an input code with a fixed vector v such that v'x = 1 for every
    stimulus (a constant-sum code, v = 1/total). Needs beta and v (a property of the encoding)."""
    return spec.beta * W @ v


def estimate_alpha(W, theta, v):
    """At a fixed point with a constant-sum code (v'x_t = 1 for all t): theta = alpha W v, so
    alpha_a = theta_a / (W v)_a for every unit with (W v)_a != 0 (a live unit). All return the same
    value; their spread is the consistency check. Undefined if W v = 0."""
    return theta / (W @ v)


def estimate_lam(W, M, theta, spec, ybar):
    """nonneg_l1 at a fixed point: lam = D_aa / <y_a> - theta_a, D = kkt_gap. ybar from
    mean_rate_from_theta or mean_rate_from_code."""
    D = np.diag(kkt_gap(W, M, spec))
    return D / ybar - theta


def lifetime_sparseness(theta, M, spec):
    """<y_a>^2 / <y_a^2> = (beta theta_a/alpha)^2 / (gamma M_aa) (p = 2, alpha > 0, fixed point)."""
    yb = mean_rate_from_theta(theta, spec)
    return yb ** 2 / (spec.gamma * np.diag(M))


def w_row_centre(W, phi):
    """Circular mean of each W row over the inputs' preferred angles phi_i: arg sum_i W_ai e^{i phi_i}
    (radians in [0, 2 pi)), and the resultant length relative to sum_i W_ai."""
    z = W @ np.exp(1j * phi)
    return np.mod(np.angle(z), 2 * np.pi), np.abs(z) / W.sum(1)


def field_centre(Y, theta_grid):
    """Response-weighted circular mean of each field over the stimulus angles (the quantity the
    W-row centre reads out), and the angle of each field's maximum."""
    z = Y @ np.exp(1j * theta_grid)
    cm = np.mod(np.angle(z), 2 * np.pi)
    peak = theta_grid[np.argmax(Y, axis=1)]
    return cm, peak


def coactivation(M):
    """Normalised co-activation M_ab / sqrt(M_aa M_bb) (= cosine similarity of the fields at a
    p = 2 fixed point)."""
    d = np.sqrt(np.diag(M))
    return M / np.outer(d, d)


def frozen_fields(W, M, theta, spec, probes):
    """Responses to probe stimuli with the weights frozen: needs W, M, theta (the bias) and the
    stimulus encoding of the probes; not the data distribution."""
    st = c.State(W, M, theta)
    Y, _ = c.infer(st, probes, spec)
    return Y
