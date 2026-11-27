"""One circuit, three dials.

    inputs   x in R^d (columns of X, d x T)          responses y in R^k (columns of Y, k x T)
    synapses W (k x d) feedforward, M (k x k) lateral (the recurrent connection is -M),
             theta (k,) adaptive threshold (only when the similarity shift alpha > 0)

Saddle objective (min over Y and W, max over M and theta):

    L = R(W) - S(M) - (beta / 2 alpha) |theta|^2 + < 1/2 y'My - y'Wx + theta'y + psi(y) >
    R(W) = beta/2 |W|_F^2
    S(M) = gamma/(2p) tr M^p   (p > 1; p = 2 is gamma/4 |M|_F^2),   S(M) = gamma/2 tr M   (p = 1)

Dials
    matrix      which data X is fed (the predictive case feeds fixed features B p_t) and the shift alpha
    constraint  psi: "signed" (0), "nonneg" (indicator y >= 0), "l1" (lam |y|_1),
                "nonneg_l1" (indicator + lam 1'y)
    penalty     p (1 = whitening target gamma I, 2 = quadratic decay, other = matrix power) and the
                gains beta, gamma

Fast activity: y = argmin_y 1/2 y'My - y'(Wx - theta) + psi(y) (strictly convex for M > 0), solved by
cyclic coordinate descent, whose coordinate map is the neuron's f-I curve (MATH.md section 2.3).
Slow plasticity (ascent for M and theta, descent for W):

    dW     = eta_W     (<y x'> - beta W)                  Hebbian
    dM     = eta_M     (<y y'> - g(M)),  g(M) = gamma M^(p-1)   anti-Hebbian (the connection is -M)
    dtheta = eta_theta (alpha <y> - beta theta)           homeostatic threshold (decays to 0 if alpha = 0)

<.> is the batch mean ("batch" mode) or the single current sample ("online" mode).
"""
from dataclasses import dataclass, field, replace

import numpy as np

from .prng import STREAM_ORDER, STREAM_W, Rng

PSI_KINDS = ("signed", "nonneg", "l1", "nonneg_l1")


@dataclass(frozen=True)
class Spec:
    psi: str = "signed"
    lam: float = 0.0          # l1 weight (l1, nonneg_l1)
    alpha: float = 0.0        # similarity shift: K -> K - alpha 1 1'
    p: float = 2.0            # lateral penalty exponent; 1 = whitening target
    beta: float = 1.0         # feedforward decay
    gamma: float = 1.0        # lateral gain / covariance target scale

    def __post_init__(self):
        if self.psi not in PSI_KINDS:
            raise ValueError(f"psi must be one of {PSI_KINDS}")
        if self.p < 1:
            raise ValueError("p >= 1")
        if self.psi in ("l1", "nonneg_l1") and self.lam <= 0:
            raise ValueError("sparse constraints need lam > 0")

    @property
    def nonneg(self):
        return self.psi in ("nonneg", "nonneg_l1")

    @property
    def has_theta(self):
        return self.alpha != 0.0


@dataclass(frozen=True)
class Rates:
    eta_W: float = 0.05
    eta_M: float = 0.05
    eta_theta: float = 0.05


@dataclass
class State:
    W: np.ndarray
    M: np.ndarray
    theta: np.ndarray

    def copy(self):
        return State(self.W.copy(), self.M.copy(), self.theta.copy())


# ----------------------------------------------------------------------------- initial state
def init_state(k, d, seed, w_scale=0.1, m0=1.0, nonneg_w=False):
    """W0 = w_scale * N(0, 1) entries (stream STREAM_W, row-major, k*d normals; absolute values if
    nonneg_w), M0 = m0 * I, theta0 = 0."""
    r = Rng(seed, STREAM_W)
    W = w_scale * r.normal(k * d).reshape(k, d)
    if nonneg_w:
        W = np.abs(W)
    return State(W=W, M=m0 * np.eye(k), theta=np.zeros(k))


# ----------------------------------------------------------------------------- penalty helpers
def mat_pow(M, e):
    """M^e for symmetric positive definite M (raises if M is not positive definite)."""
    w, V = np.linalg.eigh((M + M.T) / 2)
    if w.min() <= 0:
        raise np.linalg.LinAlgError(f"M not positive definite (min eig {w.min():.3e})")
    return (V * w ** e) @ V.T


def g_target(M, spec):
    """g(M) = 2 grad S(M) = gamma M^(p-1): the subtractive term of the lateral rule."""
    k = M.shape[0]
    if spec.p == 1:
        return spec.gamma * np.eye(k)
    if spec.p == 2:
        return spec.gamma * M
    return spec.gamma * mat_pow(M, spec.p - 1)


def S_value(M, spec):
    if spec.p == 1:
        return 0.5 * spec.gamma * float(np.trace(M))
    if spec.p == 2:
        return 0.25 * spec.gamma * float((M * M).sum())
    w = np.linalg.eigvalsh((M + M.T) / 2)
    return spec.gamma / (2 * spec.p) * float((np.maximum(w, 0) ** spec.p).sum())


# ----------------------------------------------------------------------------- activity
def prox(V, spec, step=1.0):
    """prox of step*psi (elementwise)."""
    if spec.psi == "signed":
        return V
    if spec.psi == "nonneg":
        return np.maximum(V, 0.0)
    t = step * spec.lam
    if spec.psi == "l1":
        return np.sign(V) * np.maximum(np.abs(V) - t, 0.0)
    return np.maximum(V - t, 0.0)


def coord_response(h, m_aa, spec):
    """Coordinate minimiser of 1/2 m_aa v^2 - h v + psi(v): the neuron's f-I curve (m_aa > 0).
    signed h/m; nonneg [h]_+/m; l1 sign(h)[|h| - lam]_+/m; nonneg_l1 [h - lam]_+/m."""
    return prox(h, spec) / m_aa


def drive(state, X):
    """u = W x - theta (feedforward drive minus adaptive threshold), k x T."""
    return state.W @ X - state.theta[:, None]


def inference_residual(Y, U, M, spec):
    """max |y - prox_psi(y - (M y - u))|: zero exactly at the activity optimum (drive units)."""
    if Y.size == 0:
        return 0.0
    return float(np.abs(Y - prox(Y - (M @ Y - U), spec)).max())


INFER_TOL = 1e-12
INFER_MAX_SWEEPS = 20000
DORMANT_REL = 1e-12


def dormant_mask(M):
    """Units whose self-weight has decayed below DORMANT_REL * max_b M_bb (constrained psi only).
    A silent unit's W row, M row and theta all decay geometrically, so in exact arithmetic it keeps
    its shape and could revive; numerically it underflows, so it is held at zero once dormant."""
    d = np.diag(M)
    return d <= DORMANT_REL * max(d.max(), 1e-300)


def live_min_eig(M):
    live = ~dormant_mask(M)
    if not live.any():
        return 0.0
    return float(np.linalg.eigvalsh(M[np.ix_(live, live)]).min())


def _cd_sweeps(Y, U, M, d, spec, n):
    for _ in range(n):
        for a in range(Y.shape[0]):
            h = U[a] - M[a] @ Y + d[a] * Y[a]
            Y[a] = coord_response(h, d[a], spec)


def _active_set_polish(Y, U, M, spec, tol):
    """Exact solve on each column's current active pattern (sign pattern for l1), grouped by pattern.
    A column is accepted only if the resulting point passes the KKT check; others keep their
    previous value. Returns the number of columns accepted."""
    k, T = Y.shape
    pat = np.sign(np.where(np.abs(Y) > 0, Y, 0.0)).astype(np.int8)
    lam = spec.lam if spec.psi in ("l1", "nonneg_l1") else 0.0
    keys = {}
    for t in range(T):
        keys.setdefault(pat[:, t].tobytes(), []).append(t)
    Ynew = Y.copy()
    for key, cols in keys.items():
        s = np.frombuffer(key, dtype=np.int8).astype(float)
        A = np.nonzero(s)[0]
        cols = np.array(cols)
        Z = np.zeros((k, len(cols)))
        if len(A):
            rhs = U[np.ix_(A, cols)] - lam * s[A][:, None]
            Z[A] = np.linalg.solve(M[np.ix_(A, A)], rhs)
        Ynew[:, cols] = Z
    ok = np.abs(Ynew - prox(Ynew - (M @ Ynew - U), spec)) < tol
    ok = ok.all(0)
    Y[:, ok] = Ynew[:, ok]
    return int(ok.sum())


def infer(state, X, spec, Y0=None, tol=INFER_TOL, max_sweeps=INFER_MAX_SWEEPS, polish=True):
    """Solve the activity for every column of X. Signed: Cholesky solve (exact). Otherwise cyclic
    coordinate descent a = 0..k-1 (all columns at once), from Y0 (default 0), until the inference
    residual < tol. With polish=True the descent is interleaved with an exact solve on each column's
    current active pattern, accepted only where it passes the KKT check (same optimum, found faster;
    the optimum is unique because the problem is strictly convex for M > 0).
    Returns (Y, info) with info = dict(sweeps, residual)."""
    return solve_activity(state.M, drive(state, X), spec, Y0=Y0, tol=tol, max_sweeps=max_sweeps, polish=polish)


def solve_activity(M, U, spec, Y0=None, tol=INFER_TOL, max_sweeps=INFER_MAX_SWEEPS, polish=True):
    """argmin_y 1/2 y'My - y'u + psi(y) for every column u of U (see infer)."""
    k, T = U.shape
    if spec.psi == "signed":
        try:
            L = np.linalg.cholesky((M + M.T) / 2)
        except np.linalg.LinAlgError as e:
            raise np.linalg.LinAlgError("M not positive definite in signed inference") from e
        Y = np.linalg.solve(L.T, np.linalg.solve(L, U))
        return Y, dict(sweeps=0, residual=inference_residual(Y, U, M, spec))
    d = np.diag(M).copy()
    dormant = dormant_mask(M)
    if dormant.any():
        # a dormant unit (self-weight decayed to ~0 after it fell silent) is held at y = 0; the
        # others are solved exactly with it removed
        live = ~dormant
        Y = np.zeros((k, T))
        if live.any():
            Yl, info = solve_activity(M[np.ix_(live, live)], U[live], spec,
                                      Y0=None if Y0 is None else np.asarray(Y0)[live], tol=tol,
                                      max_sweeps=max_sweeps, polish=polish)
            Y[live] = Yl
        else:
            info = dict(sweeps=0)
        return Y, dict(sweeps=info["sweeps"], residual=inference_residual(Y[~dormant], U[~dormant],
                                                                           M[np.ix_(~dormant, ~dormant)], spec)
                       if (~dormant).any() else 0.0, dormant=int(dormant.sum()))
    if d.min() <= 0:
        raise np.linalg.LinAlgError("non-positive self-weight M_aa")
    Y = np.zeros((k, T)) if Y0 is None else np.array(Y0, float, copy=True)
    res = inference_residual(Y, U, M, spec)
    sweeps = 0
    while res >= tol and sweeps < max_sweeps:
        n = 3 if polish else 1
        _cd_sweeps(Y, U, M, d, spec, n)
        sweeps += n
        if polish:
            _active_set_polish(Y, U, M, spec, tol)
        res = inference_residual(Y, U, M, spec)
    return Y, dict(sweeps=sweeps, residual=res)


# ----------------------------------------------------------------------------- moments and updates
def moments(Y, X):
    T = X.shape[1]
    return Y @ X.T / T, Y @ Y.T / T, Y.mean(1)


def plasticity_terms(state, Y, X, spec):
    """(dW, dM, dtheta) per unit rate: <yx'> - beta W, <yy'> - g(M), alpha <y> - beta theta."""
    Cyx, Cyy, ybar = moments(Y, X)
    dW = Cyx - spec.beta * state.W
    dM = Cyy - g_target(state.M, spec)
    # with alpha = 0 the same rule makes a stale threshold (e.g. after a warm start from a shifted state)
    # decay to 0, the theta-free optimum
    dth = spec.alpha * ybar - spec.beta * state.theta
    return dW, dM, dth


def learn_residual(state, Y, X, spec):
    """Relative fixed-point residual of the plasticity map:
    max(|dW|/|beta W|, |dM|/|g(M)|, |dtheta|/|beta theta|) in Frobenius norm (each denominator
    floored at 1e-12). With alpha = 0 the theta term is |beta theta|/|beta W| (theta should be 0)."""
    dW, dM, dth = plasticity_terms(state, Y, X, spec)
    wn = max(np.linalg.norm(spec.beta * state.W), 1e-12)
    r = [np.linalg.norm(dW) / wn,
         np.linalg.norm(dM) / max(np.linalg.norm(g_target(state.M, spec)), 1e-12)]
    if spec.has_theta:
        r.append(np.linalg.norm(dth) / max(np.linalg.norm(spec.beta * state.theta), 1e-12))
    elif np.any(state.theta != 0):
        r.append(np.linalg.norm(spec.beta * state.theta) / wn)
    return float(max(r))


def apply_update(state, dW, dM, dth, rates):
    state.W = state.W + rates.eta_W * dW
    M = state.M + rates.eta_M * dM
    state.M = (M + M.T) / 2
    state.theta = state.theta + rates.eta_theta * dth


# ----------------------------------------------------------------------------- objective
def J_value(Y, X, spec):
    """Reduced objective J(Y) = -R*(<yx'>) + S*(<yy'>/2) + (alpha/2 beta)|<y>|^2 + <psi(y)>.
    For p = 1 the S* term is the indicator of <yy'> <= gamma I; it is omitted here (report the
    constraint violation separately via whitening_violation)."""
    Cyx, Cyy, ybar = moments(Y, X)
    val = -0.5 / spec.beta * float((Cyx ** 2).sum()) + 0.5 * spec.alpha / spec.beta * float(ybar @ ybar)
    if spec.p > 1:
        q = spec.p / (spec.p - 1)
        w = np.maximum(np.linalg.eigvalsh((Cyy + Cyy.T) / 2), 0)
        val += spec.gamma * (spec.p - 1) / (2 * spec.p) * float(((w / spec.gamma) ** q).sum())
    if spec.psi in ("l1",):
        val += spec.lam * float(np.abs(Y).sum(0).mean())
    elif spec.psi == "nonneg_l1":
        val += spec.lam * float(Y.sum(0).mean())
    return val


def whitening_violation(Y, spec):
    T = Y.shape[1]
    return float(np.linalg.norm(Y @ Y.T / T - spec.gamma * np.eye(Y.shape[0])))


def target_gram(X, spec):
    """(gamma/beta) K_alpha with K_alpha = X'X - alpha 1 1' (the quadratic-penalty target)."""
    T = X.shape[1]
    return spec.gamma / spec.beta * (X.T @ X - spec.alpha * np.ones((T, T)))


def gram_error(Y, X, spec):
    """|(gamma/beta) K_alpha - Y'Y|_F / |(gamma/beta) K_alpha|_F."""
    Kt = target_gram(X, spec)
    return float(np.linalg.norm(Kt - Y.T @ Y) / np.linalg.norm(Kt))


def lagrangian(state, Y, X, spec):
    """The saddle function L(W, M, theta; Y) of the module docstring."""
    W, M, th = state.W, state.M, state.theta
    val = 0.5 * spec.beta * float((W ** 2).sum()) - S_value(M, spec)
    if spec.has_theta:
        val -= 0.5 * spec.beta / spec.alpha * float(th @ th)
    U = W @ X - th[:, None]
    val += float(np.mean(0.5 * (Y * (M @ Y)).sum(0) - (Y * U).sum(0)))
    if spec.psi == "l1":
        val += spec.lam * float(np.abs(Y).sum(0).mean())
    elif spec.psi == "nonneg_l1":
        val += spec.lam * float(Y.sum(0).mean())
    return val


def optimal_synapses(Y, X, spec):
    """W*, M*, theta* for given Y: the inner optima of L (M* only for p > 1)."""
    Cyx, Cyy, ybar = moments(Y, X)
    W = Cyx / spec.beta
    theta = spec.alpha / spec.beta * ybar
    if spec.p == 1:
        M = None
    elif spec.p == 2:
        M = Cyy / spec.gamma
    else:
        M = mat_pow(Cyy / spec.gamma, 1.0 / (spec.p - 1))
    return W, M, theta


# ----------------------------------------------------------------------------- learning loops
def _min_eig(M, spec):
    """Smallest eigenvalue of M (signed psi) or of its live block (constrained psi)."""
    if spec.psi == "signed":
        return float(np.linalg.eigvalsh(M).min())
    return live_min_eig(M)


@dataclass
class RunResult:
    state: State
    Y: np.ndarray
    trace: dict = field(default_factory=dict)
    converged: bool = False
    steps: int = 0
    reason: str = ""


def _record(tr, n, state, Y, X, spec, info):
    tr.setdefault("step", []).append(n)
    tr.setdefault("J", []).append(J_value(Y, X, spec))
    tr.setdefault("gram_err", []).append(gram_error(Y, X, spec))
    tr.setdefault("learn_res", []).append(learn_residual(state, Y, X, spec))
    tr.setdefault("infer_res", []).append(info["residual"])
    tr.setdefault("min_eig_M", []).append(_min_eig(state.M, spec))
    tr.setdefault("dormant", []).append(int(dormant_mask(state.M).sum()) if spec.psi != "signed" else 0)


def run_batch(state, X, spec, rates, n_steps, tol=1e-8, infer_tol=INFER_TOL, record_every=1,
              snapshots=(), callback=None):
    """Batch-moment learning: each step solves the activity for all T samples (warm-started from the
    previous step's Y), then applies one simultaneous update of W, M, theta from the batch moments.
    Stops early when learn_residual < tol. snapshots: steps at which the full state is stored."""
    st = state.copy()
    tr = {}
    snaps = {}
    Y = None
    reason = "cap"
    n = 0
    for n in range(n_steps + 1):
        Y, info = infer(st, X, spec, Y0=Y, tol=infer_tol)
        if n in snapshots:
            snaps[n] = (st.copy(), Y.copy())
        lr = learn_residual(st, Y, X, spec)
        if record_every and (n % record_every == 0 or lr < tol):
            _record(tr, n, st, Y, X, spec, info)
        if callback is not None:
            callback(n, st, Y)
        if not np.isfinite(lr):
            reason = "nonfinite"
            break
        if lr < tol:
            reason = "converged"
            break
        if n == n_steps:
            break
        dW, dM, dth = plasticity_terms(st, Y, X, spec)
        apply_update(st, dW, dM, dth, rates)
        if not np.all(np.isfinite(st.M)) or _min_eig(st.M, spec) <= 0:
            reason = "M_not_pd"
            break
    res = RunResult(state=st, Y=Y, trace=tr, converged=(reason == "converged"), steps=n, reason=reason)
    res.trace["snapshots"] = snaps
    return res


def run_online(state, X, spec, rates, n_epochs, seed=0, infer_tol=1e-10, record_every_epoch=1,
               rate_schedule=None, epoch_callback=None):
    """True one-sample-at-a-time learning. Each epoch visits the T samples in a fresh Fisher-Yates
    order (stream STREAM_ORDER of `seed`); for each sample the activity is solved from rest (y = 0)
    with the current weights, then W, M, theta are updated with that single sample's y x', y y', y.
    rate_schedule(epoch) -> multiplier of all rates (default constant).
    The trace is evaluated at epoch ends with a frozen-weight batch inference (it does not affect
    learning). epoch_callback(ep, state) is called at the start of every epoch and after the last."""
    st = state.copy()
    T = X.shape[1]
    order_rng = Rng(seed, STREAM_ORDER)
    tr = {}
    reason = "done"
    for ep in range(n_epochs + 1):
        if epoch_callback is not None:
            epoch_callback(ep, st)
        if record_every_epoch and ep % record_every_epoch == 0:
            Yb, info = infer(st, X, spec, tol=infer_tol)
            _record(tr, ep, st, Yb, X, spec, info)
        if ep == n_epochs:
            break
        mult = 1.0 if rate_schedule is None else rate_schedule(ep)
        r = Rates(rates.eta_W * mult, rates.eta_M * mult, rates.eta_theta * mult)
        perm = order_rng.permutation(T)
        for t in perm:
            x = X[:, t:t + 1]
            y, _ = infer(st, x, spec, tol=infer_tol)
            dW = y @ x.T - spec.beta * st.W
            dM = y @ y.T - g_target(st.M, spec)
            dth = spec.alpha * y[:, 0] - spec.beta * st.theta
            apply_update(st, dW, dM, dth, r)
        if not np.all(np.isfinite(st.M)) or _min_eig(st.M, spec) <= 0:
            reason = "M_not_pd"
            break
    Y, _ = infer(st, X, spec, tol=infer_tol)
    return RunResult(state=st, Y=Y, trace=tr, converged=False, steps=ep, reason=reason)


def with_(spec, **kw):
    return replace(spec, **kw)
