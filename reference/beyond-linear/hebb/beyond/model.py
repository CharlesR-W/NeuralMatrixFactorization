"""Reference implementation for the page "Beyond linear neurons" (plan: PLAN_beyond.md, Revisions 2-4).

A JavaScript port is tested against this module, so every routine is deterministic and written
without hidden state. Notation (means over stimuli, <y, z> = y.z / T):

    stimuli      g_t = (cos theta_t, sin theta_t),  theta_t = 2 pi t / T,  G is T x 2
    similarity   A = (G G^T - alpha 1 1^T) / T,  applied as  A Y = G (G^T Y)/T - alpha 1 mean(Y)^T
    responses    Y >= 0, T x N (column a = neuron a's response over the stimuli)
    moments      M = Y^T Y / T,  W = Y^T G / T (N x 2),  m = mean(Y)  (N,)
    objective    f_kappa(Y) = sum_a [-2 <y_a, A y_a> + <y_a, y_a>^2] + kappa sum_{a != c} <y_a, y_c>^2
                            = -2 (|W|_F^2 - alpha |m|^2) + (1 - kappa) sum_a M_aa^2 + kappa |M|_F^2
    gradient     (T/4) grad f = Y M_kappa - A Y,  M_kappa = (1 - kappa) diag(M) + kappa M
    drive        F(Y) = A Y - Y M_kappa = -(T/4) grad f

Contents: PRNG (mulberry32) and the two initial states; the projected-gradient solver; the
analytic isolated field (C3) and the exact discrete one-field solution; readouts with the
predeclared conventions (W4 as amended by X1); frozen-weight inference (V2.5); the batch
local-rule learning algorithm (W5); the four-point example (V2.1); a hard-rectifier conductance
network (C6/V5).
"""
import math

import numpy as np
from scipy.optimize import brentq

# ----------------------------------------------------------------------------- conventions (W4, X1)
RES_TOL = 1e-9          # solver: converged iff projected residual (drive units) < RES_TOL
SUPPORT_REL = 1e-9      # mathematical support of a unit: y > SUPPORT_REL * max(y)
LIVE_REL = 1e-6         # live: power > LIVE_REL * largest unit power ...
LIVE_ISO = 1e-3         # ... and power > LIVE_ISO * isolated-field power for that alpha
COVER_REL = 0.01        # angle covered iff max_a Y[t,a] > COVER_REL * max_{s,a} Y[s,a]
RESULTANT_REL = 1e-3    # centre unresolved if |mean(y e^{i theta})| < RESULTANT_REL * mean(y)
EVEN_CV = 0.05          # evenly spaced: CV of centre gaps < EVEN_CV (and all N live and resolved)
PEAK_TIE_REL = 1e-9     # neighbouring values closer than this (relative to max y) count as equal
INFER_TOL = 1e-12       # frozen inference: projected residual tolerance (drive units)
DEAD_DIAG = 1e-15       # inference: a unit with M_kappa[a,a] <= DEAD_DIAG is dead, u_a = 0


# ----------------------------------------------------------------------------- PRNG
M32 = 0xFFFFFFFF


def _imul(a, b):
    return (a * b) & M32


class Mulberry32:
    """mulberry32, bit-identical to the usual JavaScript one-liner:
        a |= 0; a = a + 0x6D2B79F5 | 0; t = Math.imul(a ^ a >>> 15, 1 | a);
        t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296;
    All arithmetic here is on unsigned 32-bit patterns, which is what the JS bit operations see."""

    def __init__(self, state):
        self.a = int(state) & M32

    def uint32(self):
        self.a = (self.a + 0x6D2B79F5) & M32
        a = self.a
        t = _imul(a ^ (a >> 15), 1 | a)
        t = ((t + _imul(t ^ (t >> 7), 61 | t)) & M32) ^ t
        return (t ^ (t >> 14)) & M32

    def random(self):
        return self.uint32() / 4294967296.0


def stream_state(seed, stream):
    """Initial state of PRNG stream `stream` for integer `seed`: the first uint32 drawn from
    mulberry32(16 * seed + stream). Streams: 1 preference start, 2 dense start, 3 learning start."""
    return Mulberry32(16 * int(seed) + int(stream)).uint32()


def rng(seed, stream):
    return Mulberry32(stream_state(seed, stream))


# ----------------------------------------------------------------------------- stimuli and similarity
def ring(T):
    """Angles theta_t = 2 pi t / T and the Cartesian encoding G (T x 2)."""
    th = 2 * np.pi * np.arange(T) / T
    return th, np.stack([np.cos(th), np.sin(th)], axis=1)


def apply_A(G, alpha, Y):
    """A Y = G (G^T Y)/T - alpha 1 mean(Y)^T, without forming the T x T matrix."""
    T = len(G)
    return G @ (G.T @ Y / T) - alpha * Y.mean(0)[None, :]


def A_matrix(G, alpha):
    """The T x T similarity, for checks and for the support analysis only."""
    return (G @ G.T - alpha) / len(G)


def moments(G, Y):
    T = len(G)
    return Y.T @ G / T, Y.T @ Y / T, Y.mean(0)


def M_kappa(M, kappa):
    return (1 - kappa) * np.diag(np.diag(M)) + kappa * M


def objective(G, alpha, kappa, Y):
    W, M, m = moments(G, Y)
    d = np.diag(M)
    return float(-2 * ((W ** 2).sum() - alpha * (m ** 2).sum()) + (1 - kappa) * (d ** 2).sum()
                 + kappa * (M ** 2).sum())


def drive(G, alpha, kappa, Y):
    """F(Y) = A Y - Y M_kappa = -(T/4) grad f_kappa."""
    _, M, _ = moments(G, Y)
    return apply_A(G, alpha, Y) - Y @ M_kappa(M, kappa)


def grad(G, alpha, kappa, Y):
    """grad_Y f_kappa (unscaled)."""
    return -4.0 / len(G) * drive(G, alpha, kappa, Y)


def proj_residual(Y, F):
    """max_{t,a} |Y - [Y + F]_+| = max |min(Y, -F)|, in drive units."""
    return float(np.abs(np.minimum(Y, -F)).max()) if Y.size else 0.0


# ----------------------------------------------------------------------------- initial states (W2)
PREF_AMP, PREF_CUT, PREF_NOISE = 0.4, 0.3, 0.2
DENSE_AMP = 0.5


def preference_init(T, N, seed):
    """(a) Preference start: Y[t,a] = 0.4 [cos(theta_t - phi_a) - 0.3]_+ (1 + 0.2 u_ta).
    Draw order from stream 1: phi_a = 2 pi u for a = 0..N-1, then u_ta row-major (t outer, a inner),
    one draw per entry including the zeros."""
    r = rng(seed, 1)
    phi = np.array([2 * np.pi * r.random() for _ in range(N)])
    u = np.array([r.random() for _ in range(T * N)]).reshape(T, N)
    th = 2 * np.pi * np.arange(T) / T
    Y = PREF_AMP * np.maximum(np.cos(th[:, None] - phi[None, :]) - PREF_CUT, 0) * (1 + PREF_NOISE * u)
    return Y, phi


def dense_init(T, N, seed):
    """(b) Dense start: i.i.d. Y[t,a] = 0.5 u_ta, u from stream 2 row-major. No adjustment."""
    r = rng(seed, 2)
    return DENSE_AMP * np.array([r.random() for _ in range(T * N)]).reshape(T, N)


def init_state(kind, T, N, seed):
    return preference_init(T, N, seed)[0] if kind == "pref" else dense_init(T, N, seed)


def rayleigh(G, alpha, Y):
    """Per unit <y, A y> / <y, y> (nan for a zero column)."""
    num = (Y * apply_A(G, alpha, Y)).sum(0)
    den = (Y * Y).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


# ----------------------------------------------------------------------------- solver
def step_size(alpha, kappa, M):
    """Fixed step rule (documented for the JS port):
        eta = 1 / (0.5 + |alpha| + 3 mu),  mu = (1 - kappa) max_a M_aa + kappa max_a sum_c |M_ac|.
    3 mu bounds the curvature of the quartic part (scaled by T/4) for 0 <= kappa <= 1, and |alpha|
    (plus 0.5 as a floor) bounds that of the quadratic part, so eta ~ 1/L locally."""
    d = np.diag(M)
    mu = (1 - kappa) * (d.max() if d.size else 0.0) + kappa * (np.abs(M).sum(1).max() if d.size else 0.0)
    return 1.0 / (0.5 + abs(alpha) + 3.0 * mu)


TINY = 1e-150          # projection flushes entries below this to 0 (avoids subnormal arithmetic)


def _proj(X):
    return np.where(X > TINY, X, 0.0)


def _eval(G, alpha, kappa, Y):
    T = len(G)
    W = Y.T @ G / T
    m = Y.mean(0)
    M = Y.T @ Y / T
    d = np.diag(M)
    f = float(-2 * ((W ** 2).sum() - alpha * (m ** 2).sum()) + (1 - kappa) * (d ** 2).sum()
              + kappa * (M ** 2).sum())
    F = G @ W.T - alpha * m[None, :] - Y @ M_kappa(M, kappa)
    return f, F, M


def solve(G, alpha, kappa, Y0, tol=RES_TOL, max_iter=100000, method="apg", trace_every=0):
    """Minimise f_kappa over Y >= 0 from Y0. Two deterministic methods, both with the step rule
    eta = step_size(alpha, kappa, M) evaluated at the point where the drive is taken; projection
    [x]_+ with entries below TINY flushed to 0.

    method="pg"  (plain projected gradient):  Y <- [Y + eta F(Y)]_+
    method="apg" (accelerated, the reference): with Y_{-1} = Y_0, s_0 = 1,
        Z   = [Y_k + beta_k (Y_k - Y_{k-1})]_+ ,  beta_k = (s_{k-1} - 1) / s_k,  s_k = (1 + sqrt(1 + 4 s_{k-1}^2)) / 2
        Y_{k+1} = [Z + eta(Z) F(Z)]_+
        restart (s_k <- 1, so the next beta is 0) whenever  sum F(Z) * (Y_{k+1} - Y_k) < 0
        (the step is not a descent direction for f; O'Donoghue & Candes 2015 gradient restart).
    Convergence is tested at the point where the drive was evaluated (Y for pg, Z for apg):
    projected residual max|X - [X + F(X)]_+| < tol -> that point is returned as "converged";
    otherwise after max_iter drive evaluations the last evaluated point is returned as a "cap exit"
    (never reported as converged). n_increase counts evaluations where f rose by more than 1e-13 |f|
    relative to the previous evaluation (expected for apg; restarts bound it)."""
    Y = _proj(np.array(Y0, float, copy=True))
    Yprev = Y.copy()
    s = 1.0
    f_prev = None
    n_inc = 0
    n_restart = 0
    trace = []
    it = 0
    while True:
        if method == "apg":
            s_new = (1 + math.sqrt(1 + 4 * s * s)) / 2
            beta = (s - 1) / s_new
            X = _proj(Y + beta * (Y - Yprev)) if beta > 0 else Y
        else:
            s_new, X = 1.0, Y
        f, F, M = _eval(G, alpha, kappa, X)
        if f_prev is not None and f > f_prev + 1e-13 * abs(f_prev):
            n_inc += 1
        f_prev = f
        res = proj_residual(X, F)
        if trace_every and it % trace_every == 0:
            trace.append((it, f, res))
        if res < tol or it >= max_iter:
            break
        Ynew = _proj(X + step_size(alpha, kappa, M) * F)
        if method == "apg" and float((F * (Ynew - Y)).sum()) < 0:
            s_new = 1.0
            n_restart += 1
        Yprev, Y, s = Y, Ynew, s_new
        it += 1
    return dict(Y=X, f=f, residual=res, converged=bool(res < tol), cap_hit=bool(res >= tol),
                iters=it, n_increase=n_inc, n_restart=n_restart, method=method, trace=trace)


# ----------------------------------------------------------------------------- isolated field (C3)
def alpha_of_psi(psi):
    """Continuum ring: alpha at which the isolated field [cos(t - t0) - cos psi]_+ is stationary."""
    return np.cos(psi) * (psi - np.sin(psi) * np.cos(psi)) / (2 * (np.sin(psi) - psi * np.cos(psi)))


def psi_of_alpha(alpha):
    """Half-width psi in (0, pi/2] for 0 <= alpha < 1 (alpha_of_psi is decreasing there)."""
    if not 0 <= alpha < 1:
        raise ValueError("isolated field defined for 0 <= alpha < 1")
    if alpha == 0:
        return np.pi / 2
    return brentq(lambda p: alpha_of_psi(p) - alpha, 1e-6, np.pi / 2, xtol=1e-15)


def isolated_field(alpha):
    """Continuum isolated field y(t) = c [cos(t - t0) - cos psi]_+ with <y, y> = lambda (stationary,
    kappa irrelevant). Returns psi, c, lambda (= power = eigenvalue), peak amplitude c (1 - cos psi)."""
    psi = psi_of_alpha(alpha)
    I1 = (psi - np.sin(psi) * np.cos(psi)) / (2 * np.pi)                     # = lambda
    J = (psi * (1 + 2 * np.cos(psi) ** 2) - 3 * np.sin(psi) * np.cos(psi)) / (2 * np.pi)
    c = np.sqrt(I1 / J)
    return dict(psi=psi, c=c, power=I1, amplitude=c * (1 - np.cos(psi)))


def isolated_field_values(theta, alpha, t0=0.0):
    iso = isolated_field(alpha)
    return iso["c"] * np.maximum(np.cos(theta - t0) - np.cos(iso["psi"]), 0.0)


def discrete_field(T, alpha, n, start=0):
    """Exact stationary field on the T-grid with support {start, ..., start + n - 1} (circular):
    the top eigenvector of A restricted to the support, positive, scaled so <y, y> = top eigenvalue.
    Returns y and the KKT diagnostics (min on-support value, max off-support drive, eigen-gap)."""
    th, G = ring(T)
    A = A_matrix(G, alpha)
    S = (np.arange(n) + start) % T
    lam, V = np.linalg.eigh(A[np.ix_(S, S)])
    v = V[:, -1] * np.sign(V[:, -1].sum())
    y = np.zeros(T)
    if lam[-1] > 0:
        y[S] = v * np.sqrt(T * lam[-1])
    off = np.setdiff1d(np.arange(T), S)
    Ay = A @ y
    return y, dict(n=n, start=start, lam=float(lam[-1]), gap=float(lam[-1] - lam[-2]) if n > 1 else float("inf"),
                   min_on=float(y[S].min()), max_off_drive=float(Ay[off].max()) if off.size else -np.inf)


def best_discrete_field(T, alpha):
    """The KKT-valid discrete one-field solution (positive on its support, off-support drive <= 0)
    with the lowest objective -lambda^2, over all support lengths n."""
    best = None
    for n in range(1, T):
        y, d = discrete_field(T, alpha, n)
        if d["lam"] <= 0 or d["min_on"] <= 0 or d["max_off_drive"] > 1e-12:
            continue
        if best is None or d["lam"] > best[1]["lam"]:
            best = (y, d)
    return best


# ----------------------------------------------------------------------------- readouts (W4, X1)
def _circular_runs(mask):
    """Number of maximal circular runs of True in a boolean vector."""
    if mask.all():
        return 1
    if not mask.any():
        return 0
    return int((mask & ~np.roll(mask, 1)).sum())


def n_local_maxima(y, tie_rel=PEAK_TIE_REL):
    """Local maxima of a circular sequence on its support, plateaus counted once; neighbouring
    values within tie_rel * max(y) count as equal."""
    if y.max() <= 0:
        return 0
    tol = tie_rel * y.max()
    # compress equal neighbours (circularly) into plateaus
    T = len(y)
    vals = [y[0]]
    for t in range(1, T):
        if abs(y[t] - vals[-1]) > tol:
            vals.append(y[t])
    if len(vals) > 1 and abs(vals[-1] - vals[0]) <= tol:
        vals.pop()
    v = np.array(vals)
    if len(v) == 1:
        return 1
    pk = (v > np.roll(v, 1)) & (v > np.roll(v, -1)) & (v > tol)
    return int(pk.sum())


def describe(Y, alpha, Y_iso_power=None):
    """Readouts of a population Y (T x N) with the predeclared conventions.
    Returns per-unit arrays and population summaries. Angles in degrees."""
    T, N = Y.shape
    th = 2 * np.pi * np.arange(T) / T
    step_deg = 360.0 / T
    P = (Y ** 2).mean(0)
    iso_p = isolated_field(alpha)["power"] if Y_iso_power is None else Y_iso_power
    Pmax = P.max() if N else 0.0
    live = (P > LIVE_REL * Pmax) & (P > LIVE_ISO * iso_p)
    centre = np.full(N, np.nan)
    halfw = np.full(N, np.nan)
    lobes = np.zeros(N, int)
    peaks = np.zeros(N, int)
    resolved = np.zeros(N, bool)
    on_margin = np.full(N, np.nan)
    off_max = np.full(N, np.nan)
    for a in range(N):
        y = Y[:, a]
        if y.max() <= 0:
            continue
        S = y > SUPPORT_REL * y.max()
        on_margin[a] = y[S].min() / y.max()
        off_max[a] = y[~S].max() / y.max() if (~S).any() else 0.0
        lobes[a] = _circular_runs(S)
        peaks[a] = n_local_maxima(y)
        z = (y * np.exp(1j * th)).mean()
        res_ok = abs(z) >= RESULTANT_REL * y.mean()
        if live[a] and res_ok:
            centre[a] = np.degrees(np.angle(z)) % 360
        if live[a] and res_ok and lobes[a] == 1 and peaks[a] == 1:
            resolved[a] = True
            halfw[a] = S.sum() * step_deg / 2
    peak = Y.max() if Y.size else 0.0
    covered = (Y.max(1) > COVER_REL * peak) if peak > 0 else np.zeros(T, bool)
    out = dict(power=P, live=live, resolved=resolved, centre=centre, halfwidth=halfw, lobes=lobes,
               peaks=peaks, support_on_margin=on_margin, support_off_max=off_max,
               n_live=int(live.sum()), n_resolved=int(resolved.sum()),
               n_multilobed=int(((lobes > 1) | (peaks > 1))[live].sum()),
               covered_fraction=float(covered.mean()), inactive=bool(not live.any()))
    c = np.sort(centre[resolved])
    if live.any() and len(c) >= 2:
        gaps = np.diff(np.r_[c, c[0] + 360.0])
        out["gaps"] = gaps
        out["gap_cv"] = float(gaps.std() / gaps.mean())
    else:
        out["gaps"] = np.array([])
        out["gap_cv"] = float("nan")
    out["evenly_spaced"] = bool(out["n_resolved"] == N and N >= 2 and out["gap_cv"] < EVEN_CV)
    hw = halfw[resolved]
    out["halfwidth_median"] = float(np.median(hw)) if hw.size else float("nan")
    out["halfwidth_min"] = float(hw.min()) if hw.size else float("nan")
    out["halfwidth_max"] = float(hw.max()) if hw.size else float("nan")
    out["step_deg"] = step_deg
    return out


# ----------------------------------------------------------------------------- support analysis (C1)
def residual_similarity(G, alpha, kappa, Y, a):
    """R_a = A - kappa sum_{c != a} y_c y_c^T / T (T x T)."""
    T = len(G)
    Yo = np.delete(Y, a, axis=1)
    return A_matrix(G, alpha) - kappa * (Yo @ Yo.T) / T


def support_check(G, alpha, kappa, Y, a, tie_tol=1e-9):
    """C1 diagnostics for unit a: stationarity on/off support, top restricted eigenvalue vs power,
    eigen-gap, cosine with the top eigenvector (or with the top eigenspace if the gap < tie_tol),
    largest off-support drive."""
    y = Y[:, a]
    T = len(y)
    P = float(y @ y / T)
    S = y > SUPPORT_REL * y.max()
    R = residual_similarity(G, alpha, kappa, Y, a)
    Ry = R @ y
    lam, V = np.linalg.eigh(R[np.ix_(S, S)])
    top = lam[-1]
    gap = float(lam[-1] - lam[-2]) if S.sum() > 1 else float("inf")
    tied = np.nonzero(lam >= top - tie_tol)[0]
    Vt = V[:, tied]
    ys = y[S] / np.linalg.norm(y[S])
    cosine = float(np.linalg.norm(Vt.T @ ys))
    return dict(power=P, top_eig=float(top), top_minus_power=float(top - P), gap=gap, tied=int(len(tied)),
                cosine=cosine, stat_on=float(np.abs(Ry[S] - P * y[S]).max()),
                off_drive_max=float(Ry[~S].max()) if (~S).any() else float("-inf"), n_support=int(S.sum()))


# ----------------------------------------------------------------------------- frozen inference (V2.5)
def infer(W, M, b, kappa, Gs, tol=INFER_TOL, max_sweeps=200000):
    """Responses of the frozen circuit to the stimuli Gs (S x 2): for each stimulus g,
        u = argmin_{u >= 0} 1/2 u^T M_kappa u - u^T (W g - b),
    by projected Gauss-Seidel from u = 0, units in order a = 0..N-1, vectorised over stimuli.
    Dead-unit convention: a unit with M_kappa[a,a] <= DEAD_DIAG gets u_a = 0 (its row is flagged
    'unbounded' if its drive is positive somewhere). A singular M_kappa is not regularised: the
    sweep still converges to a minimiser, which is then not unique (report cond(M_kappa)).
    Returns U and a dict (residual, sweeps, converged, dead units, unbounded units)."""
    Mk = M_kappa(M, kappa)
    H = Gs @ W.T - b[None, :]
    S, N = H.shape
    U = np.zeros((S, N))
    diag = np.diag(Mk).copy()
    dead = diag <= DEAD_DIAG
    unbounded = dead & (H.max(0) > 0)
    res = np.inf
    sw = 0
    for sw in range(1, max_sweeps + 1):
        for a in range(N):
            if dead[a]:
                U[:, a] = 0.0
                continue
            r = H[:, a] - U @ Mk[:, a] + diag[a] * U[:, a]
            U[:, a] = np.maximum(r / diag[a], 0.0)
        Fd = H - U @ Mk
        Fd[:, dead] = np.minimum(Fd[:, dead], 0.0)
        res = proj_residual(U, Fd)
        if res < tol:
            break
    return U, dict(residual=res, sweeps=sw, converged=bool(res < tol), dead=np.nonzero(dead)[0].tolist(),
                   unbounded=np.nonzero(unbounded)[0].tolist())


def weights_from(G, alpha, Y):
    """Hebbian averages of a response matrix: W = <y g^T>, M = <y y^T>, b = alpha <y>."""
    W, M, m = moments(G, Y)
    return W, M, alpha * m


def energy(W, M, b, kappa, Gs, U):
    """Mean over stimuli of E(u; g) = 1/2 u^T M_kappa u - u^T (W g - b)."""
    Mk = M_kappa(M, kappa)
    H = Gs @ W.T - b[None, :]
    return float((0.5 * np.einsum("sa,ab,sb->s", U, Mk, U) - (U * H).sum(1)).mean())


# ----------------------------------------------------------------------------- learning (W5)
LEARN = dict(eta_W=0.1, eta_M=0.3, eta_b=0.3, W0=0.5, max_outer=5000, sc_tol=1e-6, fast_tol=1e-8,
             infer_tol=1e-10)


def learning_start(N, seed):
    """W_a = 0.5 (cos phi_a, sin phi_a), phi_a = 2 pi u (stream 3), M = I, b = 0."""
    r = rng(seed, 3)
    phi = np.array([2 * np.pi * r.random() for _ in range(N)])
    return LEARN["W0"] * np.stack([np.cos(phi), np.sin(phi)], 1), np.eye(N), np.zeros(N)


def learn(G, alpha, kappa, N, seed, eta_W=None, eta_M=None, eta_b=None, max_outer=None, trace_every=0):
    """Batch two-timescale local-rule learning (fixed before the scored seeds, W5):
        U  = infer(W, M, b) on all T training stimuli (projected Gauss-Seidel from 0)
        W <- (1 - eta_W) W + eta_W <u g^T>,  M <- (1 - eta_M) M + eta_M <u u^T>,  b <- (1 - eta_b) b + eta_b alpha <u>
    stopping when the weights equal the moments of the current responses to sc_tol (max-abs, relative
    to the largest moment entry) or after max_outer outer iterations."""
    p = dict(LEARN)
    eta_W = p["eta_W"] if eta_W is None else eta_W
    eta_M = p["eta_M"] if eta_M is None else eta_M
    eta_b = p["eta_b"] if eta_b is None else eta_b
    max_outer = p["max_outer"] if max_outer is None else max_outer
    W, M, b = learning_start(N, seed)
    trace = []
    sc = np.inf
    info = {}
    U = None
    for k in range(max_outer + 1):
        U, info = infer(W, M, b, kappa, G, tol=p["infer_tol"])
        Wm, Mm, bm = weights_from(G, alpha, U)
        scale = max(np.abs(Wm).max(), np.abs(Mm).max(), np.abs(bm).max(), 1e-300)
        sc = max(np.abs(W - Wm).max(), np.abs(M - Mm).max(), np.abs(b - bm).max()) / scale
        if trace_every and k % trace_every == 0:
            trace.append((k, objective(G, alpha, kappa, U), sc, info["residual"]))
        if sc < p["sc_tol"] or k == max_outer:
            break
        W = (1 - eta_W) * W + eta_W * Wm
        M = (1 - eta_M) * M + eta_M * Mm
        b = (1 - eta_b) * b + eta_b * bm
    return dict(U=U, W=W, M=M, b=b, outer=k, sc_err=float(sc), fast_residual=float(info["residual"]),
                self_consistent=bool(sc < p["sc_tol"] and info["residual"] < p["fast_tol"]),
                f=objective(G, alpha, kappa, U), trace=trace, infer_sweeps_last=info["sweeps"])


# ----------------------------------------------------------------------------- four-point example (V2.1)
def four_points(phi):
    """Four equiprobable stimuli at radius sqrt 2, 90 degrees apart, rotated by phi (radians)."""
    ang = phi + np.arange(4) * np.pi / 2
    return np.sqrt(2) * np.stack([np.cos(ang), np.sin(ang)], 1)


def four_point_moments(phi, readout="linear"):
    """Enumerated moments of two neurons reading g_1 and g_2 (linear: u = g; rectified: u = [g]_+)."""
    g = four_points(phi)
    u = g if readout == "linear" else np.maximum(g, 0)
    return dict(E11=float((u[:, 0] ** 2).mean()), E22=float((u[:, 1] ** 2).mean()),
                E12=float((u[:, 0] * u[:, 1]).mean()), m1=float(u[:, 0].mean()), m2=float(u[:, 1].mean()),
                C=(g.T @ g / 4))


def four_point_closed(phi):
    """Closed forms for the rectified readout, valid for 0 <= phi < pi/2 (period pi/2 in phi):
    E[u1 u2] = sin(2 phi)/4, E[u_i^2] = 1/2, E[u_1] = E[u_2] = (cos phi + sin phi) / (2 sqrt 2)."""
    return dict(E12=np.sin(2 * phi) / 4, E11=0.5, E22=0.5, m=(np.cos(phi) + np.sin(phi)) / (2 * np.sqrt(2)))


def silent_synapse_drift(E12, theta):
    """Essay's rule at w = 0: dw/dt = [E(u_i u_j) - theta]_+ - lambda * 0."""
    return np.maximum(E12 - theta, 0.0)


# ----------------------------------------------------------------------------- conductance network (C6/V5)
def conductance_equilibrium(Wl, Aff, tilt, Gs, tol=1e-13, max_sweeps=100000):
    """Hard-rectifier conductance network. For each stimulus g (rows of Gs, S x B):
        u = argmin_{u >= 0}  1/2 sum_{i<j} w_ij (u_i - u_j)^2 + 1/2 sum_{i,b} a_ib (u_i - g_b)^2 + sum_i tilt_i u_i
          = argmin_{u >= 0}  1/2 u^T L u - u^T (Aff g) + tilt^T u,  L = diag(Wl 1 + Aff 1) - Wl
    (wall at zero plus a threshold tilt; Wl symmetric, zero diagonal, >= 0; Aff >= 0, every row
    attached so L is a non-singular M-matrix). Exact projected Gauss-Seidel, vectorised over stimuli."""
    N = len(Wl)
    L = np.diag(Wl.sum(1) + Aff.sum(1)) - Wl
    H = Gs @ Aff.T - tilt[None, :]
    U = np.zeros((len(Gs), N))
    d = np.diag(L)
    res = np.inf
    for sw in range(1, max_sweeps + 1):
        for i in range(N):
            r = H[:, i] - U @ L[:, i] + d[i] * U[:, i]
            U[:, i] = np.maximum(r / d[i], 0.0)
        res = proj_residual(U, H - U @ L.T)
        if res < tol:
            break
    return U, dict(residual=res, sweeps=sw, L=L)


def lateral_equilibrium(K, Aff, tilt, Gs, tol=1e-13, max_sweeps=100000):
    """Same with a general symmetric positive-definite coupling K (e.g. inhibitory off-diagonals):
    u = argmin_{u >= 0} 1/2 u^T K u - u^T (Aff g) + tilt^T u."""
    N = len(K)
    H = Gs @ Aff.T - tilt[None, :]
    U = np.zeros((len(Gs), N))
    d = np.diag(K)
    res = np.inf
    for sw in range(1, max_sweeps + 1):
        for i in range(N):
            r = H[:, i] - U @ K[:, i] + d[i] * U[:, i]
            U[:, i] = np.maximum(r / d[i], 0.0)
        res = proj_residual(U, H - U @ K.T)
        if res < tol:
            break
    return U, dict(residual=res, sweeps=sw)
