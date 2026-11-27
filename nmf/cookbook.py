"""The cookbook (MATH.md section 12): small synthetic datasets for known factorizations, and the circuit
blocks and pipelines that are compared with each textbook algorithm in lab/cookbook.py.

Datasets (deterministic, PRNG stream STREAM_DATA of `seed`; columns are samples):
    pca_cloud       3-d point cloud near a tilted plane, exact zero mean and exact sample covariance
    blobs           2-d points in well-separated groups (labels are the truth)
    place_code      a fixed population code of 2-d points (Gaussian tuning on a grid of centres)
    bars            5 x 5 images, each a sum of horizontal and vertical bars that are on independently
    nica_sources    three nonnegative, independent, well-grounded signals (telegraph, spikes, half-wave)
    orbit_movie     a ball circling on a g x g pixel grid with pixel noise; past / future frame windows
    spring_movie    a ball on a spring (1-d strip of pixels), the same windows (a recorded negative)
    rbf_regression  noisy samples of a curve and their Gaussian-bump features (least squares)

Blocks (each is the circuit of nmf/circuit.py with local rules, or a rule of the same form):
    train               one circuit, batch learning, from a stated initial state
    whitening_block     the p = 1 signed circuit; with centre=True its rules use centred moments
                        (pre- and post-synaptic rates relative to their means: the covariance rule)
    associator          Delta V = eta (<post pre'> - V): Hebbian cross-correlation with decay
    settle              Euler steps of the activity dynamics dy/dt = u - M y (signed f-I curve)
Metrics: matched correlations (Hungarian), principal-angle sines, R^2 of a phase decode.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

from . import circuit as c
from .prng import STREAM_DATA, Rng


# ----------------------------------------------------------------------------- helpers
def _normals(r, shape):
    return r.normal(int(np.prod(shape))).reshape(shape)


def _uniforms(r, shape):
    return r.uniform(int(np.prod(shape))).reshape(shape)


def _inv_sqrt_psd(C):
    w, V = np.linalg.eigh((C + C.T) / 2)
    return (V / np.sqrt(w)) @ V.T


def centre(X):
    return X - X.mean(1, keepdims=True)


# ----------------------------------------------------------------------------- 1. compression (PCA)
def pca_cloud(T=300, lams=(2.0, 0.8, 0.05), seed=0):
    """X = V diag(lams)^(1/2) Z with Z exactly centred and exactly white (Z 1 = 0, Z Z'/T = I), V a
    random rotation: the sample mean is 0 and the sample covariance (= second moment) is exactly
    V diag(lams) V'. Draw order: Z (d*T normals, row-major), then d*d normals for V."""
    lams = np.asarray(lams, float)
    d = len(lams)
    r = Rng(seed, STREAM_DATA)
    Z = centre(_normals(r, (d, T)))
    Z = _inv_sqrt_psd(Z @ Z.T / T) @ Z
    Q, R = np.linalg.qr(_normals(r, (d, d)))
    V = Q * np.sign(np.diag(R))[None, :]
    return dict(X=V @ (np.sqrt(lams)[:, None] * Z), V=V, lams=lams)


# ----------------------------------------------------------------------------- 2. grouping (clustering)
BLOB_CENTRES = ((-0.8, 0.6), (0.7, 0.8), (0.1, -0.2), (-0.5, -0.9), (0.9, -0.6))


def blobs(centres=BLOB_CENTRES, n=50, sd=0.12, seed=0):
    """n points per group, isotropic Gaussian scatter sd around each centre; the result is centred
    (the mean of all points subtracted). Returns dict(P (2 x T), labels, centres)."""
    r = Rng(seed, STREAM_DATA)
    C = np.asarray(centres, float)
    P = np.hstack([C[i][:, None] + sd * _normals(r, (2, n)) for i in range(len(C))])
    mu = P.mean(1, keepdims=True)
    return dict(P=P - mu, labels=np.repeat(np.arange(len(C)), n), centres=C - mu[:, 0])


def place_code(P, grid=6, lo=-1.4, hi=1.4, width_factor=1.0):
    """Fixed population code of 2-d points: x_j = exp(-|p - c_j|^2 / (2 w^2)) on a grid x grid lattice of
    centres c_j in [lo, hi]^2, w = width_factor * lattice spacing, rescaled to <|x|^2> = 1. Nonnegative,
    and the input similarity x'x' is local (a Gaussian kernel of the distance, approximately)."""
    g = np.linspace(lo, hi, grid)
    Cn = np.array([(a, b) for b in g for a in g]).T
    w = width_factor * (g[1] - g[0])
    D = ((P[:, None, :] - Cn[:, :, None]) ** 2).sum(0)
    X = np.exp(-D / (2 * w ** 2))
    return dict(X=X / np.sqrt(np.mean((X ** 2).sum(0))), centres=Cn, width=float(w))


# ----------------------------------------------------------------------------- 3. parts (NMF)
def bars(size=5, T=300, p_on=0.2, seed=0):
    """The bars problem (Foldiak 1990, linear version): 2*size parts, the horizontal and vertical bars of
    a size x size image; each image is the SUM of the bars that are on, each on independently with
    probability p_on, so X = A H exactly (A: d x 2 size dictionary, H: 0/1 presences). Rescaled to
    <|x|^2> = 1. Draw order: (2 size) x T uniforms, row-major."""
    nb = 2 * size
    parts = np.zeros((nb, size, size))
    for i in range(size):
        parts[i, i, :] = 1.0           # horizontal bar in row i
        parts[size + i, :, i] = 1.0    # vertical bar in column i
    A = parts.reshape(nb, -1).T
    H = (_uniforms(Rng(seed, STREAM_DATA), (nb, T)) < p_on).astype(float)
    X = A @ H
    s = 1.0 / np.sqrt(np.mean((X ** 2).sum(0)))
    return dict(X=s * X, A=A, H=H, scale=float(s), size=size)


# ----------------------------------------------------------------------------- 4. unmixing (ICA)
NICA_MIXING = ((1.0, 0.6, 0.3), (0.4, 1.0, 0.5), (0.2, 0.5, 1.0))


def nica_sources(T=1500, seed=0):
    """Three independent nonnegative sources, each rescaled to unit variance (not centred):
        telegraph  0/1, switching with probability 0.15 per step
        spikes     events with probability 0.1 per step, exponential amplitudes, decay time 2 steps
        half-wave  max(0, sin phi_t), phi a random walk with mean step 2 pi / 12, sd 0.3
    All are well-grounded (they sit at or near 0 a finite fraction of the time). Draw order: T
    uniforms (switches), T uniforms (events), T uniforms (amplitudes, by inversion), 1 uniform
    (initial phase), T normals (phase steps)."""
    r = Rng(seed, STREAM_DATA)
    s1 = (np.cumsum(r.uniform(T) < 0.15) % 2).astype(float)
    ev = (r.uniform(T) < 0.1) * -np.log(1.0 - r.uniform(T))
    s2 = np.convolve(ev, np.exp(-np.arange(15) / 2.0))[:T]
    ph = 2 * np.pi * r.random() + np.cumsum(2 * np.pi / 12 + 0.3 * r.normal(T))
    s3 = np.maximum(0.0, np.sin(ph))
    S = np.vstack([s1, s2, s3])
    return dict(S=S / S.std(1, keepdims=True), names=["telegraph", "spikes", "half-wave"])


def nica_mixtures(T=1500, seed=0, A=NICA_MIXING):
    D = nica_sources(T, seed)
    A = np.asarray(A, float)
    return dict(X=A @ D["S"], A=A, **D)


# ----------------------------------------------------------------------------- 5. dynamics from a movie
def _windows(frames, L, gap, T):
    """past_t = [f_t; f_{t-1}; ...; f_{t-L+1}], future_t = [f_{t+gap}; ...; f_{t+gap+L-1}]."""
    t = np.arange(L - 1, L - 1 + T)
    Pw = np.vstack([frames[:, t - j] for j in range(L)])
    Fw = np.vstack([frames[:, t + gap + j] for j in range(L)])
    return Pw, Fw, t


def _phases(r, n, omega, phase_noise):
    ph = np.empty(n)
    ph[0] = 2 * np.pi * r.random()
    steps = omega + phase_noise * r.normal(n - 1)
    ph[1:] = ph[0] + np.cumsum(steps)
    return ph


def orbit_movie(T=800, g=7, radius=2.1, width=1.0, noise=0.3, omega=2 * np.pi / 25, phase_noise=0.05,
                L=2, gap=1, seed=0):
    """A ball (Gaussian blob, sd `width` pixels, peak 1) circling at `radius` pixels around the centre of
    a g x g image, phase phi_{t+1} = phi_t + omega + phase_noise xi_t (the rotation of MATH.md 1, drawn
    as a picture: the ball's x and y are cos phi and sin phi), plus i.i.d. N(0, noise^2) pixel noise in
    every frame (the unpredictable nuisance). Past window = frames t, t-1; future window = frames
    t+1, t+2 (gap 1): disjoint frames, so no shared noise. Draw order: 1 uniform, n-1 normals (phase),
    then g*g*n normals (pixel noise, row-major pixels x frames).
    Returns frames (g*g x n), clean frames, P, F (windows, (L g^2) x T), phase (at the past frame t)."""
    r = Rng(seed, STREAM_DATA)
    n = T + L + gap + L
    ph = _phases(r, n, omega, phase_noise)
    c0 = (g - 1) / 2
    cx, cy = c0 + radius * np.cos(ph), c0 + radius * np.sin(ph)
    ii, jj = np.meshgrid(np.arange(g), np.arange(g), indexing="ij")     # row i (y), column j (x)
    clean = np.exp(-((ii.ravel()[:, None] - cy) ** 2 + (jj.ravel()[:, None] - cx) ** 2) / (2 * width ** 2))
    frames = clean + noise * _normals(r, (g * g, n))
    Pw, Fw, t = _windows(frames, L, gap, T)
    return dict(frames=frames, clean=clean, P=Pw, F=Fw, phase=np.mod(ph[t], 2 * np.pi), t=t, g=g,
                position=np.vstack([cx, cy])[:, t])


def spring_movie(T=800, npix=12, amp=4.0, width=1.5, noise=0.3, omega=2 * np.pi / 25, phase_noise=0.05,
                 L=2, gap=1, seed=0):
    """A ball on a spring: a blob at position c + amp cos phi on a strip of npix pixels (position only; the
    velocity is visible only across frames), same phase process, noise and windows as orbit_movie."""
    r = Rng(seed, STREAM_DATA)
    n = T + L + gap + L
    ph = _phases(r, n, omega, phase_noise)
    x = (npix - 1) / 2 + amp * np.cos(ph)
    clean = np.exp(-(np.arange(npix)[:, None] - x[None, :]) ** 2 / (2 * width ** 2))
    frames = clean + noise * _normals(r, (npix, n))
    Pw, Fw, t = _windows(frames, L, gap, T)
    return dict(frames=frames, clean=clean, P=Pw, F=Fw, phase=np.mod(ph[t], 2 * np.pi), t=t)


def cca_closed_form(P, F, k):
    """CCA by the SVD of the whitened cross-covariance R = Cff^-1/2 Cfp Cpp^-1/2 (centred moments).
    Returns dict(rho = all canonical correlations, past = top-k past canonical variates (k x T),
    B = Cff^-1/2 Cfp Cpp^-1 (the predictive-feature map of MATH.md 4.7.1, centred))."""
    Pc, Fc = centre(P), centre(F)
    T = P.shape[1]
    Wp, Wf = _inv_sqrt_psd(Pc @ Pc.T / T), _inv_sqrt_psd(Fc @ Fc.T / T)
    R = Wf @ (Fc @ Pc.T / T) @ Wp
    U, s, Vt = np.linalg.svd(R)
    return dict(rho=s, past=Vt[:k] @ Wp @ Pc, B=R @ Wp)


# ----------------------------------------------------------------------------- 6. least squares
def rbf_regression(T=200, n_basis=5, width_factor=0.6, noise=0.15, sigma_min=0.1, seed=0):
    """Noisy samples z = sin(2 pi u) + u/2 + noise of a curve at T sorted uniform points u in [0, 1], and
    their features x_j = exp(-(u - c_j)^2 / (2 w^2)) for n_basis evenly spaced centres (w =
    width_factor * spacing), scaled so that the smallest eigenvalue of C = <x x'> is sigma_min (the
    scale only sets which learning rates are stable). Uncentred: least squares without a separate
    intercept (the bumps span a near-constant). Draw order: T uniforms, then T normals."""
    r = Rng(seed, STREAM_DATA)
    u = np.sort(r.uniform(T))
    z = np.sin(2 * np.pi * u) + 0.5 * u + noise * r.normal(T)
    cs = np.linspace(0, 1, n_basis)
    w = width_factor * (cs[1] - cs[0])
    X = np.exp(-(u[None, :] - cs[:, None]) ** 2 / (2 * w ** 2))
    X *= np.sqrt(sigma_min / np.linalg.eigvalsh(X @ X.T / T).min())
    return dict(X=X, z=z, u=u, centres=cs, width=float(w))


# ----------------------------------------------------------------------------- circuit blocks
def train(X, k, spec, eta, rho=1.0, n_steps=5000, seed=0, w_scale=0.1, m0=1.0, nonneg_w=False, tol=1e-8,
          snapshots=()):
    """One circuit (nmf/circuit.py), batch learning from init_state(k, d, seed, w_scale, m0, nonneg_w),
    rates (eta, rho eta, rho eta). Returns the RunResult (Y, state, steps, reason, snapshots)."""
    st = c.init_state(k, X.shape[0], seed=seed, w_scale=w_scale, m0=m0, nonneg_w=nonneg_w)
    return c.run_batch(st, X, spec, c.Rates(eta, eta * rho, eta * rho), n_steps, tol=tol, record_every=0,
                       snapshots=snapshots)


def whitening_block(X, k=None, eta=0.02, rho=6.0, n_steps=40000, seed=0, w_scale=0.3, centre_moments=True,
                    tol=1e-9):
    """The p = 1 signed circuit (lateral rule <y y'> - I). With centre_moments=True its Hebbian and
    anti-Hebbian terms use centred rates (y - <y>)(x - <x>)' and (y - <y>)(y - <y>)': the covariance
    rule. Because the signed response y = M^-1 W x is linear, this is exactly the circuit trained on the
    centred inputs; the block then responds to the *uncentred* input with the learned filter
    F = M^-1 W (Plumbley's noncentred prewhitening). Returns dict(F, run)."""
    k = X.shape[0] if k is None else k
    Xt = centre(X) if centre_moments else X
    r = train(Xt, k, c.Spec(p=1.0), eta, rho, n_steps, seed=seed, w_scale=w_scale, tol=tol)
    return dict(F=np.linalg.solve(r.state.M, r.state.W), run=r)


def associator(post, pre, eta=0.5, tol=1e-12, max_steps=10000):
    """Hebbian cross-correlation with decay, Delta V = eta (<post pre'> - V), batch, from V = 0: the W rule
    of the circuit with the post-synaptic activity clamped to `post`. V_n = (1 - (1 - eta)^n) <post pre'>.
    Returns (V, steps)."""
    T = pre.shape[1]
    target = post @ pre.T / T
    V = np.zeros_like(target)
    n = 0
    while n < max_steps:
        dV = target - V
        if np.linalg.norm(dV) <= tol * max(np.linalg.norm(target), 1e-300):
            break
        V = V + eta * dV
        n += 1
    return V, n


def settle(M, U, dt=None, tol=1e-10, max_iter=100000):
    """Euler steps of dy/dt = u - M y from y = 0 (the signed neuron's activity dynamics; no matrix
    inverse). dt defaults to 1 / lambda_max(M). Stops at |y - M^-1 u| relative < tol, checked against a
    direct solve used only as the yardstick. Returns (Y, iterations)."""
    lam = np.linalg.eigvalsh((M + M.T) / 2)
    dt = 1.0 / lam.max() if dt is None else dt
    Y = np.zeros_like(U)
    ref = np.linalg.solve(M, U)
    for n in range(1, max_iter + 1):
        Y = Y + dt * (U - M @ Y)
        if np.linalg.norm(Y - ref) <= tol * np.linalg.norm(ref):
            return Y, n
    return Y, max_iter


# ----------------------------------------------------------------------------- metrics
def corr_matrix(A, B):
    """Pearson correlations between rows of A and rows of B (rows with zero variance give 0)."""
    Ac, Bc = centre(A), centre(B)
    na, nb = np.linalg.norm(Ac, axis=1), np.linalg.norm(Bc, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        C = (Ac @ Bc.T) / np.outer(na, nb)
    return np.nan_to_num(C)


def matched_corr(R, S, absolute=False):
    """Hungarian matching of rows of R (outputs) to rows of S (truth) maximising correlation (|corr| if
    absolute). Returns dict(corr per truth row, in S order; match = index of R row for each S row; sign)."""
    C = corr_matrix(R, S)
    G = np.abs(C) if absolute else C
    ri, si = linear_sum_assignment(-G)
    corr = np.zeros(S.shape[0])
    match = -np.ones(S.shape[0], int)
    sign = np.ones(S.shape[0])
    for a, b in zip(ri, si):
        corr[b], match[b], sign[b] = G[a, b], a, np.sign(C[a, b]) or 1.0
    return dict(corr=corr, match=match, sign=sign)


def subspace_sines(A, B):
    """Sines of the principal angles between the row spaces of A and B (k x d each)."""
    Qa, _ = np.linalg.qr(A.T)
    Qb, _ = np.linalg.qr(B.T)
    s = np.clip(np.linalg.svd(Qa.T @ Qb, compute_uv=False), 0, 1)
    return np.sqrt(1 - s ** 2)


def min_canonical_corr(A, B):
    """Smallest canonical correlation between the row sets A and B (centred): 1 iff they span the same
    space of signals."""
    Qa, _ = np.linalg.qr(centre(A).T)
    Qb, _ = np.linalg.qr(centre(B).T)
    return float(np.linalg.svd(Qa.T @ Qb, compute_uv=False).min())


def phase_r2(Z, phase):
    """In-sample R^2 of a linear (affine) regression of cos phase and sin phase on the rows of Z."""
    A = np.vstack([Z, np.ones(Z.shape[1])]).T
    out = []
    for tg in (np.cos(phase), np.sin(phase)):
        b = np.linalg.lstsq(A, tg, rcond=None)[0]
        res = tg - A @ b
        out.append(float(1 - (res ** 2).sum() / ((tg - tg.mean()) ** 2).sum()))
    return out
