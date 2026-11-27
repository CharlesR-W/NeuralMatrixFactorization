"""Datasets. Columns are samples: X is d x T, and <.> = (1/T) sum over columns.

ring_code      population code on a ring (the site's main dataset)
ring_cos       the two-dimensional ring (cos, sin) of Sengupta et al. 2018, for reference
gauss_spectrum Gaussian samples whose *sample* second moment is exactly V diag(lams) V'
rotation_toy   time series for the predictive-similarity demonstration (section 6), with the
               predictive features of Zenari et al. 2026 Eqs. 5-8 and a shuffled-pairing control
"""
import numpy as np

from .prng import STREAM_DATA, STREAM_SHUFFLE, Rng


# ----------------------------------------------------------------------------- ring
def ring_angles(T):
    return 2 * np.pi * np.arange(T) / T


def ring_code(T=120, d=16, kappa=4.0):
    """x_i(theta) = c(theta) exp(kappa (cos(theta - phi_i) - 1)), phi_i = 2 pi i / d, theta_t = 2 pi t / T.

    Each column is rescaled to the same total activity sum_i x_i = s (a "constant-sum" code; the
    rescaling changes each column by less than 1e-6 relative for the shipped d, kappa), and s is
    chosen so that the mean squared norm <|x|^2> = 1, i.e. mean(diag K) = 1.
    Returns dict(X, theta, phi, total) with total = s (so v = 1/s satisfies v'x_t = 1 for all t)."""
    th = ring_angles(T)
    phi = 2 * np.pi * np.arange(d) / d
    X = np.exp(kappa * (np.cos(th[None, :] - phi[:, None]) - 1.0))
    X = X / X.sum(0, keepdims=True)                # unit column sums
    s = 1.0 / np.sqrt(np.mean((X ** 2).sum(0)))    # then scale so <|x|^2> = 1
    X = s * X
    return dict(X=X, theta=th, phi=phi, total=float(s))


def ring_cos(T=120):
    th = ring_angles(T)
    return dict(X=np.stack([np.cos(th), np.sin(th)]), theta=th)


# ----------------------------------------------------------------------------- Gaussian, exact spectrum
def _inv_sqrt_psd(C):
    w, V = np.linalg.eigh(C)
    return (V / np.sqrt(w)) @ V.T


def random_orthogonal(d, rng):
    A = rng.normal(d * d).reshape(d, d)
    Q, R = np.linalg.qr(A)
    return Q * np.sign(np.diag(R))[None, :]


def gauss_spectrum(lams, T=400, seed=0):
    """X = V diag(lams)^(1/2) Z with Z exactly white (Z Z'/T = I, uncentered), V random orthogonal.
    Hence C = X X'/T = V diag(lams) V' to rounding error, which makes every spectral prediction
    exact for the sample rather than only in expectation. Draw order (stream STREAM_DATA): Z
    row-major (d*T normals), then the d*d normals for V."""
    lams = np.asarray(lams, float)
    d = len(lams)
    r = Rng(seed, STREAM_DATA)
    Z = r.normal(d * T).reshape(d, T)
    Z = _inv_sqrt_psd(Z @ Z.T / T) @ Z
    V = random_orthogonal(d, r)
    X = V @ (np.sqrt(lams)[:, None] * Z)
    return dict(X=X, V=V, lams=lams)


# ----------------------------------------------------------------------------- predictive toy
def rotation_toy(T=400, omega=2 * np.pi / 25, phase_noise=0.05, nuisance=0.5, n_nuisance=2, tau=1, zeta=2, seed=0):
    """State z_t in R^(2 + n_nuisance). Dims 0-1: a unit-amplitude rotation with phase
    phi_{t+1} = phi_t + omega + phase_noise * xi_t. Remaining dims: i.i.d. N(0, nuisance^2) each step
    (unpredictable).
    Past / future increment descriptors (Zenari et al. Eq. 2 and below):
        p_t = z_{t+tau} - z_t,   f_t = z_{t+zeta+tau} - z_{t+zeta},    t = 0..T-1.
    With zeta != tau and zeta != 0 the two increments share no noise term.
    Draw order (stream STREAM_DATA): phi_0 = 2 pi u, then for each step the phase normal (not drawn
    at step 0), then the n_nuisance nuisance normals."""
    r = Rng(seed, STREAM_DATA)
    n_steps = T + zeta + tau + 1
    phi = np.empty(n_steps)
    nz = np.empty((n_nuisance, n_steps))
    phi[0] = 2 * np.pi * r.random()
    for s in range(n_steps):
        if s > 0:
            phi[s] = phi[s - 1] + omega + phase_noise * r.normal(1)[0]
        nz[:, s] = nuisance * r.normal(n_nuisance)
    Zs = np.vstack([np.cos(phi), np.sin(phi), nz])
    t = np.arange(T)
    P = Zs[:, t + tau] - Zs[:, t]
    F = Zs[:, t + zeta + tau] - Zs[:, t + zeta]
    phase = np.mod(phi[t] + 0.5 * omega * tau, 2 * np.pi)   # phase at the middle of the past increment
    return dict(P=P, F=F, phase=phase, Z=Zs)


def predictive_features(P, F, eps=0.0):
    """Zenari et al. Eq. 5: G = P' Cpp^-1 Cpf Cff^-1 F (T x T), fitted through G G' (Eq. 7).
    Since G G' = T (B P)'(B P) with B = Cff^(-1/2) Cfp Cpp^(-1), the ordinary circuit fed the fixed
    features x~_t = B p_t factorises G G' / T exactly. Covariances are uncentered second moments
    (the increments have zero mean in expectation); eps is an optional Tikhonov term (C + eps I).
    Returns dict(Xt = B P, B, G, rho = canonical correlations)."""
    T = P.shape[1]
    n = P.shape[0]
    Cpp = P @ P.T / T + eps * np.eye(n)
    Cff = F @ F.T / T + eps * np.eye(F.shape[0])
    Cfp = F @ P.T / T
    B = _inv_sqrt_psd(Cff) @ Cfp @ np.linalg.inv(Cpp)
    G = P.T @ np.linalg.inv(Cpp) @ Cfp.T @ np.linalg.inv(Cff) @ F
    R = _inv_sqrt_psd(Cff) @ Cfp @ _inv_sqrt_psd(Cpp)
    rho = np.linalg.svd(R, compute_uv=False)
    return dict(Xt=B @ P, B=B, G=G, rho=rho)


def shuffled_pairing(P, F, seed=0):
    """Control: the same past descriptors P, with the future descriptors F permuted in time, so the
    state geometry is unchanged and only the past-future pairing is destroyed."""
    perm = Rng(seed, STREAM_SHUFFLE).permutation(P.shape[1])
    return P, F[:, perm], perm


def normalise_power(X):
    """Rescale so <|x|^2> = 1 (used to put predictive, shuffled and geometric inputs on one scale)."""
    return X / np.sqrt(np.mean((X ** 2).sum(0)))


# ----------------------------------------------------------------------------- registry
RING_DEFAULT = dict(T=120, d=16, kappa=4.0)
GAUSS_DEFAULT = dict(lams=[3.0, 2.0, 1.3, 0.8, 0.4, 0.2, 0.1, 0.05], T=400, seed=0)
ROTATION_DEFAULT = dict(T=400, omega=2 * np.pi / 25, phase_noise=0.05, nuisance=0.5, n_nuisance=6, tau=1, zeta=2,
                        seed=0)


def build(name, **params):
    """Named datasets used by the presets. Returns dict with at least X (d x T); ring datasets add
    theta (stimulus angles) and phi (input preferences); rotation datasets add phase.
        ring            ring_code(**RING_DEFAULT | params)
        gauss           gauss_spectrum(**GAUSS_DEFAULT | params)
        rotation_pred   predictive features B p_t of rotation_toy, rescaled to <|x|^2> = 1
        rotation_shuf   the same with the past-future pairing shuffled (control)
        rotation_geom   the raw past increments p_t, rescaled to <|x|^2> = 1 (geometric similarity)
    """
    if name == "ring":
        out = ring_code(**{**RING_DEFAULT, **params})
        return out
    if name == "gauss":
        return gauss_spectrum(**{**GAUSS_DEFAULT, **params})
    if name.startswith("rotation"):
        p = {**ROTATION_DEFAULT, **params}
        shuffle_seed = p.pop("shuffle_seed", 0)
        D = rotation_toy(**p)
        P, F = D["P"], D["F"]
        if name == "rotation_pred":
            pf = predictive_features(P, F)
            X, rho = pf["Xt"], pf["rho"]
        elif name == "rotation_shuf":
            Ps, Fs, _ = shuffled_pairing(P, F, seed=shuffle_seed)
            pf = predictive_features(Ps, Fs)
            X, rho = pf["Xt"], pf["rho"]
        elif name == "rotation_geom":
            X, rho = P, None
        else:
            raise ValueError(name)
        return dict(X=normalise_power(X), phase=D["phase"], rho=rho, P=P, F=F)
    raise ValueError(name)
