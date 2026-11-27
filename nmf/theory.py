"""Closed-form predictions for the signed linear circuit (psi = 0, alpha = 0) and the stability
results of MATH.md section 4. Notation: sigma_1 > ... > sigma_n are the eigenvalues of the input
second moment C = <x x'>, k neurons, gains beta (feedforward decay) and gamma (lateral target),
rho = eta_M / eta_W."""
import numpy as np

from . import circuit as c


def spectral_fixed_point(sig, k, p, beta=1.0, gamma=1.0):
    """Principal-subspace fixed point of the (beta, gamma, p) family:
        eig(M) = mu_i = sigma_i / beta,  output variances s_i = gamma mu_i^(p-1),
        eig(W W') = omega_i = (gamma / beta) mu_i^p, i = 1..k."""
    sig = np.sort(np.asarray(sig, float))[::-1][:k]
    mu = sig / beta
    s = gamma * mu ** (p - 1)
    om = gamma / beta * mu ** p
    return dict(mu=mu, s=s, omega=om)


def rho_star(sig, k, p, beta=1.0, gamma=1.0):
    """Critical learning-rate ratio rho = eta_M/eta_W of the continuous-time circuit at the principal
    subspace fixed point: linearly stable (up to the k(k-1)/2 rotation modes) iff rho > rho_star,
        rho_star = max_{i<j<=k} beta^(p-1) (sigma_i - sigma_j)^2 / (gamma (sigma_i^p + sigma_j^p)).
    p = 2 reproduces Pehlevan, Sengupta & Chklovskii (2018) Theorem 1 and p = 1 their Theorem 2,
    after translating their tau (their M rate eta/tau, W rate 2 eta) to rho = 1/(2 tau)."""
    s = np.sort(np.asarray(sig, float))[::-1][:k]
    best = 0.0
    for i in range(k):
        for j in range(i + 1, k):
            best = max(best, beta ** (p - 1) * (s[i] - s[j]) ** 2 / (gamma * (s[i] ** p + s[j] ** p)))
    return best


def pair_eigs(si, sj, p, rho, beta=1.0, gamma=1.0):
    """The two non-rotation eigenvalues of the (i, j) block: roots of lam^2 + b lam + c with
        c = beta^(2-p) [beta gamma rho (si^p + sj^p) - beta^p (si - sj)^2] / (si sj)
        b = beta^(1-p) [beta gamma rho (si^(p+1) - sj^(p+1)) - beta^p (si - sj)^3] / (si sj (si - sj))."""
    cc = beta ** (2 - p) * (beta * gamma * rho * (si ** p + sj ** p) - beta ** p * (si - sj) ** 2) / (si * sj)
    bb = beta ** (1 - p) * (beta * gamma * rho * (si ** (p + 1) - sj ** (p + 1))
                            - beta ** p * (si - sj) ** 3) / (si * sj * (si - sj))
    return np.roots([1.0, bb, cc])


# ----------------------------------------------------------------------------- numerical Jacobian
def _pack(W, M):
    iu = np.triu_indices(M.shape[0])
    return np.concatenate([W.ravel(), M[iu]])


def _unpack(z, k, d):
    W = z[:k * d].reshape(k, d)
    iu = np.triu_indices(k)
    M = np.zeros((k, k))
    M[iu] = z[k * d:]
    M = M + M.T - np.diag(np.diag(M))
    return W, M


def flow(z, X, spec, rho, k):
    """Continuous-time learning flow with exact inference, time in units of 1/eta_W:
    dW/dt = <yx'> - beta W,  dM/dt = rho (<yy'> - g(M)),  y = M^-1 W x (signed, alpha = 0)."""
    d = X.shape[0]
    W, M = _unpack(z, k, d)
    st = c.State(W, M, np.zeros(k))
    Y, _ = c.infer(st, X, spec)
    Cyx, Cyy, _ = c.moments(Y, X)
    dW = Cyx - spec.beta * W
    dM = rho * (Cyy - c.g_target(M, spec))
    return _pack(dW, dM)


def jacobian(state, X, spec, rho, h=1e-6):
    """Central finite-difference Jacobian of `flow` at state (W, M)."""
    k = state.M.shape[0]
    z0 = _pack(state.W, state.M)
    n = len(z0)
    J = np.empty((n, n))
    for i in range(n):
        e = np.zeros(n)
        e[i] = h
        J[:, i] = (flow(z0 + e, X, spec, rho, k) - flow(z0 - e, X, spec, rho, k)) / (2 * h)
    return J


def principal_fixed_point(X, k, spec, Q=None):
    """Construct the exact principal-subspace fixed point (W, M) from the eigendecomposition of C
    (any rotation Q of the neurons is also a fixed point)."""
    T = X.shape[1]
    C = X @ X.T / T
    w, V = np.linalg.eigh(C)
    idx = np.argsort(w)[::-1][:k]
    sig, Vk = w[idx], V[:, idx]
    mu = sig / spec.beta
    dvec = np.sqrt(spec.gamma * mu ** (spec.p - 1) / sig)   # F = Q D Vk', D^2 sig = s
    if Q is None:
        Q = np.eye(k)
    F = Q @ (dvec[:, None] * Vk.T)
    M = Q @ np.diag(mu) @ Q.T
    W = M @ F
    return c.State(W, M, np.zeros(k)), sig
