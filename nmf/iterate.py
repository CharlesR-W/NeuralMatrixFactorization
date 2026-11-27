"""The factorization iterate: the same objective J(Y) optimised directly in factor space.

The smooth part of J has the per-sample gradient (MATH.md section 3)

    G[:, t] = T dJ/dy_t = M*(Y) y_t - W*(Y) x_t + theta*(Y),
    W* = <yx'>/beta,  theta* = alpha <y>/beta,  M* = (<yy'>/gamma)^(1/(p-1))   (p > 1),

i.e. the circuit's drive with every synapse at its optimum for the current Y. Each step uses the
whole dataset, so one iterate step corresponds to one batch step (or one online epoch) of the
circuit. Preconditioners (P below):

    "none"  P = I/s: plain proximal gradient   y <- prox_{s psi}(y - s G)
    "diag"  P = diag(M*)/s (separable, any psi)
    "full"  P = M*/s (signed psi only)
    "ema"   P_{n+1} = (1 - eta_P) P_n + eta_P <yy'>(Y_n), P_0 given, and the step
            y_{n+1} = argmin_y 1/2 y'P_{n+1} y - y'(P_{n+1} y_n - s G_n) + s psi(y)
            (a preconditioned proximal step; P is a running average of the output second moment).
    "ema_memory"  as "ema" but the linear term also carries (1 - s) Gamma_n, the subgradient of psi
            selected at the previous step, with Gamma_{n+1} = b_{n+1} - P_{n+1} y_{n+1} (b the linear
            term) and Gamma_0 given; the step is then argmin 1/2 y'P y - y'b + psi(y) (penalty not
            scaled by s).

Identity (MATH.md section 3.2): with eta_W = eta_M = eta_theta = s = eta_P, beta = gamma = 1, p = 2,
P_0 = M_0 and Gamma_0 = W_0 X - theta_0 - M_0 Y_0, "ema_memory" reproduces the batch circuit exactly
on the training set for every psi; for signed psi Gamma = 0 and it reduces to "ema".

For p = 1 (whitening target) M* is not a function of Y; the iterate is then a gradient step on
J = -(|C_yx|^2 - alpha |ybar|^2)/(2 beta) followed by the symmetric (polar) projection onto <yy'> = gamma I:
    Z = Y + s (W* X - theta* 1'),   Y <- gamma^(1/2) (Z Z'/T)^(-1/2) Z      (signed psi only).
"""
import numpy as np

from . import circuit as c


def _inv_sqrt(C):
    w, V = np.linalg.eigh((C + C.T) / 2)
    return (V / np.sqrt(w)) @ V.T


def factor_gradient(Y, X, spec):
    """G[:, t] = M* y_t - W* x_t + theta* (= T dJ_smooth/dy_t), and M*."""
    W, M, th = c.optimal_synapses(Y, X, spec)
    G = M @ Y - W @ X + th[:, None]
    return G, M


def step(Y, X, spec, s, precond="none", P=None, eta_P=None, infer_tol=1e-12):
    """One iterate step. Returns (Y_next, P_next); P is used and updated only for "ema"."""
    if spec.p == 1:
        if spec.psi != "signed":
            raise ValueError("whitening iterate implemented for signed psi only")
        W, _, th = c.optimal_synapses(Y, X, spec)
        Z = Y + s * (W @ X - th[:, None])     # ascent on (|C_yx|^2 - alpha |ybar|^2) / (2 beta)
        T = X.shape[1]
        return np.sqrt(spec.gamma) * _inv_sqrt(Z @ Z.T / T) @ Z, P
    if precond == "ema_memory":
        if spec.p != 2 or spec.beta != 1 or spec.gamma != 1:
            raise ValueError("ema_memory identity needs p = 2, beta = gamma = 1")
        T = X.shape[1]
        P, Gam = P
        Cyy = Y @ Y.T / T
        Pn = (1 - eta_P) * P + eta_P * Cyy
        G = Cyy @ Y - (Y @ X.T / T) @ X + (spec.alpha * Y.mean(1))[:, None]
        b = Pn @ Y - s * G + (1 - s) * Gam
        Yn, _ = c.solve_activity(Pn, b, spec, Y0=Y, tol=infer_tol)
        return Yn, (Pn, b - Pn @ Yn)
    if precond == "ema":
        if spec.p != 2:
            raise ValueError("ema iterate defined for p = 2")
        T = X.shape[1]
        Cyy = Y @ Y.T / T
        Pn = (1 - eta_P) * P + eta_P * Cyy
        G = Cyy / spec.gamma @ Y - (Y @ X.T / T) / spec.beta @ X + (spec.alpha / spec.beta * Y.mean(1))[:, None]
        # argmin 1/2 y'Pn y - y'(Pn y_n - s G) + s psi  ==  argmin 1/2 y'(Pn/s) y - y'(Pn y_n/s - G) + psi
        Yn, _ = c.solve_activity(Pn / s, Pn @ Y / s - G, spec, Y0=Y, tol=infer_tol)
        return Yn, Pn
    G, M = factor_gradient(Y, X, spec)
    if precond == "none":
        return c.prox(Y - s * G, spec, step=s), P
    if precond == "diag":
        dinv = 1.0 / np.diag(M)
        Z = Y - s * dinv[:, None] * G
        out = np.empty_like(Z)
        for a in range(Z.shape[0]):
            out[a] = c.prox(Z[a], spec, step=s * dinv[a])
        return out, P
    if precond == "full":
        if spec.psi != "signed":
            raise ValueError("full preconditioning needs signed psi (the prox is not separable)")
        return Y - s * np.linalg.solve(M, G), P
    raise ValueError(precond)


def run(Y0, X, spec, s, n_steps, precond="none", P0=None, eta_P=None, record_every=1, tol=None,
        keep_codes=False):
    """Iterate from Y0 (the circuit's initial code; for "ema" also P0 = the circuit's M0).
    Trace of J, Gram error and the step residual max|Y_{n+1} - Y_n|/s."""
    Y = np.array(Y0, float, copy=True)
    if P0 is None:
        P = None
    elif isinstance(P0, tuple):
        P = tuple(np.array(a, float, copy=True) for a in P0)
    else:
        P = np.array(P0, float, copy=True)
    tr = {"step": [], "J": [], "gram_err": [], "res": []}
    codes = [] if keep_codes else None
    reason = "cap"
    for n in range(n_steps + 1):
        if keep_codes:
            codes.append(Y.copy())
        Yn, Pn = step(Y, X, spec, s, precond, P=P, eta_P=eta_P)
        res = float(np.abs(Yn - Y).max() / s)
        if record_every and (n % record_every == 0):
            tr["step"].append(n)
            tr["J"].append(c.J_value(Y, X, spec))
            tr["gram_err"].append(c.gram_error(Y, X, spec))
            tr["res"].append(res)
        if not np.all(np.isfinite(Yn)):
            reason = "nonfinite"
            break
        if tol is not None and res < tol:
            reason = "converged"
            break
        if n < n_steps:
            Y, P = Yn, Pn
    out = dict(Y=Y, P=P, trace=tr, reason=reason)
    if keep_codes:
        out["codes"] = codes
    return out
