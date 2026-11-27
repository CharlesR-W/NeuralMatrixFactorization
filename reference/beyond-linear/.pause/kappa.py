import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)

def solve(A, N, kappa, seed=0, iters=20000, tol=1e-10, th=None):
    """min_{Y>=0} sum_a [-2 y_a^T A y_a + |y_a|^4] + kappa sum_{a!=c} (y_a.y_c)^2 ; Y is T x N (columns = neurons).
    A is scaled by 1/T so the continuum limit is T-independent."""
    T = len(A); rng = np.random.default_rng(seed)
    phi = rng.uniform(0, 2*np.pi, N)
    Y = 0.5*np.maximum(np.cos(th[:, None]-phi[None, :]) - 0.3, 0) * (1 + 0.2*rng.random((T, N)))
    lr = 0.05
    def f(Y):
        Gm = Y.T @ Y / T
        return -2*np.einsum('ta,ts,sa->', Y, A, Y)/T + (np.diag(Gm)**2).sum() + kappa*((Gm**2).sum() - (np.diag(Gm)**2).sum())
    fv = f(Y)
    for it in range(iters):
        Gm = Y.T @ Y / T
        Gk = kappa*Gm + (1-kappa)*np.diag(np.diag(Gm))
        grad = -4*A @ Y + 4*Y @ Gk   # = T * df/dY
        while True:
            Yn = np.maximum(Y - lr*grad, 0); fn = f(Yn)
            if fn <= fv + 1e-14 or lr < 1e-8: break
            lr *= 0.5
        d = np.abs(Yn - Y).max()/lr; Y, fv = Yn, fn; lr = min(lr*1.3, 1.0)
        if d < tol: break
    return Y, fv, it

def describe(Y, th):
    out = []
    for a in range(Y.shape[1]):
        y = Y[:, a]; p = (y**2).mean()
        if p < 1e-8: out.append(None); continue
        z = (y*np.exp(1j*th)).sum(); c = np.angle(z)
        out.append((np.degrees(c) % 360, (y > 1e-6*y.max()).mean()*180, p))  # centre deg, half-width deg, power
    return out

T = 180; th = np.arange(T)*2*np.pi/T
K = np.cos(th[:, None]-th[None, :])
def alpha_of(psi): return np.cos(psi)*(psi-np.sin(psi)*np.cos(psi))/(2*(np.sin(psi)-psi*np.cos(psi)))
for alpha in (0.5, 0.8):
    psis = np.linspace(0.01, np.pi/2, 2000); psi_pred = np.degrees(psis[np.argmin(np.abs(alpha_of(psis)-alpha))])
    A = (K - alpha)/T
    for N in (6, 12):
        for kappa in (0.0, 0.3, 1.0):
            Y, fv, it = solve(A, N, kappa, th=th)
            d = describe(Y, th)
            alive = [x for x in d if x]
            cen = np.sort([x[0] for x in alive]); hw = [x[1] for x in alive] or [0]
            cov = (Y**2).sum(1)
            # residual-Perron check for each alive neuron
            errs, gaps, offs = [], [], []
            for a in range(N):
                y = Y[:, a]
                if (y**2).mean() < 1e-8: continue
                R = A - kappa*(Y @ Y.T - np.outer(y, y))/T
                S = y > 1e-9*y.max()
                lam, V = np.linalg.eigh(R[np.ix_(S, S)])
                v = V[:, -1]*np.sign(V[:, -1].sum())
                errs.append(1-abs(v @ y[S])/np.linalg.norm(y[S])); gaps.append(lam[-1]-(y**2).mean())
                offs.append((R @ y)[~S].max() if (~S).any() else -np.inf)
            print(f"alpha={alpha} N={N} kappa={kappa}: iters={it} alive={len(alive)} isolated-pred halfwidth={psi_pred:.1f} "
                  f"halfwidth mean={np.mean(hw):.1f} [{min(hw):.0f},{max(hw):.0f}] coverage cv={cov.std()/cov.mean():.2f} uncovered={np.mean(cov<1e-9):.2f}\n"
                  f"   centres={np.round(cen).astype(int)}  perron: 1-cos max={max(errs):.1e}, |eig-power| max={np.abs(gaps).max():.1e}, off-support drive max={max(offs):.1e}")
