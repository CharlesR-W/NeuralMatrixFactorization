"""Largest stable batch learning rate eta_W at the principal fixed point (signed states).

The batch update is the Euler step z_{n+1} = z_n + eta_W flow(z_n) of theory.flow (time in units of
1/eta_W, ratio rho), so a fixed point is linearly stable in discrete time iff |1 + eta_W lam| < 1 for
every non-neutral eigenvalue lam of the flow Jacobian, i.e. eta_W < min_lam -2 Re(lam) / |lam|^2.

    uv run python lab/discrete_stability.py      -> lab/results/discrete_stability.json
"""
import json
from pathlib import Path

import numpy as np

from nmf import circuit as c, presets, theory

ROOT = Path(__file__).resolve().parents[1]


def eta_max(state_id, rho=None):
    st = presets.STATE_BY_ID[state_id]
    X = presets.load_dataset(st["dataset"])["X"]
    spec = presets.spec_of(st)
    k = st["k"]
    rho = rho if rho is not None else st["rates"]["eta_M"] / st["rates"]["eta_W"]
    fp, sig = theory.principal_fixed_point(X, k, spec)
    J = theory.jacobian(fp, X, spec, rho)
    lam = np.linalg.eigvals(J)
    nz = lam[np.abs(lam) > 1e-6 * np.abs(lam).max()]
    bound = float(np.min(-2 * nz.real / np.abs(nz) ** 2))
    return dict(state=state_id, rho=rho, k=k, sigma=sig.tolist(), eta_max=bound,
                eta_shipped=st["rates"]["eta_W"], slowest_rate=float(-nz.real.max()),
                fastest_rate=float(-nz.real.min()), rho_star=theory.rho_star(sig, k, spec.p, spec.beta, spec.gamma))


if __name__ == "__main__":
    ids = [s["id"] for s in presets.STATES if s["spec"]["psi"] == "signed" and s["spec"]["alpha"] == 0
           and s["status"] != "replay"]
    out = [eta_max(i) for i in ids]
    out.append(dict(eta_max(ids[0].replace("decay", "whiten")), note="ring whitening at rho = 1"))
    (ROOT / "lab" / "results" / "discrete_stability.json").write_text(json.dumps(out, indent=1))
    for o in out:
        print(f"{o['state']:36s} rho={o['rho']:.2f} rho*={o['rho_star']:.3f} eta_max={o['eta_max']:.4f} "
              f"shipped={o['eta_shipped']} slowest={o['slowest_rate']:.4g} fastest={o['fastest_rate']:.4g}")
