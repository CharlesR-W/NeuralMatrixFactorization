"""How much the subgradient memory of MATH.md 3.2.3 matters: batch circuit versus the memoryless
EMA-preconditioned proximal iterate on the ring states (seed 3, eta = 0.2, 300 steps).

    uv run python lab/identity_memory.py      -> lab/results/identity_memory.json
"""
import json
from pathlib import Path

import numpy as np

from nmf import circuit as c, data, iterate as it

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    X = data.build("ring")["X"]
    out = []
    for name, spec in [("nonneg a=0.2", c.Spec(psi="nonneg", alpha=0.2)),
                       ("nonneg_l1 a=0.2 lam=0.005", c.Spec(psi="nonneg_l1", alpha=0.2, lam=0.005)),
                       ("l1 lam=0.003", c.Spec(psi="l1", lam=0.003)), ("signed a=0.25", c.Spec(alpha=0.25))]:
        eta, N = 0.2, 300
        st = c.init_state(7, 16, seed=3, w_scale=0.2)
        codes = []
        c.run_batch(st, X, spec, c.Rates(eta, eta, eta), N, tol=0, record_every=0, infer_tol=1e-13,
                    callback=lambda n, s, Y: codes.append(Y.copy()))
        U0 = c.drive(st, X)
        mem = it.run(codes[0], X, spec, eta, N, precond="ema_memory", P0=(st.M, U0 - st.M @ codes[0]), eta_P=eta,
                     keep_codes=True, record_every=0)["codes"]
        nom = it.run(codes[0], X, spec, eta, N, precond="ema", P0=st.M, eta_P=eta, keep_codes=True,
                     record_every=0)["codes"]
        sc = max(np.abs(a).max() for a in codes)
        out.append(dict(state=name, eta=eta, steps=N,
                        max_code_diff_with_memory=float(max(np.abs(a - b).max() for a, b in zip(codes, mem)) / sc),
                        max_code_diff_memoryless=float(max(np.abs(a - b).max() for a, b in zip(codes, nom)) / sc),
                        J_circuit=c.J_value(codes[-1], X, spec), J_memoryless=c.J_value(nom[-1], X, spec)))
        print(out[-1])
    (ROOT / "lab" / "results" / "identity_memory.json").write_text(json.dumps(out, indent=1))
