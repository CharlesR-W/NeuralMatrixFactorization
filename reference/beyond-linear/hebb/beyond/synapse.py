"""V2.1 / C7: what a synapse sees. Four equiprobable stimuli at radius sqrt 2, 90 degrees apart, rotated
by phi. Their second moment is I for every phi. Two neurons read g_1 and g_2, linearly (u = g) or through
a hard rectifier (u = [g]_+). Moments by exact enumeration of the four points (no sampling) against the
closed forms, and the initial drift [E(u_1 u_2) - theta]_+ of a silent synapse (w = 0) under the essay's rule.

Run: uv run python -m hebb.beyond.synapse   -> site/data/beyond/synapse.json
"""
import hebb.beyond  # noqa: F401

import numpy as np

from hebb.beyond import model as m
from hebb.beyond.common import dump

PHI_DEG = np.round(np.arange(0, 90.0 + 1e-9, 0.5), 6)
THETAS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]


def main():
    rows = {k: [] for k in ("C_dev", "lin_E11", "lin_E22", "lin_E12", "rect_E11", "rect_E22", "rect_E12",
                            "rect_m1", "rect_m2", "rect_cov12", "closed_E12", "closed_E11", "closed_m")}
    for pd in PHI_DEG:
        phi = np.radians(pd)
        lin = m.four_point_moments(phi, "linear")
        rec = m.four_point_moments(phi, "rect")
        cl = m.four_point_closed(phi % (np.pi / 2))
        rows["C_dev"].append(float(np.abs(lin["C"] - np.eye(2)).max()))
        rows["lin_E11"].append(lin["E11"]); rows["lin_E22"].append(lin["E22"]); rows["lin_E12"].append(lin["E12"])
        rows["rect_E11"].append(rec["E11"]); rows["rect_E22"].append(rec["E22"]); rows["rect_E12"].append(rec["E12"])
        rows["rect_m1"].append(rec["m1"]); rows["rect_m2"].append(rec["m2"])
        rows["rect_cov12"].append(rec["E12"] - rec["m1"] * rec["m2"])
        rows["closed_E12"].append(float(cl["E12"])); rows["closed_E11"].append(cl["E11"])
        rows["closed_m"].append(float(cl["m"]))
    R = {k: np.array(v) for k, v in rows.items()}
    checks = dict(
        second_moment_is_identity_maxdev=float(R["C_dev"].max()),
        linear_E12_maxabs=float(np.abs(R["lin_E12"]).max()),
        linear_Eii_maxdev_from_1=float(max(np.abs(R["lin_E11"] - 1).max(), np.abs(R["lin_E22"] - 1).max())),
        rect_E12_enum_vs_closed_maxdev=float(np.abs(R["rect_E12"] - R["closed_E12"]).max()),
        rect_Eii_maxdev_from_half=float(max(np.abs(R["rect_E11"] - 0.5).max(), np.abs(R["rect_E22"] - 0.5).max())),
        rect_mean_enum_vs_closed_maxdev=float(max(np.abs(R["rect_m1"] - R["closed_m"]).max(),
                                                 np.abs(R["rect_m2"] - R["closed_m"]).max())),
        rect_E12_at_0=float(R["rect_E12"][0]), rect_E12_at_45=float(R["rect_E12"][PHI_DEG == 45][0]),
        rect_E12_at_90=float(R["rect_E12"][-1]),
    )
    drift = {}
    for th in THETAS:
        drift[f"{th:g}"] = dict(linear=m.silent_synapse_drift(R["lin_E12"], th).tolist(),
                                rect=m.silent_synapse_drift(R["rect_E12"], th).tolist(),
                                phi_onset_deg=(float(np.degrees(np.arcsin(4 * th) / 2)) if 0 < th < 0.25 else None))
    meta = dict(
        script="hebb/beyond/synapse.py",
        description="Four-point ensemble with second moment I for every rotation phi: linear readouts have "
                    "E[u1 u2] = 0 for all phi, hard-rectified readouts have E[u1 u2] = sin(2 phi)/4 "
                    "(0 <= phi < 90 deg, period 90 deg) and E[u_i^2] = 1/2 for every phi. Exact enumeration.",
        config=dict(radius="sqrt 2", n_points=4, spacing_deg=90, phi_deg_step=0.5, thetas=THETAS,
                    rule="essay: dw/dt = [E(u_i u_j) - theta]_+ - lambda w, evaluated at w = 0"),
        seeds="none (exact enumeration over the four equiprobable points)",
        fields=dict(
            phi_deg="rotation of the four points (degrees)",
            C_dev="max |E[g g^T] - I| per phi (enumeration; rounding level)",
            lin_E11="linear readout E[u1^2] = E[g1^2]", lin_E22="linear E[u2^2]", lin_E12="linear E[u1 u2]",
            rect_E11="rectified E[[g1]_+^2]", rect_E22="rectified E[[g2]_+^2]", rect_E12="rectified E[[g1]_+ [g2]_+]",
            rect_m1="rectified E[[g1]_+]", rect_m2="rectified E[[g2]_+]",
            rect_cov12="rectified centred covariance E[u1 u2] - E[u1] E[u2] (for reference; the rule uses the "
                       "uncentred moment)",
            closed_E12="closed form sin(2 (phi mod 90))/4", closed_E11="closed form 1/2",
            closed_m="closed form (cos phi + sin phi)/(2 sqrt 2), phi mod 90",
            drift="per theta: initial growth [E(u1 u2) - theta]_+ of a silent synapse for the linear and "
                  "rectified readouts, per phi; phi_onset_deg = asin(4 theta)/2, the smallest phi with "
                  "positive rectified drift (for 0 < theta < 1/4)",
            checks="maximum deviations of enumeration from closed forms and identities"),
    )
    dump("synapse", meta, dict(phi_deg=PHI_DEG, **{k: v for k, v in R.items()}, drift=drift, checks=checks))
    for k, v in checks.items():
        print(f"  {k}: {v:.3g}")


if __name__ == "__main__":
    main()
