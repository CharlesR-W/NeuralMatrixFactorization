"""Readouts of learned responses used by the tests, the lab scripts and the preset manifest.

Conventions (fixed; the JS engine must use the same):
    live unit        max_t |Y[a, t]| > LIVE_REL * max_{a,t} |Y|
    support          {t : |Y[a, t]| > SUPPORT_REL * max_t |Y[a, t]|}
    support width    (number of support samples) * 360 / T   (degrees)
    lobes            number of circular runs of the support (with sign, for signed fields)
    major lobes      the same with the threshold LOBE_REL * max_t |Y[a, t]| (ignores tiny ripples)
    centre           response-weighted circular mean arg sum_t |Y[a,t]| e^{i theta_t} (live units)
    spacing CV       std / mean of the circular gaps between sorted centres of live units
    coverage         fraction of stimuli at which some live unit has |y| > COVER_REL * max |Y|
"""
import numpy as np

LIVE_REL = 1e-3
SUPPORT_REL = 1e-6
COVER_REL = 0.01
LOBE_REL = 0.05


def _runs(mask):
    """Number of circular runs of True in a boolean vector."""
    if mask.all():
        return 1
    if not mask.any():
        return 0
    m = mask.astype(int)
    starts = np.sum((m == 1) & (np.roll(m, 1) == 0))
    return int(starts)


def field_stats(Y, theta):
    k, T = Y.shape
    A = np.abs(Y)
    amax = A.max() if A.size else 0.0
    live = A.max(1) > LIVE_REL * amax
    z = A @ np.exp(1j * theta)
    centre = np.mod(np.angle(z), 2 * np.pi)
    resultant = np.abs(z) / np.maximum(A.sum(1), 1e-300)
    peak = theta[np.argmax(A, axis=1)]
    width = np.zeros(k)
    lobes = np.zeros(k, dtype=int)
    major = np.zeros(k, dtype=int)
    for a in range(k):
        if not live[a]:
            continue
        thr = SUPPORT_REL * A[a].max()
        pos = Y[a] > thr
        neg = Y[a] < -thr
        width[a] = (pos | neg).sum() * 360.0 / T
        lobes[a] = _runs(pos) + _runs(neg)
        big = LOBE_REL * A[a].max()
        major[a] = _runs(Y[a] > big) + _runs(Y[a] < -big)
    cl = np.sort(centre[live])
    if len(cl) >= 2:
        gaps = np.diff(np.r_[cl, cl[0] + 2 * np.pi])
        cv = float(gaps.std() / gaps.mean())
    else:
        cv = float("nan")
    cover = float((A[live].max(0) > COVER_REL * amax).mean()) if live.any() else 0.0
    frac_neg = float((Y < -SUPPORT_REL * amax).sum() / max((A > SUPPORT_REL * amax).sum(), 1))
    return dict(live=live, n_live=int(live.sum()), centre=centre, resultant=resultant, peak=peak,
                width=width, lobes=lobes, major_lobes=major, spacing_cv=cv, coverage=cover, frac_negative=frac_neg)


def subspace_error(F, Vk):
    """|P_F - P_V|_F / sqrt(2): 0 when the rows of F span the columns of Vk; sin of the largest
    principal angle is bounded by this."""
    Q, _ = np.linalg.qr(F.T)
    return float(np.linalg.norm(Q @ Q.T - Vk @ Vk.T) / np.sqrt(2))


def output_spectrum(Y):
    T = Y.shape[1]
    return np.sort(np.linalg.eigvalsh(Y @ Y.T / T))[::-1]


def phase_lock(Y, phase):
    """Per unit |sum_t y_t e^{i phase_t}| / sum_t y_t (nonneg Y): 1 = responds at a single phase."""
    z = Y @ np.exp(1j * phase)
    return np.abs(z) / np.maximum(Y.sum(1), 1e-300)


def phase_decode_error(Y, phase):
    """Mean absolute error (degrees) of a population-vector phase estimate that uses each unit's
    own response-weighted centre; computed over samples with some activity. Chance is 90."""
    cen = np.angle(Y @ np.exp(1j * phase))
    est = np.angle((Y * np.exp(1j * cen)[:, None]).sum(0))
    ok = Y.sum(0) > 0
    err = np.degrees(np.abs(np.angle(np.exp(1j * (est[ok] - phase[ok])))))
    return float(err.mean()) if ok.any() else 90.0, float(ok.mean())


def phase_r2(Y, phase):
    """Fraction of each unit's response variance explained by a least-squares fit a + b cos(phase) +
    c sin(phase) (for signed units, whose |y| has no single preferred phase)."""
    A = np.stack([np.ones_like(phase), np.cos(phase), np.sin(phase)], 1)
    coef, *_ = np.linalg.lstsq(A, Y.T, rcond=None)
    res = Y.T - A @ coef
    var = Y.var(1)
    return 1 - res.var(0) / np.maximum(var, 1e-300)
