"""site/data/presets.json and fixtures: consistency, reproducibility from the nmf package, and the
validation claims the manifest makes (MATH.md section 9)."""
import json
from pathlib import Path

import numpy as np
import pytest

from nmf import circuit as c, data, manifest, presets, prng

SITE = Path(__file__).resolve().parents[1] / "site" / "data"
MANIFEST = json.loads((SITE / "presets.json").read_text())
STATES = {s["id"]: s for s in MANIFEST["states"]}


def test_every_state_is_validated_with_fixture():
    assert set(STATES) == {s["id"] for s in presets.STATES}
    for sid, s in STATES.items():
        assert s["status"] in ("live", "replay"), sid
        assert (SITE / s["fixture"]).exists()
        if s["status"] == "replay":
            assert (SITE / s["replay"]).exists()
        for name in ("J", "steps_to_1e-04"):
            assert name in s["expected"], (sid, name)


def test_live_states_meet_their_budget():
    """[9] live: every validation seed reached learn_res < 1e-4 within the live budget."""
    for sid, s in STATES.items():
        if s["status"] != "live":
            continue
        st = s["expected"]["steps_to_1e-04"]["all"]
        assert min(st) >= 0 and max(st) <= manifest.LIVE_BUDGET, sid


def test_hero_grid_covers_every_combination():
    g = MANIFEST["hero_grid"]
    assert len(g) == 3 * 4 * 3
    for cell in g:
        assert (cell["state"] in STATES) or cell["reason"]


@pytest.mark.parametrize("sid", ["ring.shifted.nonneg.decay", "ring.geometric.signed.decay", "gauss.signed.p1_5",
                                 "rotation.predictive.nonneg.decay"])
def test_fixture_reproduces(sid):
    """The fixture's init and first checkpoints regenerate from the package (seed 0)."""
    fx = json.loads((SITE / STATES[sid]["fixture"]).read_text())
    st = presets.STATE_BY_ID[sid]
    X = presets.load_dataset(st["dataset"])["X"]
    s0 = presets.initial_state(st, 0, X)
    assert np.allclose(s0.W, fx["init"]["W"], rtol=1e-9, atol=1e-12)
    out = presets.run_batch_state(st, 0, keep_checkpoints=True, n_steps=100)
    for n in ("1", "10", "100"):
        ref = fx["batch"]["checkpoints"][n]
        got = out["checkpoints"][int(n)]
        for key in ("W", "M", "theta"):
            assert np.allclose(got[key], ref[key], rtol=1e-8, atol=1e-11), (sid, n, key)


def test_dataset_fixtures_regenerate():
    for name, d in MANIFEST["datasets"].items():
        fx = json.loads((SITE / d["fixture"]).read_text())
        X = presets.load_dataset(name)["X"]
        assert np.allclose(np.array(fx["X"]), X, rtol=1e-10, atol=1e-13), name


def test_prng_fixture():
    fx = json.loads((SITE / "fixtures" / "prng.json").read_text())
    for key, vals in fx["uint32"].items():
        seed, stream = map(int, key.split(","))
        r = prng.Rng(seed, stream)
        assert [r.uint32() for _ in range(5)] == vals
    for key, vals in fx["permutation"].items():
        seed, stream = map(int, key.split(","))
        assert prng.Rng(seed, stream).permutation(10).tolist() == vals


def test_inference_fixture():
    fx = json.loads((SITE / "fixtures" / "inference.json").read_text())
    for case in fx:
        spec = c.Spec(psi=case["psi"], lam=case["lam"])
        Y, info = c.solve_activity(np.array(case["M"]), np.array(case["U"]), spec, tol=1e-13)
        assert np.abs(Y - np.array(case["Y"])).max() < 1e-10
        assert info["residual"] < 1e-12


def test_validation_facts():
    """[4.3] [4.4] [6.2] headline numbers quoted in MATH.md, read back from the manifest."""
    ex = lambda sid, k: STATES[sid]["expected"][k]  # noqa: E731
    # tiling: 7 live, evenly spaced, unimodal, narrower with the shift
    for sid in ("ring.geometric.nonneg.decay", "ring.shifted.nonneg.decay"):
        assert ex(sid, "n_live")["min"] == 7 and ex(sid, "spacing_cv")["max"] < 0.01
        assert ex(sid, "major_lobes_max")["max"] == 1
    assert ex("ring.geometric.nonneg.decay", "width_median")["min"] > 240
    assert ex("ring.shifted.nonneg.decay", "width_median")["max"] < 125
    assert ex("ring.shifted.nonneg_l1.decay", "width_median")["max"] < ex("ring.shifted.nonneg.decay", "width_median")["min"]
    assert ex("ring.geometric.nonneg_l1.decay", "width_median")["max"] < 160
    # predictive beats both controls
    assert ex("rotation.predictive.nonneg.decay", "phase_lock_mean")["min"] > 0.85
    assert ex("rotation.increments.nonneg.decay", "phase_lock_mean")["max"] < 0.1
    assert ex("rotation.shuffled.nonneg.decay", "phase_lock_mean")["max"] < 0.7
    # the deliberately unstable state does not converge
    assert all(r != "converged" for r in ex("gauss.signed.whiten_rho1", "reasons"))
    # p-family spectrum
    for p in (1.0, 1.5, 2.0, 3.0):
        sid = f"gauss.signed.p{str(p).replace('.', '_')}"
        th = STATES[sid]["theory"]
        for spec_run in ex(sid, "spectrum")["all"]:
            assert np.allclose(spec_run, th["output_variance"], rtol=1e-6)
