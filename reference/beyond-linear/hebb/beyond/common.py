"""Shared helpers for the pilot scripts: JSON output (config, seeds and a description of every field,
rounded to 4 significant digits, as in hebb/onsite_analysis.py::dump) and a process pool."""
import json
import pathlib
import subprocess

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "site" / "data" / "beyond"
SIG = 4


def _round(x, sig=SIG):
    if isinstance(x, dict):
        return {str(k): _round(v, sig) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_round(v, sig) for v in x]
    if isinstance(x, np.ndarray):
        return _round(x.tolist(), sig)
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        if not np.isfinite(x):
            return None if np.isnan(x) else ("inf" if x > 0 else "-inf")
        if x == 0:
            return 0.0
        return float(f"{x:.{sig}g}")
    return x


def git_rev():
    """Short HEAD of the checkout (or $BEYOND_GIT_BASE when run from a copy without .git, e.g. on Modal)."""
    import os
    if os.environ.get("BEYOND_GIT_BASE"):
        return os.environ["BEYOND_GIT_BASE"]
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True).stdout.strip()
    except Exception:
        return ""


def dump(name, meta, data, sig=SIG):
    """Write site/data/beyond/<name>.json = {meta, ...data}. meta must hold script, description,
    config, seeds and fields (name -> description with units)."""
    for k in ("script", "description", "config", "seeds", "fields"):
        assert k in meta, f"meta lacks {k}"
    OUT.mkdir(parents=True, exist_ok=True)
    meta = dict(meta)
    meta.setdefault("git_base", git_rev())
    meta.setdefault("rounding", f"{sig} significant digits")
    obj = dict(meta=meta, **data)
    path = OUT / f"{name}.json"
    path.write_text(json.dumps(_round(obj, sig), separators=(",", ":")))
    kb = path.stat().st_size / 1024
    print(f"wrote {path.relative_to(ROOT)} ({kb:.0f} kB)")
    return path


def pool_map(fn, items, procs=4):
    """Parallel map over independent runs (BLAS pinned to one thread by hebb.beyond)."""
    if procs <= 1:
        return [fn(x) for x in items]
    import multiprocessing as mp
    with mp.get_context("fork").Pool(procs) as p:
        return p.map(fn, items, chunksize=1)
