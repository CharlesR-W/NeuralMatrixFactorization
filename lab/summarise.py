"""Compact summaries of fetched Modal runs, written to lab/results/ (the raw parts stay outside the
repository, in $NMF_LAB_SCRATCH/out/<run_id>/).

    uv run python lab/summarise.py <run_dir> <out_name> [name_prefix ...]

Units whose names differ only in a trailing -s<seed> / -sh<shuffle seed> are grouped; each group
records the config (minus the seed), and per seed: stop reason, steps to learn_res 1e-4 / 1e-6,
final objective J, final learning residual, and the field / phase / spectrum readouts.
"""
import collections
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _rec(r):
    out = dict(reason=r.get("reason"), J=r.get("J"), learn_res=r.get("learn_res"), gram_err=r.get("gram_err"))
    if "hits" in r:
        out["steps_to_1e-04"] = r["hits"].get("1e-04")
        out["steps_to_1e-06"] = r["hits"].get("1e-06")
    f = r.get("fields")
    if f:
        out.update(n_live=f["n_live"], spacing_cv=f["spacing_cv"],
                   width_median=sorted(f["width"])[len(f["width"]) // 2],
                   major_lobes_max=max(f.get("major_lobes", f["lobes"])), frac_negative=f["frac_negative"])
    if "phase_lock" in r:
        out["phase_lock_mean"] = sum(r["phase_lock"]) / len(r["phase_lock"])
        out["decode_err_deg"] = r.get("decode_err_deg")
    if r.get("cfg", {}).get("psi") == "signed" and "spectrum" in r:
        out["spectrum"] = r["spectrum"]
    if "dormant" in r:
        out["dormant"] = r["dormant"]
    return out


def summarise(run_dir, prefixes=()):
    groups = collections.defaultdict(list)
    cfgs = {}
    for f in sorted(Path(run_dir).glob("*.json")):
        if f.name == "MANIFEST.json":
            continue
        j = json.loads(f.read_text())
        name = j["unit"]["name"]
        if prefixes and not any(name.startswith(p) for p in prefixes):
            continue
        key = re.sub(r"-(sh|s)\d+$", "", name)
        cfg = {k: v for k, v in j["unit"].items() if k not in ("name", "seed")}
        cfgs[key] = cfg
        groups[key].append(dict(seed=j["unit"].get("seed"), **_rec(j["result"])))
    return {k: dict(cfg=cfgs[k], runs=v) for k, v in sorted(groups.items())}


if __name__ == "__main__":
    run_dir, out_name, *prefixes = sys.argv[1:]
    res = dict(run_id=Path(run_dir).name, groups=summarise(run_dir, prefixes))
    out = ROOT / "lab" / "results" / f"{out_name}.json"
    out.write_text(json.dumps(res, indent=0))
    print(out, len(res["groups"]))
