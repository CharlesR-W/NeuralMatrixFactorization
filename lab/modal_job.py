"""Fan lab jobs out on Modal CPU containers (adapted from the modal skill's template).

    uv run python lab/modal_job.py deploy                 # once per code change
    uv run python lab/modal_job.py launch cfg.json        # spawn coordinator, save $NMF_LAB_SCRATCH/runs/<id>.json
    uv run python lab/modal_job.py status <id>
    uv run python lab/modal_job.py fetch <id> out_dir     # parts -> out_dir/<id>/

cfg.json: {"units": [ {job cfg}, ... ]}; each unit is passed to lab.jobs.run and must carry a
unique "name".
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import modal

APP_NAME = "crw-nmf-lab"
TIMEOUT_S = 60 * 60
MAX_CONCURRENCY = 100
ROOT = Path(__file__).resolve().parents[1]
IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy==2.5.5", "scipy==1.18.1")
    .add_local_python_source("nmf", "lab")
)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(f"{APP_NAME}-results", create_if_missing=True)
RESULTS = "/results"


@app.function(image=IMAGE, cpu=1.0, memory=1024, timeout=TIMEOUT_S, volumes={RESULTS: vol},
              max_containers=MAX_CONCURRENCY)
def run_unit(run_id: str, unit: dict) -> str:
    from lab import jobs
    t0 = time.time()
    result = jobs.run(unit)
    part = Path(RESULTS) / run_id / f"{unit['name']}.json"
    part.parent.mkdir(parents=True, exist_ok=True)
    part.write_text(json.dumps({"unit": unit, "result": result, "seconds": time.time() - t0}))
    vol.commit()
    return str(part)


@app.function(image=IMAGE, timeout=24 * 60 * 60, volumes={RESULTS: vol})
def coordinator(run_id: str, cfg: dict) -> dict:
    units = cfg["units"]
    done, failed = [], []
    for unit, res in zip(units, run_unit.map([run_id] * len(units), units, return_exceptions=True)):
        (failed if isinstance(res, Exception) else done).append(
            {"unit": unit["name"], "error": repr(res)} if isinstance(res, Exception) else res)
    manifest = {"run_id": run_id, "n_units": len(units), "done": done, "failed": failed}
    p = Path(RESULTS) / run_id / "MANIFEST.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(manifest, indent=1))
    vol.commit()
    return manifest


def _runs_dir() -> Path:
    import os
    d = Path(os.environ.get("NMF_LAB_SCRATCH", "/data/scratch_nmf")) / "runs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def cmd_deploy():
    import subprocess
    subprocess.run([sys.executable, "-m", "modal", "deploy", __file__], check=True, cwd=ROOT)


def cmd_launch(cfg_path: str, tag: str = ""):
    cfg = json.loads(Path(cfg_path).read_text())
    run_id = time.strftime("%Y%m%d-%H%M%S") + (f"-{tag}" if tag else "")
    fn = modal.Function.from_name(APP_NAME, "coordinator")
    call = fn.spawn(run_id, cfg)
    rec = {"run_id": run_id, "call_id": call.object_id, "cfg": str(cfg_path),
           "n_units": len(cfg["units"]), "launched": time.ctime()}
    (_runs_dir() / f"{run_id}.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))


def cmd_status(run_id: str):
    rec = json.loads((_runs_dir() / f"{run_id}.json").read_text())
    call = modal.FunctionCall.from_id(rec["call_id"])
    try:
        manifest = call.get(timeout=0)
    except TimeoutError:
        try:
            n = sum(1 for e in vol.listdir(f"/{run_id}", recursive=True)
                    if e.path.endswith(".json") and not e.path.endswith("MANIFEST.json"))
        except Exception:
            n = 0
        print(f"running: {n}/{rec['n_units']} parts written")
        return
    except Exception as error:
        print(f"coordinator FAILED: {error!r}")
        return
    print(f"finished: {len(manifest['done'])} done, {len(manifest['failed'])} failed")
    for f in manifest["failed"]:
        print("  FAILED", f)


def cmd_fetch(run_id: str, out: str):
    dest = Path(out) / run_id
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    for e in vol.listdir(f"/{run_id}", recursive=True):
        if e.type != modal.volume.FileEntryType.FILE:
            continue
        target = dest / Path(e.path).relative_to(run_id)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"".join(vol.read_file(e.path)))
        n += 1
    print(f"fetched {n} files to {dest}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a or a[0] == "deploy":
        cmd_deploy()
    elif a[0] == "launch":
        cmd_launch(a[1], a[2] if len(a) > 2 else "")
    elif a[0] == "status":
        cmd_status(a[1])
    elif a[0] == "fetch":
        cmd_fetch(a[1], a[2] if len(a) > 2 else "/data/scratch_nmf/out")
    else:
        sys.exit(__doc__)
