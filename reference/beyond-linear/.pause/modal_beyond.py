"""Run the beyond pilot scripts on a Modal CPU container (the VPS agent cgroup is memory-throttled).
Same numpy/scipy versions as uv.lock. Returns logs and site/data/beyond as a tarball.

    modal run --detach modal_beyond.py --steps tests,population,support,circuit,density --tag full1
"""
import io
import json
import pathlib
import tarfile

import modal

W = pathlib.Path("/data/code/HebbianHarmonics-beyond")
OUT = pathlib.Path(__file__).resolve().parent / "modal_out"

image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("numpy==2.5.5", "scipy==1.18.1", "pytest")
         .add_local_dir(W / "hebb", "/w/hebb", ignore=["**/__pycache__/**", "**/*.pyc"])
         .add_local_file(W / "tests" / "test_beyond_model.py", "/w/tests/test_beyond_model.py")
         .add_local_dir(W / "site" / "data" / "beyond", "/w/site/data/beyond"))
app = modal.App("beyond-pilot", image=image)
vol = modal.Volume.from_name("beyond-pilot", create_if_missing=True)


@app.function(cpu=4.0, memory=4096, timeout=3000, volumes={"/out": vol})
def run(steps, git_base, tag):
    import os
    import subprocess
    import time
    os.chdir("/w")
    env = dict(os.environ, BEYOND_GIT_BASE=git_base, PYTHONPATH="/w")
    logs = {}
    for s in steps:
        t = time.time()
        cmd = (["python", "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_beyond_model.py"] if s == "tests"
               else ["python", "-m", f"hebb.beyond.{s}"])
        p = subprocess.run(cmd, capture_output=True, text=True, env=env)
        logs[s] = dict(rc=p.returncode, secs=round(time.time() - t, 1), out=p.stdout[-60000:], err=p.stderr[-8000:])
    import shutil
    d = f"/out/{tag}"
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    shutil.copytree("site/data/beyond", f"{d}/beyond")
    for k, v in logs.items():
        with open(f"{d}/{k}.log", "w") as fh:
            fh.write(f"rc={v['rc']} secs={v['secs']}\n{v['out']}\n--- stderr ---\n{v['err']}")
    with open(f"{d}/DONE", "w") as fh:
        fh.write(json.dumps({k: [v["rc"], v["secs"]] for k, v in logs.items()}))
    vol.commit()
    return {k: [v["rc"], v["secs"]] for k, v in logs.items()}


@app.local_entrypoint()
def main(steps: str = "tests", tag: str = "run"):
    """Use with `modal run --detach`: spawns the run and exits; fetch with
    `modal volume get beyond-pilot <tag> <dir>` once <tag>/DONE exists."""
    call = run.spawn(steps.split(","), "f787d94", tag)
    print("spawned", call.object_id)
