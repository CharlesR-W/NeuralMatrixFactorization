"""Pilot for the page "Beyond linear neurons" (see docs/findings_beyond.md).

Pin BLAS to one thread before numpy loads: the scripts parallelise over independent runs instead."""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
