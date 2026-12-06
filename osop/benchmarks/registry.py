# Copyright (c) 2026 Dr. D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Benchmark Hub registry with reproducibility records."""
from __future__ import annotations

import inspect
import os
import platform
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

REGISTRY: dict[str, "Benchmark"] = {}


@dataclass
class Benchmark:
    name: str
    group: str
    description: str
    fn: Callable

    def run(self, level: str = "full", seed: int = 0, outdir: str | None = None) -> dict:
        np.random.seed(seed)
        t0 = time.perf_counter()
        kwargs = {"level": level}
        if outdir is not None and "outdir" in inspect.signature(self.fn).parameters:
            kwargs["outdir"] = outdir
        res = self.fn(**kwargs)
        res = dict(res)
        res.update({
            "name": self.name, "group": self.group, "description": self.description,
            "runtime_s": round(time.perf_counter() - t0, 3),
            "provenance": provenance(seed=seed, level=level),
        })
        return res


def benchmark(name: str, group: str, description: str):
    def deco(fn):
        REGISTRY[name] = Benchmark(name, group, description, fn)
        return fn
    return deco


def provenance(**params) -> dict:
    import gmsh
    import scipy

    from .. import __author__, __copyright__, __version__
    rec = {
        "osop_version": __version__,
        "software_author": __author__,
        "copyright": __copyright__,
        "license": "MIT",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "gmsh": gmsh.__version__,
        "platform": platform.platform(),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "params": params,
    }
    try:
        import subprocess
        here = os.path.dirname(__file__)
        rec["git_commit"] = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=here,
                                           capture_output=True, text=True).stdout.strip() or None
    except Exception:  # pragma: no cover
        rec["git_commit"] = None
    return rec
