# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""OSOP Benchmark Hub: FEM verification, optimisation and adaptive-mesh benchmarks."""
from .registry import REGISTRY, benchmark, provenance  # noqa: F401
from . import fem_benchmarks  # noqa: F401,E402  (registers benchmarks)


def load_all():
    from . import (advanced_benchmarks, export_benchmarks, ipopt_benchmarks, mma_benchmarks,  # noqa: F401
                   opt_benchmarks, opt_extended_benchmarks, physics_benchmarks)
    return REGISTRY
