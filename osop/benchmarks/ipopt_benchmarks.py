# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Benchmarks of gradient-based topology optimization with IPOPT (osop.opt.gradient).
They are skipped when IPOPT (cyipopt) is not installed."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from .. import viz
from ..opt.frequency import FrequencyOptions, run_frequency
from ..opt.gradient import NLPOptions, ipopt_available, nlp_gradient_check, run_nlp_topology
from ..opt.stress import StressModel
from ..opt.topology import SIMPOptions, run_simp
from .advanced_benchmarks import _out, clamped_beam_problem, lbracket_problem
from .opt_benchmarks import mbb_problem
from .registry import benchmark

SKIP = {"metrics": {}, "criterion": "IPOPT (cyipopt) not installed", "passed": None, "skipped": True}


def _n_iter(r):
    return sum(1 for h in r.history if "iter" in h)


@benchmark("opt_ipopt_mbb", group="OPT", description=(
    "MBB beam 60 x 20, V = 0.5: minimum compliance with IPOPT (interior point, L-BFGS Hessian) against "
    "SIMP-OC on the same problem; NLP gradients (objective and constraints) against finite differences."))
def ipopt_mbb(level: str = "full", outdir=None):
    if not ipopt_available():
        return SKIP
    nx, ny = (60, 20) if level == "full" else (30, 10)
    prob = mbb_problem(nx, ny)
    rmin = 0.025 * nx
    roc = run_simp(prob, SIMPOptions(volfrac=0.5, rmin=rmin, max_iter=300))
    o = NLPOptions(objective="compliance", constraints=[{"type": "volume", "limit": 0.5}], rmin=rmin)
    r = run_nlp_topology(prob, o)
    x = np.random.default_rng(0).uniform(0.3, 0.8, prob.mesh.n_elements)
    err = nlp_gradient_check(prob, o, x)
    rel = r.objective_value / roc.compliance - 1
    path = _out(outdir, "ipopt_mbb.png")
    if path:
        fig, axs = plt.subplots(2, 1, figsize=(8, 5.6))
        viz.plot_density(prob.mesh, roc.xphys, ax=axs[0], title=f"SIMP-OC: c = {roc.compliance:.2f}, "
                                                                  f"{len(roc.history)} iterations")
        viz.plot_density(prob.mesh, r.xphys, ax=axs[1], title=f"IPOPT: c = {r.objective_value:.2f}, "
                                                                f"{_n_iter(r)} iterations")
        viz.save(fig, path)
    tol = 0.02 if level == "full" else 0.08     # on the coarse quick mesh the two find different local optima
    ok = abs(rel) < tol and abs(r.responses["volume_fraction"] - 0.5) < 1e-3 and err < 1e-4
    return {"metrics": {"compliance_oc": roc.compliance, "compliance_ipopt": r.objective_value,
                        "relative_difference": float(rel), "iterations_oc": len(roc.history),
                        "iterations_ipopt": _n_iter(r), "volume_fraction": r.responses["volume_fraction"],
                        "converged": r.converged, "gradient_fd_error": err, "runtime_s": r.runtime_s},
            "figures": [path] if path else [], "passed": bool(ok),
            "criterion": "IPOPT compliance within 2% (quick mesh 8%) of SIMP-OC; volume exact; NLP gradient FD "
                         "error < 1e-4"}


@benchmark("opt_ipopt_stress_lbracket", group="OPT", description=(
    "Hard stress constraints with IPOPT on the L-bracket (load on a solid pad): (a) minimum compliance at "
    "V <= 0.5 (Heaviside projection); (b) the same with max von Mises <= 60 (p-norm with adaptive normalisation, Heaviside "
    "projection); (c) minimum volume with max von Mises <= 60 (projection, move limit 0.2). NLP gradients against finite differences."))
def ipopt_stress_lbracket(level: str = "full", outdir=None):
    if not ipopt_available():
        return SKIP
    h = 2.5 if level == "full" else 4.0
    prob = lbracket_problem(h)
    lim = 60.0
    common = dict(rmin=2 * h, outer=6)
    oa = NLPOptions(objective="compliance", constraints=[{"type": "volume", "limit": 0.5}], projection=True,
                    beta_max=8, **common)
    ob = NLPOptions(objective="compliance", constraints=[{"type": "volume", "limit": 0.5},
                                                         {"type": "stress", "limit": lim}],
                    projection=True, beta_max=8, **common)
    oc = NLPOptions(objective="volume", constraints=[{"type": "stress", "limit": lim}], x0=1.0, projection=True,
                    beta_max=8, rmin=2 * h)
    ra, rb, rc = (run_nlp_topology(prob, o) for o in (oa, ob, oc))
    # max von Mises of the reference design (relaxed stresses, as in the constraint)
    vm_a = float(StressModel(prob, 3.0, 0.5, 8.0, Emin=1e-9).evaluate(ra.xphys, gradient=False)["sigma"][0].max())
    x = np.random.default_rng(0).uniform(0.3, 0.9, prob.mesh.n_elements)
    err = max(nlp_gradient_check(prob, ob, x), nlp_gradient_check(prob, oc, x))
    path = _out(outdir, "ipopt_stress_lbracket.png")
    if path:
        fig, axs = plt.subplots(1, 3, figsize=(13, 4.4))
        viz.plot_density(prob.mesh, ra.xphys, ax=axs[0], title=f"(a) min c, V 0.5: c = {ra.objective_value:.3g}, "
                                                               f"max vM = {vm_a:.3g}")
        viz.plot_density(prob.mesh, rb.xphys, ax=axs[1], title=f"(b) + vM <= {lim:g}: c = {rb.objective_value:.3g}, "
                                                               f"max vM = {rb.responses['max_von_mises']:.3g}")
        viz.plot_density(prob.mesh, rc.xphys, ax=axs[2], title=f"(c) min V, vM <= {lim:g}: V = "
                                                               f"{rc.objective_value:.3f}, max vM = "
                                                               f"{rc.responses['max_von_mises']:.3g}")
        viz.save(fig, path)
    ok = (vm_a > 1.1 * lim and rb.feasible and rc.feasible and rb.objective_value < 1.15 * ra.objective_value
          and err < 1e-4)
    return {"metrics": {"a_compliance": ra.objective_value, "a_max_von_mises": float(vm_a),
                        "b_compliance": rb.objective_value, "b_max_von_mises": rb.responses["max_von_mises"],
                        "b_volume_fraction": rb.responses["volume_fraction"], "b_grayness": rb.grayness,
                        "c_volume_fraction": rc.objective_value, "c_max_von_mises": rc.responses["max_von_mises"],
                        "c_grayness": rc.grayness, "stress_limit": lim,
                        "iterations": [_n_iter(ra), _n_iter(rb), _n_iter(rc)], "gradient_fd_error": err,
                        "n_elements": int(prob.mesh.n_elements)},
            "figures": [path] if path else [], "passed": bool(ok),
            "criterion": "the unconstrained design violates the limit by > 10%; designs (b) and (c) satisfy "
                         "max von Mises <= limit (5% tolerance of the p-norm estimate); (b) costs < 15% "
                         "compliance; NLP gradient FD error < 1e-4"}


@benchmark("opt_ipopt_frequency_beam", group="OPT", description=(
    "Clamped-clamped beam 8 x 1, V = 0.5: maximum fundamental eigenfrequency with the bound formulation "
    "(max beta, beta <= lambda_i) solved by IPOPT, against the SIMP-OC result on the same mesh; "
    "NLP gradients against finite differences."))
def ipopt_frequency_beam(level: str = "full", outdir=None):
    if not ipopt_available():
        return SKIP
    nx = 80 if level == "full" else 40
    prob, h = clamped_beam_problem(nx)
    roc = run_frequency(prob, FrequencyOptions(volfrac=0.5, rmin=3 * h, projection=True, max_iter=300))
    o = NLPOptions(objective="frequency", constraints=[{"type": "volume", "limit": 0.5}], rmin=3 * h,
                   projection=True, beta_max=8)
    r = run_nlp_topology(prob, o)
    x = np.random.default_rng(0).uniform(0.3, 0.9, prob.mesh.n_elements)
    err = nlp_gradient_check(prob, o, x)
    ratio = r.objective_value / roc.omega
    path = _out(outdir, "ipopt_frequency_beam.png")
    if path:
        fig, axs = plt.subplots(2, 1, figsize=(9, 4.6))
        viz.plot_density(prob.mesh, roc.xphys, ax=axs[0], title=f"SIMP-OC: omega1 = {roc.omega:.4g}, "
                                                                  f"grayness {roc.grayness:.2f}")
        viz.plot_density(prob.mesh, r.xphys, ax=axs[1], title=f"IPOPT (bound formulation): omega1 = "
                                                                f"{r.objective_value:.4g}, grayness {r.grayness:.2f}")
        viz.save(fig, path)
    ok = ratio > 0.95 and abs(r.responses["volume_fraction"] - 0.5) < 2e-3 and err < 1e-4
    return {"metrics": {"omega1_oc": roc.omega, "omega1_ipopt": r.objective_value, "ratio": float(ratio),
                        "frequencies_ipopt": r.responses["frequencies"], "grayness_oc": roc.grayness,
                        "grayness_ipopt": r.grayness, "iterations_ipopt": _n_iter(r),
                        "volume_fraction": r.responses["volume_fraction"], "gradient_fd_error": err},
            "figures": [path] if path else [], "passed": bool(ok),
            "criterion": "IPOPT omega1 at least 95% of SIMP-OC on the same mesh; volume 0.5; NLP gradient "
                         "FD error < 1e-4"}
