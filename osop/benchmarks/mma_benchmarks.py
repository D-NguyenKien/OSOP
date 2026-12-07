# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Benchmarks of the Method of Moving Asymptotes (osop.opt.mma): Svanberg's test problems,
and MMA / GCMMA against IPOPT and the Optimality Criteria on OSOP's topology problems."""
from __future__ import annotations

import time

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

from .. import viz
from ..opt.frequency import FrequencyOptions, run_frequency
from ..opt.gradient import NLPOptions, ipopt_available, run_nlp_topology
from ..opt.mma import mma_minimize
from ..opt.topology import SIMPOptions, run_simp
from .advanced_benchmarks import _out, clamped_beam_problem, lbracket_problem
from .opt_benchmarks import mbb_problem
from .registry import benchmark

SOLVER_COLORS = {"OC": "#9c9c9c", "MMA": "#257de0", "GCMMA": "#00b894", "IPOPT": "#f47230"}


@benchmark("opt_mma_svanberg", group="OPT", description=(
    "MMA and GCMMA on test problems of Svanberg: the five-segment cantilever (minimum weight with a "
    "deflection constraint, analytic optimum x_j ~ C_j^(1/4)) and the toy problem with two nonconvex "
    "constraints (against SciPy SLSQP)."))
def mma_svanberg(level: str = "full", outdir=None):
    cc = np.array([61.0, 37.0, 19.0, 7.0, 1.0])

    def cantilever(x):
        return 0.0624 * x.sum(), np.full(5, 0.0624), np.array([(cc / x ** 3).sum() - 1]), (-3 * cc / x ** 4)[None]

    def toy(x):
        f = np.array([((x - [5, 2, 1]) ** 2).sum() - 9, ((x - [3, 4, 3]) ** 2).sum() - 9])
        return (x ** 2).sum(), 2 * x, f, np.array([2 * (x - [5, 2, 1]), 2 * (x - [3, 4, 3])])

    x_opt = cc ** 0.25 * (cc ** 0.25).sum() ** (1 / 3)
    sl = minimize(lambda x: (x ** 2).sum(), [4, 3, 2], method="SLSQP", bounds=[(0, 5)] * 3,
                  constraints=[{"type": "ineq", "fun": lambda x: -toy(x)[2]}], options={"ftol": 1e-14})
    m, ok = {"cantilever_f_exact": float(0.0624 * x_opt.sum()), "toy_f_slsqp": float(sl.fun)}, True
    for name, g in (("mma", False), ("gcmma", True)):
        a = mma_minimize(cantilever, np.full(5, 5.0), np.ones(5), np.full(5, 10.0), 1, gcmma=g, xtol=1e-8,
                         ftol=1e-12)
        b = mma_minimize(toy, np.array([4.0, 3.0, 2.0]), np.zeros(3), np.full(3, 5.0), 2, gcmma=g, xtol=1e-9,
                         ftol=1e-14)
        ea = float(np.abs(a["x"] / x_opt - 1).max())
        eb = float(np.abs(b["x"] - sl.x).max())
        m.update({f"{name}_cantilever_f": a["f0"], f"{name}_cantilever_x_error": ea,
                  f"{name}_cantilever_iterations": a["iterations"], f"{name}_cantilever_evaluations": a["evaluations"],
                  f"{name}_toy_f": b["f0"], f"{name}_toy_x_error": eb, f"{name}_toy_iterations": b["iterations"],
                  f"{name}_toy_evaluations": b["evaluations"]})
        ok &= ea < 1e-5 and eb < 1e-5 and a["converged"] and b["converged"]
    return {"metrics": m, "figures": [], "passed": bool(ok),
            "criterion": "cantilever: x within 1e-5 (relative) of the analytic optimum; toy problem: x within "
                         "1e-5 of SLSQP; both converged, for MMA and GCMMA"}


def _iters(r):
    return sum(1 for h in r.history if "iter" in h)


@benchmark("opt_mma_comparison", group="OPT", description=(
    "MMA and GCMMA against IPOPT (and SIMP-OC where it applies) on four topology problems: MBB beam "
    "minimum compliance; L-bracket minimum compliance with V <= 0.5 and max von Mises <= 60; L-bracket "
    "minimum volume with max von Mises <= 60; clamped beam maximum fundamental frequency (bound "
    "formulation, V = 0.5). Objective, feasibility, iterations and run time; IPOPT columns are skipped "
    "without cyipopt."))
def mma_comparison(level: str = "full", outdir=None):
    full = level == "full"
    solvers = ["mma", "gcmma"] + (["ipopt"] if ipopt_available() else [])
    nx, ny = (60, 20) if full else (30, 10)
    mbb = mbb_problem(nx, ny)
    rmin_mbb = 0.025 * nx
    h = 4.0
    lb = lbracket_problem(h)
    cases = [("mbb", "MBB beam, min c, V <= 0.5", mbb,
              dict(constraints=[{"type": "volume", "limit": 0.5}], rmin=rmin_mbb), "min")]
    if full:
        beam, hb = clamped_beam_problem(40)
        cases += [
            ("stress_c", "L-bracket, min c, V <= 0.5, vM <= 60", lb,
             dict(objective="compliance", constraints=[{"type": "volume", "limit": 0.5},
                                                       {"type": "stress", "limit": 60.0}],
                  projection=True, beta_max=8, rmin=2 * h, outer=6), "min"),
            ("stress_v", "L-bracket, min V, vM <= 60", lb,
             dict(objective="volume", constraints=[{"type": "stress", "limit": 60.0}], x0=1.0, projection=True,
                  beta_max=8, rmin=2 * h), "min"),
            ("frequency", "Clamped beam, max omega1, V = 0.5", beam,
             dict(objective="frequency", constraints=[{"type": "volume", "limit": 0.5}], rmin=3 * hb,
                  projection=True, beta_max=8), "max")]
    res, metrics = {}, {}
    t = time.perf_counter()
    roc = run_simp(mbb, SIMPOptions(volfrac=0.5, rmin=rmin_mbb, max_iter=300))
    res[("mbb", "oc")] = (roc.compliance, True, len(roc.history), time.perf_counter() - t, roc.xphys, mbb.mesh)
    if full:
        t = time.perf_counter()
        rf = run_frequency(beam, FrequencyOptions(volfrac=0.5, rmin=3 * hb, projection=True, max_iter=300))
        res[("frequency", "oc")] = (rf.omega, True, len(rf.history), time.perf_counter() - t, rf.xphys, beam.mesh)
    for key, _, prob, kw, _ in cases:
        for s in solvers:
            r = run_nlp_topology(prob, NLPOptions(solver=s, **kw))
            res[(key, s)] = (r.objective_value, r.feasible, _iters(r), r.runtime_s, r.xphys, r.mesh)
    ok = True
    for (key, s), (val, feas, it, rt, *_rest) in res.items():
        metrics[f"{key}_{s}"] = {"objective": float(val), "feasible": bool(feas), "iterations": int(it),
                                 "runtime_s": float(rt)}
    for key, _, _, _, sense in cases:
        ref_s = "ipopt" if "ipopt" in solvers else ("oc" if (key, "oc") in res else None)
        for s in ("mma", "gcmma"):
            val, feas = res[(key, s)][:2]
            ok &= feas
            if ref_s is not None:
                ref = res[(key, ref_s)][0]
                rel = val / ref - 1 if sense == "min" else ref / val - 1      # > 0: worse than the reference
                metrics[f"{key}_{s}"][f"worse_than_{ref_s}"] = float(rel)
                ok &= rel < 0.03
    figs = []
    path = _out(outdir, "mma_comparison.png")
    if path:
        cols = ["oc"] + solvers
        fig, axs = plt.subplots(len(cases), len(cols), figsize=(3.6 * len(cols), 2.3 * len(cases)), squeeze=False)
        for i, (key, label, *_r) in enumerate(cases):
            for j, s in enumerate(cols):
                ax = axs[i, j]
                if (key, s) not in res:
                    ax.axis("off")
                    ax.text(0.5, 0.55, label, ha="center", va="center", fontsize=9, transform=ax.transAxes)
                    ax.text(0.5, 0.4, f"({s.upper()} not applicable)", ha="center", va="center", fontsize=8,
                            color="#6b6b6b", transform=ax.transAxes)
                    continue
                val, feas, it, rt, xp, mesh = res[(key, s)]
                viz.plot_density(mesh, xp, ax=ax, title=f"{s.upper()}: {val:.4g}, {rt:.0f} s"
                                 + ("" if feas else " (infeasible)"))
                ax.title.set_fontsize(9)
            if (key, cols[0]) in res:
                axs[i, 0].set_title(f"{label}\n" + axs[i, 0].get_title(), fontsize=9)
        viz.save(fig, path)
        figs.append(path)
    path = _out(outdir, "mma_runtime.png")
    if path:
        names = [label for _, label, *_r in cases]
        fig, ax = plt.subplots(figsize=(8, 0.9 + 0.75 * len(cases)))
        order = ["OC", "MMA", "GCMMA", "IPOPT"]
        width = 0.8 / len(order)
        for k, sname in enumerate(order):
            ys, xs = [], []
            for i, (key, *_r) in enumerate(cases):
                if (key, sname.lower()) in res:
                    ys.append(i + (k - 1.5) * width)
                    xs.append(res[(key, sname.lower())][3])
            if xs:
                ax.barh(ys, xs, height=width * 0.9, color=SOLVER_COLORS[sname], label=sname)
        ax.set_yticks(range(len(cases)), names, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("run time [s]")
        ax.grid(axis="x", color="#e0e0e0", lw=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.legend(frameon=False, fontsize=8, loc="upper right")
        viz.save(fig, path)
        figs.append(path)
    return {"metrics": metrics, "figures": figs, "passed": bool(ok),
            "criterion": "MMA and GCMMA feasible on every problem and at most 3% worse than IPOPT (without IPOPT: "
                         "SIMP-OC where it applies)"}
