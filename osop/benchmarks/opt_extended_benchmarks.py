# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Benchmarks of the 0.8 optimization extensions: linear buckling, buckling-constrained topology
optimization, stress and frequency topology optimization in 3D, adaptive remeshing for
frequency and stress-constrained problems, and the exact IPOPT Hessian. Benchmarks that need
IPOPT are skipped when cyipopt is not installed."""
from __future__ import annotations

import time

import matplotlib.pyplot as plt
import numpy as np

from .. import mesh as M
from .. import viz
from ..amr.adapt import AdaptiveTopologyOptions, adaptive_topology
from ..fem.buckling import linear_buckling
from ..model import DirichletBC, LoadCase, Material, NodalLoad, TractionLoad
from ..opt.beso import BESOOptions, run_beso
from ..opt.buckling import BucklingModel, buckling_and_gradient
from ..opt.frequency import FrequencyOptions, run_frequency
from ..opt.gradient import NLPOptions, _Responses, ipopt_available, nlp_gradient_check, run_nlp_topology
from ..opt.stress import StressModel, StressOptions, run_stress_beso
from ..opt.topology import TopologyProblem
from .advanced_benchmarks import _out
from .opt_benchmarks import mbb_problem
from .registry import benchmark

SKIP = {"metrics": {}, "criterion": "IPOPT (cyipopt) not installed", "passed": None, "skipped": True}


def _fd_check(fun, x, grad, idx, h=1e-6):
    err = 0.0
    for i in idx:
        xp, xm = x.copy(), x.copy()
        xp[i] += h
        xm[i] -= h
        fd = (fun(xp) - fun(xm)) / (2 * h)
        err = max(err, abs(fd - grad[i]) / np.abs(grad).max())
    return float(err)


def _plot3d(ax, mesh, xphys, title, color=None, thr=0.5):
    """Solid elements (density > thr) of a 3D design as a point cloud of their centroids."""
    c = mesh.centroids()
    s = xphys > thr
    ax.scatter(c[s, 0], c[s, 1], c[s, 2], c=(xphys[s] if color is None else color[s]), s=4, cmap="viridis",
               marker="s", depthshade=False)
    span = np.ptp(mesh.nodes, axis=0)
    ax.set_box_aspect(span / span.max())
    ax.set_title(title, fontsize=9)
    ax.set_axis_off()


# ------------------------------------------------------------------------------- buckling
def column_loadcase(m, axis, P=1.0, area=1.0):
    vec = np.zeros(m.dim)
    vec[axis] = -P / area
    return vec


@benchmark("fem_buckling_euler", group="FEM", description=(
    "Linear buckling of a cantilever column (L = 10, square or rectangular section b = 0.5, E = 1000, "
    "nu = 0) against Euler's load P_cr = pi^2 EI / (4 L^2) and the second mode 9 P_cr; 2D (quad4, quad8) "
    "and 3D (hex8, hex20). Buckling load factor sensitivities against finite differences."))
def buckling_euler(level: str = "full", outdir=None):
    E, L, b = 1000.0, 10.0, 0.5
    f = 1 if level == "full" else 2
    rows = {}
    # 2D, plane stress, unit thickness
    for name, (nx, order) in {"quad4": (80 // f, 1), "quad8": (40 // f, 2)}.items():
        m = M.generate({"type": "rectangle", "L": b, "H": L}, h=L / nx, quad=True, order=order)
        lc = LoadCase([DirichletBC(m.node_sets["bottom"], (0, 1))],
                      [TractionLoad(m.facet_sets["top"], np.array([0.0, -1.0 / b]))])
        r = linear_buckling(m, Material(E=E, nu=0.0), lc, 3)
        pcr = np.pi ** 2 * E * (b ** 3 / 12) / (4 * L ** 2)
        rows[name] = {"n_elements": int(m.n_elements), "P1": float(r.load_factors[0]),
                      "P1_over_Euler": float(r.load_factors[0] / pcr), "P2_over_P1": float(r.load_factors[1] / r.load_factors[0])}
    # 3D, square section (the two bending modes coincide)
    for name in ("hex8", "hex20"):
        if name == "hex8":
            m = M.structured_hex(40 // f, 2, 2, L, b, b)
        else:
            m = M.quadratic(M.structured_hex(20 // f, 1, 1, L, b, b))
        lc = LoadCase([DirichletBC(m.node_sets["left"], (0, 1, 2))],
                      [TractionLoad(m.facet_sets["right"], np.array([-1.0 / b ** 2, 0.0, 0.0]))])
        r = linear_buckling(m, Material(E=E, nu=0.0), lc, 4)
        pcr = np.pi ** 2 * E * (b ** 4 / 12) / (4 * L ** 2)
        rows[name] = {"n_elements": int(m.n_elements), "P1": float(r.load_factors[0]),
                      "P1_over_Euler": float(r.load_factors[0] / pcr),
                      "P2_over_P1": float(r.load_factors[1] / r.load_factors[0]),
                      "P3_over_P1": float(r.load_factors[2] / r.load_factors[0])}
    # sensitivities on a random design (2D quad4 and 3D hex8)
    errs = []
    for m, lc in ((M.generate({"type": "rectangle", "L": 2, "H": 8}, h=0.4, quad=True), None),
                  (M.structured_hex(8, 2, 2, 4.0, 1.0, 1.0), None)):
        if m.dim == 2:
            lc = LoadCase([DirichletBC(m.node_sets["bottom"], (0, 1))],
                          [TractionLoad(m.facet_sets["top"], np.array([0.0, -1.0]))])
        else:
            lc = LoadCase([DirichletBC(m.node_sets["left"], (0, 1, 2))],
                          [TractionLoad(m.facet_sets["right"], np.array([-1.0, 0.0, 0.0]))])
        prob = TopologyProblem(m, Material(E=100.0, nu=0.3), lc)
        x = np.random.default_rng(1).uniform(0.4, 1.0, m.n_elements)
        lam, g = buckling_and_gradient(prob, x)
        idx = list(np.argsort(-np.abs(g))[:3]) + list(np.random.default_rng(2).choice(m.n_elements, 3))
        errs.append(_fd_check(lambda y: buckling_and_gradient(prob, y)[0], x, g, idx))
    ok = (abs(rows["quad8"]["P1_over_Euler"] - 1) < 0.01 and abs(rows["hex20"]["P1_over_Euler"] - 1) < 0.01
          and abs(rows["quad4"]["P1_over_Euler"] - 1) < 0.03
          and abs(rows["quad8"]["P2_over_P1"] / 9 - 1) < 0.03 and abs(rows["hex20"]["P2_over_P1"] - 1) < 1e-6
          and max(errs) < 1e-4)
    return {"metrics": {**rows, "gradient_fd_error": max(errs)}, "passed": bool(ok),
            "criterion": "P1 within 1% of Euler (quad8, hex20) and 3% (quad4); P2/P1 within 3% of 9 (quad8); "
                         "equal bending modes of the square section (hex20); load factor gradients within "
                         "1e-4 of finite differences. hex8 is reported only (shear locking with 2 x 2 elements "
                         "over the section)."}


def column_problem(h: float):
    """Column 1 x 3, clamped at the bottom, compressed by a load on the middle fifth of the top
    edge (introduced by a small passive solid block)."""
    m = M.generate({"type": "rectangle", "L": 1.0, "H": 3.0}, h=h, quad=True)
    ft = m.facet_sets["top"]
    m.facet_sets["load"] = ft[np.all(np.abs(m.nodes[ft][..., 0] - 0.5) <= 0.1 + 1e-9, axis=1)]
    c = m.centroids()
    pas = np.flatnonzero((c[:, 1] > 3 - 2 * h) & (np.abs(c[:, 0] - 0.5) < 0.1 + 1e-9))
    lc = LoadCase([DirichletBC(m.node_sets["bottom"], (0, 1))],
                  [TractionLoad(m.facet_sets["load"], np.array([0.0, -1e-3 / 0.2]))])
    return TopologyProblem(m, Material(E=1.0, nu=0.3), lc, passive_solid=pas)


@benchmark("opt_ipopt_buckling_column", group="OPT", description=(
    "Buckling-constrained topology optimization (IPOPT) of a column 1 x 3 compressed by a central top "
    "load, V <= 0.25: (a) minimum compliance; (b) minimum compliance with the four lowest buckling load "
    "factors >= 2 lambda_1(a) (Ferrari, Sigmund & Guest 2021 setting). NLP gradients against finite "
    "differences."))
def ipopt_buckling_column(level: str = "full", outdir=None):
    if not ipopt_available():
        return SKIP
    h = 1 / 15 if level == "full" else 0.1
    prob = column_problem(h)
    common = dict(rmin=2.5 * h, projection=True, beta_max=8)
    oa = NLPOptions(objective="compliance", constraints=[{"type": "volume", "limit": 0.25}], outer=6, **common)
    ra = run_nlp_topology(prob, oa)
    la = BucklingModel(prob).evaluate(ra.xphys, 4, gradient=False)["load_factors"]
    lim = 2.0 * float(la[0])
    ob = NLPOptions(objective="compliance", constraints=[{"type": "volume", "limit": 0.25},
                                                         {"type": "buckling", "limit": lim}], outer=8, **common)
    rb = run_nlp_topology(prob, ob)
    x = np.random.default_rng(0).uniform(0.3, 0.9, prob.mesh.n_elements)
    err = nlp_gradient_check(prob, ob, x)
    path = _out(outdir, "buckling_column.png")
    if path:
        fig, axs = plt.subplots(1, 2, figsize=(6.4, 6.4))
        viz.plot_density(prob.mesh, ra.xphys, ax=axs[0], title=f"(a) min c\nc = {ra.objective_value:.3g}, "
                                                               f"P1 = {la[0]:.3g}")
        viz.plot_density(prob.mesh, rb.xphys, ax=axs[1], title=f"(b) + P_i >= {lim:.3g}\nc = "
                                                               f"{rb.objective_value:.3g}, P1 = "
                                                               f"{rb.responses['load_factors'][0]:.3g}")
        viz.save(fig, path)
    ok = rb.feasible and rb.responses["load_factors"][0] >= lim * (1 - 1e-3) and err < 1e-4
    return {"metrics": {"a_compliance": ra.objective_value, "a_load_factors": la.tolist(),
                        "b_compliance": rb.objective_value, "b_load_factors": rb.responses["load_factors"],
                        "buckling_limit": lim, "compliance_increase": rb.objective_value / ra.objective_value - 1,
                        "b_volume_fraction": rb.responses["volume_fraction"], "a_grayness": ra.grayness,
                        "b_grayness": rb.grayness, "n_elements": int(prob.mesh.n_elements),
                        "gradient_fd_error": err},
            "figures": [path] if path else [], "passed": bool(ok),
            "criterion": "design (b) feasible: volume <= 0.25 and lowest load factor >= 2 lambda_1(a); NLP "
                         "gradient (with buckling constraints) within 1e-4 of finite differences"}


# ------------------------------------------------------------------------------- 3D stress / frequency
def lbracket3d_problem(h: float):
    m = M.generate({"type": "l_bracket_3d", "L": 100, "a": 40, "pad": 8, "T": 10}, h=h)
    lc = LoadCase([DirichletBC(m.node_sets["top"], (0, 1, 2))],
                  [NodalLoad(m.node_sets["load"], np.array([0.0, -100.0, 0.0]))])
    return TopologyProblem(m, Material(E=70e3, nu=0.3), lc, passive_solid=m.element_sets["pad"])


@benchmark("opt_stress_lbracket_3d", group="OPT", description=(
    "Stress-based topology optimization in 3D: the L-bracket extruded to thickness 10 (tetrahedra), "
    "BESO with the weighted compliance / p-norm von Mises objective (w = 0.5) against the "
    "minimum-compliance BESO design, V = 0.4; 3D adjoint stress, compliance and NLP gradients against "
    "finite differences."))
def stress_lbracket_3d(level: str = "full", outdir=None):
    h = 3.0 if level == "full" else 4.0
    prob = lbracket3d_problem(h)
    rmin = 2 * h
    rc = run_beso(prob, BESOOptions(volfrac=0.4, rmin=rmin, max_iter=300))
    solid_c = rc.xphys > 0.5
    vm_c = float(StressModel(prob).evaluate(rc.x, gradient=False, mask=solid_c)["vm"][0][solid_c].max())
    rs = run_stress_beso(prob, StressOptions(volfrac=0.4, rmin=rmin, max_iter=300, stress_weight=0.5))
    x = np.random.default_rng(0).uniform(0.3, 0.9, prob.mesh.n_elements)
    err = max(nlp_gradient_check(prob, NLPOptions(objective="stress", constraints=[{"type": "volume", "limit": 0.4}],
                                                  rmin=rmin), x),
              nlp_gradient_check(prob, NLPOptions(objective="compliance",
                                                  constraints=[{"type": "volume", "limit": 0.4},
                                                               {"type": "stress", "limit": 5.0}],
                                                  rmin=rmin, projection=True, beta=4), x))
    path = _out(outdir, "stress_lbracket_3d.png")
    if path:
        fig = plt.figure(figsize=(11, 5))
        ax1 = fig.add_subplot(1, 2, 1, projection="3d")
        ax2 = fig.add_subplot(1, 2, 2, projection="3d")
        _plot3d(ax1, prob.mesh, rc.xphys, f"minimum compliance: max vM = {vm_c:.3g}, c = {rc.compliance:.3g}")
        _plot3d(ax2, prob.mesh, rs.xphys, f"stress-based: max vM = {rs.max_von_mises:.3g}, c = {rs.compliance:.3g}")
        for ax in (ax1, ax2):
            ax.view_init(elev=55, azim=-90)
        viz.save(fig, path)
    red = 1 - rs.max_von_mises / vm_c
    inc = rs.compliance / rc.compliance - 1
    need = 0.15 if level == "full" else 0.05
    ok = red > need and inc < 0.10 and abs(rs.volume_fraction - 0.4) < 0.01 and err < 1e-4
    return {"metrics": {"n_elements": int(prob.mesh.n_elements), "compliance_design_max_vm": vm_c,
                        "compliance_design_compliance": rc.compliance, "stress_design_max_vm": rs.max_von_mises,
                        "stress_design_compliance": rs.compliance, "peak_stress_reduction": float(red),
                        "compliance_increase": float(inc), "volume_fraction": rs.volume_fraction,
                        "iterations": [len(rc.history), len(rs.history)], "gradient_fd_error": err},
            "figures": [path] if path else [], "passed": bool(ok),
            "criterion": "peak von Mises reduced by > 15% (quick mesh 5%) for < 10% more compliance; volume "
                         "0.4; 3D NLP gradients (stress objective, stress constraint with projection) within "
                         "1e-4 of finite differences"}


def beam3d_problem(nx: int, point_mass: float = 1.0):
    n = nx // 8
    m = M.structured_hex(nx, n, n, 8.0, 1.0, 1.0)
    lc = LoadCase([DirichletBC(np.r_[m.node_sets["left"], m.node_sets["right"]], (0, 1, 2))], [])
    mid = np.flatnonzero(np.abs(m.nodes[:, 0] - 4.0) < 1e-9)
    return TopologyProblem(m, Material(E=1e3, nu=0.3, rho=1.0), lc), [(mid, point_mass)], 8.0 / nx


@benchmark("opt_frequency_3d", group="OPT", description=(
    "Maximum fundamental eigenfrequency in 3D: clamped-clamped beam 8 x 1 x 1 (hexahedra) carrying a "
    "non-structural mass of 1 at mid-span (a quarter of the structural mass), V = 0.5, SIMP-OC with the "
    "Du-Olhoff interpolation and projection, against the uniform beam of the same mass; 3D eigenvalue "
    "and NLP bound-formulation gradients against finite differences."))
def frequency_3d(level: str = "full", outdir=None):
    nx = 48 if level == "full" else 40
    prob, pm, h = beam3d_problem(nx)
    r = run_frequency(prob, FrequencyOptions(volfrac=0.5, rmin=3 * h, projection=True, max_iter=300),
                      point_masses=pm)
    gain = r.frequencies[0] / r.initial_frequencies[0]
    x = np.random.default_rng(0).uniform(0.3, 0.9, prob.mesh.n_elements)
    err = nlp_gradient_check(prob, NLPOptions(objective="frequency", constraints=[{"type": "volume", "limit": 0.5}],
                                              rmin=3 * h), x, point_masses=pm)
    c = prob.mesh.centroids()
    # connectivity: every cross-section along the span keeps solid material
    sections = [r.xphys[np.abs(c[:, 0] - xc) < h / 2 + 1e-9].max() for xc in np.unique(np.round(c[:, 0], 9))]
    path = _out(outdir, "frequency_3d.png")
    if path:
        fig = plt.figure(figsize=(10, 4))
        ax = fig.add_subplot(1, 1, 1, projection="3d")
        _plot3d(ax, prob.mesh, r.xphys, f"omega1 = {2 * np.pi * r.frequencies[0]:.4g} (uniform "
                                        f"{2 * np.pi * r.initial_frequencies[0]:.4g}), grayness {r.grayness:.2f}")
        ax.view_init(elev=25, azim=-60)
        viz.save(fig, path)
    ok = gain > 1.5 and min(sections) > 0.5 and abs(r.volume_fraction - 0.5) < 1e-3 and err < 1e-4
    return {"metrics": {"n_elements": int(prob.mesh.n_elements), "omega1": float(2 * np.pi * r.frequencies[0]),
                        "omega1_uniform": float(2 * np.pi * r.initial_frequencies[0]), "gain": float(gain),
                        "omega2_over_omega1": float(r.frequencies[1] / r.frequencies[0]),
                        "grayness": r.grayness, "iterations": len(r.history), "converged": r.converged,
                        "min_section_density": float(min(sections)), "volume_fraction": r.volume_fraction,
                        "gradient_fd_error": err},
            "figures": [path] if path else [], "passed": bool(ok),
            "criterion": "omega1 > 1.5 x the uniform design of the same mass; every cross-section keeps solid "
                         "material (connected design); volume 0.5; NLP gradient within 1e-4 of FD"}


# ------------------------------------------------------------------------------- adaptive remeshing
@benchmark("amr_topology_frequency", group="AMR", description=(
    "Adaptive remeshing for frequency topology optimization: clamped-clamped beam 8 x 1 (triangles) with "
    "a mid-span mass, SIMP-OC with 2 remeshing cycles (ZZ error of the first mode + density gradient) "
    "against SIMP-OC on a uniform mesh of the finest size."))
def amr_frequency(level: str = "full", outdir=None):
    hmin = 0.05 if level == "full" else 0.1
    spec = {"type": "rectangle", "L": 8.0, "H": 1.0}
    mat = Material(E=1e3, nu=0.3, rho=1.0)

    def lcf(m):
        return LoadCase([DirichletBC(np.r_[m.node_sets["left"], m.node_sets["right"]], (0, 1))], [])

    def pf(m):
        return np.zeros(0, int), np.zeros(0, int)

    def pmf(m):
        return [(np.array([int(np.argmin(np.linalg.norm(m.nodes - [4.0, 0.5], axis=1)))]), 1.0)]

    fo = FrequencyOptions(volfrac=0.5, rmin=0.3, projection=True, max_iter=300)
    t0 = time.perf_counter()
    out = adaptive_topology(spec, 0.4, mat, lcf, pf, AdaptiveTopologyOptions(
        method="frequency", frequency=fo, cycles=2, iters_per_cycle=60, final_iters=300, h_min=hmin, h_max=0.4),
        point_masses_fn=pmf)
    ta = time.perf_counter() - t0
    ra = out["result"]
    mu = M.generate(spec, h=hmin)
    t0 = time.perf_counter()
    ru = run_frequency(TopologyProblem(mu, mat, lcf(mu)), fo, point_masses=pmf(mu))
    tu = time.perf_counter() - t0
    wa, wu = 2 * np.pi * ra.frequencies[0], 2 * np.pi * ru.frequencies[0]
    nda = out["cycles"][-1]["n_dofs"]
    path = _out(outdir, "amr_frequency.png")
    if path:
        fig, axs = plt.subplots(3, 1, figsize=(9, 6.5))
        viz.plot_density(ra.mesh, ra.xphys, ax=axs[0], title=f"adaptive: omega1 = {wa:.4g}, {nda} DOF")
        viz.plot_mesh(ra.mesh, ax=axs[1], lw=0.1, title="adaptive mesh (final cycle)")
        viz.plot_density(mu, ru.xphys, ax=axs[2], title=f"uniform h = {hmin}: omega1 = {wu:.4g}, {mu.n_dofs} DOF")
        viz.save(fig, path)
    ratio = 0.8 if level == "full" else 1.0
    ok = wa > 0.98 * wu and nda < ratio * mu.n_dofs
    return {"metrics": {"omega1_adaptive": float(wa), "omega1_uniform": float(wu), "dofs_adaptive": int(nda),
                        "dofs_uniform": int(mu.n_dofs), "runtime_adaptive_s": ta, "runtime_uniform_s": tu,
                        "grayness_adaptive": ra.grayness, "grayness_uniform": ru.grayness,
                        "cycles": [{k: v for k, v in c.items() if k != "frequencies"} for c in out["cycles"]]},
            "figures": [path] if path else [], "passed": bool(ok),
            "criterion": "adaptive omega1 at least 98% of the uniform fine-mesh design with < 80% of its DOF "
                         "(quick: fewer DOF)"}


@benchmark("amr_topology_stress", group="AMR", description=(
    "Adaptive remeshing for stress-constrained topology optimization (IPOPT): L-bracket, minimum "
    "compliance with V <= 0.5 and max von Mises <= 60 (p-norm, Heaviside projection), 2 remeshing cycles "
    "(ZZ error + density gradient), against the same problem on a uniform mesh of the finest size."))
def amr_stress(level: str = "full", outdir=None):
    if not ipopt_available():
        return SKIP
    hmin = 1.5 if level == "full" else 3.0
    spec = {"type": "l_bracket", "L": 100, "a": 40, "pad": 8}
    mat = Material(E=70e3, nu=0.3)

    def lcf(m):
        return LoadCase([DirichletBC(m.node_sets["top"], (0, 1))], [NodalLoad(m.node_sets["load"], np.array([0, -100.0]))])

    def pf(m):
        return m.element_sets["pad"], np.zeros(0, int)

    lim = 60.0
    no = NLPOptions(objective="compliance", constraints=[{"type": "volume", "limit": 0.5},
                                                         {"type": "stress", "limit": lim}],
                    projection=True, beta_max=8, rmin=5.0, outer=6)
    t0 = time.perf_counter()
    out = adaptive_topology(spec, 6.0, mat, lcf, pf, AdaptiveTopologyOptions(
        method="nlp", nlp=no, cycles=2, iters_per_cycle=3, h_min=hmin, h_max=6.0))
    ta = time.perf_counter() - t0
    ra = out["result"]
    mu = M.generate(spec, h=hmin)
    s, _ = pf(mu)
    t0 = time.perf_counter()
    ru = run_nlp_topology(TopologyProblem(mu, mat, lcf(mu), s), no)
    tu = time.perf_counter() - t0
    nda = out["cycles"][-1]["n_dofs"]
    path = _out(outdir, "amr_stress.png")
    if path:
        fig, axs = plt.subplots(1, 3, figsize=(13, 4.4))
        viz.plot_density(ra.mesh, ra.xphys, ax=axs[0], title=f"adaptive: c = {ra.objective_value:.3g}, max vM = "
                                                             f"{ra.responses['max_von_mises']:.3g}, {nda} DOF")
        viz.plot_mesh(ra.mesh, ax=axs[1], lw=0.1, title="adaptive mesh (final cycle)")
        viz.plot_density(mu, ru.xphys, ax=axs[2], title=f"uniform: c = {ru.objective_value:.3g}, max vM = "
                                                        f"{ru.responses['max_von_mises']:.3g}, {mu.n_dofs} DOF")
        viz.save(fig, path)
    ratio = 0.85 if level == "full" else 1.0
    ok = ra.feasible and ru.feasible and ra.objective_value < 1.05 * ru.objective_value and nda < ratio * mu.n_dofs
    return {"metrics": {"compliance_adaptive": ra.objective_value, "compliance_uniform": ru.objective_value,
                        "max_von_mises_adaptive": ra.responses["max_von_mises"],
                        "max_von_mises_uniform": ru.responses["max_von_mises"], "stress_limit": lim,
                        "dofs_adaptive": int(nda), "dofs_uniform": int(mu.n_dofs), "runtime_adaptive_s": ta,
                        "runtime_uniform_s": tu, "cycles": out["cycles"]},
            "figures": [path] if path else [], "passed": bool(ok),
            "criterion": "both designs feasible (max von Mises <= 60 with the 5% p-norm tolerance, V <= 0.5); "
                         "adaptive compliance within 5% of the uniform design with < 85% of its DOF (quick: "
                         "fewer DOF)"}


# ------------------------------------------------------------------------------- exact Hessian
@benchmark("opt_ipopt_exact_hessian", group="OPT", description=(
    "Exact Hessian of the compliance / volume Lagrangian for IPOPT (density filter and Heaviside "
    "projection, several load cases) against finite differences of the gradient, and IPOPT with the "
    "exact Hessian against the limited-memory (L-BFGS) Hessian on the MBB beam (V = 0.5): iterations, "
    "run time and compliance."))
def ipopt_exact_hessian(level: str = "full", outdir=None):
    if not ipopt_available():
        return SKIP
    # Hessian check
    prob = mbb_problem(12, 4)
    errs = []
    for o in (NLPOptions(objective="compliance", constraints=[{"type": "volume", "limit": 0.5}], rmin=1.5,
                         hessian="exact"),
              NLPOptions(objective="volume", constraints=[{"type": "compliance", "limit": 50.0}], rmin=1.5,
                         projection=True, beta=4, hessian="exact")):
        r = _Responses(prob, o)
        z = np.random.default_rng(1).uniform(0.3, 0.9, r.n)
        e = r.at(z)
        lam = np.random.default_rng(2).uniform(0.5, 2.0, len(e["g"]))
        H = r.hessian(z, 0.7, lam)
        for i in np.random.default_rng(3).choice(r.n, 6, replace=False):
            d = np.zeros(r.n)
            d[i] = 1e-6
            gp, gm = r._scaled(z + d), r._scaled(z - d)
            fd = (0.7 * (gp["df"] - gm["df"]) + lam @ (gp["dg"] - gm["dg"])) / 2e-6
            errs.append(float(np.abs(fd - H[:, i]).max() / np.abs(H).max()))
    nx, ny = (30, 10) if level == "full" else (15, 5)
    prob = mbb_problem(nx, ny)
    runs = {}
    for hs in ("lbfgs", "exact"):
        o = NLPOptions(objective="compliance", constraints=[{"type": "volume", "limit": 0.5}], rmin=0.025 * nx * 1.0,
                       hessian=hs)
        t0 = time.perf_counter()
        r = run_nlp_topology(prob, o)
        runs[hs] = {"compliance": r.objective_value, "iterations": sum(1 for h in r.history if "iter" in h),
                    "runtime_s": time.perf_counter() - t0, "converged": r.converged, "grayness": r.grayness}
    rel = runs["exact"]["compliance"] / runs["lbfgs"]["compliance"] - 1
    ok = max(errs) < 1e-5 and abs(rel) < 0.05
    return {"metrics": {"hessian_fd_error": max(errs), **{f"{k}_{kk}": vv for k, v in runs.items() for kk, vv in v.items()},
                        "compliance_difference": float(rel), "n_elements": int(prob.mesh.n_elements)},
            "passed": bool(ok),
            "criterion": "Hessian within 1e-5 of finite differences of the gradient; both IPOPT runs within 5% "
                         "in compliance (no speed criterion: see the run times)"}
