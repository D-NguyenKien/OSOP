# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Benchmarks of the advanced analyses and optimizations: modal analysis, plane frames,
frame sizing, stress-based and frequency topology optimization, multiple load cases."""
from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np

from .. import mesh as M
from .. import viz
from ..fem.frame import Frame, Section, frame_loads, frame_supports, solve_frame
from ..fem.modal import modal_analysis
from ..model import DirichletBC, LoadCase, Material, NodalLoad
from ..opt.beso import BESOOptions, run_beso
from ..opt.frame_sizing import FrameModel, FrameSizingProblem, solve_frame_sizing, stepped_cantilever
from ..opt.frequency import FrequencyOptions, eigenvalue_and_gradient, run_frequency
from ..opt.stress import StressModel, StressOptions, run_stress_beso, stress_pnorm_and_gradient
from ..opt.topology import SIMPOptions, TopologyProblem, compliance_and_gradient, run_simp
from .registry import benchmark


def _out(outdir, name):
    if outdir is None:
        return None
    os.makedirs(outdir, exist_ok=True)
    return os.path.join(outdir, name)


# --------------------------------------------------------------------------- modal analysis
@benchmark("fem_modal_cantilever", group="FEM", description=(
    "Natural frequencies of a slender cantilever (L/H = 20, plane stress): first two bending "
    "frequencies against Euler-Bernoulli beam theory, f_n = (beta_n L)^2 / (2 pi L^2) sqrt(EI / (rho A)), "
    "for quad4, tri3 and tri6 elements."))
def modal_cantilever(level: str = "full"):
    L, H, E, nu, rho = 200.0, 10.0, 200e3, 0.3, 7.85e-9
    I, A = H**3 / 12, H
    fb = np.array([(b**2 / (2 * np.pi * L**2)) * np.sqrt(E * I / (rho * A)) for b in (1.875104, 4.694091)])
    hs = {"quad4": 1.0, "tri3": 1.0, "tri6": 2.5} if level == "full" else {"quad4": 2.0, "tri3": 1.5, "tri6": 5.0}
    metrics, ok = {"euler_bernoulli": fb.tolist()}, True
    for et, h in hs.items():
        m = M.generate({"type": "rectangle", "L": L, "H": H}, h=h, quad=et == "quad4", order=2 if et == "tri6" else 1)
        r = modal_analysis(m, Material(E, nu, rho=rho), LoadCase([DirichletBC(m.node_sets["left"], (0, 1))]), 4)
        bend = r.frequencies[:2]
        err = (bend / fb - 1).tolist()
        metrics[et] = {"n_dofs": int(m.n_dofs), "frequencies": r.frequencies.tolist(), "rel_error": err}
        tol1 = 0.01 if level == "full" else 0.03
        ok &= abs(err[0]) < tol1 and abs(err[1]) < 0.03 + tol1
    return {"metrics": metrics, "passed": bool(ok),
            "criterion": "f1 within 1% (quick 3%) and f2 within 4% (quick 6%) of Euler-Bernoulli theory "
                         "(the 2D model includes shear and rotary inertia, which lower f2 slightly)"}


# --------------------------------------------------------------------------- plane frames
@benchmark("fem_frame_beams", group="FEM", description=(
    "Plane frame element (Euler-Bernoulli beam-column) against closed-form beam results: cantilever tip "
    "deflection PL^3/3EI and root stress, fixed-fixed beam with central load PL^3/192EI, inclined "
    "cantilever with combined axial and bending load."))
def frame_beams(level: str = "full"):
    E, L, P, b, h = 200e3, 1000.0, 1000.0, 20.0, 50.0
    I = b * h**3 / 12
    errs = {}
    n = 6
    fr = Frame(np.column_stack([np.linspace(0, L, n), np.zeros(n)]), np.column_stack([np.arange(n - 1), np.arange(1, n)]),
               E, 0.0, Section("rectangle", b))
    s = np.full(n - 1, h)
    _, u = solve_frame(fr, s, frame_loads(fr, [(n - 1, (0, -P))]), frame_supports(fr, [(0, (0, 1, 2))]))
    errs["cantilever_tip"] = abs(u[3 * (n - 1) + 1] / (-P * L**3 / (3 * E * I)) - 1)
    errs["cantilever_root_stress"] = abs(np.abs(fr.stresses(s, u)).max() / (P * L * (h / 2) / I) - 1)
    n = 9
    fr = Frame(np.column_stack([np.linspace(0, L, n), np.zeros(n)]), np.column_stack([np.arange(n - 1), np.arange(1, n)]),
               E, 0.0, Section("rectangle", b))
    _, u = solve_frame(fr, np.full(n - 1, h), frame_loads(fr, [(4, (0, -P))]),
                       frame_supports(fr, [(0, (0, 1, 2)), (8, (0, 1, 2))]))
    errs["fixed_fixed_centre"] = abs(u[13] / (-P * L**3 / (192 * E * I)) - 1)
    # inclined cantilever (30 degrees), tip load perpendicular and along the axis
    n, d = 5, 30.0
    ang = np.radians(30)
    t = np.array([np.cos(ang), np.sin(ang)])
    nvec = np.array([-np.sin(ang), np.cos(ang)])
    nodes = np.outer(np.linspace(0, L, n), t)
    fr = Frame(nodes, np.column_stack([np.arange(n - 1), np.arange(1, n)]), E, 0.0, Section("circle"))
    Fv = P * nvec + 2 * P * t
    s = np.full(n - 1, d)
    _, u = solve_frame(fr, s, frame_loads(fr, [(n - 1, tuple(Fv))]), frame_supports(fr, [(0, (0, 1, 2))]))
    A, Ic = np.pi * d**2 / 4, np.pi * d**4 / 64
    tip = u[3 * (n - 1):3 * (n - 1) + 2]
    errs["inclined_transverse"] = abs(tip @ nvec / (P * L**3 / (3 * E * Ic)) - 1)
    errs["inclined_axial"] = abs(tip @ t / (2 * P * L / (E * A)) - 1)
    errs["inclined_stress"] = abs(np.abs(fr.stresses(s, u)).max() / (2 * P / A + P * L * (d / 2) / Ic) - 1)
    ok = max(errs.values()) < 1e-9
    return {"metrics": {k: float(v) for k, v in errs.items()}, "passed": bool(ok),
            "criterion": "all relative errors < 1e-9 (the element is exact for end loads)"}


@benchmark("opt_frame_sizing", group="OPT", description=(
    "Frame sizing: (a) stepped cantilever with a tip load, whose minimum-weight design is the fully "
    "stressed design h_i = sqrt(6 M_i / (b sigma)) (closed form); (b) statically indeterminate portal frame "
    "with stress and drift limits: analytic sensitivities against finite differences, constraints met."))
def frame_sizing(level: str = "full", outdir=None):
    n = 8 if level == "full" else 5
    prob, exact = stepped_cantilever(n=n)
    r = solve_frame_sizing(prob)
    err_w = abs(r["weight"] / exact["weight"] - 1)
    err_s = float(np.abs(r["sizes"] / exact["sizes"] - 1).max())
    nodes = np.array([[0, 0], [0, 3000], [2000, 3000], [4000, 3000], [4000, 0]], float)
    fr = Frame(nodes, np.array([[0, 1], [1, 2], [2, 3], [3, 4]]), 200e3, 7.85e-9, Section("circle"))
    pp = FrameSizingProblem(fr, [(2, (0, -50e3)), (1, (10e3, 0))], [(0, (0, 1, 2)), (4, (0, 1, 2))],
                            stress_limit=160.0, disp_limit=15.0, s_min=20.0, s_max=400.0)
    fm = FrameModel(pp)
    s0 = np.array([150.0, 180.0, 170.0, 140.0])
    u, sig, du, dsig = fm.analyse(s0)
    fd_err = 0.0
    for i in range(len(s0)):
        e = 1e-4 * s0[i]
        sp_, sm_ = s0.copy(), s0.copy()
        sp_[i] += e
        sm_[i] -= e
        a, b = fm.analyse(sp_, False), fm.analyse(sm_, False)
        fd_err = max(fd_err, np.abs((a[1] - b[1]) / (2 * e) - dsig[:, :, i]).max() / np.abs(dsig).max(),
                     np.abs((a[0] - b[0]) / (2 * e) - du[:, i]).max() / np.abs(du).max())
    rp = solve_frame_sizing(pp)
    path = _out(outdir, "frame_sizing.png")
    if path:
        fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
        x = np.arange(n) + 0.5
        axs[0].bar(x - 0.2, exact["sizes"], 0.4, label="fully stressed (exact)", color="#bbbbbb")
        axs[0].bar(x + 0.2, r["sizes"], 0.4, label="OSOP (SLSQP)", color="#3b6ea8")
        axs[0].set_xlabel("segment (root = 1)")
        axs[0].set_ylabel("section height [mm]")
        axs[0].set_title("stepped cantilever")
        axs[0].legend(fontsize=8)
        viz.plot_frame(fr, rp["sizes"], ax=axs[1], title=f"portal frame: weight {rp['weight']:.4g}")
        viz.save(fig, path)
    ok = err_w < 1e-6 and err_s < 1e-4 and fd_err < 1e-5 and rp["success"] \
        and rp["max_stress_ratio"] < 1 + 1e-6 and rp["max_disp_ratio"] < 1 + 1e-6
    return {"metrics": {"cantilever_weight": r["weight"], "exact_weight": exact["weight"], "weight_error": err_w,
                        "max_size_error": err_s, "iterations": r["n_iter"], "sensitivity_fd_error": float(fd_err),
                        "portal_weight": rp["weight"], "portal_sizes": rp["sizes"].tolist(),
                        "portal_stress_ratio": rp["max_stress_ratio"], "portal_disp_ratio": rp["max_disp_ratio"]},
            "figures": [path] if path else [], "passed": bool(ok),
            "criterion": "cantilever weight within 1e-6 and sizes within 1e-4 of the closed form; FD "
                         "sensitivity error < 1e-5; portal frame feasible (stress and drift ratios <= 1)"}


# --------------------------------------------------------------------------- stress-based topology
def lbracket_problem(h: float = 2.0):
    m = M.generate({"type": "l_bracket", "L": 100, "a": 40, "pad": 8}, h=h, quad=True)
    lc = LoadCase([DirichletBC(m.node_sets["top"], (0, 1))], [NodalLoad(m.node_sets["load"], np.array([0, -100.0]))])
    return TopologyProblem(m, Material(E=70e3, nu=0.3), lc, passive_solid=m.element_sets["pad"])


@benchmark("opt_stress_lbracket", group="OPT", description=(
    "Stress-based topology optimization of the L-bracket (re-entrant corner, V = 0.4): BESO with the "
    "weighted compliance / p-norm von Mises objective (w = 0.5) against the minimum-compliance BESO design "
    "on the same mesh; adjoint p-norm sensitivities against finite differences."))
def stress_lbracket(level: str = "full", outdir=None):
    h = 2.0 if level == "full" else 3.0
    prob = lbracket_problem(h)
    rmin = 2 * h                     # two elements: larger filters blur the corner and weaken the effect
    rc = run_beso(prob, BESOOptions(volfrac=0.4, rmin=rmin, max_iter=300))
    model = StressModel(prob)
    solid_c = rc.xphys > 0.5
    rcs = model.evaluate(rc.x, gradient=False, mask=solid_c)
    vm_c = float(rcs["vm"][0][solid_c].max())
    rs = run_stress_beso(prob, StressOptions(volfrac=0.4, rmin=rmin, max_iter=300, stress_weight=0.5))
    # adjoint sensitivities on a continuous design
    rng = np.random.default_rng(0)
    x = rng.uniform(0.4, 1.0, prob.mesh.n_elements)
    f, g = stress_pnorm_and_gradient(prob, x)
    errs = []
    for e in rng.choice(prob.mesh.n_elements, 6, replace=False):
        d = np.zeros_like(x)
        d[e] = 1e-4
        fd = (stress_pnorm_and_gradient(prob, x + d)[0] - stress_pnorm_and_gradient(prob, x - d)[0]) / 2e-4
        errs.append(abs(fd - g[e]) / np.abs(g).max())
    red = 1 - rs.max_von_mises / vm_c
    path = _out(outdir, "stress_lbracket.png")
    if path:
        fig, axs = plt.subplots(1, 3, figsize=(13, 4.4))
        viz.plot_density(prob.mesh, rc.xphys, ax=axs[0],
                         title=f"min. compliance: c = {rc.compliance:.3g}, max vM = {vm_c:.3g}")
        viz.plot_density(prob.mesh, rs.xphys, ax=axs[1],
                         title=f"stress-based: c = {rs.compliance:.3g}, max vM = {rs.max_von_mises:.3g}")
        viz.plot_field(prob.mesh, np.where(rs.xphys > 0.5, rs.von_mises, np.nan), ax=axs[2], cmap="turbo",
                       title="von Mises stress, stress-based design")
        viz.save(fig, path)
    min_red = 0.15 if level == "full" else 0.10
    ok = (rc.converged and rs.converged and abs(rs.volume_fraction - 0.4) < 2e-3 and red > min_red
          and rs.compliance < 1.1 * rc.compliance and max(errs) < 1e-4)
    return {"metrics": {"compliance_design": {"compliance": rc.compliance, "max_von_mises": vm_c,
                                              "iterations": len(rc.history)},
                        "stress_design": {"compliance": rs.compliance, "max_von_mises": rs.max_von_mises,
                                          "pnorm_stress": rs.pnorm_stress, "iterations": len(rs.history),
                                          "volume_fraction": rs.volume_fraction},
                        "peak_stress_reduction": float(red), "adjoint_fd_error": float(max(errs)),
                        "n_elements": int(prob.mesh.n_elements)},
            "figures": [path] if path else [], "passed": bool(ok),
            "criterion": "both converged, volume 0.4; peak von Mises at least 15% (quick 10%) below the minimum-compliance "
                         "design with less than 10% more compliance; adjoint FD error < 1e-4"}


# --------------------------------------------------------------------------- frequency topology
def clamped_beam_problem(nx: int):
    L, H = 8.0, 1.0
    m = M.generate({"type": "rectangle", "L": L, "H": H}, h=L / nx, quad=True)
    lc = LoadCase([DirichletBC(np.concatenate([m.node_sets["left"], m.node_sets["right"]]), (0, 1))])
    return TopologyProblem(m, Material(E=1e7, nu=0.3, rho=1.0), lc), L / nx


@benchmark("opt_frequency_beam", group="OPT", description=(
    "Maximum fundamental eigenfrequency of a clamped-clamped beam 8 x 1 (E = 1e7, rho = 1, V = 0.5; "
    "Du & Olhoff 2007 setting): SIMP with the Du-Olhoff mass interpolation, damped OC and Heaviside "
    "projection. Eigenvalue sensitivities against finite differences."))
def frequency_beam(level: str = "full", outdir=None):
    nx = 80 if level == "full" else 40
    prob, h = clamped_beam_problem(nx)
    r = run_frequency(prob, FrequencyOptions(volfrac=0.5, rmin=3 * h, projection=True, max_iter=300))
    rng = np.random.default_rng(0)
    x = rng.uniform(0.05, 1.0, prob.mesh.n_elements)
    _, g = eigenvalue_and_gradient(prob, x)
    errs = []
    for e in rng.choice(prob.mesh.n_elements, 5, replace=False):
        d = np.zeros_like(x)
        d[e] = 1e-5
        fd = (eigenvalue_and_gradient(prob, x + d)[0] - eigenvalue_and_gradient(prob, x - d)[0]) / 2e-5
        errs.append(abs(fd - g[e]) / np.abs(g).max())
    w0 = 2 * np.pi * r.initial_frequencies[0]
    gain = r.omega / w0
    path = _out(outdir, "frequency_beam.png")
    if path:
        fig, axs = plt.subplots(2, 1, figsize=(9, 5.2))
        viz.plot_density(prob.mesh, r.xphys, ax=axs[0],
                         title=f"omega1 = {r.omega:.4g} (uniform design {w0:.4g}), grayness {r.grayness:.3f}")
        it = [hh["iter"] for hh in r.history]
        axs[1].plot(it, [hh["omega"] for hh in r.history], label="omega1")
        axs[1].plot(it, [2 * np.pi * hh["frequency_2"] for hh in r.history], "--", label="omega2")
        axs[1].set_xlabel("iteration")
        axs[1].legend()
        viz.save(fig, path)
    min_gain = 2.0 if level == "full" else 1.5     # the coarse quick mesh cannot resolve the full gain
    ok = gain > min_gain and abs(r.volume_fraction - 0.5) < 1e-3 and max(errs) < 1e-4
    return {"metrics": {"omega1_uniform": float(w0), "omega1": r.omega, "gain": float(gain),
                        "omega2_over_omega1": float(r.frequencies[1] / r.frequencies[0]),
                        "grayness": r.grayness, "iterations": len(r.history), "converged": r.converged,
                        "volume_fraction": r.volume_fraction, "sensitivity_fd_error": float(max(errs)),
                        "n_elements": int(prob.mesh.n_elements)},
            "figures": [path] if path else [], "passed": bool(ok),
            "criterion": "omega1 more than doubled (quick mesh: x1.5) with respect to the uniform design, volume 0.5, "
                         "eigenvalue sensitivity FD error < 1e-4"}


# --------------------------------------------------------------------------- multiple load cases
@benchmark("opt_multiload_symmetry", group="OPT", description=(
    "Two symmetric load cases (upward and downward tip load on a cantilever 2 x 1): the weighted-compliance "
    "SIMP design must be symmetric about the mid-plane, while a single load case is not; weighted-compliance "
    "sensitivities against finite differences."))
def multiload(level: str = "full", outdir=None):
    nx, ny = (80, 40) if level == "full" else (40, 20)
    m = M.structured_quad(nx, ny, 2.0, 1.0)
    tip = m.nodes_where(lambda x: np.isclose(x[:, 0], 2.0) & np.isclose(x[:, 1], 0.5))
    bc = [DirichletBC(m.node_sets["left"], (0, 1))]
    up, down = LoadCase(bc, [NodalLoad(tip, np.array([0.0, 1.0]))]), LoadCase(bc, [NodalLoad(tip, np.array([0.0, -1.0]))])
    mat = Material(E=1.0, nu=0.3)
    opts = SIMPOptions(volfrac=0.4, rmin=3 * 2.0 / nx, max_iter=200)
    r2 = run_simp(TopologyProblem(m, mat, [up, down], weights=[1.0, 1.0]), opts)
    c = m.centroids()
    mirror = np.lexsort((np.round(1.0 - c[:, 1], 9), np.round(c[:, 0], 9)))
    order = np.lexsort((np.round(c[:, 1], 9), np.round(c[:, 0], 9)))
    asym = float(np.abs(r2.xphys[order] - r2.xphys[mirror]).max())
    prob = TopologyProblem(m, mat, [up, down], weights=[0.3, 0.7])
    rng = np.random.default_rng(0)
    x = rng.uniform(0.3, 0.7, m.n_elements)
    _, g = compliance_and_gradient(prob, opts, x)
    errs = []
    for e in rng.choice(m.n_elements, 5, replace=False):
        d = np.zeros_like(x)
        d[e] = 1e-4
        fd = (compliance_and_gradient(prob, opts, x + d)[0] - compliance_and_gradient(prob, opts, x - d)[0]) / 2e-4
        errs.append(abs(fd - g[e]) / np.abs(g).max())
    path = _out(outdir, "multiload.png")
    if path:
        r1 = run_simp(TopologyProblem(m, mat, down), opts)
        fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
        viz.plot_density(m, r1.xphys, ax=axs[0], title="one load case (downward)")
        viz.plot_density(m, r2.xphys, ax=axs[1], title="two load cases (up and down)")
        viz.save(fig, path)
    ok = asym < 1e-6 and max(errs) < 1e-5 and abs(r2.volume_fraction - 0.4) < 1e-3
    return {"metrics": {"weighted_compliance": r2.compliance, "asymmetry": asym, "iterations": len(r2.history),
                        "sensitivity_fd_error": float(max(errs))},
            "figures": [path] if path else [], "passed": bool(ok),
            "criterion": "two-case design symmetric (max density difference < 1e-6), volume exact, "
                         "FD error < 1e-5"}
