# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Optimisation and adaptive-mesh benchmarks."""
from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np

from .. import mesh as M
from ..amr.adapt import AdaptiveTopologyOptions, AMROptions, adaptive_fem, adaptive_topology
from ..fem import solve
from ..model import DirichletBC, LoadCase, Material, Mesh, NodalLoad, TractionLoad
from ..opt.shape_rbf import HoleShapeProblem, solve_hole_shape
from ..opt.sizing import TrussSizingProblem, solve_sizing, ten_bar_truss
from ..opt.beso import BESOOptions, run_beso
from ..opt.topology import SIMPOptions, TopologyProblem, compliance_and_gradient, run_simp
from .. import viz
from .analytic import kirsch_stress
from .errors import energy_error
from .fem_benchmarks import kirsch_problem
from .registry import benchmark


def _out(outdir, name):
    if outdir is None:
        return None
    os.makedirs(outdir, exist_ok=True)
    return os.path.join(outdir, name)


# --------------------------------------------------------------------------- MBB (SIMP-OC)
def mbb_problem(nx=60, ny=20):
    m = M.structured_quad(nx, ny, float(nx), float(ny))
    corner = m.nodes_where(lambda x: (np.isclose(x[:, 0], nx)) & (np.isclose(x[:, 1], 0)))
    topleft = m.nodes_where(lambda x: (np.isclose(x[:, 0], 0)) & (np.isclose(x[:, 1], ny)))
    lc = LoadCase(bcs=[DirichletBC(m.node_sets["left"], (0,)), DirichletBC(corner, (1,))],
                  loads=[NodalLoad(topleft, np.array([0.0, -1.0]))])
    return TopologyProblem(m, Material(E=1.0, nu=0.3), lc)


@benchmark("opt_mbb_simp", group="OPT", description=(
    "MBB beam (half model, 60x20 quad4, volume fraction 0.5, p=3): SIMP + density filter + OC. "
    "Checks volume constraint, convergence and analytic sensitivities vs finite differences."))
def mbb(level: str = "full", outdir=None):
    nx, ny = (60, 20) if level == "full" else (30, 10)
    prob = mbb_problem(nx, ny)
    opts = SIMPOptions(volfrac=0.5, penal=3.0, rmin=0.04 * nx, max_iter=300)
    res = run_simp(prob, opts)
    # sensitivity verification
    rng = np.random.default_rng(0)
    x = rng.uniform(0.3, 0.7, prob.mesh.n_elements)
    c, g = compliance_and_gradient(prob, opts, x)
    errs = []
    for e in rng.choice(prob.mesh.n_elements, 5, replace=False):
        d = np.zeros_like(x)
        d[e] = 1e-3
        fd = (compliance_and_gradient(prob, opts, x + d)[0] - compliance_and_gradient(prob, opts, x - d)[0]) / 2e-3
        errs.append(abs(fd - g[e]) / max(abs(g).max(), 1e-30))
    path = _out(outdir, "mbb_simp.png")
    if path:
        fig, ax = plt.subplots(2, 1, figsize=(8, 5.5))
        full = np.concatenate([res.xphys.reshape(nx, ny)[::-1], res.xphys.reshape(nx, ny)])
        ax[0].imshow(1 - full.T, cmap="gray", origin="lower", vmin=0, vmax=1)
        ax[0].set_title(f"MBB beam (mirrored) - compliance {res.compliance:.2f}")
        ax[0].axis("off")
        ax[1].plot([h["compliance"] for h in res.history])
        ax[1].set_xlabel("iteration")
        ax[1].set_ylabel("compliance")
        ax[1].grid(alpha=0.3)
        viz.save(fig, path)
    m = {"compliance": res.compliance, "initial_compliance": res.history[0]["compliance"],
         "volume_fraction": res.volume_fraction, "iterations": len(res.history),
         "converged": res.converged, "grayness": res.grayness,
         "max_rel_sensitivity_error": float(max(errs)), "n_elements": int(prob.mesh.n_elements)}
    ok = (abs(res.volume_fraction - 0.5) < 1e-4 and res.converged and max(errs) < 1e-4
          and res.compliance < 0.5 * m["initial_compliance"])
    return {"metrics": m, "figures": [path] if path else [],
            "criterion": "|V-0.5|<1e-4, converged, FD sensitivity error < 1e-4, compliance halved",
            "passed": bool(ok)}


@benchmark("opt_mbb_beso_heaviside", group="OPT", description=(
    "MBB beam: crisp 0/1 designs by two routes - SIMP with Heaviside projection (beta continuation "
    "1 -> 32, OC update) and soft-kill BESO (bi-directional evolutionary optimization) - against "
    "plain SIMP-OC. Checks convergence, the volume constraint, agreement of the two crisp designs "
    "and projected sensitivities vs finite differences."))
def mbb_beso_heaviside(level: str = "full", outdir=None):
    nx, ny = (60, 20) if level == "full" else (30, 10)
    prob = mbb_problem(nx, ny)
    rmin = max(0.04 * nx, 2.0)  # projection needs a filter radius of at least ~2 elements
    base = dict(volfrac=0.5, penal=3.0, rmin=rmin, max_iter=400)
    runs = {"simp_oc": run_simp(prob, SIMPOptions(**base)),
            "simp_oc_heaviside": run_simp(prob, SIMPOptions(**base, projection=True)),
            "beso": run_beso(prob, BESOOptions(volfrac=0.5, rmin=rmin))}
    # projected sensitivities vs central finite differences at several beta, evaluated at the
    # (connected) SIMP design - a random field projected with a large beta is nearly singular
    o = SIMPOptions(**base, projection=True)
    rng = np.random.default_rng(1)
    x = runs["simp_oc"].x
    fd_err = {}
    for beta in (1.0, 8.0, 32.0):
        _, g = compliance_and_gradient(prob, o, x, beta)
        errs = []
        for e in rng.choice(prob.mesh.n_elements, 5, replace=False):
            d = np.zeros_like(x)
            d[e] = 1e-5
            fd = (compliance_and_gradient(prob, o, x + d, beta)[0]
                  - compliance_and_gradient(prob, o, x - d, beta)[0]) / 2e-5
            errs.append(abs(fd - g[e]) / max(abs(g).max(), 1e-30))
        fd_err[f"beta_{beta:g}"] = float(max(errs))
    m = {k: {"compliance": r.compliance, "volume_fraction": r.volume_fraction, "iterations": len(r.history),
             "converged": r.converged, "grayness": r.grayness} for k, r in runs.items()}
    m["max_rel_sensitivity_error"] = fd_err
    hv, beso = runs["simp_oc_heaviside"], runs["beso"]
    m["beso_vs_heaviside_rel_diff"] = abs(beso.compliance - hv.compliance) / hv.compliance
    path = _out(outdir, "mbb_beso_heaviside.png")
    if path:
        fig, ax = plt.subplots(3, 1, figsize=(8, 7.5))
        for a, (k, r) in zip(ax, runs.items()):
            full = np.concatenate([r.xphys.reshape(nx, ny)[::-1], r.xphys.reshape(nx, ny)])
            a.imshow(1 - full.T, cmap="gray", origin="lower", vmin=0, vmax=1)
            a.set_title(f"{k}: compliance {r.compliance:.1f}, grayness {r.grayness:.3f}, "
                        f"{len(r.history)} iterations")
            a.axis("off")
        viz.save(fig, path)
    ok = (all(r.converged for r in runs.values())
          and all(abs(r.volume_fraction - 0.5) < 1e-3 for r in runs.values())
          and hv.grayness < 0.01 and m["beso_vs_heaviside_rel_diff"] < 0.03
          and max(fd_err.values()) < 1e-4)
    return {"metrics": m, "figures": [path] if path else [],
            "criterion": "all converged with |V-0.5|<1e-3; Heaviside design grayness < 0.01; BESO compliance "
                         "within 3% of the Heaviside design; projected FD sensitivity error < 1e-4 "
                         "(beta = 1, 8, 32)",
            "passed": bool(ok)}


# --------------------------------------------------------------------------- 10-bar sizing
@benchmark("opt_sizing_10bar", group="OPT", description=(
    "Classic 10-bar truss (P=100 kips, E=1e4 ksi, rho=0.1 lb/in3, |stress|<=25 ksi, |u|<=2 in, "
    "A>=0.1 in2). Literature optimum 5060.8 lb (Haftka & Gurdal); stress-only case 1593.2 lb."))
def ten_bar(level: str = "full", outdir=None):
    mesh, mat, lc = ten_bar_truss()
    r1 = solve_sizing(TrussSizingProblem(mesh, mat, lc, stress_limit=25.0, disp_limit=2.0))
    r2 = solve_sizing(TrussSizingProblem(mesh, mat, lc, stress_limit=25.0, disp_limit=None))
    ref1, ref2 = 5060.8, 1593.2
    path = _out(outdir, "truss10.png")
    if path:
        fig, ax = plt.subplots(figsize=(7, 3.8))
        A = r1["areas"]
        for e, (a, b) in enumerate(mesh.elements):
            p = mesh.nodes[[a, b]]
            ax.plot(p[:, 0], p[:, 1], color="#c0392b" if r1["stress"][e] > 0 else "#2c5d8f",
                    lw=0.5 + 0.25 * A[e])
            diag = np.all(np.abs(p[1] - p[0]) > 1e-9)
            pos = p[0] + (0.25 if diag else 0.5) * (p[1] - p[0])
            ax.text(*pos, f"A{e + 1}={A[e]:.2f}", fontsize=7, ha="center", va="bottom",
                    bbox={"fc": "white", "ec": "none", "alpha": 0.8, "pad": 0.5})
        ax.plot(*mesh.nodes[[4, 5]].T, "k^", ms=9)
        for n in (1, 3):
            ax.annotate("", xy=mesh.nodes[n], xytext=mesh.nodes[n] + [0, 70],
                        arrowprops={"arrowstyle": "->", "color": "k", "lw": 1.5})
        ax.set_aspect("equal")
        ax.set_title(f"10-bar truss: W = {r1['weight']:.2f} lb (ref. {ref1})  red=tension")
        ax.axis("off")
        viz.save(fig, path)
    m = {"case_stress_disp": {"weight": r1["weight"], "reference": ref1, "areas": r1["areas"],
                              "max_stress_ratio": r1["max_stress_ratio"], "max_disp_ratio": r1["max_disp_ratio"],
                              "iterations": r1["n_iter"]},
         "case_stress_only": {"weight": r2["weight"], "reference": ref2, "areas": r2["areas"]}}
    ok = abs(r1["weight"] - ref1) / ref1 < 1e-3 and abs(r2["weight"] - ref2) / ref2 < 1e-3 \
        and r1["max_stress_ratio"] < 1 + 1e-6 and r1["max_disp_ratio"] < 1 + 1e-6
    return {"metrics": m, "figures": [path] if path else [],
            "criterion": "both weights within 0.1% of literature; constraints satisfied", "passed": bool(ok)}


# --------------------------------------------------------------------------- RBF shape
def biaxial_hole_loadcase(sx=1.0, sy=2.0):
    def lcf(m):
        return LoadCase(bcs=[DirichletBC(m.node_sets["left"], (0,)), DirichletBC(m.node_sets["bottom"], (1,))],
                        loads=[TractionLoad(m.facet_sets["right"], np.array([sx, 0.0])),
                               TractionLoad(m.facet_sets["top"], np.array([0.0, sy]))])
    return lcf


@benchmark("opt_rbf_hole_shape", group="OPT", description=(
    "RBF shape optimisation of a hole under biaxial stress (sx:sy = 1:2) at constant hole area. "
    "Theory (infinite plate): optimum is an ellipse with axis ratio sy/sx = 2 and uniform "
    "hoop stress sx+sy = 3 (circle: peak 5). Gradients by the semi-analytic adjoint method, checked "
    "against central finite differences."))
def rbf_hole(level: str = "full", outdir=None):
    h, hs = (0.8, 0.03) if level == "full" else (1.0, 0.05)
    m = M.generate({"type": "plate_with_hole", "W": 10, "H": 10, "R": 1}, h=h,
                   refine=[{"near": "hole", "size": hs, "dist": 3.0}])
    prob = HoleShapeProblem(m, Material(1.0, 0.3), biaxial_hole_loadcase(), n_ctrl=6)
    r = solve_hole_shape(prob, maxiter=60)
    hole = m.node_sets["hole"]
    pts = r["mesh"].nodes[hole]
    ax_x, ax_y = pts[:, 0].max(), pts[:, 1].max()
    ratio = ax_y / ax_x
    path = _out(outdir, "rbf_hole.png")
    if path:
        fig, axs = plt.subplots(1, 2, figsize=(10, 4.4))
        from ..fem.post import element_stress, nodal_average, von_mises
        for a, mm, title in ((axs[0], m, "initial (circle)"), (axs[1], r["mesh"], "optimised (RBF)")):
            res = solve(mm, prob.material, prob.loadcase_fn(mm))
            vm = nodal_average(mm, von_mises(element_stress(mm, prob.material, res.u)))
            viz.plot_field(mm, vm, ax=a, title=f"{title}: max von Mises {vm.max():.2f}", vmin=0, vmax=5,
                           cmap="turbo")
            a.set_xlim(0, 3)
            a.set_ylim(0, 3)
        t = np.linspace(0, np.pi / 2, 50)
        a_e = 1 / np.sqrt(2)
        axs[1].plot(a_e * np.cos(t), 2 * a_e * np.sin(t), "w--", lw=1, label="ideal ellipse 1:2")
        axs[1].legend(loc="upper right", fontsize=8)
        viz.save(fig, path)
    m_ = {"max_vm_initial": r["max_vm0"], "max_vm_optimised": r["max_vm"], "theory_optimum": 3.0,
          "axis_ratio": float(ratio), "axis_ratio_theory": 2.0, "semi_axes": [float(ax_x), float(ax_y)],
          "area_change": r["area_change"], "iterations": r["n_iter"], "design": r["design"],
          "n_dofs": int(m.n_dofs), "adjoint_gradient_error": r["gradient_check"]}
    ok = abs(ratio - 2) / 2 < 0.15 and r["max_vm"] < 0.75 * r["max_vm0"] and abs(r["area_change"]) < 1e-6 \
        and r["gradient_check"] < 1e-4
    return {"metrics": m_, "figures": [path] if path else [],
            "criterion": "axis ratio within 15% of 2; peak stress reduced > 25%; hole area preserved; "
                         "adjoint gradient within 1e-4 of finite differences",
            "passed": bool(ok)}


# --------------------------------------------------------------------------- AMR (FEM)
@benchmark("amr_kirsch", group="AMR", description=(
    "Error-driven AMR (ZZ estimator, equidistribution) on the Kirsch problem vs uniform "
    "refinement, measured with the EXACT energy error.  Research question 1: lower error at the "
    "same number of DOF?"))
def amr_kirsch(level: str = "full", outdir=None):
    mat = Material(1.0, 0.3)
    spec = {"type": "plate_with_hole", "W": 5, "H": 5, "R": 1}

    def lcf(m):
        return kirsch_problem(0, mesh=m)[1]

    def ex(m, u):
        return energy_error(m, mat, u, kirsch_stress)

    tgt = 0.005 if level == "full" else 0.01
    hist = adaptive_fem(spec, 0.8, mat, lcf, AMROptions(target_rel_error=tgt, max_cycles=7), ex)
    uni = []
    for h in ([0.2, 0.1, 0.05, 0.025] if level == "full" else [0.2, 0.1, 0.05]):
        mm = M.generate(spec, h=h)
        r = solve(mm, mat, lcf(mm))
        e, n = ex(mm, r.u)
        uni.append({"h": h, "n_dofs": int(mm.n_dofs), "exact_rel_error": e / n})
    ad = [{k: v for k, v in rec.items() if k not in ("mesh", "u")} for rec in hist]
    # DOF needed by uniform refinement to reach the final adaptive error (log-log interpolation)
    ud = np.log([u["n_dofs"] for u in uni])
    ue = np.log([u["exact_rel_error"] for u in uni])
    slope, icpt = np.polyfit(ue, ud, 1)
    final = ad[-1]
    uniform_dofs_needed = float(np.exp(icpt + slope * np.log(final["exact_rel_error"])))
    path = _out(outdir, "amr_kirsch.png")
    if path:
        fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
        axs[0].loglog([u["n_dofs"] for u in uni], [u["exact_rel_error"] for u in uni], "o-", label="uniform")
        axs[0].loglog([a["n_dofs"] for a in ad], [a["exact_rel_error"] for a in ad], "s-", label="adaptive (exact)")
        axs[0].loglog([a["n_dofs"] for a in ad], [a["est_rel_error"] for a in ad], "x--", label="adaptive (estimated)")
        axs[0].set_xlabel("DOF")
        axs[0].set_ylabel("relative energy error")
        axs[0].grid(alpha=0.3, which="both")
        axs[0].legend()
        viz.plot_mesh(hist[-1]["mesh"], ax=axs[1], lw=0.15,
                      title=f"final adaptive mesh ({final['n_dofs']} DOF)")
        axs[1].set_xlim(0, 3)
        axs[1].set_ylim(0, 3)
        viz.save(fig, path)
    eff = [a["effectivity"] for a in ad[1:]]
    m = {"adaptive": ad, "uniform": uni, "uniform_dofs_for_same_error": uniform_dofs_needed,
         "dof_saving_factor": uniform_dofs_needed / final["n_dofs"], "effectivity_range": [min(eff), max(eff)]}
    ok = m["dof_saving_factor"] > 2 and 0.8 < min(eff) and max(eff) < 1.25
    return {"metrics": m, "figures": [path] if path else [],
            "criterion": "uniform refinement needs > 2x more DOF for the same exact error; "
                         "estimator effectivity in [0.8, 1.25]", "passed": bool(ok)}


@benchmark("amr_kirsch_3d", group="AMR", description=(
    "3D error-driven AMR with tet4 elements: thick quarter plate with a cylindrical hole in plane "
    "strain (w = 0 on both faces), for which the Kirsch solution is exact in 3D. ZZ estimator, "
    "equidistribution and remeshing of the CAD geometry vs uniform refinement, measured with the "
    "EXACT energy error."))
def amr_kirsch_3d(level: str = "full", outdir=None):
    from .analytic import kirsch_stress_3d, kirsch_traction
    mat = Material(1.0, 0.3)
    spec = {"type": "plate_with_hole_3d", "W": 5.0, "H": 5.0, "R": 1.0, "T": 0.5}
    right, top = kirsch_traction(1.0, 1.0)

    def pad(f):
        return lambda p: np.column_stack([f(p[:, :2]), np.zeros(len(p))])

    def lcf(m):
        return LoadCase(
            bcs=[DirichletBC(m.node_sets["left"], (0,)), DirichletBC(m.node_sets["bottom"], (1,)),
                 DirichletBC(np.concatenate([m.node_sets["front"], m.node_sets["back"]]), (2,))],
            loads=[TractionLoad(m.facet_sets["right"], pad(right)), TractionLoad(m.facet_sets["top"], pad(top))])

    def ex(m, u):
        return energy_error(m, mat, u, lambda p: kirsch_stress_3d(p, nu=mat.nu))

    tgt = 0.03 if level == "full" else 0.045
    hist = adaptive_fem(spec, 0.8, mat, lcf, AMROptions(target_rel_error=tgt, max_cycles=6, h_min=0.03,
                                                         h_max=1.0), ex)
    uni = []
    for h in ([0.8, 0.5, 0.35, 0.25, 0.18, 0.13] if level == "full" else [0.8, 0.5, 0.35, 0.25]):
        mm = M.generate(spec, h=h)
        r = solve(mm, mat, lcf(mm))
        e, n = ex(mm, r.u)
        uni.append({"h": h, "n_dofs": int(mm.n_dofs), "exact_rel_error": e / n})
    ad = [{k: v for k, v in rec.items() if k not in ("mesh", "u")} for rec in hist]
    ud = np.log([u["n_dofs"] for u in uni])
    ue = np.log([u["exact_rel_error"] for u in uni])
    slope, icpt = np.polyfit(ue, ud, 1)  # least squares: robust to the scatter of 3D meshes
    final = ad[-1]
    uniform_dofs_needed = float(np.exp(icpt + slope * np.log(final["exact_rel_error"])))
    path = _out(outdir, "amr_kirsch_3d.png")
    if path:
        fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
        axs[0].loglog([u["n_dofs"] for u in uni], [u["exact_rel_error"] for u in uni], "o-", label="uniform")
        axs[0].loglog([a["n_dofs"] for a in ad], [a["exact_rel_error"] for a in ad], "s-", label="adaptive (exact)")
        axs[0].loglog([a["n_dofs"] for a in ad], [a["est_rel_error"] for a in ad], "x--", label="adaptive (estimated)")
        axs[0].set_xlabel("DOF")
        axs[0].set_ylabel("relative energy error")
        axs[0].grid(alpha=0.3, which="both")
        axs[0].legend()
        fm = hist[-1]["mesh"]
        face = Mesh(fm.nodes[:, :2], fm.facet_sets["front"], "tri3")
        viz.plot_mesh(face, ax=axs[1], lw=0.2, title=f"final 3D mesh, face z = 0 ({final['n_dofs']} DOF)")
        axs[1].set_xlim(0, 3)
        axs[1].set_ylim(0, 3)
        viz.save(fig, path)
    eff = [a["effectivity"] for a in ad[1:]]
    m = {"adaptive": ad, "uniform": uni, "uniform_dofs_for_same_error": uniform_dofs_needed,
         "dof_saving_factor": uniform_dofs_needed / final["n_dofs"], "effectivity_range": [min(eff), max(eff)]}
    ok = m["dof_saving_factor"] > 2 and 0.7 < min(eff) and max(eff) < 1.3
    return {"metrics": m, "figures": [path] if path else [],
            "criterion": "uniform refinement needs > 2x more DOF for the same exact error; "
                         "estimator effectivity in [0.7, 1.3]", "passed": bool(ok)}


@benchmark("amr_kirsch_quadratic", group="AMR", description=(
    "Error-driven AMR with quadratic elements: tri6 on the 2D Kirsch plate and tet10 on the thick "
    "3D plate (plane strain, exact Kirsch solution). ZZ estimator with superconvergent patch "
    "recovery (SPR), equidistribution with the h^(2 + dim/2) element error model, vs uniform "
    "quadratic meshes, measured with the EXACT energy error."))
def amr_kirsch_quadratic(level: str = "full", outdir=None):
    from .analytic import kirsch_stress_3d, kirsch_traction
    mat = Material(1.0, 0.3)
    out, figs = {}, []
    # 2D, tri6
    spec2 = {"type": "plate_with_hole", "W": 5, "H": 5, "R": 1}

    def lcf2(m):
        return kirsch_problem(0, mesh=m)[1]

    def ex2(m, u):
        return energy_error(m, mat, u, kirsch_stress)

    # 3D, tet10
    spec3 = {"type": "plate_with_hole_3d", "W": 5.0, "H": 5.0, "R": 1.0, "T": 0.5}
    right, top = kirsch_traction(1.0, 1.0)

    def pad(f):
        return lambda p: np.column_stack([f(p[:, :2]), np.zeros(len(p))])

    def lcf3(m):
        return LoadCase(
            bcs=[DirichletBC(m.node_sets["left"], (0,)), DirichletBC(m.node_sets["bottom"], (1,)),
                 DirichletBC(np.concatenate([m.node_sets["front"], m.node_sets["back"]]), (2,))],
            loads=[TractionLoad(m.facet_sets["right"], pad(right)), TractionLoad(m.facet_sets["top"], pad(top))])

    def ex3(m, u):
        return energy_error(m, mat, u, lambda p: kirsch_stress_3d(p, nu=mat.nu))

    full = level == "full"
    cases = {
        "tri6_2d": (spec2, lcf2, ex2, AMROptions(target_rel_error=2e-4 if full else 1e-3, max_cycles=7, order=2,
                                                  h_max=2.0), [0.4, 0.2, 0.1, 0.05] if full else [0.4, 0.2, 0.1],
                    (0.8, 1.25)),
        "tet10_3d": (spec3, lcf3, ex3, AMROptions(target_rel_error=3e-3 if full else 6e-3, max_cycles=5, order=2,
                                                   h_max=1.5, h_min=0.03), [0.8, 0.5, 0.35, 0.25] if full
                     else [0.8, 0.5, 0.35], (0.7, 1.3)),
    }
    ok = True
    for name, (spec, lcf, ex, opts, hs, eff_rng) in cases.items():
        hist = adaptive_fem(spec, 1.0, mat, lcf, opts, ex)
        uni = []
        for h in hs:
            mm = M.generate(spec, h=h, order=2)
            r = solve(mm, mat, lcf(mm))
            e, n = ex(mm, r.u)
            uni.append({"h": h, "n_dofs": int(mm.n_dofs), "exact_rel_error": e / n})
        ad = [{k: v for k, v in rec.items() if k not in ("mesh", "u")} for rec in hist]
        slope, icpt = np.polyfit(np.log([u["exact_rel_error"] for u in uni]), np.log([u["n_dofs"] for u in uni]), 1)
        final = ad[-1]
        needed = float(np.exp(icpt + slope * np.log(final["exact_rel_error"])))
        eff = [a["effectivity"] for a in ad[1:]]
        out[name] = {"adaptive": ad, "uniform": uni, "uniform_dofs_for_same_error": needed,
                     "dof_saving_factor": needed / final["n_dofs"], "effectivity_range": [min(eff), max(eff)]}
        ok = ok and needed / final["n_dofs"] > 2 and eff_rng[0] < min(eff) and max(eff) < eff_rng[1]
        if name == "tri6_2d":
            out[name]["final_mesh"] = hist[-1]["mesh"]
    path = _out(outdir, "amr_kirsch_quadratic.png")
    if path:
        fig, axs = plt.subplots(1, 3, figsize=(15, 4.4))
        for ax, name in zip(axs[:2], cases):
            d = out[name]
            ax.loglog([u["n_dofs"] for u in d["uniform"]], [u["exact_rel_error"] for u in d["uniform"]], "o-",
                      label="uniform")
            ax.loglog([a["n_dofs"] for a in d["adaptive"]], [a["exact_rel_error"] for a in d["adaptive"]], "s-",
                      label="adaptive (exact)")
            ax.loglog([a["n_dofs"] for a in d["adaptive"]], [a["est_rel_error"] for a in d["adaptive"]], "x--",
                      label="adaptive (SPR estimate)")
            ax.set_title(name.replace("_", " "))
            ax.set_xlabel("DOF")
            ax.set_ylabel("relative energy error")
            ax.grid(alpha=0.3, which="both")
            ax.legend()
        viz.plot_mesh(out["tri6_2d"]["final_mesh"], ax=axs[2], lw=0.15, title="final adaptive tri6 mesh")
        axs[2].set_xlim(0, 3)
        axs[2].set_ylim(0, 3)
        viz.save(fig, path)
        figs.append(path)
    out["tri6_2d"].pop("final_mesh")
    return {"metrics": out, "figures": figs,
            "criterion": "for tri6 and tet10, uniform quadratic refinement needs > 2x more DOF for the same "
                         "exact error; SPR effectivity in [0.8, 1.25] (2D) and [0.7, 1.3] (3D) after the "
                         "first cycle", "passed": bool(ok)}


# --------------------------------------------------------------------------- adaptive topology
BRACKET_MAT = Material(E=70e3, nu=0.33, thickness=8.0, name="aluminium (MPa, mm)")


def bracket_loadcase(m):
    return LoadCase(bcs=[DirichletBC(np.concatenate([m.node_sets["bolt1"], m.node_sets["bolt2"]]), (0, 1))],
                    loads=[NodalLoad(m.node_sets["load"], np.array([0.0, -1000.0]))])


def bracket_passive(m):
    return m.element_sets["rings"], np.zeros(0, int)


@benchmark("amr_topology_bracket", group="AMR", description=(
    "Adaptive Structural Optimisation of the automotive bracket with bolt holes: SIMP-OC with 3 "
    "remeshing cycles driven by ZZ error + density gradient, design transfer and volume "
    "preservation, compared with SIMP-OC on a uniform mesh of the finest size."))
def amr_bracket(level: str = "full", outdir=None):
    hmin = 0.75 if level == "full" else 1.5
    so = SIMPOptions(volfrac=0.4, rmin=3.0, max_iter=150)
    ad = adaptive_topology({"type": "bracket"}, 4.0, BRACKET_MAT, bracket_loadcase, bracket_passive,
                           AdaptiveTopologyOptions(simp=so, cycles=3, iters_per_cycle=25,
                                                   final_iters=150, h_min=hmin, h_max=4.0))
    mu = M.generate({"type": "bracket"}, h=hmin)
    s, v = bracket_passive(mu)
    ru = run_simp(TopologyProblem(mu, BRACKET_MAT, bracket_loadcase(mu), s, v),
                  SIMPOptions(**{**so.__dict__, "max_iter": 225}))
    ra = ad["result"]
    path = _out(outdir, "amr_bracket.png")
    if path:
        fig, axs = plt.subplots(2, 2, figsize=(12, 6.4))
        viz.plot_density(ra.mesh, ra.xphys, ax=axs[0, 0],
                         title=f"adaptive: C={ra.compliance:.2f}, {ra.mesh.n_dofs} DOF, {ad['runtime_s']:.0f}s")
        viz.plot_mesh(ra.mesh, ax=axs[0, 1], lw=0.1, title="adaptive mesh (final cycle)")
        viz.plot_density(mu, ru.xphys, ax=axs[1, 0],
                         title=f"uniform h={hmin}: C={ru.compliance:.2f}, {mu.n_dofs} DOF, {ru.runtime_s:.0f}s")
        cyc = ad["cycles"]
        axs[1, 1].bar([f"cycle {c['cycle']}" for c in cyc], [c["n_dofs"] for c in cyc], color="#3b6ea8")
        axs[1, 1].axhline(mu.n_dofs, color="#c0392b", ls="--", label="uniform mesh DOF")
        axs[1, 1].set_ylabel("DOF")
        axs[1, 1].legend()
        viz.save(fig, path)
    m = {"adaptive": {"compliance": ra.compliance, "n_dofs": int(ra.mesh.n_dofs), "runtime_s": ad["runtime_s"],
                      "volume_fraction": ra.volume_fraction, "grayness": ra.grayness, "cycles": ad["cycles"]},
         "uniform": {"compliance": ru.compliance, "n_dofs": int(mu.n_dofs), "runtime_s": ru.runtime_s,
                     "volume_fraction": ru.volume_fraction, "grayness": ru.grayness,
                     "iterations": len(ru.history)}}
    m["compliance_diff_rel"] = (ra.compliance - ru.compliance) / ru.compliance
    m["dof_ratio"] = ra.mesh.n_dofs / mu.n_dofs
    m["speedup"] = ru.runtime_s / ad["runtime_s"]
    ok = abs(m["compliance_diff_rel"]) < 0.03 and m["dof_ratio"] < 0.8 and abs(ra.volume_fraction - 0.4) < 1e-3
    return {"metrics": m, "figures": [path] if path else [],
            "criterion": "compliance within 3% of uniform-mesh design, < 80% of its DOF, volume kept",
            "passed": bool(ok)}
