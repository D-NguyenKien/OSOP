# Copyright (c) 2026 Dr. D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""FEM verification benchmarks (analytical solutions + reference solver)."""
from __future__ import annotations

import numpy as np

from .. import mesh as M
from ..fem import dirichlet_dofs, element_stress, nodal_average, solve
from ..io import ccx_available, run_ccx
from ..model import DirichletBC, LoadCase, Material, Mesh, NodalLoad, TractionLoad
from .analytic import TimoshenkoCantilever, kirsch_stress, kirsch_traction
from .errors import convergence_rate, energy_error
from .registry import benchmark


def _patch_mesh(etype: str) -> Mesh:
    if etype == "tet4":
        return M.generate({"type": "box", "L": 2.0, "W": 1.0, "H": 1.5}, h=0.4)
    spec = {"type": "plate_with_hole", "W": 3.0, "H": 2.0, "R": 0.7}
    return M.generate(spec, h=0.35, quad=(etype == "quad4"))


@benchmark("fem_patch_test", group="FEM", description=(
    "Patch test: a linear displacement field imposed on the boundary of an unstructured mesh "
    "must be reproduced exactly (to round-off) by tri3, quad4 and tet4 elements."))
def patch_test(level: str = "full"):
    out = {}
    for etype in ("tri3", "quad4", "tet4"):
        m = _patch_mesh(etype)
        d = m.dim
        A = np.array([[1e-3, 2e-3, -5e-4], [-1e-3, 3e-3, 1e-3], [5e-4, 1e-3, -2e-3]])[:d, :d]
        b = np.array([1e-3, -2e-3, 5e-4])[:d]

        def field(x):
            return x @ A.T + b

        # boundary nodes = nodes of boundary facets (all named sets) -> impose exact field
        bnodes = np.unique(np.concatenate(list(m.facet_sets.values())))
        bcs = [DirichletBC(bnodes, tuple(range(d)), value=field)]
        mat = Material(E=200e3, nu=0.3)
        r = solve(m, mat, LoadCase(bcs=bcs))
        err = np.abs(r.displacement - field(m.nodes)).max() / np.abs(field(m.nodes)).max()
        sig = element_stress(m, mat, r.u)
        sig_spread = float((sig.max(0) - sig.min(0)).max() / np.abs(sig).max())
        out[etype] = {"rel_disp_error": float(err), "stress_spread": sig_spread,
                      "n_elements": int(m.n_elements), "interior_nodes": int(m.n_nodes - len(bnodes))}
    worst = max(max(v["rel_disp_error"], v["stress_spread"]) for v in out.values())
    return {"metrics": out, "criterion": "max relative error < 1e-8", "passed": worst < 1e-8}


@benchmark("fem_cantilever_timoshenko", group="FEM", description=(
    "Plane-stress cantilever with parabolic end shear (exact Timoshenko-Goodier solution). "
    "Mesh refinement study: tip deflection error and energy-norm error convergence rate (expected ~1)."))
def cantilever(level: str = "full"):
    ex = TimoshenkoCantilever()
    mat = Material(E=ex.E, nu=ex.nu)
    sizes = [(8, 2), (16, 4), (32, 8), (64, 16)] if level == "full" else [(8, 2), (16, 4), (32, 8)]
    rows = {}
    for etype in ("quad4", "tri3"):
        hs, errs, tips = [], [], []
        for nx, ny in sizes:
            m = (M.structured_quad if etype == "quad4" else M.structured_tri)(nx, ny, ex.L, ex.D)
            m.nodes[:, 1] -= ex.D / 2
            left = m.node_sets["left"]
            bcs = [DirichletBC(left, (0, 1), value=ex.displacement)]
            lc = LoadCase(bcs=bcs, loads=[TractionLoad(m.facet_sets["right"], ex.end_traction)])
            r = solve(m, mat, lc)
            tip = m.nodes_where(lambda x: (np.abs(x[:, 0] - ex.L) < 1e-9) & (np.abs(x[:, 1]) < 1e-9))
            tips.append(float(r.displacement[tip[0], 1]))
            e, ref = energy_error(m, mat, r.u, ex.stress)
            hs.append(ex.L / nx)
            errs.append(e / ref)
        rows[etype] = {
            "h": hs, "tip_deflection": tips, "tip_exact": ex.tip_deflection,
            "tip_rel_error": [abs(t - ex.tip_deflection) / ex.tip_deflection for t in tips],
            "energy_rel_error": errs, "energy_rate": convergence_rate(hs, errs),
        }
    tip_tol = 0.01 if level == "full" else 0.02
    passed = (rows["quad4"]["tip_rel_error"][-1] < tip_tol and rows["quad4"]["energy_rate"] > 0.85
              and rows["tri3"]["energy_rate"] > 0.85)
    return {"metrics": rows, "criterion": "quad4 finest tip error < 1% (2% quick); asymptotic energy rate > 0.85 (theory: 1)",
            "passed": bool(passed)}


def kirsch_problem(h: float, a: float = 1.0, W: float = 5.0, refine_hole: float | None = None,
                   mesh: Mesh | None = None):
    """Quarter plate with hole, exact Kirsch tractions on the outer edges."""
    if mesh is None:
        ref = [{"near": "hole", "size": refine_hole, "dist": 2.0}] if refine_hole else None
        mesh = M.generate({"type": "plate_with_hole", "W": W, "H": W, "R": a}, h=h, refine=ref)
    right, top = kirsch_traction(a, 1.0)
    lc = LoadCase(
        bcs=[DirichletBC(mesh.node_sets["left"], (0,)), DirichletBC(mesh.node_sets["bottom"], (1,))],
        loads=[TractionLoad(mesh.facet_sets["right"], right), TractionLoad(mesh.facet_sets["top"], top)],
    )
    return mesh, lc


@benchmark("fem_kirsch_plate", group="FEM", description=(
    "Plate with circular hole under uniaxial tension (Kirsch). Exact tractions on a finite "
    "quarter model; stress concentration factor Kt=3 and energy-norm convergence."))
def kirsch(level: str = "full"):
    mat = Material(E=1.0, nu=0.3)
    hs = [0.4, 0.2, 0.1, 0.05] if level == "full" else [0.4, 0.2, 0.1]
    out = {"h": [], "n_dofs": [], "Kt": [], "energy_rel_error": []}
    for h in hs:
        m, lc = kirsch_problem(h)
        r = solve(m, mat, lc)
        sig_n = nodal_average(m, element_stress(m, mat, r.u))
        top = np.argmin(np.hypot(m.nodes[:, 0], m.nodes[:, 1] - 1.0))
        e, ref = energy_error(m, mat, r.u, lambda p: kirsch_stress(p))
        out["h"].append(h)
        out["n_dofs"].append(int(m.n_dofs))
        out["Kt"].append(float(sig_n[top, 0]))
        out["energy_rel_error"].append(e / ref)
    out["energy_rate"] = convergence_rate(out["h"], out["energy_rel_error"])
    out["Kt_exact"] = 3.0
    kt_err = [abs(k - 3.0) / 3.0 for k in out["Kt"]]
    out["Kt_rel_error"] = kt_err
    ok = all(np.diff(kt_err) < 0) and out["energy_rate"] > 0.8
    if level == "full":
        ok = ok and kt_err[-1] < 0.05
    return {"metrics": out, "criterion": "Kt error decreases monotonically (finest < 5% in full run); "
            "asymptotic energy rate > 0.8", "passed": bool(ok)}


@benchmark("fem_crosscheck_calculix", group="FEM", description=(
    "Same mesh, loads and constraints solved by OSOP and by CalculiX (ccx): 3D tet4 bracket "
    "and 2D plate. Reports max nodal displacement difference."))
def crosscheck_ccx(level: str = "full"):
    if not ccx_available():
        return {"metrics": {}, "criterion": "CalculiX not installed", "passed": None, "skipped": True}
    out = {}
    mat = Material(E=70e3, nu=0.33, thickness=8.0)
    m = M.generate({"type": "bracket3d"}, h=4.0 if level == "full" else 6.0)
    lc = LoadCase(bcs=[DirichletBC(np.concatenate([m.node_sets["bolt1"], m.node_sets["bolt2"]]), (0, 1, 2))],
                  loads=[TractionLoad(m.facet_sets["load"], np.array([0.0, -2.0, 0.5]))])
    r = solve(m, mat, lc)
    fx, v = dirichlet_dofs(m, lc.bcs)
    uc = run_ccx(m, mat, r.F, fx, v)
    out["tet4_bracket3d"] = {"n_dofs": int(m.n_dofs),
                             "rel_max_diff": float(np.abs(uc - r.u).max() / np.abs(r.u).max()),
                             "max_disp_osop": float(np.abs(r.u).max()), "max_disp_ccx": float(np.abs(uc).max())}
    m2 = M.generate({"type": "bracket"}, h=4.0)
    mat2 = Material(E=70e3, nu=0.33, thickness=8.0)
    lc2 = LoadCase(bcs=[DirichletBC(np.concatenate([m2.node_sets["bolt1"], m2.node_sets["bolt2"]]), (0, 1))],
                   loads=[NodalLoad(m2.node_sets["load"], np.array([0.0, -1000.0]))])
    r2 = solve(m2, mat2, lc2)
    fx2, v2 = dirichlet_dofs(m2, lc2.bcs)
    uc2 = run_ccx(m2, mat2, r2.F, fx2, v2)
    out["tri3_bracket2d"] = {"n_dofs": int(m2.n_dofs),
                             "rel_max_diff": float(np.abs(uc2 - r2.u).max() / np.abs(r2.u).max()),
                             "note": "ccx expands 2D CPS3 into 3D wedge elements, so ~1% difference is expected"}
    passed = out["tet4_bracket3d"]["rel_max_diff"] < 1e-5 and out["tri3_bracket2d"]["rel_max_diff"] < 0.02
    return {"metrics": out, "criterion": "3D: < 1e-5 relative; 2D: < 2%", "passed": bool(passed)}


@benchmark("fem_3d_cantilever", group="FEM", description=(
    "3D tet4 cantilever beam (box) under end shear vs Timoshenko beam theory: convergence "
    "of tip deflection under mesh refinement (linear tets are stiff in bending)."))
def cantilever3d(level: str = "full"):
    L, b, hgt = 10.0, 1.0, 1.0
    mat = Material(E=1000.0, nu=0.3)
    P = 1.0
    I = b * hgt**3 / 12
    G = mat.E / (2 * (1 + mat.nu))
    k = 10 * (1 + mat.nu) / (12 + 11 * mat.nu)
    exact = P * L**3 / (3 * mat.E * I) + P * L / (k * G * b * hgt)
    hs = [0.5, 0.25, 0.125] if level == "full" else [0.5, 0.25]
    tips, dofs = [], []
    for h in hs:
        m = M.generate({"type": "box", "L": L, "W": b, "H": hgt}, h=h)
        lc = LoadCase(bcs=[DirichletBC(m.node_sets["xmin"], (0, 1, 2))],
                      loads=[TractionLoad(m.facet_sets["xmax"], np.array([0, 0, -P / (b * hgt)]))])
        r = solve(m, mat, lc, method="direct")
        tip = m.node_sets["xmax"]
        tips.append(float(-r.displacement[tip, 2].mean()))
        dofs.append(int(m.n_dofs))
    errs = [abs(t - exact) / exact for t in tips]
    return {"metrics": {"h": hs, "n_dofs": dofs, "tip_deflection": tips, "beam_theory": exact,
                        "rel_error": errs},
            "criterion": "error decreases monotonically; finest error < 10% (20% quick) - linear tets "
                         "are stiff in bending",
            "passed": bool(all(np.diff(errs) < 0) and errs[-1] < (0.10 if level == "full" else 0.20))}
