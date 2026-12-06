# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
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
    if etype in ("tet4", "tet10", "hex8", "hex20"):
        return M.generate({"type": "box", "L": 2.0, "W": 1.0, "H": 1.5}, h=0.4,
                          order=2 if etype in ("tet10", "hex20") else 1, quad=etype.startswith("hex"))
    if etype == "tri6":  # higher-order patch test needs straight-sided (affine) elements
        return M.generate({"type": "rectangle", "L": 3.0, "H": 2.0}, h=0.35, order=2)
    if etype in ("quad8_affine", "quad9_affine", "hex20_affine"):
        # quadratic fields are exact on affine (parallelogram / parallelepiped) elements only:
        # graded structured grid of rectangles / bricks
        rng = np.random.default_rng(3)
        if etype == "hex20_affine":
            m = M.structured_hex(4, 3, 3, 2.0, 1.5, 1.0)
        else:
            m = M.structured_quad(5, 4, 3.0, 2.0)
        for k in range(m.dim):  # random monotone grading of every coordinate direction
            xs = np.unique(m.nodes[:, k])
            new = xs.copy()
            new[1:-1] += rng.uniform(-0.25, 0.25, len(xs) - 2) * np.diff(xs)[:-1]
            m.nodes[:, k] = new[np.searchsorted(xs, m.nodes[:, k])]
        return M.quadratic(m, serendipity=etype != "quad9_affine")
    spec = {"type": "plate_with_hole", "W": 3.0, "H": 2.0, "R": 0.7}
    quad = etype in ("quad4", "quad8", "quad9")
    return M.generate(spec, h=0.35, quad=quad, order=2 if etype in ("quad8", "quad9") else 1,
                      serendipity=etype != "quad9")


def _bending_field(mat: Material, dim: int, a: float = 1.0):
    """Exact pure-bending solution (sigma_xx = a*y, all other stresses zero): a quadratic
    displacement field in equilibrium without body forces (plane stress in 2D)."""
    E, nu = mat.E, mat.nu

    def u(x):
        out = np.zeros_like(x)
        out[:, 0] = a * x[:, 0] * x[:, 1] / E
        if dim == 2:
            out[:, 1] = -a / (2 * E) * (x[:, 0] ** 2 + nu * x[:, 1] ** 2)
        else:
            out[:, 1] = -a / (2 * E) * (x[:, 0] ** 2 + nu * (x[:, 1] ** 2 - x[:, 2] ** 2))
            out[:, 2] = -a * nu * x[:, 1] * x[:, 2] / E
        return out

    def sxx(x):
        return a * x[:, 1]

    return u, sxx


@benchmark("fem_patch_test", group="FEM", description=(
    "Patch tests: a linear displacement field on unstructured meshes (tri3, quad4, quad8 and quad9 "
    "with curved edges, tet4, hex8, hex20) and a quadratic pure-bending field (tri6, tet10, and quad8, "
    "quad9, hex20 on graded affine grids) imposed on the boundary must be reproduced exactly (to "
    "round-off) in the interior."))
def patch_test(level: str = "full"):
    out = {}
    mat = Material(E=200e3, nu=0.3)
    for etype in ("tri3", "quad4", "tet4", "tri6", "tet10", "quad8", "quad9", "hex8", "hex20",
                  "quad8_affine", "quad9_affine", "hex20_affine"):
        m = _patch_mesh(etype)
        d = m.dim
        bnodes = np.unique(np.concatenate([np.ravel(f) for f in m.facet_sets.values()]))
        if etype in ("tri6", "tet10") or etype.endswith("_affine"):
            field, sxx = _bending_field(mat, d)
        else:
            A = np.array([[1e-3, 2e-3, -5e-4], [-1e-3, 3e-3, 1e-3], [5e-4, 1e-3, -2e-3]])[:d, :d]
            b = np.array([1e-3, -2e-3, 5e-4])[:d]

            def field(x, A=A, b=b):
                return x @ A.T + b
            sxx = None
        r = solve(m, mat, LoadCase(bcs=[DirichletBC(bnodes, tuple(range(d)), value=field)]))
        err = np.abs(r.displacement - field(m.nodes)).max() / np.abs(field(m.nodes)).max()
        sig = element_stress(m, mat, r.u)
        if sxx is None:  # constant stress field
            sig_err = float((sig.max(0) - sig.min(0)).max() / np.abs(sig).max())
        else:  # linear stress field, exact at the element centroid
            exact = np.zeros_like(sig)
            exact[:, 0] = sxx(m.centroids())
            sig_err = float(np.abs(sig - exact).max() / np.abs(exact).max())
        out[etype] = {"element": m.etype, "field": "quadratic" if sxx is not None else "linear",
                      "rel_disp_error": float(err), "rel_stress_error": sig_err,
                      "n_elements": int(m.n_elements), "interior_nodes": int(m.n_nodes - len(bnodes))}
    worst = max(max(v["rel_disp_error"], v["rel_stress_error"]) for v in out.values())
    return {"metrics": out, "criterion": "max relative error < 1e-8", "passed": worst < 1e-8}


@benchmark("fem_cantilever_timoshenko", group="FEM", description=(
    "Plane-stress cantilever with parabolic end shear (exact Timoshenko-Goodier solution). "
    "Mesh refinement study: tip deflection error and energy-norm error convergence rate "
    "(expected 1 for tri3/quad4 and 2 for tri6, quad8 and quad9)."))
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
    # quadratic quadrilaterals (structured grids): energy error converges as h^2
    for etype in ("quad8", "quad9"):
        hs, errs, tips, dofs = [], [], [], []
        for nx, ny in sizes[:-1]:
            m = M.quadratic(M.structured_quad(nx, ny, ex.L, ex.D), serendipity=etype == "quad8")
            m.nodes[:, 1] -= ex.D / 2
            lc = LoadCase(bcs=[DirichletBC(m.node_sets["left"], (0, 1), value=ex.displacement)],
                          loads=[TractionLoad(m.facet_sets["right"], ex.end_traction)])
            r = solve(m, mat, lc)
            tip = int(np.argmin(np.hypot(m.nodes[:, 0] - ex.L, m.nodes[:, 1])))
            tips.append(float(r.displacement[tip, 1]))
            e, ref = energy_error(m, mat, r.u, ex.stress)
            hs.append(ex.L / nx)
            errs.append(e / ref)
            dofs.append(int(m.n_dofs))
        rows[etype] = {"h": hs, "n_dofs": dofs, "tip_deflection": tips, "tip_exact": ex.tip_deflection,
                       "tip_rel_error": [abs(t - ex.tip_deflection) / ex.tip_deflection for t in tips],
                       "energy_rel_error": errs, "energy_rate": convergence_rate(hs, errs)}
    # quadratic triangles (unstructured Gmsh meshes): energy error converges as h^2
    hs, errs, tips, dofs = [], [], [], []
    for ny in ([1, 2, 4, 8] if level == "full" else [2, 4, 8]):
        h = ex.D / ny
        m = M.generate({"type": "rectangle", "L": ex.L, "H": ex.D}, h=h, order=2)
        m.nodes[:, 1] -= ex.D / 2
        lc = LoadCase(bcs=[DirichletBC(m.node_sets["left"], (0, 1), value=ex.displacement)],
                      loads=[TractionLoad(m.facet_sets["right"], ex.end_traction)])
        r = solve(m, mat, lc)
        tip = int(np.argmin(np.hypot(m.nodes[:, 0] - ex.L, m.nodes[:, 1])))
        tips.append(float(r.displacement[tip, 1]))
        e, ref = energy_error(m, mat, r.u, ex.stress)
        hs.append(h)
        errs.append(e / ref)
        dofs.append(int(m.n_dofs))
    rows["tri6"] = {"h": hs, "n_dofs": dofs, "tip_deflection": tips, "tip_exact": ex.tip_deflection,
                    "tip_rel_error": [abs(t - ex.tip_deflection) / ex.tip_deflection for t in tips],
                    "energy_rel_error": errs, "energy_rate": convergence_rate(hs, errs)}
    tip_tol = 0.01 if level == "full" else 0.02
    passed = (rows["quad4"]["tip_rel_error"][-1] < tip_tol and rows["quad4"]["energy_rate"] > 0.85
              and rows["tri3"]["energy_rate"] > 0.85
              and rows["tri6"]["energy_rate"] > 1.7 and rows["tri6"]["tip_rel_error"][-1] < 1e-3
              and all(rows[q]["energy_rate"] > 1.7 and rows[q]["tip_rel_error"][-1] < 1e-3
                      for q in ("quad8", "quad9")))
    return {"metrics": rows, "criterion": "quad4 finest tip error < 1% (2% quick); asymptotic energy rate "
            "> 0.85 for tri3/quad4 (theory: 1) and > 1.7 for tri6/quad8/quad9 (theory: 2); quadratic "
            "elements: tip error < 0.1%",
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
    "Same mesh, loads and constraints solved by OSOP and by CalculiX (ccx): 3D bracket with tet4 "
    "(C3D4), tet10 (C3D10), hex8 (C3D8) and hex20 (C3D20) elements, and 2D bracket with tri3 (CPS3) "
    "and quad8 (CPS8). Reports the max nodal displacement difference."))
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
    m3 = M.generate({"type": "bracket3d"}, h=6.0 if level == "full" else 8.0, order=2)
    lc3 = LoadCase(bcs=[DirichletBC(np.concatenate([m3.node_sets["bolt1"], m3.node_sets["bolt2"]]), (0, 1, 2))],
                   loads=[TractionLoad(m3.facet_sets["load"], np.array([0.0, -2.0, 0.5]))])
    r3 = solve(m3, mat, lc3)
    fx3, v3 = dirichlet_dofs(m3, lc3.bcs)
    uc3 = run_ccx(m3, mat, r3.F, fx3, v3)
    out["tet10_bracket3d"] = {"n_dofs": int(m3.n_dofs),
                              "rel_max_diff": float(np.abs(uc3 - r3.u).max() / np.abs(r3.u).max()),
                              "max_disp_osop": float(np.abs(r3.u).max()), "max_disp_ccx": float(np.abs(uc3).max())}
    for etype, h3 in (("hex8", 6.0 if level == "full" else 8.0), ("hex20", 8.0 if level == "full" else 10.0)):
        mh = M.generate({"type": "bracket3d"}, h=h3, quad=True, order=2 if etype == "hex20" else 1)
        lch = LoadCase(bcs=[DirichletBC(np.concatenate([mh.node_sets["bolt1"], mh.node_sets["bolt2"]]), (0, 1, 2))],
                       loads=[TractionLoad(mh.facet_sets["load"], np.array([0.0, -2.0, 0.5]))])
        rh = solve(mh, mat, lch)
        fxh, vh = dirichlet_dofs(mh, lch.bcs)
        uch = run_ccx(mh, mat, rh.F, fxh, vh)
        out[f"{etype}_bracket3d"] = {"n_dofs": int(mh.n_dofs),
                                     "rel_max_diff": float(np.abs(uch - rh.u).max() / np.abs(rh.u).max()),
                                     "max_disp_osop": float(np.abs(rh.u).max()),
                                     "max_disp_ccx": float(np.abs(uch).max())}
    mat2 = Material(E=70e3, nu=0.33, thickness=8.0)
    note = "ccx expands 2D elements into 3D bricks/wedges, so a small difference is expected"
    for etype in ("tri3", "quad8"):
        m2 = M.generate({"type": "bracket"}, h=4.0, quad=etype == "quad8", order=2 if etype == "quad8" else 1)
        lc2 = LoadCase(bcs=[DirichletBC(np.concatenate([m2.node_sets["bolt1"], m2.node_sets["bolt2"]]), (0, 1))],
                       loads=[NodalLoad(m2.node_sets["load"], np.array([0.0, -1000.0]))])
        r2 = solve(m2, mat2, lc2)
        fx2, v2 = dirichlet_dofs(m2, lc2.bcs)
        uc2 = run_ccx(m2, mat2, r2.F, fx2, v2)
        out[f"{etype}_bracket2d"] = {"n_dofs": int(m2.n_dofs),
                                     "rel_max_diff": float(np.abs(uc2 - r2.u).max() / np.abs(r2.u).max()),
                                     "note": note}
    passed = (all(out[f"{e}_bracket3d"]["rel_max_diff"] < 1e-5 for e in ("tet4", "tet10", "hex8", "hex20"))
              and all(out[f"{e}_bracket2d"]["rel_max_diff"] < 0.02 for e in ("tri3", "quad8")))
    return {"metrics": out, "criterion": "3D: < 1e-5 relative; 2D: < 2%", "passed": bool(passed)}


@benchmark("fem_3d_cantilever", group="FEM", description=(
    "3D cantilever beam (box) under end shear vs Timoshenko beam theory: convergence of the "
    "tip deflection with tet4 and hex8 (stiff in bending) and accuracy of tet10 and hex20 on coarse meshes."))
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
    # quadratic tetrahedra on the coarsest meshes
    q = {"h": [], "n_dofs": [], "tip_deflection": [], "rel_error": []}
    for h in hs[:2]:
        m = M.generate({"type": "box", "L": L, "W": b, "H": hgt}, h=h, order=2)
        lc = LoadCase(bcs=[DirichletBC(m.node_sets["xmin"], (0, 1, 2))],
                      loads=[TractionLoad(m.facet_sets["xmax"], np.array([0, 0, -P / (b * hgt)]))])
        r = solve(m, mat, lc)
        tip = float(-r.displacement[m.node_sets["xmax"], 2].mean())
        q["h"].append(h)
        q["n_dofs"].append(int(m.n_dofs))
        q["tip_deflection"].append(tip)
        q["rel_error"].append(abs(tip - exact) / exact)
    # structured hexahedra: hex8 (fully integrated, stiff in bending) and hex20
    hexes = {}
    for etype, ns in (("hex8", [1, 2, 4] if level == "full" else [1, 2]), ("hex20", [1, 2])):
        rows = {"n_through_thickness": ns, "n_dofs": [], "tip_deflection": [], "rel_error": []}
        for n in ns:
            m = M.structured_hex(10 * n, n, n, L, b, hgt)
            if etype == "hex20":
                m = M.quadratic(m)
            lc = LoadCase(bcs=[DirichletBC(m.node_sets["left"], (0, 1, 2))],
                          loads=[TractionLoad(m.facet_sets["right"], np.array([0, 0, -P / (b * hgt)]))])
            r = solve(m, mat, lc)
            tip = float(-r.displacement[m.node_sets["right"], 2].mean())
            rows["n_dofs"].append(int(m.n_dofs))
            rows["tip_deflection"].append(tip)
            rows["rel_error"].append(abs(tip - exact) / exact)
        hexes[etype] = rows
    ok_lin = all(np.diff(errs) < 0) and errs[-1] < (0.10 if level == "full" else 0.20)
    ok_quad = q["rel_error"][0] < 0.02 and q["rel_error"][0] < errs[-1]
    ok_hex = (all(np.diff(hexes["hex8"]["rel_error"]) < 0) and hexes["hex20"]["rel_error"][-1] < 0.015
              and hexes["hex20"]["rel_error"][0] < hexes["hex8"]["rel_error"][-1])
    return {"metrics": {"h": hs, "n_dofs": dofs, "tip_deflection": tips, "beam_theory": exact,
                        "rel_error": errs, "tet10": q, **hexes},
            "criterion": "tet4: error decreases monotonically, finest error < 10% (20% quick) - linear "
                         "tets are stiff in bending; tet10 on the coarsest mesh: error < 2% and below "
                         "the finest tet4 error; structured hex8 converges monotonically; hex20 with two "
                         "elements through the thickness is within 1.5% (3D clamping effects ~1% remain) and "
                         "with one element already better than the finest hex8",
            "passed": bool(ok_lin and ok_quad and ok_hex)}


@benchmark("fem_large_model_solvers", group="FEM", description=(
    "Solvers for large 3D models: structured hex8 cantilever with more than 1e5 DOF (full run; "
    "4e4 quick) solved by the sparse direct solver (SuperLU), by CG "
    "preconditioned with smoothed-aggregation algebraic multigrid (pyamg, rigid body modes as "
    "near-null space) and, when petsc4py is installed, by PETSc CG + GAMG. Same solution, "
    "wall-clock times and iteration counts."))
def large_model_solvers(level: str = "full"):
    import time

    from ..fem.solver import Assembler, petsc_available, pyamg_available
    n = 20 if level == "full" else 12
    m = M.structured_hex(4 * n, n, n, 10.0, 2.5, 2.5)
    mat = Material(E=1000.0, nu=0.3)
    lc = LoadCase(bcs=[DirichletBC(m.node_sets["left"], (0, 1, 2))],
                  loads=[TractionLoad(m.facet_sets["right"], np.array([0.0, 0.0, -1.0]))])
    t0 = time.perf_counter()
    asm = Assembler(m, mat)
    t_asm = time.perf_counter() - t0
    methods = ["direct"] + (["amg"] if pyamg_available() else []) + (["petsc"] if petsc_available() else [])
    out, sols = {}, {}
    for meth in methods:
        t0 = time.perf_counter()
        r = solve(m, mat, lc, assembler=asm, method=meth, rtol=1e-10)
        out[meth] = {"wall_s": time.perf_counter() - t0, "t_solve": r.stats["t_solve"], **r.stats["solver"]}
        sols[meth] = r.u
    ref = sols["direct"]
    for meth in methods[1:]:
        out[meth]["rel_diff_to_direct"] = float(np.abs(sols[meth] - ref).max() / np.abs(ref).max())
    metrics = {"n_dofs": int(m.n_dofs), "n_elements": int(m.n_elements), "t_assemble": t_asm,
               "tip_deflection": float(-ref.reshape(-1, 3)[m.node_sets["right"], 2].mean()), "solvers": out,
               "pyamg": pyamg_available(), "petsc": petsc_available()}
    if "amg" not in out:
        return {"metrics": metrics, "criterion": "pyamg not installed", "passed": None, "skipped": True}
    ok = all(v.get("rel_diff_to_direct", 0) < 1e-6 for v in out.values())
    if level == "full":
        ok = ok and m.n_dofs > 1e5 and out["amg"]["t_solve"] < out["direct"]["t_solve"]
    metrics["amg_speedup"] = out["direct"]["t_solve"] / out["amg"]["t_solve"]
    return {"metrics": metrics, "passed": bool(ok),
            "criterion": "iterative solutions within 1e-6 of the direct solution; full run: > 1e5 DOF and "
                         "AMG-preconditioned CG faster than the direct solver"}
