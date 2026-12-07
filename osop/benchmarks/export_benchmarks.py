# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Benchmark of the design export (osop.export): a topology optimization result is exported to
STEP and STL, the exported geometry is meshed again from the file and re-analysed, and the
compliance and volume are compared with the density design."""
from __future__ import annotations

import os
import tempfile

import matplotlib.pyplot as plt
import numpy as np

from .. import mesh as M
from .. import viz
from ..export import ExportOptions, export_design, mesh_volume, read_stl, step_volume, surface_check
from ..fem.solver import solve
from ..model import DirichletBC, LoadCase, Material, NodalLoad
from ..opt.topology import SIMPOptions, TopologyProblem, run_simp
from .advanced_benchmarks import _out
from .registry import benchmark

W_LOAD = 0.1      # half width of the load window at the tip


def cantilever_loadcase(mesh, L: float) -> LoadCase:
    """Clamped at x = 0; unit downward force on the nodes of the tip window |y - 0.5|, |z - 0.5| <= 0.1
    (selected by coordinates, so that the same load can be put on any re-meshed geometry)."""
    X, d = mesh.nodes, mesh.dim
    clamp = np.flatnonzero(np.abs(X[:, 0]) < 1e-6)
    near = np.abs(X[:, 0] - L) < 1e-6
    for k in range(1, d):
        near &= np.abs(X[:, k] - 0.5) <= W_LOAD + 1e-6
    vec = np.zeros(d)
    vec[1] = -1.0
    return LoadCase([DirichletBC(clamp, tuple(range(d)))], [NodalLoad(np.flatnonzero(near), vec)])


def cantilever_problem(dim: int, n: int):
    """Cantilever 2 x 1 (2D, quad4) or 4 x 1 x 1 (3D, hex8) with n elements per unit length and
    a passive solid pad under the load."""
    if dim == 2:
        m, L = M.structured_quad(2 * n, n, 2.0, 1.0), 2.0
    else:
        m, L = M.structured_hex(4 * n, n, n, 4.0, 1.0, 1.0), 4.0
    h = 1.0 / n
    c = m.centroids()
    pad = np.flatnonzero((c[:, 0] > L - 2 * h) & np.all(np.abs(c[:, 1:] - 0.5) < W_LOAD + h, axis=1))
    mat = Material(E=1.0, nu=0.3)
    return TopologyProblem(m, mat, cantilever_loadcase(m, L), passive_solid=pad), L, h


def _case(dim: int, n: int, outdir: str, check_step: bool):
    prob, L, h = cantilever_problem(dim, n)
    r = run_simp(prob, SIMPOptions(volfrac=0.3, rmin=3.0 * h, projection=True,
                                   max_iter=300 if dim == 2 else 200))
    res = export_design(prob.mesh, r.xphys, os.path.join(outdir, f"cantilever_{dim}d"), ExportOptions())
    mat = prob.material
    if dim == 2:     # the 2D STEP face, meshed with quadratic triangles
        mm = M.generate({"type": "cad_file", "path": res.files["step_2d"]}, h=h / 2, order=2)
    else:            # the STL surface, filled with quadratic tetrahedra
        mm = M.generate({"type": "stl_file", "path": res.files["stl"]}, h=h, order=2)
    c_re = solve(mm, mat, cantilever_loadcase(mm, L)).compliance
    out = {"n_elements": int(prob.mesh.n_elements), "compliance_design": r.compliance,
           "grayness": r.grayness, "design_volume_fraction": res.design_volume_fraction,
           "export_volume_fraction": res.volume_fraction, "threshold": res.iso,
           "remesh_volume_fraction": float(mm.measures().sum() / prob.mesh.measures().sum()),
           "remesh_elements": int(mm.n_elements), "remesh_type": mm.etype,
           "compliance_reanalysis": c_re, "compliance_ratio": c_re / r.compliance,
           "n_parts": res.n_parts, "n_holes": res.n_holes, "n_triangles": res.n_triangles,
           "curves": res.curves, "files": {k: os.path.basename(v) for k, v in res.files.items()}}
    if dim == 3:
        # reference without the bending stiffness error of hex8: the thresholded design on hex20
        mq = M.quadratic(prob.mesh)
        xt = np.where(r.xphys >= res.iso, 1.0, 1e-9)
        out["compliance_thresholded_hex20"] = solve(mq, mat, cantilever_loadcase(mq, L), scale=xt).compliance
        out["reanalysis_over_hex20"] = c_re / out["compliance_thresholded_hex20"]
    V, F = read_stl(res.files["stl"])
    chk = surface_check(F)
    out["stl_closed"], out["stl_oriented"] = chk["closed"], chk["oriented"]
    # closed STL volume against the exported volume (2D: the STL is meshed from the CAD solid)
    out["stl_volume_error"] = abs(abs(mesh_volume(V, F)) - res.volume) / res.volume
    if check_step and dim == 3:   # read the faceted STEP solid back with OpenCASCADE
        out["step_volume_error"] = abs(step_volume(res.files["step"]) - res.volume) / res.volume
    return out, prob, r, (V, F)


def _plot(path, cases):
    fig = plt.figure(figsize=(13, 4.6))
    (o2, p2, r2, _), (o3, _, _, (V, F)) = cases
    ax = fig.add_subplot(1, 2, 1)
    viz.plot_density(p2.mesh, r2.xphys, ax=ax, title=f"2D design and exported contour\nre-analysis / design "
                                                     f"compliance = {o2['compliance_ratio']:.3f}")
    from ..export import design_contours
    Vc, rings, _, keep, _ = design_contours(p2.mesh, r2.xphys, ExportOptions())
    for i, hs in keep:
        for k in [i] + hs:
            q = Vc[rings[k] + [rings[k][0]]]
            ax.plot(q[:, 0], q[:, 1], "r-", lw=1.0)
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    ax = fig.add_subplot(1, 2, 2, projection="3d")
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]
    light = np.array([0.4, 0.3, 0.85]) / np.linalg.norm([0.4, 0.3, 0.85])
    ax.add_collection3d(Poly3DCollection(V[F], facecolors=plt.cm.Blues(0.35 + 0.6 * np.clip(n @ light, 0, 1)),
                                         edgecolor="none"))
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 1)
    ax.set_zlim(0, 1)
    ax.set_box_aspect((4, 1, 1), zoom=1.0)
    ax.view_init(28, -62)
    ax.set_axis_off()
    ax.set_title(f"3D exported STL ({o3['n_triangles']} triangles)\nre-analysis / design compliance = "
                 f"{o3['compliance_ratio']:.3f}")
    viz.save(fig, path)


@benchmark("cad_export_reanalysis", group="CAD", description=(
    "Export of topology designs to STEP and STL: SIMP cantilevers in 2D (quad4) and 3D (hex8) are "
    "exported (iso-contour / iso-surface at the volume-preserving threshold), the exported geometry is "
    "meshed again from the file (2D STEP face with tri6, STL with tet10) and re-analysed with the same "
    "supports and load; the STEP solids are read back with OpenCASCADE."))
def export_reanalysis(level: str = "full", outdir=None):
    full = level == "full"
    work = outdir or tempfile.mkdtemp(prefix="osop_export_")
    c2 = _case(2, 40 if full else 30, work, check_step=False)
    c3 = _case(3, 8 if full else 6, work, check_step=full)
    o2, o3 = c2[0], c3[0]
    path = _out(outdir, "export_reanalysis.png")
    if path:
        _plot(path, (c2, c3))
    ok = all(o["stl_closed"] and o["stl_oriented"] for o in (o2, o3))
    ok &= all(abs(o["export_volume_fraction"] / o["design_volume_fraction"] - 1) < 0.01 for o in (o2, o3))
    ok &= o2["stl_volume_error"] < 0.01         # STL of the extruded CAD solid
    ok &= abs(o2["remesh_volume_fraction"] / o2["export_volume_fraction"] - 1) < 0.01   # STEP face re-meshed
    ok &= abs(o2["compliance_ratio"] - 1) < (0.05 if full else 0.10)
    if full:
        ok &= o3["step_volume_error"] < 1e-6 and abs(o3["compliance_ratio"] - 1) < 0.10
    return {"metrics": {"2d": o2, "3d": o3}, "figures": [path] if path else [], "passed": bool(ok),
            "criterion": "STL closed and consistently oriented; exported volume within 1% of the design; "
                         "files read back: 2D STEP face re-meshed and 2D STL (of the extruded CAD solid) "
                         "within 1% of the exported area / volume, 3D faceted STEP solid volume exact "
                         "(< 1e-6, full run); re-analysed "
                         "compliance "
                         "within 5% of the design in 2D (quick 10%) and within 10% in 3D (full run; the "
                         "quick 3D mesh is too coarse, see the documentation)"}
