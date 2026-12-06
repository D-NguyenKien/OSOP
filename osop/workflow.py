# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Integrated workflow: one project file -> CAD -> Mesh -> FEM -> Optimisation -> Results.

A project is a JSON document (see examples/*.json).  Every run writes a self-contained
result folder with the input, mesh statistics, results, VTU/PNG files and a provenance
record (versions, parameters, timings) so the run can be reproduced and compared.
"""
from __future__ import annotations

import copy
import json
import os
import time

import numpy as np

from . import io, viz
from . import mesh as M
from .benchmarks.registry import provenance
from .fem import element_stress, nodal_average, solve, von_mises
from .model import DirichletBC, LoadCase, Material, Mesh, NodalLoad, TractionLoad


def load_project(path: str) -> dict:
    with open(path) as f:
        p = json.load(f)
    p.setdefault("name", os.path.splitext(os.path.basename(path))[0])
    return p


def build_mesh(project: dict) -> Mesh:
    g = project["geometry"]
    if g["type"] == "truss":
        m = Mesh(np.array(g["nodes"], float), np.array(g["bars"], int), "bar2")
        m.node_sets.update({k: np.array(v, int) for k, v in g.get("node_sets", {}).items()})
        return m
    ms = project.get("mesh", {})
    return M.generate(g, h=ms.get("h", 1.0), quad=ms.get("quad", False), refine=ms.get("refine"),
                      h_min=ms.get("h_min"), order=ms.get("order", 1))


def build_material(project: dict) -> Material:
    return Material(**project["material"])


def build_loadcase_fn(project: dict):
    bcs_spec = project.get("boundary_conditions", [])
    loads_spec = project.get("loads", [])

    def fn(mesh: Mesh) -> LoadCase:
        bcs, loads = [], []
        for b in bcs_spec:
            sets = b["set"] if isinstance(b["set"], list) else [b["set"]]
            nodes = np.unique(np.concatenate([mesh.node_sets[s] for s in sets]))
            bcs.append(DirichletBC(nodes, tuple(b.get("components", range(mesh.dim))), b.get("value", 0.0)))
        for ld in loads_spec:
            if ld["type"] == "force":
                loads.append(NodalLoad(mesh.node_sets[ld["set"]], np.array(ld["vector"], float)))
            elif ld["type"] == "traction":
                loads.append(TractionLoad(mesh.facet_sets[ld["set"]], np.array(ld["vector"], float)))
            else:
                raise ValueError(f"unknown load type {ld['type']}")
        return LoadCase(bcs=bcs, loads=loads)

    return fn


def _passive_fn(opt: dict):
    def fn(mesh: Mesh):
        s = [mesh.element_sets[n] for n in opt.get("passive_solid", []) if n in mesh.element_sets]
        v = [mesh.element_sets[n] for n in opt.get("passive_void", []) if n in mesh.element_sets]
        cat = lambda a: np.concatenate(a) if a else np.zeros(0, int)  # noqa: E731
        return cat(s), cat(v)
    return fn


OPTIMIZATION_TYPES = ("topology", "shape_rbf", "sizing")
LOAD_TYPES = ("force", "traction")
SIMP_KEYS = ("volfrac", "penal", "rmin", "move", "max_iter", "tol", "filter", "projection",
             "beta", "beta_max", "beta_interval", "eta", "ctol")
BESO_KEYS = ("volfrac", "er", "ar_max", "rmin", "penal", "xmin", "tau", "max_iter")
TOPOLOGY_METHODS = ("simp", "beso")


def validate_project(project: dict, mesh: Mesh | None = None) -> dict:
    """Check a project without solving it.

    Verifies the required sections, builds the geometry and mesh, and checks that every
    boundary-condition, load and passive-region name refers to a set that exists in the mesh.
    Returns ``{"valid": bool, "errors": [...], "warnings": [...], "mesh": summary | None}``.
    """
    errors, warnings = [], []
    for key in ("geometry", "material"):
        if key not in project:
            errors.append(f"missing required section '{key}'")
    if not project.get("boundary_conditions"):
        errors.append("no boundary_conditions: the structure would be unconstrained")
    opt = project.get("optimization")
    if opt is not None and opt.get("type") not in OPTIMIZATION_TYPES:
        errors.append(f"optimization.type must be one of {OPTIMIZATION_TYPES}")
    for ld in project.get("loads", []):
        if ld.get("type") not in LOAD_TYPES:
            errors.append(f"load type must be one of {LOAD_TYPES}, got {ld.get('type')!r}")
    if "material" in project:
        try:
            build_material(project)
        except TypeError as exc:
            errors.append(f"invalid material: {exc}")
    ms = project.get("mesh", {})
    if ms.get("order", 1) not in (1, 2):
        errors.append("mesh.order must be 1 (linear) or 2 (quadratic)")
    elif ms.get("order", 1) == 2:
        if ms.get("quad"):
            errors.append("quadratic elements are triangles/tetrahedra: mesh.quad must be false with order 2")
        if "adaptive" in ms or (opt or {}).get("adaptive"):
            errors.append("adaptive refinement uses linear elements: set mesh.order to 1")
    if "adaptive" in ms:
        try:
            from .amr.adapt import AMROptions
            AMROptions(**ms["adaptive"])
        except TypeError as exc:
            errors.append(f"invalid mesh.adaptive options: {exc}")
    if "adaptive" in ms and opt is not None:
        errors.append("mesh.adaptive (adaptive analysis) cannot be combined with an optimization; "
                      "use optimization.adaptive for adaptive topology optimization")
    if opt is not None and opt.get("type") == "topology":
        method = opt.get("method", "simp")
        try:
            if method == "beso":
                from .opt.beso import BESOOptions
                BESOOptions(**{k: opt[k] for k in BESO_KEYS if k in opt})
                if "adaptive" in opt:
                    errors.append("adaptive remeshing is available with method 'simp' only")
                for k in ("projection", "filter", "move", "beta", "beta_max", "beta_interval", "eta"):
                    if k in opt:
                        warnings.append(f"option '{k}' is a SIMP option and is ignored by BESO")
            elif method == "simp":
                from .opt.topology import SIMPOptions
                SIMPOptions(**{k: opt[k] for k in SIMP_KEYS if k in opt})
            else:
                errors.append(f"optimization.method must be one of {TOPOLOGY_METHODS}")
        except (TypeError, ValueError) as exc:
            errors.append(f"invalid topology options: {exc}")
    if errors:
        return {"valid": False, "errors": errors, "warnings": warnings, "mesh": None}
    try:
        mesh = mesh or build_mesh(project)
    except Exception as exc:  # geometry or meshing failure
        return {"valid": False, "errors": [f"geometry/mesh failed: {exc}"], "warnings": warnings, "mesh": None}
    for b in project.get("boundary_conditions", []):
        for s in (b["set"] if isinstance(b["set"], list) else [b["set"]]):
            if s not in mesh.node_sets:
                errors.append(f"boundary condition set '{s}' not found; available: {sorted(mesh.node_sets)}")
    for ld in project.get("loads", []):
        sets = mesh.facet_sets if ld["type"] == "traction" else mesh.node_sets
        if ld.get("set") not in sets:
            errors.append(f"load set '{ld.get('set')}' not found; available: {sorted(sets)}")
        elif len(ld.get("vector", [])) != mesh.dim:
            errors.append(f"load vector on '{ld['set']}' must have {mesh.dim} components")
    if opt is not None:
        for key in ("passive_solid", "passive_void"):
            for n in opt.get(key, []):
                if n not in mesh.element_sets:
                    warnings.append(f"{key} region '{n}' not found and will be ignored")
        if opt["type"] == "sizing" and mesh.etype != "bar2":
            errors.append("sizing optimization requires a truss geometry (type 'truss')")
        if opt["type"] == "shape_rbf" and opt.get("hole", "hole") not in mesh.node_sets:
            errors.append(f"shape_rbf hole set '{opt.get('hole', 'hole')}' not found")
    return {"valid": not errors, "errors": errors, "warnings": warnings, "mesh": mesh.summary()}


def run_project(project: dict, outdir: str, verbose: bool = True) -> dict:
    """Run a project end-to-end and write all outputs to `outdir`."""
    os.makedirs(outdir, exist_ok=True)
    t0 = time.perf_counter()
    log = []

    def step(msg):
        log.append({"t": round(time.perf_counter() - t0, 3), "step": msg})
        if verbose:
            print(f"[{log[-1]['t']:8.2f}s] {msg}")

    io.write_json(os.path.join(outdir, "project.json"), project)
    mat = build_material(project)
    lcf = build_loadcase_fn(project)
    step("geometry + mesh")
    mesh = build_mesh(project)
    summary = {"name": project["name"], "mesh": mesh.summary()}
    step(f"mesh: {mesh.n_elements} {mesh.etype} elements, {mesh.n_dofs} DOF")

    opt = project.get("optimization")
    results = {}
    if opt is None and "adaptive" in project.get("mesh", {}):
        from .amr.adapt import AMROptions, adaptive_fem
        a = project["mesh"]["adaptive"]
        step(f"adaptive analysis (target relative error {a.get('target_rel_error', 0.02)})")
        hist = adaptive_fem(project["geometry"], project["mesh"].get("h", 1.0), mat, lcf, AMROptions(**a))
        mesh = hist[-1]["mesh"]
        summary["final_mesh"] = mesh.summary()
        results["cycles"] = [{k: v for k, v in r.items() if k not in ("mesh", "u")} for r in hist]
        res = solve(mesh, mat, lcf(mesh))
    elif opt is None or mesh.etype == "bar2" and opt.get("type") != "sizing":
        step("linear static analysis")
        res = solve(mesh, mat, lcf(mesh))
    if opt is None or mesh.etype == "bar2" and opt.get("type") != "sizing":
        sig = element_stress(mesh, mat, res.u)
        vm = von_mises(sig)
        results.update({"compliance": res.compliance, "max_displacement": float(np.abs(res.u).max()),
                        "max_von_mises": float(vm.max()), "solver": res.stats})
        if mesh.etype != "bar2":
            io.write_vtu(os.path.join(outdir, "results.vtu"), mesh,
                         point_data={"displacement": res.displacement,
                                     "von_mises_nodal": nodal_average(mesh, vm)},
                         cell_data={"von_mises": vm})
        if mesh.dim == 2 and mesh.etype != "bar2":
            ax = viz.plot_field(mesh, nodal_average(mesh, vm), title="von Mises stress (deformed shape, magnified)", cmap="turbo",
                                deformed=res.displacement,
                                scale=0.05 * np.ptp(mesh.nodes) / max(np.abs(res.u).max(), 1e-30))
            viz.save(ax, os.path.join(outdir, "von_mises.png"))
            if "final_mesh" in summary:
                viz.save(viz.plot_mesh(mesh, lw=0.1), os.path.join(outdir, "final_mesh.png"))
    elif opt["type"] == "topology":
        from .amr.adapt import AdaptiveTopologyOptions, adaptive_topology
        from .opt.topology import SIMPOptions, TopologyProblem, run_simp
        so = SIMPOptions(**{k: opt[k] for k in SIMP_KEYS if k in opt})
        pf = _passive_fn(opt)
        if opt.get("method", "simp") == "beso":
            from .opt.beso import BESOOptions, run_beso
            step("topology optimisation (BESO, soft-kill)")
            s, v = pf(mesh)
            r = run_beso(TopologyProblem(mesh, mat, lcf(mesh), s, v),
                         BESOOptions(**{k: opt[k] for k in BESO_KEYS if k in opt}))
        elif "adaptive" in opt:
            a = opt["adaptive"]
            step(f"adaptive topology optimisation ({a.get('cycles', 3)} remeshing cycles)")
            ao = AdaptiveTopologyOptions(simp=so, **{k: v for k, v in a.items()})
            out = adaptive_topology(project["geometry"], project.get("mesh", {}).get("h", 4.0), mat, lcf, pf, ao,
                                    verbose=verbose)
            r = out["result"]
            results["cycles"] = out["cycles"]
        else:
            step("topology optimisation (SIMP-OC" + (", Heaviside projection)" if so.projection else ")"))
            s, v = pf(mesh)
            r = run_simp(TopologyProblem(mesh, mat, lcf(mesh), s, v), so)
        results.update({"compliance": r.compliance, "volume_fraction": r.volume_fraction,
                        "iterations": len(r.history), "converged": r.converged, "grayness": r.grayness,
                        "history": r.history})
        fm = r.mesh
        summary["final_mesh"] = fm.summary()
        io.write_vtu(os.path.join(outdir, "results.vtu"), fm,
                     point_data={"displacement": r.u.reshape(-1, fm.dim)},
                     cell_data={"density": r.xphys, "design_variable": r.x})
        if fm.dim == 2:
            viz.save(viz.plot_density(fm, r.xphys, title=f"compliance {r.compliance:.4g}"),
                     os.path.join(outdir, "design.png"))
            viz.save(viz.plot_mesh(fm, lw=0.1), os.path.join(outdir, "final_mesh.png"))
    elif opt["type"] == "shape_rbf":
        from .opt.shape_rbf import HoleShapeProblem, solve_hole_shape
        step("RBF shape optimisation")
        keys = ("hole", "fixed_sets", "slide_x0", "slide_y0", "center", "n_ctrl", "p_norm")
        prob = HoleShapeProblem(mesh, mat, lcf, **{k: (tuple(opt[k]) if isinstance(opt[k], list) else opt[k])
                                                   for k in keys if k in opt})
        r = solve_hole_shape(prob, maxiter=opt.get("max_iter", 60))
        results.update({k: r[k] for k in ("objective0", "objective", "max_vm0", "max_vm", "area_change",
                                          "n_iter", "success", "design", "history")})
        fm = r["mesh"]
        res = solve(fm, mat, lcf(fm))
        vm = von_mises(element_stress(fm, mat, res.u))
        io.write_vtu(os.path.join(outdir, "results.vtu"), fm, point_data={"displacement": res.displacement},
                     cell_data={"von_mises": vm})
        viz.save(viz.plot_field(fm, nodal_average(fm, vm), title="optimised shape: von Mises", cmap="turbo"),
                 os.path.join(outdir, "shape.png"))
    elif opt["type"] == "sizing":
        from .opt.sizing import TrussSizingProblem, solve_sizing
        step("truss sizing optimisation (SLSQP, analytic sensitivities)")
        prob = TrussSizingProblem(mesh, mat, lcf(mesh), stress_limit=opt["stress_limit"],
                                  disp_limit=opt.get("disp_limit"), A_min=opt.get("A_min", 0.1),
                                  A_max=opt.get("A_max", 100.0))
        r = solve_sizing(prob)
        results.update({k: r[k] for k in ("weight", "areas", "success", "n_iter", "max_stress_ratio",
                                          "max_disp_ratio", "stress")})
    else:
        raise ValueError(f"unknown optimisation type {opt['type']}")

    step("write results")
    summary["results"] = results
    summary["runtime_s"] = round(time.perf_counter() - t0, 3)
    summary["log"] = log
    summary["provenance"] = provenance(project=copy.deepcopy(project))
    io.write_json(os.path.join(outdir, "results.json"), summary)
    return summary
