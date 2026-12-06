# Copyright (c) 2026 Dr. D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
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
                      h_min=ms.get("h_min"))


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
    if opt is None or mesh.etype == "bar2" and opt.get("type") != "sizing":
        step("linear static analysis")
        res = solve(mesh, mat, lcf(mesh))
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
    elif opt["type"] == "topology":
        from .amr.adapt import AdaptiveTopologyOptions, adaptive_topology
        from .opt.topology import SIMPOptions, TopologyProblem, run_simp
        so = SIMPOptions(**{k: opt[k] for k in ("volfrac", "penal", "rmin", "move", "max_iter", "tol", "filter")
                            if k in opt})
        pf = _passive_fn(opt)
        if "adaptive" in opt:
            a = opt["adaptive"]
            step(f"adaptive topology optimisation ({a.get('cycles', 3)} remeshing cycles)")
            ao = AdaptiveTopologyOptions(simp=so, **{k: v for k, v in a.items()})
            out = adaptive_topology(project["geometry"], project.get("mesh", {}).get("h", 4.0), mat, lcf, pf, ao,
                                    verbose=verbose)
            r = out["result"]
            results["cycles"] = out["cycles"]
        else:
            step("topology optimisation (SIMP-OC)")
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
