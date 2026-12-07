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
from .model import DirichletBC, LoadCase, Material, Mesh, NodalLoad, PressureLoad, TractionLoad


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
                      h_min=ms.get("h_min"), order=ms.get("order", 1),
                      serendipity=ms.get("serendipity", True))


def build_material(project: dict) -> Material:
    return Material(**project["material"])


def build_loadcase_fn(project: dict):
    """Function mesh -> LoadCase for the project's ``boundary_conditions`` and ``loads``.

    With ``load_cases`` (topology optimization), the function returns a list of LoadCase, one
    per entry {"name", "weight", "loads", "boundary_conditions" (optional, default: the
    project's)}; their weights are given by :func:`load_case_weights`.
    """
    if project.get("load_cases"):
        fns = [_single_loadcase_fn(lc.get("boundary_conditions", project.get("boundary_conditions", [])),
                                   lc.get("loads", [])) for lc in project["load_cases"]]
        return lambda mesh: [f(mesh) for f in fns]
    return _single_loadcase_fn(project.get("boundary_conditions", []), project.get("loads", []))


def load_case_weights(project: dict):
    if project.get("load_cases"):
        return [float(lc.get("weight", 1.0)) for lc in project["load_cases"]]
    return None


def _all_loads(project: dict) -> list:
    if project.get("load_cases"):
        return [ld for lc in project["load_cases"] for ld in lc.get("loads", [])]
    return project.get("loads", [])


def _all_bcs(project: dict) -> list:
    out = list(project.get("boundary_conditions", []))
    for lc in project.get("load_cases", []) or []:
        out += lc.get("boundary_conditions", [])
    return out


def _single_loadcase_fn(bcs_spec, loads_spec):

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
            elif ld["type"] == "pressure":
                loads.append(PressureLoad(mesh.facet_sets[ld["set"]], float(ld["value"])))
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


def _point_masses(spec: list, mesh: Mesh) -> list:
    """[{"set": name | "at": [x, y(, z)], "mass": m}, ...] -> [(node indices, mass), ...]."""
    out = []
    for pm in spec or []:
        if "set" in pm:
            nodes = mesh.node_sets[pm["set"]]
        else:
            d = np.linalg.norm(mesh.nodes - np.asarray(pm["at"], float)[None, :mesh.dim], axis=1)
            nodes = np.array([int(np.argmin(d))])
        out.append((nodes, float(pm["mass"])))
    return out


EXPORT_KEYS = ("iso", "smooth", "min_part", "thickness", "formats", "mesh_size", "splines")


def _export_options(spec):
    """optimization.export: true or {iso, smooth, min_part, thickness, formats, mesh_size, splines}."""
    from .export import ExportOptions
    if spec is True:
        return ExportOptions()
    if not isinstance(spec, dict):
        raise ValueError("export must be true or an object")
    unknown = set(spec) - set(EXPORT_KEYS)
    if unknown:
        raise ValueError(f"unknown export options {sorted(unknown)}; allowed: {list(EXPORT_KEYS)}")
    return ExportOptions(**spec)


def _export(opt: dict, mesh: Mesh, xphys, outdir: str, material, results: dict, step):
    """Write design.step / design.stl (and design_2d.step in 2D) when optimization.export is set."""
    if not opt.get("export"):
        return
    from .export import export_design
    eo = _export_options(opt["export"])
    step("export design (" + ", ".join(eo.formats) + ")")
    thick = eo.thickness if eo.thickness is not None else material.thickness
    r = export_design(mesh, np.asarray(xphys, float), os.path.join(outdir, "design"), eo, thickness=thick)
    s = r.summary()
    s["files"] = {k: os.path.basename(v) for k, v in s["files"].items()}
    results["export"] = s


# ----------------------------------------------------------------------------- plane frames
def build_frame(project: dict):
    """Frame model, loads and supports of a project with geometry type 'frame'."""
    from .fem.frame import Frame, Section
    g, mat = project["geometry"], project["material"]
    fr = Frame(np.array(g["nodes"], float), np.array(g["members"], int), float(mat["E"]), float(mat.get("rho", 0.0)),
               Section(**g.get("section", {})), {k: np.array(v, int) for k, v in g.get("node_sets", {}).items()})
    supports = [(fr.node_sets[b["set"]], tuple(b.get("components", (0, 1, 2)))) for b in project.get("boundary_conditions", [])]
    loads = [(fr.node_sets[ld["set"]], tuple(ld["vector"])) for ld in project.get("loads", [])]
    sizes = np.broadcast_to(np.asarray(g.get("sizes", g.get("size", 1.0)), float), (fr.n_members,)).copy()
    return fr, loads, supports, sizes


def _frame_summary(fr) -> dict:
    return {"etype": "frame2 (beam-column)", "n_nodes": int(len(fr.nodes)), "n_elements": int(fr.n_members),
            "n_dofs": int(fr.n_dofs), "node_sets": sorted(fr.node_sets)}


def _validate_frame(project: dict, errors: list, warnings: list):
    g = project["geometry"]
    for key in ("nodes", "members"):
        if key not in g:
            errors.append(f"frame geometry needs '{key}'")
    if errors:
        return None
    sets = g.get("node_sets", {})
    for b in project.get("boundary_conditions", []):
        if b.get("set") not in sets:
            errors.append(f"boundary condition set '{b.get('set')}' not found; available: {sorted(sets)}")
        if any(c not in (0, 1, 2) for c in b.get("components", (0, 1, 2))):
            errors.append("frame support components must be among 0 (u), 1 (v), 2 (rotation)")
    for ld in project.get("loads", []):
        if ld.get("type", "force") != "force":
            errors.append("frame loads must be of type 'force' (Fx, Fy[, Mz]) at a node set")
        if ld.get("set") not in sets:
            errors.append(f"load set '{ld.get('set')}' not found; available: {sorted(sets)}")
        elif len(ld.get("vector", [])) not in (2, 3):
            errors.append(f"load vector on '{ld['set']}' must have 2 or 3 components (Fx, Fy[, Mz])")
    if "E" not in project.get("material", {}):
        errors.append("frame material needs E")
    opt = project.get("optimization")
    if opt is not None and opt.get("type") != "frame_sizing":
        errors.append("a frame geometry supports optimization type 'frame_sizing' only")
    if opt is not None and "stress_limit" not in opt:
        errors.append("frame_sizing needs stress_limit")
    if errors:
        return None
    try:
        fr, *_ = build_frame(project)
    except (ValueError, TypeError, KeyError) as exc:
        errors.append(f"invalid frame: {exc}")
        return None
    if opt is not None and fr.rho <= 0:
        errors.append("frame_sizing needs a positive material density rho (weight objective)")
    return _frame_summary(fr)


def _run_frame(project: dict, outdir: str, step) -> dict:
    from .fem.frame import frame_loads, frame_supports, solve_frame
    fr, loads, supports, sizes = build_frame(project)
    opt = project.get("optimization")
    results = {}
    if opt is None:
        step("linear static frame analysis")
        _, u = solve_frame(fr, sizes, frame_loads(fr, loads), frame_supports(fr, supports))
        sig = fr.stresses(sizes, u)
        results.update({"max_displacement": float(np.abs(np.delete(u, np.s_[2::3])).max()),
                        "max_stress": float(np.abs(sig).max()), "weight": fr.weight(sizes) if fr.rho > 0 else None,
                        "displacement": u.reshape(-1, 3).tolist(), "member_stress": np.abs(sig).max(axis=1).tolist()})
    else:
        from .opt.frame_sizing import FrameSizingProblem, solve_frame_sizing
        step("frame sizing optimisation (SLSQP, analytic sensitivities)")
        prob = FrameSizingProblem(fr, loads, supports, stress_limit=opt["stress_limit"],
                                  disp_limit=opt.get("disp_limit"), s_min=opt.get("s_min", 1.0),
                                  s_max=opt.get("s_max", 100.0))
        r = solve_frame_sizing(prob, s0=sizes if "sizes" in project["geometry"] else None,
                               maxiter=opt.get("max_iter", 200))
        results.update({k: r[k] for k in ("weight", "sizes", "success", "n_iter", "max_stress_ratio",
                                          "max_disp_ratio", "stress")})
        sizes = r["sizes"]
    viz.save(viz.plot_frame(fr, sizes, title="frame: member sizes"), os.path.join(outdir, "frame.png"))
    return results


OPTIMIZATION_TYPES = ("topology", "shape_rbf", "sizing", "frame_sizing")
LOAD_TYPES = ("force", "traction", "pressure")
SIMP_KEYS = ("volfrac", "penal", "rmin", "move", "max_iter", "tol", "filter", "projection",
             "beta", "beta_max", "beta_interval", "eta", "ctol")
BESO_KEYS = ("volfrac", "er", "ar_max", "rmin", "penal", "xmin", "tau", "max_iter")
STRESS_KEYS = BESO_KEYS + ("pnorm", "q", "stress_weight", "jump_tol")
FREQUENCY_KEYS = ("volfrac", "penal", "rmin", "move", "eta_oc", "max_iter", "tol", "ftol", "n_modes",
                  "mode_tol", "projection", "beta", "beta_max", "beta_interval", "eta", "aggregate", "drop_tol")
TOPOLOGY_METHODS = ("simp", "beso", "ipopt", "mma", "gcmma", "slsqp")
NLP_METHODS = ("ipopt", "mma", "gcmma", "slsqp")
TOPOLOGY_OBJECTIVES = ("compliance", "stress", "frequency")
NLP_OBJECTIVES = ("compliance", "volume", "stress", "frequency", "buckling")
NLP_KEYS = ("objective", "constraints", "penal", "rmin", "projection", "beta", "beta_max", "eta", "pnorm", "q",
            "n_modes", "outer", "inner_iter", "tol", "outer_tol", "scale", "x0", "move", "hessian", "fallback")
ANALYSIS_TYPES = ("static", "modal", "heat", "transient_heat", "thermal_stress", "dynamic", "harmonic",
                  "nonlinear", "buckling")


def _nlp_options(opt: dict, method: str):
    """NLPOptions of a gradient-based (IPOPT/SLSQP) topology optimization. ``volfrac`` is a
    shortcut for a volume constraint."""
    from .opt.gradient import NLPOptions
    kw = {k: opt[k] for k in NLP_KEYS if k in opt}
    cons = [dict(c) for c in kw.get("constraints", [])]
    if "volfrac" in opt and not any(c.get("type") == "volume" for c in cons):
        cons.append({"type": "volume", "limit": opt["volfrac"]})
    kw["constraints"] = cons
    kw.setdefault("objective", "compliance")
    return NLPOptions(solver=method, **kw)


def _check_adaptive_topology(opt: dict, errors: list):
    from .amr.adapt import AdaptiveTopologyOptions
    a = opt["adaptive"]
    if isinstance(a, bool):
        return
    if not isinstance(a, dict):
        errors.append("optimization.adaptive must be true, false or a dict of options")
        return
    try:
        AdaptiveTopologyOptions(**{k: v for k, v in a.items() if k != "h0"})
    except (TypeError, ValueError) as exc:
        errors.append(f"invalid optimization.adaptive options: {exc}")


def adaptive_setting(project: dict) -> dict:
    """Adaptive mesh of a topology optimization (on by default).

    ``optimization.adaptive``: missing (default) -> on wherever it is available, otherwise a
    uniform mesh with the reason; ``false`` -> uniform mesh; ``true`` or a dict of options ->
    on (an error if it is not available). Returns ``{"used": bool, "requested": "default" |
    "on" | "off", "reason": str, "options": dict | None}``. By default the mesh size h is the
    resolution of the design: the adaptive mesh starts at 2h (option h0), is refined down to h/2
    along the design boundary and coarsened up to 4h in the void, in 3 cycles. With a dict of
    options, h is the starting size (h_max = h, h_min = h/4 unless given)."""
    opt = project.get("optimization") or {}
    a = opt.get("adaptive", None)
    requested = "default" if a is None else ("off" if a is False else "on")
    if requested == "off":
        return {"used": False, "requested": "off", "reason": "switched off (\"adaptive\": false)", "options": None}
    ms = project.get("mesh", {})
    objective, method = _topology_kind(opt)
    why = None
    if method == "beso":
        why = "BESO (also used for the stress objective) runs on a fixed mesh; use 'simp', 'mma' or 'ipopt' for an adaptive mesh"
    elif ms.get("quad"):
        why = "quadrilateral / hexahedral meshes are not adapted (mesh.quad); use triangles / tetrahedra"
    elif ms.get("order", 1) != 1:
        why = "the adaptive loop uses linear elements (mesh.order = 1)"
    elif project.get("geometry", {}).get("type") in ("truss", "frame"):
        why = "not a continuum geometry"
    if why:
        return {"used": False, "requested": requested, "reason": why, "options": None}
    h = float(ms.get("h", 4.0))
    if isinstance(a, dict):      # explicit options: the mesh size h is the starting size
        o = {"h0": h, "h_max": h, "h_min": h / 4.0, **a}
    else:                        # default: h is the resolution of the design; the adaptive mesh
        # starts at 2h, is refined to h/2 along the design boundary and coarsened to 4h in the void
        o = {"h0": 2.0 * h, "h_max": 4.0 * h, "h_min": 0.5 * h}
    o.setdefault("cycles", 3)
    if method == "simp" and "max_iter" in opt:
        o.setdefault("final_iters", opt["max_iter"])
    return {"used": True, "requested": requested,
            "reason": "on by default (set \"adaptive\": false for a uniform mesh)" if requested == "default"
            else "on", "options": o}


def _h0(opt: dict) -> float:
    return float(opt["adaptive"]["h0"])


def _adaptive_kw(a: dict) -> dict:
    return {k: v for k, v in a.items() if k != "h0"}


def _topology_kind(opt: dict) -> tuple[str, str]:
    """(objective, method) of a topology optimization. Default method: MMA when the problem
    has a list of constraints or the objective is volume or buckling (these need a general
    nonlinear programming method); otherwise SIMP-OC, and BESO for the stress objective."""
    obj = opt.get("objective", "compliance")
    if opt.get("constraints") or obj in ("volume", "buckling"):
        default = "mma"
    else:
        default = {"stress": "beso"}.get(obj, "simp")
    return obj, opt.get("method", default)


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
    if not _all_bcs(project) and project.get("analysis", {}).get("type") not in ("heat", "transient_heat"):
        errors.append("no boundary_conditions: the structure would be unconstrained")
    if project.get("geometry", {}).get("type") == "frame":
        summary = _validate_frame(project, errors, warnings)
        return {"valid": not errors, "errors": errors, "warnings": warnings, "mesh": summary}
    opt = project.get("optimization")
    if "loads" in project and "load_cases" in project:
        errors.append("give either 'loads' or 'load_cases', not both")
    if project.get("load_cases") and (opt is None or opt.get("type") != "topology"):
        errors.append("'load_cases' (several load cases) is supported for topology optimization only")
    an = project.get("analysis", {}).get("type", "static")
    if an not in ANALYSIS_TYPES:
        errors.append(f"analysis.type must be one of {ANALYSIS_TYPES}")
    elif an == "modal":
        if opt is not None:
            errors.append("analysis 'modal' cannot be combined with an optimization")
        if float(project.get("material", {}).get("rho", 0.0)) <= 0:
            errors.append("modal analysis needs a positive material density rho")
    elif an != "static":
        from .physics_workflow import validate_physics
        validate_physics(project, project["analysis"], errors, warnings)
    if opt is not None and opt.get("type") not in OPTIMIZATION_TYPES:
        errors.append(f"optimization.type must be one of {OPTIMIZATION_TYPES}")
    for ld in _all_loads(project):
        if ld.get("type") not in LOAD_TYPES:
            errors.append(f"load type must be one of {LOAD_TYPES}, got {ld.get('type')!r}")
    if "material" in project:
        try:
            build_material(project)
        except TypeError as exc:
            errors.append(f"invalid material: {exc}")
    from .fem.solver import SOLVERS
    if project.get("solver", {}).get("method", "direct") not in SOLVERS:
        errors.append(f"solver.method must be one of {SOLVERS}")
    if project.get("solver", {}).get("pc", "gamg") not in ("gamg", "hypre"):
        errors.append("solver.pc must be 'gamg' or 'hypre' (PETSc preconditioner)")
    ms = project.get("mesh", {})
    if ms.get("order", 1) not in (1, 2):
        errors.append("mesh.order must be 1 (linear) or 2 (quadratic)")
    elif ms.get("order", 1) == 2:
        if not isinstance(ms.get("serendipity", True), bool):
            errors.append("mesh.serendipity must be true (quad8/hex20) or false (quad9)")
        if (opt or {}).get("adaptive"):
            errors.append("adaptive topology optimization uses linear elements: set mesh.order to 1, "
                          "or \"adaptive\": false")
    if ("adaptive" in ms or (opt or {}).get("adaptive")) and ms.get("quad"):
        errors.append("adaptive refinement remeshes with triangles / tetrahedra: mesh.quad must be false")
    if "adaptive" in ms:
        try:
            from .amr.adapt import AMROptions
            AMROptions(**ms["adaptive"])
        except TypeError as exc:
            errors.append(f"invalid mesh.adaptive options: {exc}")
    if "adaptive" in ms and opt is not None:
        errors.append("mesh.adaptive (adaptive analysis) cannot be combined with an optimization; "
                      "use optimization.adaptive for adaptive topology optimization")
    if opt is not None and opt.get("type") == "frame_sizing":
        errors.append("frame_sizing requires a frame geometry (type 'frame')")
    if opt is not None and opt.get("type") == "topology":
        objective, method = _topology_kind(opt)
        try:
            if method in NLP_METHODS:
                from .opt.gradient import ipopt_available
                no = _nlp_options(opt, method)
                kinds = {no.objective} | {c["type"] for c in no.constraints}
                if method == "ipopt" and not ipopt_available():
                    errors.append("method 'ipopt' needs IPOPT: install the Ipopt library and 'pip install cyipopt' "
                                  "(see the documentation), or use method 'mma' (no extra dependency)")
                if "frequency" in kinds and float(project.get("material", {}).get("rho", 0.0)) <= 0:
                    errors.append("frequency responses need a positive material density rho")
                if "frequency" in kinds and project.get("load_cases"):
                    errors.append("frequency responses use the boundary conditions only: remove 'load_cases'")
                if kinds & {"compliance", "stress", "buckling"} and not _all_loads(project):
                    errors.append("compliance, stress and buckling responses need loads")
                if "buckling" in kinds and project.get("load_cases"):
                    warnings.append("buckling responses use the first load case")
                if "adaptive" in opt:
                    _check_adaptive_topology(opt, errors)
                unknown = set(opt) - set(NLP_KEYS) - {"type", "method", "volfrac", "passive_solid", "passive_void", "adaptive",
                                                       "point_masses", "export", "retry", "preflight"}
                for k in sorted(unknown):
                    warnings.append(f"option '{k}' is not used by method '{method}'")
            elif objective not in TOPOLOGY_OBJECTIVES:
                errors.append(f"optimization.objective must be one of {TOPOLOGY_OBJECTIVES}")
            elif objective == "stress":
                from .opt.stress import StressOptions
                if method != "beso":
                    errors.append("the stress objective is solved by BESO: use method 'beso'")
                StressOptions(**{k: opt[k] for k in STRESS_KEYS if k in opt})
                if opt.get("adaptive"):
                    errors.append("adaptive remeshing is not available with BESO: use method 'mma' or 'ipopt' for "
                                  "stress problems with adaptive refinement, or \"adaptive\": false")
            elif objective == "frequency":
                from .opt.frequency import FrequencyOptions
                if method != "simp":
                    errors.append("the frequency objective is solved by SIMP: use method 'simp'")
                FrequencyOptions(**{k: opt[k] for k in FREQUENCY_KEYS if k in opt})
                if float(project.get("material", {}).get("rho", 0.0)) <= 0:
                    errors.append("frequency optimization needs a positive material density rho")
                if "adaptive" in opt:
                    _check_adaptive_topology(opt, errors)
                if project.get("load_cases"):
                    errors.append("the frequency objective uses the boundary conditions only: remove 'load_cases'")
            elif method == "beso":
                from .opt.beso import BESOOptions
                BESOOptions(**{k: opt[k] for k in BESO_KEYS if k in opt})
                if opt.get("adaptive"):
                    errors.append("adaptive remeshing is not available with BESO (use 'simp', 'mma' or 'ipopt', "
                                  "or \"adaptive\": false)")
                for k in ("projection", "filter", "move", "beta", "beta_max", "beta_interval", "eta"):
                    if k in opt:
                        warnings.append(f"option '{k}' is a SIMP option and is ignored by BESO")
            elif method == "simp":
                from .opt.topology import SIMPOptions
                SIMPOptions(**{k: opt[k] for k in SIMP_KEYS if k in opt})
                if "adaptive" in opt:
                    _check_adaptive_topology(opt, errors)
                if project.get("load_cases") and opt.get("adaptive", True) is not False:
                    warnings.append("adaptive remeshing estimates the error of the first load case only")
            else:
                errors.append(f"optimization.method must be one of {TOPOLOGY_METHODS}")
            if opt.get("export"):
                _export_options(opt["export"])
        except (TypeError, ValueError) as exc:
            errors.append(f"invalid topology options: {exc}")
    if errors:
        return {"valid": False, "errors": errors, "warnings": warnings, "mesh": None}
    try:
        mesh = mesh or build_mesh(project)
    except Exception as exc:  # geometry or meshing failure
        return {"valid": False, "errors": [f"geometry/mesh failed: {exc}"], "warnings": warnings, "mesh": None}
    for b in _all_bcs(project):
        for s in (b["set"] if isinstance(b["set"], list) else [b["set"]]):
            if s not in mesh.node_sets:
                errors.append(f"boundary condition set '{s}' not found; available: {sorted(mesh.node_sets)}")
    for ld in _all_loads(project):
        sets = mesh.facet_sets if ld["type"] in ("traction", "pressure") else mesh.node_sets
        if ld.get("set") not in sets:
            errors.append(f"load set '{ld.get('set')}' not found; available: {sorted(sets)}")
        elif ld["type"] == "pressure":
            if "value" not in ld:
                errors.append(f"pressure load on '{ld['set']}' needs 'value'")
        elif len(ld.get("vector", [])) != mesh.dim:
            errors.append(f"load vector on '{ld['set']}' must have {mesh.dim} components")
    th = project.get("thermal", {})
    for t in th.get("temperatures", []):
        for s in (t["set"] if isinstance(t["set"], list) else [t["set"]]):
            if s not in mesh.node_sets:
                errors.append(f"temperature set '{s}' not found; available: {sorted(mesh.node_sets)}")
    for ld in th.get("loads", []):
        if ld.get("type") in ("flux", "convection"):
            for s in (ld["set"] if isinstance(ld["set"], list) else [ld["set"]]):
                if s not in mesh.facet_sets:
                    errors.append(f"thermal load set '{s}' not found; available: {sorted(mesh.facet_sets)}")
    if opt is not None:
        for key in ("passive_solid", "passive_void"):
            for n in opt.get(key, []):
                if n not in mesh.element_sets:
                    warnings.append(f"{key} region '{n}' not found and will be ignored")
        if opt["type"] == "sizing" and mesh.etype != "bar2":
            errors.append("sizing optimization requires a truss geometry (type 'truss')")
        if opt["type"] == "shape_rbf" and opt.get("hole", "hole") not in mesh.node_sets:
            errors.append(f"shape_rbf hole set '{opt.get('hole', 'hole')}' not found")
        if opt["type"] == "shape_rbf" and opt.get("gradient", "adjoint") not in ("adjoint", "fd"):
            errors.append("shape_rbf gradient must be 'adjoint' or 'fd'")
        for pm in opt.get("point_masses", []):
            if "set" in pm and pm["set"] not in mesh.node_sets:
                errors.append(f"point mass set '{pm['set']}' not found")
            elif "set" not in pm and len(pm.get("at", [])) != mesh.dim:
                errors.append(f"point mass needs 'set' or 'at' with {mesh.dim} coordinates")
            if "mass" not in pm:
                errors.append("point mass needs 'mass'")
    out = {"valid": not errors, "errors": errors, "warnings": warnings, "mesh": mesh.summary()}
    if opt is not None and opt.get("type") == "topology":
        ad = adaptive_setting(project)
        out["adaptive_mesh"] = {k: ad[k] for k in ("used", "reason")}
    return out


def _run_once(project: dict, outdir: str, verbose: bool = True) -> dict:
    """One attempt. The linear solver of the optimization loops is `solver.method` (default
    'auto': a direct solver for small models, AMG-preconditioned CG for large ones)."""
    from .fem import linsolve
    sv = project.get("solver", {})
    with linsolve.configure(sv.get("method", "auto"), rtol=sv.get("rtol"), pc=sv.get("pc")):
        out = _run_once_inner(project, outdir, verbose)
        rep = linsolve.report()
    if rep["solves"] and isinstance(out, dict) and isinstance(out.get("results"), dict):
        out["results"]["linear_solver"] = rep
        res_file = os.path.join(out.get("outdir", outdir), "results.json")
        if os.path.exists(res_file):
            with open(res_file) as f:
                saved = json.load(f)
            saved.setdefault("results", {})["linear_solver"] = rep
            io.write_json(res_file, saved)
    return out


def _run_once_inner(project: dict, outdir: str, verbose: bool = True) -> dict:
    """One run of a project (see :func:`run_project`)."""
    os.makedirs(outdir, exist_ok=True)
    t0 = time.perf_counter()
    log = []

    def step(msg):
        log.append({"t": round(time.perf_counter() - t0, 3), "step": msg})
        if verbose:
            print(f"[{log[-1]['t']:8.2f}s] {msg}")

    io.write_json(os.path.join(outdir, "project.json"), project)
    if project["geometry"].get("type") == "frame":
        step("frame model")
        results = _run_frame(project, outdir, step)
        fr, *_ = build_frame(project)
        return _finish(project, outdir, {"name": project["name"], "mesh": _frame_summary(fr)}, results, log, t0, step)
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
        hist = adaptive_fem(project["geometry"], project["mesh"].get("h", 1.0), mat, lcf,
                            AMROptions(**{"order": project["mesh"].get("order", 1), **a}))
        mesh = hist[-1]["mesh"]
        summary["final_mesh"] = mesh.summary()
        results["cycles"] = [{k: v for k, v in r.items() if k not in ("mesh", "u")} for r in hist]
        res = solve(mesh, mat, lcf(mesh))
    elif opt is None and project.get("analysis", {}).get("type", "static") not in ("static", "modal"):
        from .physics_workflow import run_physics
        results.update(run_physics(project, mesh, mat, lcf, outdir, step))
        return _finish(project, outdir, summary, results, log, t0, step)
    elif opt is None and project.get("analysis", {}).get("type") == "modal":
        from .fem.modal import modal_analysis
        n_modes = int(project["analysis"].get("n_modes", 6))
        step(f"modal analysis ({n_modes} modes)")
        mr = modal_analysis(mesh, mat, lcf(mesh), n_modes)
        results.update({"frequencies": mr.frequencies.tolist(), "eigenvalues": mr.eigenvalues.tolist()})
        io.write_vtu(os.path.join(outdir, "results.vtu"), mesh,
                     point_data={f"mode_{k + 1}": mr.modes[:, k].reshape(-1, mesh.dim) for k in range(len(mr.frequencies))})
        if mesh.dim == 2:
            phi = mr.modes[:, 0].reshape(-1, 2)
            ax = viz.plot_field(mesh, np.linalg.norm(phi, axis=1), deformed=phi,
                                scale=0.08 * np.ptp(mesh.nodes) / max(np.abs(phi).max(), 1e-30), cmap="viridis",
                                title=f"mode 1: f = {mr.frequencies[0]:.5g}")
            viz.save(ax, os.path.join(outdir, "mode_1.png"))
        return _finish(project, outdir, summary, results, log, t0, step)
    elif opt is None or mesh.etype == "bar2" and opt.get("type") != "sizing":
        method = project.get("solver", {}).get("method", "direct")
        step(f"linear static analysis (solver: {method})")
        res = solve(mesh, mat, lcf(mesh), method=method)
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
        ad = adaptive_setting(project)
        if ad["requested"] == "on" and not ad["used"]:
            raise ValueError(f"adaptive mesh requested but not available: {ad['reason']}")
        opt = {k: v for k, v in opt.items() if k != "adaptive"}
        if ad["used"]:
            opt["adaptive"] = ad["options"]
        results["adaptive_mesh"] = ad
        step("adaptive mesh: " + ("ON" if ad["used"] else "OFF") + f" - {ad['reason']}")
        so = SIMPOptions(**{k: opt[k] for k in SIMP_KEYS if k in opt})
        pf = _passive_fn(opt)
        objective, method = _topology_kind(opt)
        weights = load_case_weights(project)
        if method in NLP_METHODS:
            from .opt.gradient import run_nlp_topology
            no = _nlp_options(opt, method)
            cons = ", ".join(f"{c['type']} <= {c['limit']}" if c["type"] not in ("frequency", "buckling") else
                             f"{c['type']} >= {c['limit']}" for c in no.constraints)
            step(f"gradient-based topology optimisation ({method.upper()}): {no.objective} subject to {cons}")
            if "adaptive" in opt:
                a = opt["adaptive"]
                step(f"adaptive remeshing ({a.get('cycles', 3)} cycles)")
                ao = AdaptiveTopologyOptions(method="nlp", nlp=no, **{**{"iters_per_cycle": 3}, **_adaptive_kw(a)})
                out = adaptive_topology(project["geometry"], _h0(opt), mat, lcf, pf,
                                        ao, verbose=verbose, weights=weights,
                                        point_masses_fn=lambda m: _point_masses(opt.get("point_masses"), m))
                r = out["result"]
                results["cycles"] = out["cycles"]
            else:
                s, v = pf(mesh)
                prob = TopologyProblem(mesh, mat, lcf(mesh), s, v, None if no.objective == "frequency" else weights)
                r = run_nlp_topology(prob, no, point_masses=_point_masses(opt.get("point_masses"), mesh))
            results.update({"objective": no.objective, "objective_value": r.objective_value,
                            "constraints": r.constraints, "feasible": r.feasible, **r.responses,
                            "volume_fraction": r.responses["volume_fraction"], "iterations":
                            sum(1 for h in r.history if "iter" in h), "converged": r.converged,
                            "grayness": r.grayness, "solver_messages": r.messages, "history": r.history})
            fm = r.mesh
            summary["final_mesh"] = fm.summary()
            title = f"{no.objective} {r.objective_value:.4g}, V = {r.responses['volume_fraction']:.3f}"
            io.write_vtu(os.path.join(outdir, "results.vtu"), fm, cell_data={"density": r.xphys,
                                                                             "design_variable": r.x})
            if fm.dim == 2:
                viz.save(viz.plot_density(fm, r.xphys, title=title), os.path.join(outdir, "design.png"))
            _export(opt, fm, r.xphys, outdir, mat, results, step)
            return _finish(project, outdir, summary, results, log, t0, step)
        if objective == "stress":
            from .opt.stress import StressOptions, run_stress_beso
            step("stress-based topology optimisation (BESO, p-norm von Mises, adjoint)")
            s, v = pf(mesh)
            r = run_stress_beso(TopologyProblem(mesh, mat, lcf(mesh), s, v, weights),
                                StressOptions(**{k: opt[k] for k in STRESS_KEYS if k in opt}))
            results.update({"max_von_mises": r.max_von_mises, "pnorm_stress": r.pnorm_stress})
        elif objective == "frequency":
            from .opt.frequency import FrequencyOptions, run_frequency
            step("frequency topology optimisation (SIMP, maximum fundamental eigenfrequency)")
            fo = FrequencyOptions(**{k: opt[k] for k in FREQUENCY_KEYS if k in opt})
            if "adaptive" in opt:
                a = opt["adaptive"]
                step(f"adaptive remeshing ({a.get('cycles', 3)} cycles)")
                ao = AdaptiveTopologyOptions(method="frequency", frequency=fo, **_adaptive_kw(a))
                out = adaptive_topology(project["geometry"], _h0(opt), mat, lcf, pf,
                                        ao, verbose=verbose,
                                        point_masses_fn=lambda m: _point_masses(opt.get("point_masses"), m))
                r = out["result"]
                results["cycles"] = out["cycles"]
            else:
                s, v = pf(mesh)
                r = run_frequency(TopologyProblem(mesh, mat, lcf(mesh), s, v), fo,
                                  point_masses=_point_masses(opt.get("point_masses"), mesh))
            results.update({"frequencies": r.frequencies.tolist(), "initial_frequencies": r.initial_frequencies.tolist(),
                            "frequency": r.frequency})
        elif method == "beso":
            from .opt.beso import BESOOptions, run_beso
            step("topology optimisation (BESO, soft-kill)")
            s, v = pf(mesh)
            r = run_beso(TopologyProblem(mesh, mat, lcf(mesh), s, v, weights),
                         BESOOptions(**{k: opt[k] for k in BESO_KEYS if k in opt}))
        elif "adaptive" in opt:
            a = opt["adaptive"]
            step(f"adaptive topology optimisation ({a.get('cycles', 3)} remeshing cycles)")
            ao = AdaptiveTopologyOptions(simp=so, **_adaptive_kw(a))
            out = adaptive_topology(project["geometry"], _h0(opt), mat, lcf, pf, ao,
                                    verbose=verbose, weights=weights)
            r = out["result"]
            results["cycles"] = out["cycles"]
        else:
            step("topology optimisation (SIMP-OC" + (", Heaviside projection)" if so.projection else ")"))
            s, v = pf(mesh)
            r = run_simp(TopologyProblem(mesh, mat, lcf(mesh), s, v, weights), so)
        if objective != "frequency":
            results["compliance"] = r.compliance
        results.update({"volume_fraction": r.volume_fraction,
                        "iterations": len(r.history), "converged": r.converged, "grayness": r.grayness,
                        "history": r.history})
        fm = r.mesh
        summary["final_mesh"] = fm.summary()
        if objective == "frequency":
            pdata = {"mode_1": r.modes[:, 0].reshape(-1, fm.dim)}
            title = f"f1 {r.frequency:.4g} (uniform design {r.initial_frequencies[0]:.4g})"
        else:
            pdata = {"displacement": r.u.reshape(-1, fm.dim)}
            title = f"compliance {r.compliance:.4g}" if objective == "compliance" else \
                f"max von Mises {r.max_von_mises:.4g}, compliance {r.compliance:.4g}"
        cdata = {"density": r.xphys, "design_variable": r.x}
        if objective == "stress":
            cdata["von_mises"] = r.von_mises
        io.write_vtu(os.path.join(outdir, "results.vtu"), fm, point_data=pdata, cell_data=cdata)
        if fm.dim == 2:
            viz.save(viz.plot_density(fm, r.xphys, title=title), os.path.join(outdir, "design.png"))
            viz.save(viz.plot_mesh(fm, lw=0.1), os.path.join(outdir, "final_mesh.png"))
        _export(opt, fm, r.xphys, outdir, mat, results, step)
    elif opt["type"] == "shape_rbf":
        from .opt.shape_rbf import HoleShapeProblem, solve_hole_shape
        step("RBF shape optimisation")
        keys = ("hole", "fixed_sets", "slide_x0", "slide_y0", "center", "n_ctrl", "p_norm", "gradient")
        prob = HoleShapeProblem(mesh, mat, lcf, **{k: (tuple(opt[k]) if isinstance(opt[k], list) else opt[k])
                                                   for k in keys if k in opt})
        r = solve_hole_shape(prob, maxiter=opt.get("max_iter", 60))
        results.update({k: r[k] for k in ("objective0", "objective", "max_vm0", "max_vm", "area_change",
                                          "n_iter", "success", "design", "history", "gradient", "gradient_check")})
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
    return _finish(project, outdir, summary, results, log, t0, step)


def _finish(project, outdir, summary, results, log, t0, step) -> dict:
    step("write results")
    summary["results"] = results
    summary["runtime_s"] = round(time.perf_counter() - t0, 3)
    summary["log"] = log
    summary["provenance"] = provenance(project=copy.deepcopy(project))
    io.write_json(os.path.join(outdir, "results.json"), summary)
    return summary


class RunError(RuntimeError):
    """A run failed in every attempt; ``diagnosis`` and ``attempts`` explain why in words."""

    def __init__(self, diagnosis: dict, attempts: list):
        self.diagnosis, self.attempts = diagnosis, attempts
        lines = [diagnosis["message"], "What to do: " + diagnosis["advice"]]
        if len(attempts) > 1:
            lines.append("Attempts: " + "; ".join(f"{a['label']}: {a['outcome']}" for a in attempts))
        lines.append("Detail: " + diagnosis.get("detail", ""))
        super().__init__("\n".join(lines))


def run_project(project: dict, outdir: str, verbose: bool = True) -> dict:
    """Run a project end-to-end and write all outputs to `outdir`."""
    opt = project.get("optimization") or {}
    if opt.get("type") != "topology":
        return _run_once(project, outdir, verbose)
    from . import diagnose
    pre = None
    if opt.get("preflight", True):
        try:
            from .preflight import preflight
            pre = preflight(project)
            if verbose:
                for w in pre["warnings"]:
                    print(f"pre-flight warning: {w}")
                for n in pre["notes"]:
                    print(f"pre-flight: {n}")
                e = pre.get("estimate") or {}
                if e:
                    what = ("run time at most about" if e.get("upper_bound") else "estimated run time")
                    print(f"pre-flight: {what} {e['time_s']:.0f} s (range {e['time_range_s'][0]:.0f}-"
                          f"{e['time_range_s'][1]:.0f} s), {e.get('linear_solver', 'direct')} solver memory about {e['memory_mb']:.0f} MB")
        except Exception as exc:                          # the checks must never stop a run
            pre = {"warnings": [], "notes": [f"pre-flight checks skipped: {exc}"], "estimate": {}}
    if pre is not None and pre.get("singular"):           # nothing to optimise: stop with a clear message
        msg = pre["warnings"][-1]
        raise RunError({"code": "singular", "message": msg.split(". ")[0] + ".",
                        "advice": "Add supports (boundary_conditions) so that every piece of the part is held "
                                  "in all directions (in 3D: three translations and three rotations).",
                        "detail": msg}, [])
    max_retry = int(opt.get("retry", 2))
    if pre is not None and (pre.get("stress") or {}).get("unattainable"):
        max_retry = 0             # the limit is exceeded even by the solid part: retries cannot help
    attempts, best, used = [], None, []
    current, label = project, "as specified"
    for k in range(max_retry + 1):
        d = outdir if k == 0 else os.path.join(outdir, "attempts", str(k + 1))
        t = time.perf_counter()
        try:
            s = _run_once(current, d, verbose)
            r = s["results"]
            viol = diagnose.violation(r) if "constraints" in r else 0.0
            if viol > 0:
                diag = diagnose.explain_infeasible(r)
                outcome = f"infeasible (largest violation {100 * viol:.1f}%)"
            else:
                diag, outcome = None, "ok"
            att = {"label": label, "outcome": outcome, "time_s": round(time.perf_counter() - t, 1), "dir": d}
            if best is None or viol < best[0]:
                best = (viol, s, d, k)
        except Exception as exc:                          # noqa: BLE001 - reported to the user
            diag = diagnose.explain_error(exc)
            att = {"label": label, "outcome": f"error: {diag['message']}", "time_s": round(time.perf_counter() - t, 1),
                   "dir": d, "detail": diag["detail"]}
        attempts.append(att)
        used.append(label)
        if diag is None:
            break
        if verbose:
            print(f"attempt {k + 1} ({label}): {att['outcome']}")
        nxt = diagnose.fallbacks(current, diag, used) if k < max_retry else []
        if not nxt:
            break
        label, current = nxt[0]
        if verbose:
            print(f"retrying with {label}: {diag['advice']}")
    if best is None:
        raise RunError(diag, attempts)
    viol, s, d, k = best
    if d != outdir:                                       # the best design came from a retry: copy it
        import shutil
        for name in os.listdir(d):
            src = os.path.join(d, name)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(outdir, name))
    r = s["results"]
    r["attempts"] = [{kk: v for kk, v in a.items() if kk != "dir"} for a in attempts]
    r["returned_attempt"] = k + 1
    if pre is not None:
        r["preflight"] = pre
    if viol > 0:
        r["diagnosis"] = diagnose.explain_infeasible(r)
    io.write_json(os.path.join(outdir, "results.json"), s)
    return s
