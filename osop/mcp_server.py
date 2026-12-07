# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""MCP (Model Context Protocol) server: lets AI agents drive OSOP workflows.

Start it with ``osop-mcp`` (or ``osop mcp``).  It speaks MCP over stdio, so any MCP
client (Claude Desktop, Claude Code, IDE agents, ...) can call the tools below.

Controlled access
-----------------
* Every file the server writes goes into a single **workspace** directory
  (``$OSOP_WORKSPACE``, default ``./osop_workspace``).  Run names are sanitised, so a
  client cannot write elsewhere.
* CAD and STL files (``geometry.type`` ``cad_file`` / ``stl_file``) are only read from inside the workspace.
* Problem size is capped by ``$OSOP_MCP_MAX_DOFS`` (default 300 000 DOF) and run time of
  optimisation loops by the iteration limits in the project.
* Tools never execute arbitrary code: they only build, mesh, solve and optimise models.
"""
from __future__ import annotations

import contextlib
import copy
import glob
import json
import os
import re
import sys

import anyio

from . import __version__, about as _about

try:  # MCP Python SDK 2.x
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:  # pragma: no cover - MCP Python SDK 1.x
    from mcp.server.fastmcp import FastMCP as _Server

INSTRUCTIONS = """\
OSOP (Open Structural Optimization Platform) runs CAD -> mesh -> FEM -> optimisation ->
adaptive mesh refinement for 2D/3D linear elastic structures.
Typical use: call `list_capabilities` and `list_examples`, start from `get_example`,
modify the project (geometry, mesh size, material, boundary conditions, loads,
optimization), check it with `validate_project`, then `run_project` and read the
results with `get_run_results`. Units are consistent but user-defined (e.g. N, mm, MPa).
Use `run_benchmark` to verify the solver.
Topology runs are checked before they start (warnings: unattainable stress limits, stress
singularities, rigid-body motion, run time and memory) and retried with fallbacks (MMA, uniform
mesh, GCMMA, coarser mesh) when they fail; read `warnings`, `attempts` and `diagnosis` in the
`run_project` answer and pass them on to the user in plain words.
"""

MAX_DOFS = int(os.environ.get("OSOP_MCP_MAX_DOFS", "300000"))
EXAMPLES_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples")

server = _Server(name="osop", instructions=INSTRUCTIONS)


# ----------------------------------------------------------------------------- helpers
def workspace() -> str:
    root = os.path.abspath(os.environ.get("OSOP_WORKSPACE", os.path.join(os.getcwd(), "osop_workspace")))
    os.makedirs(os.path.join(root, "runs"), exist_ok=True)
    return root


def _safe_name(name: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_.-]", "_", name or "run").strip("._") or "run"
    return clean[:80]


def _run_dir(run_name: str) -> str:
    return os.path.join(workspace(), "runs", _safe_name(run_name))


def _check_cad_path(project: dict) -> None:
    g = project.get("geometry", {})
    if g.get("type") in ("cad_file", "stl_file"):
        root = workspace()
        path = os.path.abspath(os.path.join(root, g.get("path", "")))
        if os.path.commonpath([root, path]) != root:
            raise ValueError("CAD files must be inside the OSOP workspace")
        if not os.path.exists(path):
            raise ValueError(f"CAD file not found in the workspace: {g.get('path')}")
        g["path"] = path


def _scalars(d: dict) -> dict:
    """Keep the compact part of a results dict (drop long histories and arrays)."""
    out = {}
    for k, v in d.items():
        if isinstance(v, (int, float, str, bool)) or v is None:
            out[k] = v
        elif isinstance(v, dict) and len(json.dumps(v, default=str)) < 2000:
            out[k] = v
        elif isinstance(v, list) and len(v) <= 20 and all(isinstance(x, (int, float)) for x in v):
            out[k] = v
    return out


def _jsonable(obj):
    from .io import NumpyEncoder
    return json.loads(json.dumps(obj, cls=NumpyEncoder))


async def _in_thread(fn, *args):
    """Run blocking work in a worker thread; keep stdout clean for the MCP stdio channel."""
    def call():
        with contextlib.redirect_stdout(sys.stderr):
            return fn(*args)
    return await anyio.to_thread.run_sync(call)


# ----------------------------------------------------------------------------- tools
@server.tool()
def about() -> str:
    """OSOP version, author and license."""
    return _about()


@server.tool()
def list_capabilities() -> dict:
    """Geometry types (with parameters and named boundaries), element types, load types and
    optimization methods supported by OSOP."""
    return {
        "version": __version__,
        "geometry_types": {
            "rectangle": {"params": {"L": "length", "H": "height"},
                          "boundaries": ["left", "right", "bottom", "top"], "regions": ["domain"]},
            "plate_with_hole": {"params": {"W": "half/quarter width", "H": "height", "R": "hole radius",
                                           "quarter": "bool, symmetric quarter model (default true)"},
                                "boundaries": ["hole", "left", "bottom", "right", "top"], "regions": ["domain"]},
            "bracket": {"params": {"L": 120, "H": 60, "r_hole": 5, "edge": 12, "ring": 4},
                        "boundaries": ["bolt1", "bolt2", "load", "outer"], "regions": ["design", "rings"]},
            "plate_with_hole_3d": {"params": {"W": "width", "H": "height", "R": "hole radius", "T": "thickness"},
                                   "boundaries": ["hole", "left", "bottom", "right", "top", "front", "back"],
                                   "regions": ["domain"]},
            "box": {"params": {"L": "x size", "W": "y size", "H": "z size"},
                    "boundaries": ["xmin", "xmax", "ymin", "ymax", "zmin", "zmax"], "regions": ["domain"]},
            "bracket3d": {"params": {"L": 120, "H": 60, "r_hole": 5, "edge": 12, "T": 8},
                          "boundaries": ["bolt1", "bolt2", "load"], "regions": ["domain"]},
            "cad_file": {"params": {"path": "STEP/IGES/BREP file inside the workspace",
                                    "groups": "{name: {bbox: [xmin,ymin,zmin,xmax,ymax,zmax]}}"},
                         "boundaries": "defined by 'groups'", "regions": ["domain"]},
            "l_bracket": {"params": {"L": "outer size", "a": "arm width", "pad": "optional load-pad size at the "
                                     "free arm tip (default 0)"},
                          "boundaries": ["top", "right", "left", "bottom", "inner_h", "inner_v",
                                         "load (pad > 0)"],
                          "regions": ["domain", "pad, design (pad > 0)"]},
            "l_bracket_3d": {"params": {"L": "outer size", "a": "arm width", "pad": "load-pad size (default 0)",
                                        "T": "thickness (z, default 10)"},
                             "boundaries": ["top", "right", "left", "bottom", "inner_h", "inner_v", "front",
                                            "back", "load (pad > 0)"],
                             "regions": ["domain", "pad, design (pad > 0)"]},
            "stl_file": {"params": {"path": "closed STL surface inside the workspace (e.g. an exported design)",
                                    "angle": "optional: split at sharper edges (degrees) for bbox groups"},
                         "boundaries": "one surface (patches with 'angle')", "regions": ["domain"]},
            "truss": {"params": {"nodes": "[[x,y],...]", "bars": "[[i,j],...]", "node_sets": "{name: [i,...]}"}},
            "frame": {"params": {"nodes": "[[x,y],...]", "members": "[[i,j],...]", "node_sets": "{name: [i,...]}",
                                 "section": "{kind: rectangle (with width b, size = height) | circle "
                                            "(size = diameter)}",
                                 "sizes": "member section sizes (one value or one per member)"},
                      "notes": "plane Euler-Bernoulli frame, 3 DOF per node (ux, uy, rz); boundary "
                               "condition components 0, 1, 2; load vectors [Fx, Fy] or [Fx, Fy, Mz]"},
        },
        "any_geometry_option": "'groups' with bounding boxes adds named boundary groups",
        "element_types": ["tri3", "quad4 (mesh.quad=true)", "tet4 (3D)", "hex8 (3D, mesh.quad=true)",
                          "tri6 / tet10 (mesh.order=2, quadratic)",
                          "quad8 / hex20 (mesh.quad=true, mesh.order=2, serendipity)",
                          "quad9 (2D, mesh.quad=true, mesh.order=2, mesh.serendipity=false)",
                          "bar2 (truss)", "beam2 (plane frame)"],
        "mesh_options": {"h": "element size", "quad": "quadrilaterals (2D) or hexahedra (3D)",
                         "order": "1 linear, 2 quadratic",
                         "serendipity": "with quad and order 2: true quad8/hex20 (default), false quad9 (2D)",
                         "refine": "[{near, size, dist}] local refinement",
                         "adaptive": "{target_rel_error, max_cycles, h_min, h_max}: error-driven adaptive "
                                     "analysis, 2D and 3D, triangles/tetrahedra of order 1 or 2 "
                                     "(SPR error estimator for quadratic elements)"},
        "solver": "{method: auto (default for optimization: direct for small/medium models, PETSc GAMG or "
                  "pyamg CG above) | direct (default for analysis; PARDISO if installed) | superlu | pardiso | "
                  "petsc (parallel under mpiexec) | amg | cg, rtol, pc: gamg | hypre}",
        "load_types": {"force": "total force vector distributed over a node set",
                       "traction": "surface traction (force per area) on a boundary",
                       "pressure": "{set, value}: normal pressure on a boundary (positive into the body)"},
        "load_cases": "instead of 'loads' (topology optimization only): [{name, weight, loads, "
                      "boundary_conditions (optional)}]; the objective is the weighted sum of compliances",
        "analysis": {"static": "default", "modal": "natural frequencies and mode shapes; analysis "
                                                  "{type: modal, n_modes}; needs material.rho",
                     "buckling": "linear buckling load factors and modes of the first load case; analysis "
                                 "{type: buckling, n_modes (4)}; continuum elements, compressive loads",
                     "heat": "steady heat conduction; material.k; section thermal {temperatures: [{set, "
                             "value}], loads: [{type: flux, set, q} | {type: convection, set, h, T_inf} | "
                             "{type: source, Q, region?}]}; no boundary_conditions needed",
                     "transient_heat": "theta-method; analysis {dt, n_steps, theta (1), T0, save_every}; "
                                       "material.rho and cp",
                     "thermal_stress": "steady conduction then static analysis with alpha (T - T_ref); "
                                       "material.alpha, analysis.T_ref",
                     "dynamic": "Newmark (average acceleration); analysis {dt, n_steps, amplitude {type: step|"
                                "ramp (t_ramp)|sine (frequency)|pulse (duration)}, rayleigh [a0, a1] or "
                                "damping_ratio + damping_frequencies [f1, f2], save_every}; needs rho",
                     "harmonic": "frequency response; analysis {frequencies: list or {min, max, n}, rayleigh or "
                                 "damping_ratio, loss_factor}; needs rho",
                     "nonlinear": "model hyperelastic (large deformation, neo-Hookean, 2D plane strain) or "
                                  "plastic (J2, material.sigma_y and H, 3D or plane strain); analysis {n_steps, "
                                  "load_factors, max_iter, tol}"},
        "optimization": {
            "topology": "method 'simp' (default): SIMP + density filter + OC; keys volfrac, penal, rmin, "
                        "max_iter, passive_solid, passive_void; projection true (Heaviside, with beta, "
                        "beta_max, beta_interval, eta) for crisp 0/1 designs. The ADAPTIVE MESH IS ON BY "
                        "DEFAULT (2D triangles and 3D tetrahedra; SIMP, frequency objective, mma/gcmma/ipopt/slsqp): "
                        "mesh.h is the design resolution (start 2h, refined to h/2 at the boundary, 4h in "
                        "the void); set 'adaptive': false for a uniform mesh, or a dict {cycles, "
                        "iters_per_cycle, final_iters, h_min, h_max} (mesh.h is then the starting size). "
                        "BESO, mesh.quad and mesh.order 2 always use a uniform mesh; validate_project "
                        "reports 'adaptive_mesh'. Stress and frequency objectives work in 3D. method 'beso': bi-directional evolutionary "
                        "optimization (0/1 design); keys volfrac, er, ar_max, rmin, penal, tau, max_iter. "
                        "'objective': 'compliance' (default); 'stress' (BESO, weighted compliance and "
                        "p-norm von Mises with adjoint sensitivities; keys stress_weight, pnorm, q); "
                        "'frequency' (SIMP, maximize the fundamental eigenfrequency; needs material.rho; "
                        "keys n_modes, move, eta_oc, point_masses [{set or at, mass}]). "
                        "method 'mma' (method of moving asymptotes, built in, no extra dependency), 'gcmma' "
                        "(globally convergent MMA, more robust, more FE solves), 'ipopt' (needs cyipopt; falls "
                        "back to MMA if IPOPT fails, key fallback) or 'slsqp' (small meshes): gradient-based SIMP with "
                        "objective 'compliance' | 'volume' | 'stress' | 'frequency' | 'buckling' and a list of "
                        "constraints [{type: volume | compliance | stress | frequency | buckling, limit}] (e.g. "
                        "minimum compliance with a hard von Mises limit, or buckling load factors >= limit for "
                        "the first load case); keys rmin, projection, beta_max, outer, inner_iter, move, n_modes, "
                        "hessian ('lbfgs' default | 'exact': ipopt, compliance/volume only, slow on large meshes), "
                        "adaptive. Any topology method: 'export': true or {formats [step, stl], iso (number or "
                        "'volume'), smooth, min_part, thickness} writes design.step / design.stl (and "
                        "design_2d.step in 2D) to the run folder; results.export lists them",
            "shape_rbf": "RBF morphing of a hole boundary at constant area; keys hole, n_ctrl, max_iter, "
                         "gradient ('adjoint' default, or 'fd')",
            "sizing": "minimum-weight truss sizing; keys stress_limit, disp_limit, A_min, A_max",
            "frame_sizing": "minimum-weight plane-frame sizing (geometry 'frame'); keys stress_limit, "
                            "disp_limit, s_min, s_max",
        },
        "limits": {"max_dofs": MAX_DOFS, "workspace": workspace()},
    }


@server.tool()
def list_examples() -> list[dict]:
    """Ready-to-run example projects shipped with OSOP."""
    out = []
    for path in sorted(glob.glob(os.path.join(EXAMPLES_DIR, "*.json"))):
        with open(path) as f:
            p = json.load(f)
        if "geometry" in p:
            out.append({"name": os.path.splitext(os.path.basename(path))[0],
                        "description": p.get("description", "")})
    return out


@server.tool()
def get_example(name: str) -> dict:
    """Return the project JSON of an example (see `list_examples`), to be modified and run."""
    path = os.path.join(EXAMPLES_DIR, _safe_name(name) + ".json")
    if not os.path.exists(path):
        raise ValueError(f"unknown example {name!r}")
    with open(path) as f:
        return json.load(f)


@server.tool()
async def validate_project(project: dict) -> dict:
    """Check a project without solving: required sections, geometry/mesh build, and that all
    boundary-condition, load and region names exist. Returns errors, warnings and mesh size."""
    from .workflow import validate_project as _validate
    p = copy.deepcopy(project)
    try:
        _check_cad_path(p)
    except ValueError as exc:
        return {"valid": False, "errors": [str(exc)], "warnings": [], "mesh": None}
    res = await _in_thread(_validate, p)
    if res["mesh"] and res["mesh"]["n_dofs"] > MAX_DOFS:
        res["valid"] = False
        res["errors"].append(f"mesh has {res['mesh']['n_dofs']} DOF, above the limit {MAX_DOFS}; "
                             "increase mesh.h")
    return _jsonable(res)


@server.tool()
async def mesh_geometry(geometry: dict, h: float, quad: bool = False, order: int = 1) -> dict:
    """Mesh a geometry spec (e.g. {"type": "bracket"}) with element size h and return mesh
    statistics: element type, node/element/DOF counts and the named sets. quad: quadrilaterals
    (2D) or hexahedra (3D); order 2: quadratic elements."""
    from . import mesh as M
    p = {"geometry": copy.deepcopy(geometry)}
    _check_cad_path(p)
    m = await _in_thread(lambda: M.generate(p["geometry"], h=h, quad=quad, order=order))
    return m.summary()


@server.tool()
async def run_project(project: dict, run_name: str) -> dict:
    """Run a project (analysis or optimization) and store all outputs in the workspace under
    runs/<run_name>: results.json, results.vtu (ParaView) and PNG figures.
    Returns the key results and the list of output files."""
    from .workflow import run_project as _run, validate_project as _validate
    p = copy.deepcopy(project)
    p.setdefault("name", _safe_name(run_name))
    _check_cad_path(p)
    check = await _in_thread(_validate, p)
    if not check["valid"]:
        return _jsonable({"status": "invalid", **check})
    if check["mesh"]["n_dofs"] > MAX_DOFS:
        return {"status": "rejected", "errors": [f"{check['mesh']['n_dofs']} DOF exceeds limit {MAX_DOFS}"]}
    from .workflow import RunError
    outdir = _run_dir(run_name)
    try:
        summary = await _in_thread(lambda: _run(p, outdir, verbose=False))
    except RunError as exc:            # every attempt failed: a plain-language diagnosis
        return _jsonable({"status": "failed", "diagnosis": exc.diagnosis, "attempts": exc.attempts,
                          "warnings": check["warnings"]})
    r = summary["results"]
    pre = r.get("preflight") or {}
    out = {"status": "ok", "run_dir": outdir, "files": sorted(os.listdir(outdir)),
           "mesh": summary["mesh"], "results": _scalars(r), "runtime_s": summary["runtime_s"],
           "warnings": check["warnings"] + pre.get("warnings", [])}
    for k in ("attempts", "returned_attempt", "diagnosis"):
        if k in r:
            out[k] = r[k]
    if pre.get("notes"):
        out["preflight_notes"] = pre["notes"]
    return _jsonable(out)


@server.tool()
def list_runs() -> list[dict]:
    """Runs stored in the workspace with their status and main result."""
    out = []
    for d in sorted(glob.glob(os.path.join(workspace(), "runs", "*"))):
        path = os.path.join(d, "results.json")
        if os.path.exists(path):
            with open(path) as f:
                s = json.load(f)
            out.append({"run_name": os.path.basename(d), "runtime_s": s.get("runtime_s"),
                        "results": {k: v for k, v in _scalars(s.get("results", {})).items()
                                    if k in ("compliance", "weight", "max_von_mises", "volume_fraction",
                                             "max_vm", "max_displacement")}})
    return out


@server.tool()
def get_run_results(run_name: str, include_history: bool = False) -> dict:
    """Full results of a stored run (mesh, results, log, provenance). Convergence histories
    are omitted unless include_history is true."""
    path = os.path.join(_run_dir(run_name), "results.json")
    if not os.path.exists(path):
        raise ValueError(f"no run named {run_name!r}")
    with open(path) as f:
        s = json.load(f)
    if not include_history:
        s["results"] = _scalars(s.get("results", {}))
    s["files"] = sorted(os.listdir(os.path.dirname(path)))
    return s


@server.tool()
def list_benchmarks() -> list[dict]:
    """Benchmarks of the OSOP Benchmark Hub (verification and optimization problems)."""
    from .benchmarks import load_all
    return [{"name": n, "group": b.group, "description": b.description} for n, b in load_all().items()]


@server.tool()
async def run_benchmark(name: str, quick: bool = True) -> dict:
    """Run one benchmark and return pass/fail, the criterion and the metrics.
    quick=true uses coarser meshes (seconds); quick=false runs the full version."""
    from .benchmarks import load_all
    reg = load_all()
    if name not in reg:
        raise ValueError(f"unknown benchmark {name!r}; see list_benchmarks")
    outdir = os.path.join(workspace(), "benchmarks")
    os.makedirs(outdir, exist_ok=True)
    r = await _in_thread(lambda: reg[name].run(level="quick" if quick else "full", outdir=outdir))
    r = _jsonable(r)
    r.pop("provenance", None)
    return r


def main() -> None:
    """Entry point of the ``osop-mcp`` command (stdio transport)."""
    workspace()
    server.run()


if __name__ == "__main__":
    main()
