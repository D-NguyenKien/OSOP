# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Command line interface:  osop <command> ...

  osop run PROJECT.json [-o OUTDIR]        run an integrated CAD-Mesh-FEM-Optimisation project
  osop mesh SPEC.json -s H [-o mesh.vtu]   mesh a geometry spec and print statistics
  osop cad SPEC.json -o part.step          export a parametric geometry to STEP
  osop bench list                          list benchmarks of the Benchmark Hub
  osop bench run [NAMES...] [--quick] [-o DIR]   run benchmarks, write JSON + figures + report
  osop validate PROJECT.json               check a project without solving it
  osop mcp                                 start the MCP server (stdio) for AI agents
  osop about                               author and copyright notice
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np


def _json_or_file(s: str) -> dict:
    return json.load(open(s)) if os.path.exists(s) else json.loads(s)


def cmd_run(a):
    from .workflow import load_project, run_project
    p = load_project(a.project)
    if getattr(a, "adaptive", None) is not None and (p.get("optimization") or {}).get("type") == "topology":
        o = p["optimization"]
        if a.adaptive is False:
            o["adaptive"] = False
        elif not isinstance(o.get("adaptive"), dict):
            o["adaptive"] = True
    out = a.output or os.path.join("results", p["name"])
    from .workflow import RunError
    try:
        s = run_project(p, out, verbose=not a.quiet)
    except RunError as exc:
        print(f"\nOSOP could not complete the run.\n{exc}", file=sys.stderr)
        sys.exit(2)
    r = s["results"]
    for w in (r.get("preflight") or {}).get("warnings", []):
        print(f"warning: {w}")
    if len(r.get("attempts", [])) > 1:
        for i, at in enumerate(r["attempts"], 1):
            print(f"attempt {i} ({at['label']}): {at['outcome']}")
        print(f"returned: attempt {r['returned_attempt']}")
    if r.get("diagnosis"):
        print(f"{r['diagnosis']['message']}\nWhat to do: {r['diagnosis']['advice']}")
    ad = s["results"].get("adaptive_mesh")
    if ad:
        print(f"adaptive mesh: {'ON' if ad['used'] else 'OFF'} - {ad['reason']}")
    from .io import NumpyEncoder
    short = {k: v for k, v in s["results"].items() if not isinstance(v, (list, dict, np.ndarray))}
    print(json.dumps(short, indent=2, cls=NumpyEncoder))
    print(f"results written to {out}/")


def cmd_mesh(a):
    from . import io
    from . import mesh as M
    spec = _json_or_file(a.spec)
    m = M.generate(spec, h=a.size, quad=a.quad, order=a.order)
    print(json.dumps(m.summary(), indent=2))
    if a.output:
        if a.output.endswith(".vtu"):
            io.write_vtu(a.output, m, cell_data={"quality_area": m.measures()})
        else:
            from . import viz
            viz.save(viz.plot_mesh(m), a.output)
        print(f"written {a.output}")


def cmd_validate(a):
    from .workflow import load_project, validate_project
    p = load_project(a.project)
    res = validate_project(p)
    if a.preflight and res["valid"] and (p.get("optimization") or {}).get("type") == "topology":
        from .preflight import preflight
        res["preflight"] = preflight(p)
    print(json.dumps(res, indent=2, default=str))
    if not res["valid"]:
        sys.exit(1)


def cmd_mcp(a):
    try:
        from .mcp_server import main as mcp_main
    except ImportError:
        sys.exit("the MCP server needs the 'mcp' package: pip install 'osop[mcp]'")
    mcp_main()


def cmd_cad(a):
    from .geometry import export_step
    export_step(_json_or_file(a.spec), a.output)
    print(f"written {a.output}")


def cmd_export(a):
    """Export the density design of a finished topology run (results.vtu) as STEP / STL."""
    from .export import ExportOptions, export_design
    from .io import read_vtu
    src = a.source
    vtu = os.path.join(src, "results.vtu") if os.path.isdir(src) else src
    if not os.path.exists(vtu):
        sys.exit(f"no results.vtu in {src}")
    mesh, _, cells = read_vtu(vtu)
    if "density" not in cells:
        sys.exit(f"{vtu} has no 'density' cell field (not a topology optimization result)")
    thickness = a.thickness
    pj = os.path.join(os.path.dirname(vtu), "project.json")
    if thickness is None and os.path.exists(pj):
        thickness = float(json.load(open(pj)).get("material", {}).get("thickness", 1.0))
    iso = a.iso if a.iso == "volume" else float(a.iso)
    opts = ExportOptions(iso=iso, smooth=a.smooth, min_part=a.min_part, formats=tuple(a.formats))
    base = a.output or os.path.join(os.path.dirname(vtu), "design")
    r = export_design(mesh, cells["density"], base, opts, thickness=thickness)
    for k, f in r.files.items():
        print(f"written {f}")
    print(f"volume fraction {r.volume_fraction:.4f} (design {r.design_volume_fraction:.4f}), threshold "
          f"{r.iso:.3f}, {r.n_parts} part(s), {r.n_holes} hole(s), watertight: {r.watertight}")


def cmd_bench(a):
    from .benchmarks import load_all
    reg = load_all()
    if a.action == "list":
        for name, b in reg.items():
            print(f"{b.group:3s}  {name:28s} {b.description[:90]}...")
        return
    names = a.names or list(reg)
    out = a.output or "benchmark_results"
    os.makedirs(out, exist_ok=True)
    from .io import write_json
    summary = []
    for n in names:
        if n not in reg:
            sys.exit(f"unknown benchmark {n}")
        print(f"running {n} ...", flush=True)
        r = reg[n].run(level="quick" if a.quick else "full", outdir=out)
        write_json(os.path.join(out, f"{n}.json"), r)
        status = "SKIP" if r.get("skipped") else ("PASS" if r["passed"] else "FAIL")
        summary.append({"name": n, "group": r["group"], "status": status, "runtime_s": r["runtime_s"],
                        "criterion": r["criterion"]})
        print(f"  {status}  ({r['runtime_s']:.1f}s)  {r['criterion']}")
    # merge with an existing summary so partial re-runs keep the other entries
    spath = os.path.join(out, "summary.json")
    prev = {s["name"]: s for s in json.load(open(spath))} if os.path.exists(spath) else {}
    prev.update({s["name"]: s for s in summary})
    write_json(spath, [prev[n] for n in reg if n in prev])
    failed = [s for s in summary if s["status"] == "FAIL"]
    print(f"\n{len(summary) - len(failed)}/{len(summary)} benchmarks passed or skipped; results in {out}/")
    if failed:
        sys.exit(1)


def main(argv=None):
    np.set_printoptions(precision=4, suppress=True)
    from .fem import mpi_solver
    if mpi_solver.mpi_size() > 1:
        mpi_solver.init()
        if mpi_solver.mpi_rank() > 0:
            # under mpiexec: ranks > 0 only take part in the distributed linear solves of rank 0
            mpi_solver.serve()
            return 0
    from . import __author__, __copyright__, __version__, about
    ap = argparse.ArgumentParser(prog="osop", description="Open Structural Optimization Platform",
                                 epilog=f"Author: {__author__}. {__copyright__}. MIT License.")
    ap.add_argument("--version", action="version", version=f"OSOP {__version__} - {__copyright__} (MIT License)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run a project file")
    r.add_argument("project")
    r.add_argument("-o", "--output")
    r.add_argument("-q", "--quiet", action="store_true")
    ad = r.add_mutually_exclusive_group()
    ad.add_argument("--no-adaptive", dest="adaptive", action="store_false", default=None,
                    help="topology optimization on a uniform mesh (default: adaptive mesh where available)")
    ad.add_argument("--adaptive", dest="adaptive", action="store_true",
                    help="require the adaptive mesh (an error where it is not available)")
    r.set_defaults(fn=cmd_run)
    m = sub.add_parser("mesh", help="mesh a geometry spec (JSON file or string)")
    m.add_argument("spec")
    m.add_argument("-s", "--size", type=float, default=1.0)
    m.add_argument("--quad", action="store_true", help="quadrilaterals (2D) or hexahedra (3D)")
    m.add_argument("--order", type=int, default=1, choices=(1, 2), help="element order")
    m.add_argument("-o", "--output", help=".vtu or .png")
    m.set_defaults(fn=cmd_mesh)
    c = sub.add_parser("cad", help="export a parametric geometry to STEP/BREP")
    c.add_argument("spec")
    c.add_argument("-o", "--output", required=True)
    c.set_defaults(fn=cmd_cad)
    b = sub.add_parser("bench", help="Benchmark Hub")
    b.add_argument("action", choices=["list", "run"])
    b.add_argument("names", nargs="*")
    b.add_argument("--quick", action="store_true")
    b.add_argument("-o", "--output")
    b.set_defaults(fn=cmd_bench)
    e = sub.add_parser("export", help="export a topology design (result folder or results.vtu) to STEP/STL")
    e.add_argument("source", help="result folder of 'osop run' or a results.vtu file")
    e.add_argument("-f", "--formats", nargs="+", default=["step", "stl"], choices=["step", "stl"])
    e.add_argument("--iso", default="volume", help="density threshold (0-1) or 'volume' (default: keep the "
                                                   "design volume)")
    e.add_argument("--smooth", type=int, default=10, help="smoothing passes (default 10)")
    e.add_argument("--min-part", type=float, default=0.01, help="remove pieces smaller than this fraction")
    e.add_argument("--thickness", type=float, help="2D: extrusion thickness (default: material thickness)")
    e.add_argument("-o", "--output", help="output path without extension (default: <folder>/design)")
    e.set_defaults(fn=cmd_export)
    v = sub.add_parser("validate", help="check a project file without solving it")
    v.add_argument("project")
    v.add_argument("--preflight", action="store_true",
                   help="topology optimization: also run the pre-flight checks (stress limit, singularities, "
                        "time and memory estimate)")
    v.set_defaults(fn=cmd_validate)
    mc = sub.add_parser("mcp", help="start the MCP server (stdio) for AI agents")
    mc.set_defaults(fn=cmd_mcp)
    ab = sub.add_parser("about", help="author and copyright notice")
    ab.set_defaults(fn=lambda _a: print(about()))
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
