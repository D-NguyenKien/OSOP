# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Robustness campaign: 3D shapes (including an imported STEP part) x topology methods x
constraint types, run exactly as a user would (``osop run`` on a project file with the
default settings, adaptive mesh included), each with a time limit.

Every run ends in one of four outcomes:

- ``ok``: finished and every constraint is satisfied;
- ``infeasible``: finished, but a constraint is violated;
- ``error``: stopped with an error (the message is recorded);
- ``timeout``: did not finish within the time limit.

Limits are set relative to the solid part, so that every problem is meaningful for every
shape: stress limit 2.5 x the 99th-percentile von Mises stress of the solid part, frequency
limit 0.8 x its first frequency, buckling limit 0.3 x its first load factor.

Run: ``python -m osop.benchmarks.robustness OUTDIR [--jobs 2] [--timeout 900] [--only shape,...]
[--configs name,...] [--coarse 2]``.
It writes OUTDIR/robustness.json and OUTDIR/robustness.md (a table of the outcomes).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STEP = os.path.join(os.path.dirname(os.path.dirname(HERE)), "examples", "cad", "angle_bracket.step")
ALU = {"E": 70000.0, "nu": 0.33, "rho": 2.7e-9}

SHAPES = {
    "box": {
        "geometry": {"type": "box", "L": 80, "W": 20, "H": 30},
        "mesh": {"h": 4.0},
        "boundary_conditions": [{"set": "xmin", "components": [0, 1, 2]}],
        "loads": [{"type": "traction", "set": "xmax", "vector": [0, 0, -1.0]}],
    },
    "l_bracket": {
        "geometry": {"type": "l_bracket_3d", "L": 100, "a": 40, "pad": 8, "T": 10},
        "mesh": {"h": 5.0},
        "boundary_conditions": [{"set": "top", "components": [0, 1, 2]}],
        "loads": [{"type": "force", "set": "load", "vector": [0, -100, 0]}],
        "passive_solid": ["pad"],
    },
    "bracket_plate": {
        "geometry": {"type": "bracket3d", "T": 8.0},
        "mesh": {"h": 5.0},
        "boundary_conditions": [{"set": ["bolt1", "bolt2"], "components": [0, 1, 2]}],
        "loads": [{"type": "traction", "set": "load", "vector": [0, -2.0, 0]}],
    },
    "cad_angle": {
        "geometry": {"type": "cad_file", "path": STEP,
                     "groups": {"bolts": {"bbox": [34, 14, -0.1, 72, 26, 8.1]},
                                "load": {"bbox": [-0.1, 13.9, 37.9, 8.1, 26.1, 50.1]}}},
        "mesh": {"h": 4.0},
        "boundary_conditions": [{"set": "bolts", "components": [0, 1, 2]}],
        "loads": [{"type": "traction", "set": "load", "vector": [-1.0, 0, 0]}],
    },
}

V = 0.3


def configs(ref: dict) -> dict:
    """The optimization section of every configuration, with limits from the solid part."""
    s, f, lam = 2.5 * ref["stress_p99"], 0.8 * ref["f1"], 0.3 * ref["lambda1"]
    vol = {"type": "volume", "limit": V}
    stress = {"type": "stress", "limit": round(s, 4)}
    return {
        "simp_compliance": {"volfrac": V},
        "beso_compliance": {"method": "beso", "volfrac": V},
        "beso_stress_objective": {"objective": "stress", "volfrac": V},
        "oc_frequency": {"objective": "frequency", "volfrac": V},
        "mma_compliance_stress": {"constraints": [vol, stress]},
        "ipopt_compliance_stress": {"method": "ipopt", "constraints": [vol, stress]},
        "gcmma_compliance_stress": {"method": "gcmma", "constraints": [vol, stress]},
        "mma_volume_stress": {"objective": "volume", "constraints": [stress]},
        "ipopt_volume_stress": {"method": "ipopt", "objective": "volume", "constraints": [stress]},
        "mma_frequency": {"objective": "frequency", "constraints": [vol]},
        "mma_compliance_frequency": {"constraints": [vol, {"type": "frequency", "limit": round(f, 3)}]},
        "mma_compliance_buckling": {"constraints": [vol, {"type": "buckling", "limit": round(lam, 4)}]},
    }


def project(shape: str, name: str, opt: dict, coarse: float = 1.0) -> dict:
    """The project file of one case; `coarse` multiplies the mesh size (and the filter radius)."""
    sh = SHAPES[shape]
    h = sh["mesh"]["h"] * coarse
    o = {"type": "topology", "rmin": 2.0 * h, **opt}
    if "passive_solid" in sh:
        o["passive_solid"] = sh["passive_solid"]
    p = {"name": f"{shape}__{name}", "geometry": sh["geometry"], "mesh": {**sh["mesh"], "h": h}, "material": ALU,
         "boundary_conditions": sh["boundary_conditions"], "optimization": o}
    if opt.get("objective") != "frequency":
        p["loads"] = sh["loads"]
    return p


def reference(shape: str) -> dict:
    """von Mises stress, first frequency and first buckling load factor of the solid part."""
    from ..workflow import run_project
    import tempfile
    sh = SHAPES[shape]
    base = {"name": shape, "geometry": sh["geometry"], "mesh": sh["mesh"], "material": ALU,
            "boundary_conditions": sh["boundary_conditions"], "loads": sh["loads"]}
    out = {}
    with tempfile.TemporaryDirectory() as d:
        r = run_project({**base}, os.path.join(d, "s"), verbose=False)
        from ..io import read_vtu
        vm = None
        try:
            _, _, cd = read_vtu(os.path.join(d, "s", "results.vtu"))
            vm = next((np.asarray(v) for k, v in cd.items() if "mises" in k.lower()), None)
        except Exception:                      # noqa: BLE001
            pass
        out["stress_max"] = float(r["results"]["max_von_mises"])
        out["stress_p99"] = float(np.percentile(vm, 99)) if vm is not None and vm.size else out["stress_max"]
        r = run_project({**{k: v for k, v in base.items() if k != "loads"},
                         "analysis": {"type": "modal", "n_modes": 2}}, os.path.join(d, "m"), verbose=False)
        out["f1"] = float(r["results"]["frequencies"][0])
        r = run_project({**base, "analysis": {"type": "buckling", "n_modes": 2}}, os.path.join(d, "b"),
                        verbose=False)
        out["lambda1"] = float(r["results"]["load_factors"][0])
    return out


def _outcome(res_path: str, proc: subprocess.CompletedProcess | None, timed_out: bool) -> dict:
    if timed_out:
        return {"outcome": "timeout"}
    if proc.returncode != 0 or not os.path.exists(res_path):
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()
        msg = next((ln for ln in reversed(tail) if ln.strip()), "no output")
        return {"outcome": "error", "message": msg[:300]}
    r = json.load(open(res_path))["results"]
    cons = r.get("constraints") or []
    feasible = r.get("feasible", all(c.get("satisfied", True) for c in cons))
    if "volume_fraction" in r and not cons:             # OC / BESO: one volume constraint
        feasible = r["volume_fraction"] <= V * 1.01
    return {"outcome": "ok" if feasible else "infeasible", "objective_value": r.get("objective_value"),
            "volume_fraction": r.get("volume_fraction"), "max_von_mises": r.get("max_von_mises"),
            "constraints": cons, "messages": (r.get("solver_messages") or [])[-2:],
            "attempts": r.get("attempts"), "warnings": r.get("preflight", {}).get("warnings"),
            "estimate": r.get("preflight", {}).get("estimate"),
            "q_min": min((c["q_min"] for c in r.get("cycles") or [] if "q_min" in c), default=None)}


def run_case(case: dict, outdir: str, timeout: float, threads: int = 2) -> dict:
    d = os.path.join(outdir, case["name"])
    os.makedirs(d, exist_ok=True)
    pf = os.path.join(d, "project.json")
    json.dump(case["project"], open(pf, "w"), indent=1)
    # share the cores between the parallel jobs: more threads than cores make the threaded
    # solvers (MKL PARDISO, OpenMP) wait for each other and run many times slower
    n = str(max(1, int(threads)))
    env = {**os.environ, "OMP_NUM_THREADS": n, "OPENBLAS_NUM_THREADS": n, "MKL_NUM_THREADS": n}
    t0 = time.perf_counter()
    try:
        proc = subprocess.run([sys.executable, "-m", "osop.cli", "run", pf, "-o", os.path.join(d, "out"), "-q"],
                              capture_output=True, text=True, timeout=timeout, env=env)
        out = _outcome(os.path.join(d, "out", "results.json"), proc, False)
    except subprocess.TimeoutExpired:
        out = _outcome("", None, True)
    out.update({"case": case["name"], "shape": case["shape"], "config": case["config"],
                "time_s": round(time.perf_counter() - t0, 1)})
    return out


def table(results: list) -> str:
    shapes = list(dict.fromkeys(r["shape"] for r in results))
    cfgs = list(dict.fromkeys(r["config"] for r in results))
    idx = {(r["shape"], r["config"]): r for r in results}
    sym = {"ok": "ok", "infeasible": "INFEASIBLE", "error": "ERROR", "timeout": "TIMEOUT"}
    lines = ["| configuration | " + " | ".join(shapes) + " |", "|---|" + "---|" * len(shapes)]
    for c in cfgs:
        cells = []
        for s in shapes:
            r = idx.get((s, c))
            cells.append("–" if r is None else f"{sym[r['outcome']]} ({r['time_s']:.0f} s)")
        lines.append(f"| {c} | " + " | ".join(cells) + " |")
    n = len(results)
    counts = {k: sum(r["outcome"] == k for r in results) for k in sym}
    lines += ["", f"{counts['ok']}/{n} ok, {counts['infeasible']} infeasible, {counts['error']} errors, "
              f"{counts['timeout']} timeouts; total run time {sum(r['time_s'] for r in results) / 60:.0f} min"]
    errs = [r for r in results if r["outcome"] in ("error", "infeasible")]
    if errs:
        lines += ["", "| case | outcome | detail |", "|---|---|---|"]
        for r in errs:
            det = r.get("message") or "; ".join(f"{c['type']} {c['value']:.4g} (limit {c['limit']:.4g})"
                                                 for c in r.get("constraints", []) if not c.get("satisfied"))
            lines.append(f"| {r['case']} | {r['outcome']} | {str(det).replace('|', '/')[:200]} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("outdir")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--only", default="", help="comma-separated shapes")
    ap.add_argument("--configs", default="", help="comma-separated configurations")
    ap.add_argument("--coarse", type=float, default=1.0,
                    help="multiply the mesh size (and filter radius) of every case, e.g. 2 for a quick matrix")
    a = ap.parse_args(argv)
    os.makedirs(a.outdir, exist_ok=True)
    shapes = [s for s in SHAPES if not a.only or s in a.only.split(",")]
    refs_path = os.path.join(a.outdir, "references.json")
    refs = json.load(open(refs_path)) if os.path.exists(refs_path) else {}
    for s in shapes:
        if s not in refs:
            refs[s] = reference(s)
            json.dump(refs, open(refs_path, "w"), indent=1)
    cases = []
    for s in shapes:
        for c, opt in configs(refs[s]).items():
            if a.configs and c not in a.configs.split(","):
                continue
            cases.append({"name": f"{s}__{c}", "shape": s, "config": c, "project": project(s, c, opt, a.coarse)})
    log = os.path.join(a.outdir, "results.jsonl")         # one line per finished case: resumable
    done = {}
    if os.path.exists(log):
        for ln in open(log):
            r = json.loads(ln)
            done[r["case"]] = r
    results = [done[c["name"]] for c in cases if c["name"] in done]
    todo = [c for c in cases if c["name"] not in done]
    with ThreadPoolExecutor(a.jobs) as ex:
        threads = max(1, (os.cpu_count() or 2) // max(1, a.jobs))
        for r in ex.map(lambda cs: run_case(cs, a.outdir, a.timeout, threads), todo):
            print(f"{r['case']:45s} {r['outcome']:10s} {r['time_s']:7.1f} s {r.get('message', '')[:100]}", flush=True)
            with open(log, "a") as fh:
                fh.write(json.dumps(r, default=str) + "\n")
            results.append(r)
    order = {c["name"]: i for i, c in enumerate(cases)}
    results.sort(key=lambda r: order[r["case"]])
    json.dump({"references": refs, "results": results}, open(os.path.join(a.outdir, "robustness.json"), "w"),
              indent=1, default=str)
    open(os.path.join(a.outdir, "robustness.md"), "w").write(table(results))
    print(table(results))


if __name__ == "__main__":
    main()
