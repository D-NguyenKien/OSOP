# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Plain-language explanations of failed or infeasible runs, and the fallbacks tried next.

:func:`explain_error` turns an exception (or a solver message) into ``{"code", "message",
"advice"}``; :func:`explain_infeasible` does the same for a finished run whose constraints
are not met; :func:`fallbacks` lists the modified projects that ``run_project`` tries after a
failed attempt.
"""
from __future__ import annotations

import copy

_PATTERNS = [
    # (code, substrings (lower case), message, advice)
    ("ipopt_restoration", ("restoration phase failed", "restoration failed"),
     "IPOPT could not find a step that reduces the constraint violation (its restoration phase failed).",
     "OSOP retries with MMA; if that also fails, the constraints may be too strict for the volume allowed."),
    ("ipopt_missing", ("needs ipopt", "ipopt is not installed", "no module named 'cyipopt'"),
     "IPOPT is not installed.",
     "Use method 'mma' (built in), or install IPOPT (see the installation guide)."),
    ("singular", ("singular", "rank", "not positive definite", "factor is exactly singular"),
     "The stiffness matrix is singular: the part can move without deforming.",
     "Check that the supports fix every rigid-body motion (in 3D: three translations and three rotations) "
     "and that the part is in one piece; with a density design, a region may have been cut off."),
    ("memory", ("memoryerror", "unable to allocate", "out of memory", "cannot allocate"),
     "The computer ran out of memory.",
     "Use a larger mesh size (mesh.h), fewer adaptive cycles, or the iterative solver (solver.method 'amg')."),
    ("eigen", ("arpack", "eigenvalue", "eigs", "lanczos"),
     "The eigenvalue solver did not converge (frequency or buckling response).",
     "Check the supports and the material density; a coarser mesh or fewer modes (n_modes) can help."),
    ("mesh", ("gmsh", "meshing", "could not mesh", "invalid boundary mesh", "no elements", "plc error"),
     "The geometry could not be meshed.",
     "Try a slightly different mesh size, check the CAD file for small gaps or sliver faces, or simplify "
     "small features."),
    ("nan", ("nan", "infinite", "inf encountered"),
     "The computation produced invalid numbers (NaN).",
     "Usually caused by a disconnected design or extreme parameters; OSOP retries with safer settings."),
    ("timeout", ("timeout", "time limit"),
     "The run did not finish within the time limit.",
     "Use a coarser mesh or fewer iterations for a first design."),
]


def explain_error(exc) -> dict:
    """``{"code", "message", "advice", "detail"}`` for an exception or an error message."""
    text = f"{type(exc).__name__}: {exc}" if isinstance(exc, BaseException) else str(exc)
    low = text.lower()
    for code, keys, msg, advice in _PATTERNS:
        if any(k in low for k in keys):
            return {"code": code, "message": msg, "advice": advice, "detail": text[:500]}
    return {"code": "unknown", "message": "The run stopped with an unexpected error.",
            "advice": "Run 'osop validate' on the project; if the problem persists, report the detail below.",
            "detail": text[:500]}


def explain_infeasible(results: dict) -> dict:
    """Why a finished run is infeasible, in words."""
    bad = [c for c in results.get("constraints", []) if not c.get("satisfied", True)]
    parts = []
    for c in bad:
        rel = c["value"] / c["limit"] - 1 if c["limit"] else 0.0
        if c["type"] in ("frequency", "buckling"):
            parts.append(f"{c['type']} {c['value']:.4g} is below the required {c['limit']:.4g} ({-100 * rel:.1f}% short)")
        else:
            parts.append(f"{c['type']} {c['value']:.4g} exceeds the limit {c['limit']:.4g} by {100 * rel:.1f}%")
    msg = "The design does not meet every constraint: " + "; ".join(parts) + "." if parts else \
        "The design does not meet every constraint."
    advice = ("If the violation is small, more iterations (outer, inner_iter) or a uniform mesh may remove it. "
              "If it is large, the limits may be unattainable for the allowed volume: see the pre-flight warnings "
              "and relax a limit or allow more material.")
    return {"code": "infeasible", "message": msg, "advice": advice}


def violation(results: dict) -> float:
    """Largest relative constraint violation of a finished run (0 if feasible)."""
    v = 0.0
    for c in results.get("constraints", []):
        if c.get("satisfied", True) or not c.get("limit"):
            continue
        r = c["value"] / c["limit"] - 1
        v = max(v, -r if c["type"] in ("frequency", "buckling") else r)
    return float(v)


def fallbacks(project: dict, diagnosis: dict, used: list[str]) -> list[tuple[str, dict]]:
    """Modified projects to try after a failed or infeasible attempt, most promising first:
    MMA instead of IPOPT / SLSQP, GCMMA instead of MMA (infeasible runs), a uniform mesh instead
    of the adaptive one, and a 1.5x coarser mesh after memory or time problems. ``used`` holds
    the labels already tried."""
    from .workflow import NLP_METHODS, _topology_kind, adaptive_setting
    opt = project.get("optimization") or {}
    if opt.get("type") != "topology":
        return []
    _, method = _topology_kind(opt)
    out = []

    def add(label, change):
        if label not in used:
            p = copy.deepcopy(project)
            change(p["optimization"], p)
            out.append((label, p))

    code = diagnosis.get("code")
    if code in ("memory", "timeout"):
        add("coarser mesh (mesh.h x 1.5)", lambda o, p: p["mesh"].__setitem__("h", 1.5 * float(p["mesh"].get("h", 4.0))))
    if method in ("ipopt", "slsqp"):
        add("method MMA", lambda o, p: o.__setitem__("method", "mma"))
    if adaptive_setting(project)["used"] and code not in ("ipopt_missing",):
        add("uniform mesh (adaptive off)", lambda o, p: o.__setitem__("adaptive", False))
    if code == "infeasible" and method in NLP_METHODS and method != "gcmma":
        add("method GCMMA", lambda o, p: o.__setitem__("method", "gcmma"))
    return out
