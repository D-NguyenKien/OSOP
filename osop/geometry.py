# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Parametric CAD geometry built on the OpenCASCADE kernel (through the Gmsh API).

A geometry is described by a JSON-serialisable *spec* dict, e.g.

    {"type": "plate_with_hole", "W": 10, "H": 10, "R": 1, "quarter": True}

so that every project can be rebuilt exactly (reproducibility) and re-meshed
(adaptive refinement).  Each builder creates the OCC model inside an active
Gmsh session and returns named boundary/region groups:

    {"boundaries": {name: [curve/surface tags]}, "regions": {name: [surface/volume tags]}}

CAD files (STEP/IGES/BREP) are imported with {"type": "cad_file", "path": ...};
named groups can then be selected by bounding boxes with spec["groups"].
"""
from __future__ import annotations

import math

import gmsh

EPS = 1e-6

BUILDERS = {}


def builder(name):
    def deco(fn):
        BUILDERS[name] = fn
        return fn
    return deco


def _bbox_entities(dim, xmin, ymin, zmin, xmax, ymax, zmax, tol=1e-6):
    return [t for _, t in gmsh.model.getEntitiesInBoundingBox(
        xmin - tol, ymin - tol, zmin - tol, xmax + tol, ymax + tol, zmax + tol, dim)]


def _bbox(dim, tag):
    return gmsh.model.getBoundingBox(dim, tag)


def _curves_on_circle(cx, cy, r, tol=1e-6):
    """Boundary curves lying on a circle of radius r centred at (cx, cy)."""
    out = []
    for _, c in gmsh.model.getEntities(1):
        pts = [gmsh.model.getValue(1, c, [p]) for p in _param_samples(c)]
        if all(abs(math.hypot(p[0] - cx, p[1] - cy) - r) < 1e-4 * max(r, 1) for p in pts):
            out.append(c)
    return out


def _param_samples(c, n=5):
    lo, hi = gmsh.model.getParametrizationBounds(1, c)
    return [lo[0] + (hi[0] - lo[0]) * k / (n - 1) for k in range(n)]


@builder("rectangle")
def rectangle(spec):
    L, H = spec["L"], spec["H"]
    gmsh.model.occ.addRectangle(0, 0, 0, L, H)
    gmsh.model.occ.synchronize()
    return {
        "boundaries": {
            "left": _bbox_entities(1, 0, 0, 0, 0, H, 0),
            "right": _bbox_entities(1, L, 0, 0, L, H, 0),
            "bottom": _bbox_entities(1, 0, 0, 0, L, 0, 0),
            "top": _bbox_entities(1, 0, H, 0, L, H, 0),
        },
        "regions": {"domain": [t for _, t in gmsh.model.getEntities(2)]},
    }


@builder("plate_with_hole")
def plate_with_hole(spec):
    """Plate with a central circular hole; quarter model (symmetry) by default."""
    W, H, R = spec["W"], spec["H"], spec["R"]
    occ = gmsh.model.occ
    if spec.get("quarter", True):
        rect = occ.addRectangle(0, 0, 0, W, H)
        disk = occ.addDisk(0, 0, 0, R, R)
        occ.cut([(2, rect)], [(2, disk)])
        occ.synchronize()
        return {
            "boundaries": {
                "hole": _curves_on_circle(0, 0, R),
                "left": _bbox_entities(1, 0, R, 0, 0, H, 0),
                "bottom": _bbox_entities(1, R, 0, 0, W, 0, 0),
                "right": _bbox_entities(1, W, 0, 0, W, H, 0),
                "top": _bbox_entities(1, 0, H, 0, W, H, 0),
            },
            "regions": {"domain": [t for _, t in gmsh.model.getEntities(2)]},
        }
    rect = occ.addRectangle(-W, -H, 0, 2 * W, 2 * H)
    disk = occ.addDisk(0, 0, 0, R, R)
    occ.cut([(2, rect)], [(2, disk)])
    occ.synchronize()
    return {
        "boundaries": {
            "hole": _curves_on_circle(0, 0, R),
            "left": _bbox_entities(1, -W, -H, 0, -W, H, 0),
            "right": _bbox_entities(1, W, -H, 0, W, H, 0),
            "bottom": _bbox_entities(1, -W, -H, 0, W, -H, 0),
            "top": _bbox_entities(1, -W, H, 0, W, H, 0),
        },
        "regions": {"domain": [t for _, t in gmsh.model.getEntities(2)]},
    }


def _bracket_holes(spec):
    L, H = spec.get("L", 120.0), spec.get("H", 60.0)
    r = spec.get("r_hole", 5.0)
    a = spec.get("edge", 12.0)
    return L, H, r, [
        ("bolt1", a, a), ("bolt2", a, H - a), ("load", L - a, H / 2),
    ]


@builder("bracket")
def bracket(spec):
    """2D automotive-style bracket: plate with two bolt holes (fixed) and a load hole.

    Solid rings (width `ring`) around the holes are separate non-design regions.
    """
    occ = gmsh.model.occ
    L, H, r, holes = _bracket_holes(spec)
    ring = spec.get("ring", 4.0)
    plate = occ.addRectangle(0, 0, 0, L, H)
    outer_disks = [(2, occ.addDisk(x, y, 0, r + ring, r + ring)) for _, x, y in holes]
    inner_disks = [(2, occ.addDisk(x, y, 0, r, r)) for _, x, y in holes]
    out, _ = occ.fragment([(2, plate)], outer_disks)
    occ.cut(out, inner_disks)
    occ.synchronize()
    rings, design = [], []
    for _, s in gmsh.model.getEntities(2):
        x0, y0, _, x1, y1, _ = _bbox(2, s)
        is_ring = any(abs(x0 - (x - r - ring)) < 1e-4 and abs(x1 - (x + r + ring)) < 1e-4
                      and abs(y0 - (y - r - ring)) < 1e-4 and abs(y1 - (y + r + ring)) < 1e-4
                      for _, x, y in holes)
        (rings if is_ring else design).append(s)
    bnd = {name: _curves_on_circle(x, y, r) for name, x, y in holes}
    bnd["outer"] = (_bbox_entities(1, 0, 0, 0, 0, H, 0) + _bbox_entities(1, L, 0, 0, L, H, 0)
                    + _bbox_entities(1, 0, 0, 0, L, 0, 0) + _bbox_entities(1, 0, H, 0, L, H, 0))
    return {"boundaries": bnd, "regions": {"design": design, "rings": rings}}


@builder("box")
def box(spec):
    L, W, H = spec["L"], spec["W"], spec["H"]
    gmsh.model.occ.addBox(0, 0, 0, L, W, H)
    gmsh.model.occ.synchronize()
    return {
        "boundaries": {
            "xmin": _bbox_entities(2, 0, 0, 0, 0, W, H), "xmax": _bbox_entities(2, L, 0, 0, L, W, H),
            "ymin": _bbox_entities(2, 0, 0, 0, L, 0, H), "ymax": _bbox_entities(2, 0, W, 0, L, W, H),
            "zmin": _bbox_entities(2, 0, 0, 0, L, W, 0), "zmax": _bbox_entities(2, 0, 0, H, L, W, H),
        },
        "regions": {"domain": [t for _, t in gmsh.model.getEntities(3)]},
    }


@builder("bracket3d")
def bracket3d(spec):
    """Extruded (plate) version of the bracket with cylindrical bolt holes."""
    occ = gmsh.model.occ
    L, H, r, holes = _bracket_holes(spec)
    T = spec.get("T", 8.0)
    plate = occ.addBox(0, 0, 0, L, H, T)
    cyls = [(3, occ.addCylinder(x, y, -1, 0, 0, T + 2, r)) for _, x, y in holes]
    occ.cut([(3, plate)], cyls)
    occ.synchronize()
    bnd = {}
    for name, x, y in holes:
        bnd[name] = [s for s in _bbox_entities(2, x - r, y - r, 0, x + r, y + r, T)
                     if _bbox(2, s)[2] < EPS and _bbox(2, s)[5] > T - EPS]
    return {"boundaries": bnd, "regions": {"domain": [t for _, t in gmsh.model.getEntities(3)]}}


@builder("plate_with_hole_3d")
def plate_with_hole_3d(spec):
    """Quarter plate with a cylindrical hole, extruded to thickness T (3D)."""
    W, H, R, T = spec["W"], spec["H"], spec["R"], spec.get("T", 1.0)
    occ = gmsh.model.occ
    plate = occ.addBox(0, 0, 0, W, H, T)
    cyl = occ.addCylinder(0, 0, -1, 0, 0, T + 2, R)
    occ.cut([(3, plate)], [(3, cyl)])
    occ.synchronize()
    return {
        "boundaries": {
            "hole": [s for s in _bbox_entities(2, 0, 0, 0, R, R, T)
                     if _bbox(2, s)[2] < EPS and _bbox(2, s)[5] > T - EPS],
            "left": _bbox_entities(2, 0, R, 0, 0, H, T),
            "bottom": _bbox_entities(2, R, 0, 0, W, 0, T),
            "right": _bbox_entities(2, W, 0, 0, W, H, T),
            "top": _bbox_entities(2, 0, H, 0, W, H, T),
            "front": _bbox_entities(2, 0, 0, 0, W, H, 0),
            "back": _bbox_entities(2, 0, 0, T, W, H, T),
        },
        "regions": {"domain": [t for _, t in gmsh.model.getEntities(3)]},
    }


@builder("cad_file")
def cad_file(spec):
    """Import STEP / IGES / BREP.  Named groups come from spec['groups'] (bounding boxes)."""
    gmsh.model.occ.importShapes(spec["path"])
    gmsh.model.occ.synchronize()
    dim = 3 if gmsh.model.getEntities(3) else 2
    return {"boundaries": {}, "regions": {"domain": [t for _, t in gmsh.model.getEntities(dim)]}}


def build(spec) -> dict:
    """Build geometry in the active Gmsh session; apply optional bbox group selectors."""
    if spec["type"] not in BUILDERS:
        raise ValueError(f"unknown geometry type {spec['type']!r}; available: {sorted(BUILDERS)}")
    groups = BUILDERS[spec["type"]](spec)
    dim = model_dim()
    for name, sel in spec.get("groups", {}).items():
        bb = sel["bbox"]
        groups["boundaries"][name] = _bbox_entities(dim - 1, *bb, tol=sel.get("tol", 1e-6))
    return groups


def model_dim() -> int:
    return 3 if gmsh.model.getEntities(3) else 2


def export_step(spec, path: str):
    """Build the geometry and write it as a STEP (or BREP by extension) file."""
    from .mesh import gmsh_session
    with gmsh_session():
        build(spec)
        gmsh.write(path)
    return path
