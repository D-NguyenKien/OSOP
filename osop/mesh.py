# Copyright (c) 2026 Dr. D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Meshing with the Gmsh API: geometry spec -> osop.model.Mesh.

Supports global size, local refinement near named boundaries, quad recombination
(2D), and a background size field defined on a previous mesh (used by AMR).
"""
from __future__ import annotations

import contextlib

import gmsh
import numpy as np

from . import geometry
from .model import Mesh

GMSH_TYPES = {1: ("line2", 2), 2: ("tri3", 3), 3: ("quad4", 4), 4: ("tet4", 4)}


@contextlib.contextmanager
def gmsh_session(verbose: bool = False):
    owns = not gmsh.isInitialized()
    if owns:
        gmsh.initialize(interruptible=False)
    gmsh.option.setNumber("General.Terminal", 1 if verbose else 0)
    gmsh.option.setNumber("General.Verbosity", 2 if verbose else 0)
    gmsh.clear()
    try:
        yield
    finally:
        gmsh.clear()
        if owns:
            gmsh.finalize()


def _set_background_view(bg_mesh: Mesh, node_sizes: np.ndarray):
    """Create a list-based post-processing view holding target sizes and use it as size field."""
    view = gmsh.view.add("osop_size")
    X = bg_mesh.nodes
    el = bg_mesh.elements
    if bg_mesh.etype == "tri3":
        xyz = np.zeros((len(el), 3, 3))
        xyz[:, :, :2] = X[el]
        data = np.concatenate([xyz.transpose(0, 2, 1).reshape(len(el), 9), node_sizes[el]], axis=1)
        gmsh.view.addListData(view, "ST", len(el), data.ravel().tolist())
    elif bg_mesh.etype == "tet4":
        xyz = X[el]
        data = np.concatenate([xyz.transpose(0, 2, 1).reshape(len(el), 12), node_sizes[el]], axis=1)
        gmsh.view.addListData(view, "SS", len(el), data.ravel().tolist())
    else:
        raise ValueError("background size field needs a tri3 or tet4 mesh")
    f = gmsh.model.mesh.field.add("PostView")
    gmsh.model.mesh.field.setNumber(f, "ViewTag", view)
    return f


def generate(spec: dict, h: float, *, quad: bool = False, refine: list | None = None,
             size_field: tuple[Mesh, np.ndarray] | None = None, h_min: float | None = None,
             algorithm: int | None = None, verbose: bool = False, save: str | None = None) -> Mesh:
    """Mesh the geometry described by `spec`.

    h           : global target element size
    quad        : recombine triangles into quads (2D)
    refine      : [{"near": boundary_name, "size": h_local, "dist": d}] local refinement
    size_field  : (old_mesh, nodal_sizes) background size field (AMR)
    save        : optional path to also write the native Gmsh .msh file
    """
    with gmsh_session(verbose):
        groups = geometry.build(spec)
        dim = geometry.model_dim()
        opt = gmsh.option.setNumber
        opt("Mesh.MeshSizeMax", h)
        opt("Mesh.MeshSizeMin", h_min if h_min is not None else h / 50)
        fields = []
        for r in refine or []:
            tags = groups["boundaries"][r["near"]]
            fd = gmsh.model.mesh.field.add("Distance")
            gmsh.model.mesh.field.setNumbers(fd, "CurvesList" if dim == 2 else "SurfacesList", tags)
            gmsh.model.mesh.field.setNumber(fd, "Sampling", 100)
            ft = gmsh.model.mesh.field.add("Threshold")
            gmsh.model.mesh.field.setNumber(ft, "InField", fd)
            gmsh.model.mesh.field.setNumber(ft, "SizeMin", r["size"])
            gmsh.model.mesh.field.setNumber(ft, "SizeMax", h)
            gmsh.model.mesh.field.setNumber(ft, "DistMin", r.get("dist_min", 0.0))
            gmsh.model.mesh.field.setNumber(ft, "DistMax", r.get("dist", 5 * r["size"]))
            fields.append(ft)
        if size_field is not None:
            fields.append(_set_background_view(*size_field))
            opt("Mesh.MeshSizeExtendFromBoundary", 0)
            opt("Mesh.MeshSizeFromPoints", 0)
            opt("Mesh.MeshSizeFromCurvature", 0)
        if fields:
            fmin = gmsh.model.mesh.field.add("Min")
            gmsh.model.mesh.field.setNumbers(fmin, "FieldsList", fields)
            gmsh.model.mesh.field.setAsBackgroundMesh(fmin)
        if algorithm is not None:
            opt("Mesh.Algorithm", algorithm)
        elif size_field is not None:
            opt("Mesh.Algorithm", 5)  # Delaunay follows background fields closely
        if quad and dim == 2:
            opt("Mesh.RecombineAll", 1)
            opt("Mesh.Algorithm", 8)
            opt("Mesh.RecombinationAlgorithm", 1)
            opt("Mesh.SubdivisionAlgorithm", 1)  # guarantees an all-quad mesh
        for name, tags in groups["boundaries"].items():
            if tags:
                gmsh.model.addPhysicalGroup(dim - 1, tags, name=name)
        for name, tags in groups["regions"].items():
            if tags:
                gmsh.model.addPhysicalGroup(dim, tags, name=name)
        gmsh.model.mesh.generate(dim)
        if save:
            gmsh.write(save)
        return _extract(groups, dim)


def _extract(groups: dict, dim: int) -> Mesh:
    node_tags, coords, _ = gmsh.model.mesh.getNodes()
    coords = coords.reshape(-1, 3)
    types, el_tags, el_nodes = gmsh.model.mesh.getElements(dim)
    if len(types) != 1:
        names = [gmsh.model.mesh.getElementProperties(t)[0] for t in types]
        raise RuntimeError(f"mixed element types {names}; mesh must contain one element type")
    etype, nen = GMSH_TYPES[int(types[0])]
    conn_tags = el_nodes[0].reshape(-1, nen)
    used = np.unique(conn_tags)
    tag2idx = np.full(int(node_tags.max()) + 1, -1, dtype=np.int64)
    tag2idx[used] = np.arange(len(used))
    order = np.argsort(node_tags)
    pos = order[np.searchsorted(node_tags[order], used)]
    nodes = coords[pos, :dim]
    elements = tag2idx[conn_tags]
    eltag2idx = {int(t): i for i, t in enumerate(el_tags[0])}

    if etype == "quad4":  # ensure counter-clockwise ordering
        X = nodes[elements]
        x, y = X[..., 0], X[..., 1]
        area2 = (x * np.roll(y, -1, 1) - np.roll(x, -1, 1) * y).sum(1)
        flip = area2 < 0
        elements[flip] = elements[flip][:, ::-1]

    facet_sets, node_sets, element_sets = {}, {}, {}
    for name, tags in groups["boundaries"].items():
        facets = []
        for t in tags:
            ftypes, _, fnodes = gmsh.model.mesh.getElements(dim - 1, t)
            for ft, fn in zip(ftypes, fnodes):
                facets.append(fn.reshape(-1, GMSH_TYPES[int(ft)][1]))
        if facets:
            f = tag2idx[np.concatenate(facets).astype(np.int64)]
            facet_sets[name] = f
            node_sets[name] = np.unique(f)
    for name, tags in groups["regions"].items():
        idx = []
        for t in tags:
            _, etags, _ = gmsh.model.mesh.getElements(dim, t)
            if len(etags):
                idx.extend(eltag2idx[int(e)] for e in etags[0])
        element_sets[name] = np.array(sorted(idx), dtype=np.int64)
    return Mesh(nodes=nodes, elements=elements, etype=etype, node_sets=node_sets,
                facet_sets=facet_sets, element_sets=element_sets)


def structured_quad(nx: int, ny: int, L: float, H: float) -> Mesh:
    """Structured nx x ny quad4 grid on [0,L]x[0,H] (classic topology optimisation domain).

    Element e = i*ny + j  (i: column, j: row).  Node sets: left/right/bottom/top.
    """
    xs, ys = np.linspace(0, L, nx + 1), np.linspace(0, H, ny + 1)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    nodes = np.column_stack([X.ravel(), Y.ravel()])
    nid = np.arange((nx + 1) * (ny + 1)).reshape(nx + 1, ny + 1)
    n0 = nid[:-1, :-1].ravel()
    n1 = nid[1:, :-1].ravel()
    n2 = nid[1:, 1:].ravel()
    n3 = nid[:-1, 1:].ravel()
    elements = np.column_stack([n0, n1, n2, n3])
    sets = {"left": nid[0, :], "right": nid[-1, :], "bottom": nid[:, 0], "top": nid[:, -1]}

    def edge_facets(ids):
        return np.column_stack([ids[:-1], ids[1:]])

    return Mesh(nodes, elements, "quad4", node_sets=dict(sets),
                facet_sets={k: edge_facets(v) for k, v in sets.items()})


def structured_tri(nx: int, ny: int, L: float, H: float) -> Mesh:
    q = structured_quad(nx, ny, L, H)
    e = q.elements
    tris = np.concatenate([e[:, [0, 1, 2]], e[:, [0, 2, 3]]])
    return Mesh(q.nodes, tris, "tri3", node_sets=q.node_sets, facet_sets=q.facet_sets)
