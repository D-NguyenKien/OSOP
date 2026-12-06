# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Meshing with the Gmsh API: geometry spec -> osop.model.Mesh.

Supports global size, local refinement near named boundaries, quad recombination
(2D), quadratic elements (tri6, tet10), and a background size field defined on a
previous mesh (used by AMR).
"""
from __future__ import annotations

import contextlib

import gmsh
import numpy as np

from . import geometry
from .model import Mesh

GMSH_TYPES = {1: ("line2", 2), 2: ("tri3", 3), 3: ("quad4", 4), 4: ("tet4", 4),
              8: ("line3", 3), 9: ("tri6", 6), 11: ("tet10", 10)}


# node permutation swapping corners 1 and 2 (and the matching mid-nodes): reverses orientation
_FLIP = {"tri3": [0, 2, 1], "tri6": [0, 2, 1, 5, 4, 3], "tet4": [0, 2, 1, 3],
         "tet10": [0, 2, 1, 3, 6, 5, 4, 7, 9, 8]}


def _size_callback(bg_mesh: Mesh, node_sizes: np.ndarray, k: int = 4):
    """Mesh-size callback interpolating nodal target sizes of a background mesh
    (inverse-distance weighting of the k nearest background nodes; used in 3D)."""
    from scipy.spatial import cKDTree
    used = np.unique(bg_mesh.corner_elements)
    tree = cKDTree(bg_mesh.nodes[used])
    sizes = np.asarray(node_sizes, float)[used]
    k = min(k, len(used))

    def cb(dim, tag, x, y, z, lc):
        d, i = tree.query((x, y, z)[: bg_mesh.dim], k=k)
        w = 1.0 / (np.atleast_1d(d) + 1e-12) ** 2
        return float(min(lc, (w @ sizes[np.atleast_1d(i)]) / w.sum()))

    return cb


def _gmsh_permutation(gmsh_type: int, etype: str) -> np.ndarray:
    """perm such that osop_connectivity = gmsh_connectivity[:, perm] (matched by reference
    coordinates; Gmsh and VTK/CalculiX differ in the tet10 edge order)."""
    from .fem.elements import reference_nodes
    ref = reference_nodes(etype)
    g = gmsh.model.mesh.getElementProperties(gmsh_type)[4].reshape(-1, ref.shape[1])
    perm = np.array([int(np.argmin(np.linalg.norm(g - r, axis=1))) for r in ref])
    if not np.allclose(g[perm], ref):
        raise RuntimeError(f"cannot match Gmsh node ordering for {etype}")
    return perm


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
    # inflate the background mesh very slightly about its centre so that it covers the true
    # (curved, round-off perturbed) geometry: Gmsh aborts on queries outside its octree
    X = bg_mesh.nodes
    c = 0.5 * (X.min(axis=0) + X.max(axis=0))
    X = c + (X - c) * (1.0 + 1e-3)
    el = bg_mesh.corner_elements
    if bg_mesh.etype in ("tri3", "tri6"):
        xyz = np.zeros((len(el), 3, 3))
        xyz[:, :, :2] = X[el]
        data = np.concatenate([xyz.transpose(0, 2, 1).reshape(len(el), 9), node_sizes[el]], axis=1)
        gmsh.view.addListData(view, "ST", len(el), data.ravel().tolist())
    elif bg_mesh.etype in ("tet4", "tet10"):
        xyz = X[el]
        data = np.concatenate([xyz.transpose(0, 2, 1).reshape(len(el), 12), node_sizes[el]], axis=1)
        gmsh.view.addListData(view, "SS", len(el), data.ravel().tolist())
    else:
        raise ValueError("background size field needs a triangle or tetrahedron mesh")
    f = gmsh.model.mesh.field.add("PostView")
    gmsh.model.mesh.field.setNumber(f, "ViewTag", view)
    return f


def generate(spec: dict, h: float, *, quad: bool = False, refine: list | None = None,
             size_field: tuple[Mesh, np.ndarray] | None = None, h_min: float | None = None,
             algorithm: int | None = None, order: int = 1, verbose: bool = False,
             save: str | None = None) -> Mesh:
    """Mesh the geometry described by `spec`.

    h           : global target element size
    quad        : recombine triangles into quads (2D)
    order       : 1 linear elements (tri3/quad4/tet4), 2 quadratic elements (tri6/tet10);
                  mid-nodes are placed on the curved CAD boundary
    refine      : [{"near": boundary_name, "size": h_local, "dist": d}] local refinement
    size_field  : (old_mesh, nodal_sizes) background size field (AMR)
    save        : optional path to also write the native Gmsh .msh file
    """
    if order not in (1, 2):
        raise ValueError("order must be 1 or 2")
    if order == 2 and quad:
        raise ValueError("quadratic elements are tri6/tet10: use quad=False with order=2")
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
        size_cb = None
        if size_field is not None:
            if dim == 2:
                fields.append(_set_background_view(*size_field))
            else:  # 3D: Gmsh's list-view octree is not robust here -> size callback
                size_cb = _size_callback(*size_field)
            opt("Mesh.MeshSizeExtendFromBoundary", 0)
            opt("Mesh.MeshSizeFromPoints", 0)
            opt("Mesh.MeshSizeFromCurvature", 0)
        if size_cb is not None:
            gmsh.model.mesh.setSizeCallback(size_cb)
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
        try:
            gmsh.model.mesh.generate(dim)
        finally:
            if size_cb is not None:
                gmsh.model.mesh.removeSizeCallback()
        if order == 2:
            gmsh.model.mesh.setOrder(2)
            # untangle elements whose curved edges fold them (coarse meshes on small holes)
            gmsh.model.mesh.optimize("HighOrderElastic")
            gmsh.model.mesh.optimize("HighOrder")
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
    if etype in ("tri6", "tet10"):
        conn_tags = conn_tags[:, _gmsh_permutation(int(types[0]), etype)]
    used = np.unique(conn_tags)
    tag2idx = np.full(int(node_tags.max()) + 1, -1, dtype=np.int64)
    tag2idx[used] = np.arange(len(used))
    order = np.argsort(node_tags)
    pos = order[np.searchsorted(node_tags[order], used)]
    nodes = coords[pos, :dim]
    elements = tag2idx[conn_tags]
    eltag2idx = {int(t): i for i, t in enumerate(el_tags[0])}

    if etype in _FLIP:  # positive orientation (required by CalculiX and the quad4 kernel)
        Xc = nodes[elements[:, 1:dim + 1]] - nodes[elements[:, [0]]]
        flip = np.linalg.det(Xc) < 0
        elements[flip] = elements[flip][:, _FLIP[etype]]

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
