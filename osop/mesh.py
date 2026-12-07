# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Meshing with the Gmsh API: geometry spec -> osop.model.Mesh.

Supports global size, local refinement near named boundaries, quadrilateral (2D) and
hexahedral (3D) recombination, quadratic elements (tri6, tet10, quad8, quad9, hex20), and a
background size field defined on a previous mesh (used by AMR). Structured grids and the
conversion of a linear mesh to quadratic elements are pure numpy.
"""
from __future__ import annotations

import contextlib

import gmsh
import numpy as np

from . import geometry
from .model import Mesh

GMSH_TYPES = {1: ("line2", 2), 2: ("tri3", 3), 3: ("quad4", 4), 4: ("tet4", 4), 5: ("hex8", 8),
              8: ("line3", 3), 9: ("tri6", 6), 10: ("quad9", 9), 11: ("tet10", 10), 16: ("quad8", 8),
              17: ("hex20", 20)}
_PERMUTED = ("tri6", "tet10", "quad8", "quad9", "hex20")


# node permutation swapping corners 1 and 2 (and the matching mid-nodes): reverses orientation
_FLIP = {"tri3": [0, 2, 1], "tri6": [0, 2, 1, 5, 4, 3], "tet4": [0, 2, 1, 3],
         "tet10": [0, 2, 1, 3, 6, 5, 4, 7, 9, 8],
         "quad4": [0, 3, 2, 1], "quad8": [0, 3, 2, 1, 7, 6, 5, 4], "quad9": [0, 3, 2, 1, 7, 6, 5, 4, 8],
         "hex8": [4, 5, 6, 7, 0, 1, 2, 3],
         "hex20": [4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11, 16, 17, 18, 19]}


def orientation(mesh_nodes: np.ndarray, elements: np.ndarray, etype: str) -> np.ndarray:
    """Sign of the Jacobian at the element centre (+1 for the positive orientation)."""
    from .fem.elements import quadrature, reference_shape
    X = mesh_nodes[elements]
    pts, _ = quadrature(etype, "centroid")
    _, dN = reference_shape(etype, pts)
    return np.sign(np.linalg.det(np.einsum("na,end->ead", dN[0], X)))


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


def element_quality(mesh: Mesh) -> np.ndarray:
    """Shape quality of each simplex in [0, 1] (1 = equilateral, 0 = degenerate): the
    normalised mean-ratio measure, triangles 4 sqrt(3) A / sum(l^2) and tetrahedra
    12 (3 V)^(2/3) / sum(l^2), computed on the corner nodes. Other element types get 1."""
    lin = mesh.linear()
    el = lin.corner_elements
    X = mesh.nodes[el]
    k = el.shape[1]
    if lin.etype not in ("tri3", "tet4"):
        return np.ones(mesh.n_elements)
    pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
    l2 = sum(((X[:, i] - X[:, j]) ** 2).sum(axis=1) for i, j in pairs)
    D = X[:, 1:] - X[:, [0]]
    if lin.etype == "tri3":
        a = 0.5 * np.abs(D[:, 0, 0] * D[:, 1, 1] - D[:, 0, 1] * D[:, 1, 0])
        q = 4.0 * np.sqrt(3.0) * a / l2
    else:
        v = np.abs(np.linalg.det(D)) / 6.0
        q = 12.0 * (3.0 * v) ** (2.0 / 3.0) / l2
    return np.clip(q, 0.0, 1.0)


def quality_summary(mesh: Mesh, poor: float = 0.1) -> dict:
    """``{"q_min", "q_mean", "n_poor"}`` of :func:`element_quality` (poor: q below ``poor``)."""
    q = element_quality(mesh)
    return {"q_min": float(q.min()), "q_mean": float(q.mean()), "n_poor": int((q < poor).sum())}


def _repair_poor_tets(threshold: float = 0.1, passes: int = 2):
    """Run Gmsh's optimisers again while some tetrahedra have a scaled Jacobian (minSICN)
    below ``threshold`` (slivers left by the first pass)."""
    for _ in range(passes):
        try:
            _, tags, _ = gmsh.model.mesh.getElements(3)
            tags = np.concatenate([np.asarray(t) for t in tags]) if len(tags) else np.zeros(0)
            if not len(tags):
                return
            q = np.asarray(gmsh.model.mesh.getElementQualities(tags.astype(np.int64).tolist(), "minSICN"))
        except Exception:  # older Gmsh without element qualities
            return
        if q.min() >= threshold:
            return
        gmsh.option.setNumber("Mesh.OptimizeThreshold", max(threshold, 0.3))
        gmsh.model.mesh.optimize("", force=True)
        gmsh.model.mesh.optimize("Netgen", force=True)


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
             algorithm: int | None = None, order: int = 1, serendipity: bool = True,
             verbose: bool = False, save: str | None = None) -> Mesh:
    """Mesh the geometry described by `spec`.

    h           : global target element size
    quad        : quadrilaterals (2D, recombination) or hexahedra (3D, every tetrahedron is
                  split into four hexahedra; the target size is kept)
    order       : 1 linear elements (tri3/quad4/tet4/hex8), 2 quadratic elements (tri6/tet10, or
                  quad8/hex20 when quad=True); mid-nodes are placed on the curved CAD boundary
    serendipity : with quad=True and order=2, False gives the 9-node Lagrange quadrilateral
                  (quad9, 2D only) instead of quad8
    refine      : [{"near": boundary_name, "size": h_local, "dist": d}] local refinement
    size_field  : (old_mesh, nodal_sizes) background size field (AMR)
    save        : optional path to also write the native Gmsh .msh file
    """
    if order not in (1, 2):
        raise ValueError("order must be 1 or 2")
    with gmsh_session(verbose):
        groups = geometry.build(spec)
        dim = geometry.model_dim()
        if quad and order == 2 and dim == 3 and not serendipity:
            raise ValueError("27-node hexahedra are not supported: use serendipity=True (hex20)")
        if quad and dim == 3 and size_field is not None:
            raise ValueError("adaptive size fields are supported for triangles and tetrahedra only")
        opt = gmsh.option.setNumber
        hex_split = 2.5 if quad and dim == 3 else 1.0   # tetrahedra are split into 4 hexahedra (edge ~ h)
        h, h_min = h * hex_split, (h_min * hex_split if h_min is not None else None)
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
            gmsh.model.mesh.field.setNumber(ft, "SizeMin", r["size"] * hex_split)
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
        elif quad and dim == 3:
            opt("Mesh.SubdivisionAlgorithm", 2)  # all-hexahedral mesh by subdivision
        for name, tags in groups["boundaries"].items():
            if tags:
                gmsh.model.addPhysicalGroup(dim - 1, tags, name=name)
        for name, tags in groups["regions"].items():
            if tags:
                gmsh.model.addPhysicalGroup(dim, tags, name=name)
        if dim == 3 and not quad:
            opt("Mesh.Optimize", 1)              # Gmsh tetrahedron optimiser (default on)
            opt("Mesh.OptimizeThreshold", 0.3)   # ... also for moderately poor elements
            if size_field is not None:           # graded (adaptive) meshes: Netgen optimiser too
                opt("Mesh.OptimizeNetgen", 1)
        try:
            gmsh.model.mesh.generate(dim)
        finally:
            if size_cb is not None:
                gmsh.model.mesh.removeSizeCallback()
        if dim == 3 and not quad:
            _repair_poor_tets()
        if order == 2:
            opt("Mesh.SecondOrderIncomplete", 1 if quad and serendipity else 0)
            gmsh.model.mesh.setOrder(2)
            # untangle elements whose curved edges fold them (coarse meshes on small holes);
            # skipped for hexahedra, where Gmsh's high-order optimiser is very slow
            if not (quad and dim == 3):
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
    if etype in _PERMUTED:
        conn_tags = conn_tags[:, _gmsh_permutation(int(types[0]), etype)]
    used = np.unique(conn_tags)
    tag2idx = np.full(int(node_tags.max()) + 1, -1, dtype=np.int64)
    tag2idx[used] = np.arange(len(used))
    order = np.argsort(node_tags)
    pos = order[np.searchsorted(node_tags[order], used)]
    nodes = coords[pos, :dim]
    elements = tag2idx[conn_tags]
    eltag2idx = {int(t): i for i, t in enumerate(el_tags[0])}

    if etype in _FLIP:  # positive orientation (required by CalculiX and the element kernels)
        flip = orientation(nodes, elements, etype) < 0
        elements[flip] = elements[flip][:, _FLIP[etype]]

    facet_sets, node_sets, element_sets = {}, {}, {}
    for name, tags in groups["boundaries"].items():
        facets = []
        for t in tags:
            ftypes, _, fnodes = gmsh.model.mesh.getElements(dim - 1, t)
            for ft, fn in zip(ftypes, fnodes):
                fname, fnn = GMSH_TYPES[int(ft)]
                fn = fn.reshape(-1, fnn)
                if fname in ("quad8", "quad9"):
                    fn = fn[:, _gmsh_permutation(int(ft), fname)]
                facets.append(fn)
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


def structured_hex(nx: int, ny: int, nz: int, L: float, H: float, W: float) -> Mesh:
    """Structured nx x ny x nz hex8 grid on [0,L]x[0,H]x[0,W].

    Element e = (i*ny + j)*nz + k.  Node and facet (quad4) sets: left/right (x), bottom/top (y),
    back/front (z).
    """
    xs, ys, zs = np.linspace(0, L, nx + 1), np.linspace(0, H, ny + 1), np.linspace(0, W, nz + 1)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    nodes = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    nid = np.arange(len(nodes)).reshape(nx + 1, ny + 1, nz + 1)
    c = [nid[:-1, :-1, :-1], nid[1:, :-1, :-1], nid[1:, 1:, :-1], nid[:-1, 1:, :-1],
         nid[:-1, :-1, 1:], nid[1:, :-1, 1:], nid[1:, 1:, 1:], nid[:-1, 1:, 1:]]
    elements = np.column_stack([a.ravel() for a in c])

    def faces(F):  # F: 2D array of node ids on a boundary plane -> quad4 facets
        return np.column_stack([F[:-1, :-1].ravel(), F[1:, :-1].ravel(), F[1:, 1:].ravel(), F[:-1, 1:].ravel()])

    planes = {"left": nid[0], "right": nid[-1], "bottom": nid[:, 0], "top": nid[:, -1],
              "back": nid[:, :, 0], "front": nid[:, :, -1]}
    return Mesh(nodes, elements, "hex8", node_sets={k: v.ravel() for k, v in planes.items()},
                facet_sets={k: faces(v) for k, v in planes.items()})


# element -> (local corner pairs of its edges, local corner quadruples of its faces)
_EDGES = {"tri3": ((0, 1), (1, 2), (2, 0)),
          "tet4": ((0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3)),
          "quad4": ((0, 1), (1, 2), (2, 3), (3, 0)),
          "hex8": ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
                   (0, 4), (1, 5), (2, 6), (3, 7))}
_QUADRATIC = {("tri3", True): "tri6", ("tri3", False): "tri6", ("tet4", True): "tet10",
              ("tet4", False): "tet10", ("quad4", True): "quad8", ("quad4", False): "quad9",
              ("hex8", True): "hex20"}


def quadratic(mesh: Mesh, serendipity: bool = True) -> Mesh:
    """Quadratic version of a linear mesh with straight edges (mid-nodes at edge midpoints):
    tri3 -> tri6, tet4 -> tet10, quad4 -> quad8 (or quad9 with serendipity=False), hex8 -> hex20.

    The corner nodes keep their indices; facet sets get their mid-nodes (line3, tri6, quad8 or
    quad9 facets) and node sets the mid-nodes of their facets (or of edges inside the set)."""
    key = (mesh.etype, serendipity)
    if key not in _QUADRATIC:
        raise ValueError(f"no quadratic version of {mesh.etype} (serendipity={serendipity})")
    new_type = _QUADRATIC[key]
    el = mesh.elements
    nn = mesh.n_nodes
    pairs = np.concatenate([el[:, list(e)] for e in _EDGES[mesh.etype]])
    key_e = np.sort(pairs, axis=1)
    uniq, inv = np.unique(key_e, axis=0, return_inverse=True)
    inv = inv.ravel()
    mid_nodes = 0.5 * (mesh.nodes[uniq[:, 0]] + mesh.nodes[uniq[:, 1]])
    mids = (nn + inv).reshape(len(_EDGES[mesh.etype]), -1).T          # (ne, n_edges)
    nodes = [mesh.nodes, mid_nodes]
    conn = [el, mids]
    if new_type == "quad9":
        nodes.append(mesh.nodes[el].mean(axis=1))
        conn.append((nn + len(uniq) + np.arange(len(el)))[:, None])
    edge_id = {tuple(e): nn + i for i, e in enumerate(uniq.tolist())}

    def mid(a, b):
        return np.array([edge_id[(min(x, y), max(x, y))] for x, y in zip(a, b)], dtype=np.int64)

    all_nodes = np.vstack(nodes)
    facet_sets = {}
    for name, f in mesh.facet_sets.items():  # line2 -> line3, tri3 -> tri6, quad4 -> quad8
        f = np.asarray(f)
        k = f.shape[1]
        cyc = [(i, (i + 1) % k) for i in range(k)] if k > 2 else [(0, 1)]
        facet_sets[name] = np.column_stack([f] + [mid(f[:, a], f[:, b]) for a, b in cyc])
    node_sets = {}
    for name, ids in mesh.node_sets.items():
        ids = np.asarray(ids)
        if name in facet_sets:
            node_sets[name] = np.unique(np.concatenate([ids, facet_sets[name].ravel()]))
        else:
            inside = np.isin(uniq, ids).all(axis=1)
            node_sets[name] = np.unique(np.concatenate([ids, nn + np.flatnonzero(inside)]))
    return Mesh(all_nodes, np.hstack(conn), new_type, node_sets=node_sets, facet_sets=facet_sets,
                element_sets=dict(mesh.element_sets))
