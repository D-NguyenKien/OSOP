# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Vectorised element kinematics: reference elements, quadrature, B matrices.

Supported: bar2 (2D/3D truss), tri3 (CST), tri6 (quadratic triangle), quad4 (bilinear,
2x2 Gauss), quad8 (serendipity) and quad9 (Lagrange) quadrilaterals (3x3 Gauss), tet4
(linear tetrahedron), tet10 (quadratic tetrahedron), hex8 (trilinear brick, 2x2x2 Gauss)
and hex20 (serendipity brick, 3x3x3 Gauss).
Voigt order: 2D (xx, yy, xy), 3D (xx, yy, zz, xy, yz, zx).
Node ordering follows VTK and CalculiX: corners first, then the edge mid-nodes
tri6 (01, 12, 20), tet10 (01, 12, 02, 03, 13, 23), quad8 (01, 12, 23, 30), quad9 (quad8 +
centre), hex8 (bottom face 0123 counter-clockwise, then top face 4567) and hex20 (edges 01, 12,
23, 30, 45, 56, 67, 74, 04, 15, 26, 37).
"""
from __future__ import annotations

import numpy as np

from ..model import Mesh

_G = 1.0 / np.sqrt(3.0)
QUAD_GAUSS = np.array([[-_G, -_G], [_G, -_G], [_G, _G], [-_G, _G]])

# edges carrying the mid-nodes of the quadratic simplices (local corner indices)
EDGES = {"tri6": ((0, 1), (1, 2), (2, 0)),
         "tet10": ((0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3))}
_SIMPLEX = {"tri3": 2, "tri6": 2, "tet4": 3, "tet10": 3}
# tensor-product (quadrilateral / hexahedral) elements: dimension and Gauss points per direction
_TENSOR = {"quad4": 2, "quad8": 2, "quad9": 2, "hex8": 3, "hex20": 3}
_GAUSS_N = {"quad4": 2, "quad8": 3, "quad9": 3, "hex8": 2, "hex20": 3}
# edges of the tensor-product elements (local corner indices, in mid-node order)
TENSOR_EDGES = {"quad": ((0, 1), (1, 2), (2, 3), (3, 0)),
                "hex": ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
                        (0, 4), (1, 5), (2, 6), (3, 7))}
_HEX_CORNERS = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                         [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], float)
_QUAD_CORNERS = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float)


def n_strain(dim: int) -> int:
    return 3 if dim == 2 else 6


def reference_nodes(etype: str) -> np.ndarray:
    """Node coordinates of the reference element (nen, dim)."""
    if etype in _TENSOR:
        c = _QUAD_CORNERS if _TENSOR[etype] == 2 else _HEX_CORNERS
        if etype in ("quad4", "hex8"):
            return c.copy()
        mids = np.array([0.5 * (c[a] + c[b]) for a, b in TENSOR_EDGES["quad" if len(c) == 4 else "hex"]])
        out = np.vstack([c, mids])
        return np.vstack([out, np.zeros((1, 2))]) if etype == "quad9" else out
    d = _SIMPLEX[etype]
    corners = np.vstack([np.zeros(d), np.eye(d)])
    if etype in EDGES:
        mids = np.array([0.5 * (corners[a] + corners[b]) for a, b in EDGES[etype]])
        return np.vstack([corners, mids])
    return corners


def simplex_rule(dim: int, n: int):
    """Collapsed (Duffy) Gauss rule with n points per direction on the reference simplex.

    Positive weights; exact for polynomials up to degree 2n - dim.
    """
    g, w = np.polynomial.legendre.leggauss(n)
    g, w = 0.5 * (g + 1.0), 0.5 * w
    if dim == 2:
        U, V = np.meshgrid(g, g, indexing="ij")
        WU, WV = np.meshgrid(w, w, indexing="ij")
        pts = np.column_stack([U.ravel(), (V * (1 - U)).ravel()])
        return pts, (WU * WV * (1 - U)).ravel()
    U, V, W = np.meshgrid(g, g, g, indexing="ij")
    WU, WV, WW = np.meshgrid(w, w, w, indexing="ij")
    pts = np.column_stack([U.ravel(), (V * (1 - U)).ravel(), (W * (1 - U) * (1 - V)).ravel()])
    return pts, (WU * WV * WW * (1 - U) ** 2 * (1 - V)).ravel()


def gauss_rule(dim: int, n: int):
    """Tensor-product Gauss-Legendre rule on [-1, 1]^dim (points (n^dim, dim), weights)."""
    g, w = np.polynomial.legendre.leggauss(n)
    P = np.meshgrid(*([g] * dim), indexing="ij")
    W = np.meshgrid(*([w] * dim), indexing="ij")
    return np.column_stack([p.ravel() for p in P]), np.prod([x.ravel() for x in W], axis=0)


_T3 = (np.array([[1 / 6, 1 / 6], [2 / 3, 1 / 6], [1 / 6, 2 / 3]]), np.full(3, 1 / 6))
_a, _b = 0.5854101966249685, 0.1381966011250105
_T4 = (np.array([[_b, _b, _b], [_a, _b, _b], [_b, _a, _b], [_b, _b, _a]]), np.full(4, 1 / 24))


def quadrature(etype: str, kind: str = "stiffness"):
    """Reference quadrature (points (nq, dim), weights (nq,)).

    kind='stiffness' integrates the element stiffness exactly (straight-sided elements);
    kind='centroid' is a single point; kind='accurate' is a higher-order rule for norms.
    """
    if kind == "centroid":
        if etype in _TENSOR:
            d = _TENSOR[etype]
            return np.zeros((1, d)), np.array([2.0 ** d])
        d = _SIMPLEX[etype]
        return np.full((1, d), 1.0 / (d + 1)), np.array([1.0 / (2.0 if d == 2 else 6.0)])
    if etype == "quad4" and kind != "accurate":
        return QUAD_GAUSS, np.ones(4)
    if etype in _TENSOR:
        return gauss_rule(_TENSOR[etype], 4 if kind == "accurate" else _GAUSS_N[etype])
    d = _SIMPLEX[etype]
    if kind == "accurate":
        return simplex_rule(d, 4)
    if etype == "tri3":
        return np.full((1, 2), 1 / 3), np.array([0.5])
    if etype == "tet4":
        return np.full((1, 3), 0.25), np.array([1 / 6])
    return _T3 if d == 2 else _T4


def error_rule(etype: str):
    """Reference quadrature used for error norms and the ZZ estimator: exact for the
    recovered (linear) fields on linear elements, high order on quadratic elements."""
    if etype == "tri3":
        return _T3
    if etype == "tet4":
        return _T4
    if etype == "quad4":
        return QUAD_GAUSS, np.ones(4)
    if etype == "hex8":
        return gauss_rule(3, 2)
    return quadrature(etype, "accurate")


def reference_shape(etype: str, pts: np.ndarray):
    """Shape functions N (nq, nen) and reference gradients dN (nq, nen, dim) at pts."""
    pts = np.atleast_2d(np.asarray(pts, float))
    nq = len(pts)
    if etype == "quad4":
        xi, eta = pts[:, 0], pts[:, 1]
        N = 0.25 * np.column_stack([(1 - xi) * (1 - eta), (1 + xi) * (1 - eta),
                                    (1 + xi) * (1 + eta), (1 - xi) * (1 + eta)])
        dN = 0.25 * np.stack([np.stack([-(1 - eta), -(1 - xi)], -1),
                              np.stack([(1 - eta), -(1 + xi)], -1),
                              np.stack([(1 + eta), (1 + xi)], -1),
                              np.stack([-(1 + eta), (1 - xi)], -1)], axis=1)
        return N, dN
    if etype in _TENSOR:
        return _tensor_shape(etype, pts)
    d = _SIMPLEX[etype]
    L = np.column_stack([1 - pts.sum(axis=1), pts])          # barycentric (nq, d+1)
    G = np.vstack([-np.ones(d), np.eye(d)])                  # dL/dxi (d+1, d)
    if etype in ("tri3", "tet4"):
        return L, np.broadcast_to(G, (nq, d + 1, d)).copy()
    edges = EDGES[etype]
    Nc = L * (2 * L - 1)
    dNc = (4 * L - 1)[:, :, None] * G[None]
    Ne = np.column_stack([4 * L[:, a] * L[:, b] for a, b in edges])
    dNe = np.stack([4 * (L[:, b, None] * G[a] + L[:, a, None] * G[b]) for a, b in edges], axis=1)
    return np.concatenate([Nc, Ne], axis=1), np.concatenate([dNc, dNe], axis=1)


def _lagrange_1d(r: np.ndarray, x: np.ndarray, quadratic: bool):
    """1D Lagrange functions (values, derivatives) of the nodes r (nen,) at x (nq,) -> (nq, nen)."""
    x, r = x[:, None], r[None, :]
    if not quadratic:
        return 0.5 * (1 + r * x), 0.5 * r + 0 * x
    v = np.where(r == 0, 1 - x ** 2, 0.5 * x * (x + r))
    d = np.where(r == 0, -2 * x, x + 0.5 * r)
    return v, d


def _tensor_shape(etype: str, pts: np.ndarray):
    """Shape functions of the quadrilateral / hexahedral elements (Lagrange or serendipity)."""
    R = reference_nodes(etype)                                # (nen, d)
    nq, nen, d = len(pts), len(R), R.shape[1]
    if etype in ("quad4", "hex8", "quad9"):                   # tensor-product Lagrange
        vals, ders = zip(*(_lagrange_1d(R[:, k], pts[:, k], etype == "quad9") for k in range(d)))
        N = np.prod(vals, axis=0)
        dN = np.empty((nq, nen, d))
        for k in range(d):
            dN[..., k] = np.prod([ders[j] if j == k else vals[j] for j in range(d)], axis=0)
        return N, dN
    # serendipity (quad8, hex20): corners  prod(1 + x r)/2^d * (sum(x r) - (d - 1)),
    # mid-edge nodes (r_k = 0)  (1 - x_k^2) prod_{j != k}(1 + x_j r_j) / 2^(d-1)
    X = pts[:, None, :]                                       # (nq, 1, d)
    F = 1 + X * R[None]                                       # (nq, nen, d)
    zero = R == 0                                             # (nen, d)
    corner = ~zero.any(axis=1)
    N = np.empty((nq, nen))
    dN = np.empty((nq, nen, d))

    def prod_except(A, skip):
        return np.prod([A[..., j] for j in range(d) if j not in skip], axis=0) if d > len(skip) else 1.0

    S = (X * R[None]).sum(axis=2) - (d - 1)                   # (nq, nen)
    P = np.prod(F, axis=2) / 2 ** d
    N[:, corner] = (P * S)[:, corner]
    for k in range(d):
        dP = R[None, :, k] * prod_except(F, {k}) / 2 ** d
        dN[:, corner, k] = (dP * S + P * R[None, :, k])[:, corner]
    for a in np.flatnonzero(~corner):
        k = int(np.flatnonzero(zero[a])[0])
        Fa, xk = F[:, a, :], pts[:, k]
        Q = prod_except(Fa, {k}) / 2 ** (d - 1)
        N[:, a] = (1 - xk ** 2) * Q
        for m in range(d):
            if m == k:
                dN[:, a, m] = -2 * xk * Q
            else:
                dN[:, a, m] = (1 - xk ** 2) * R[a, m] * prod_except(Fa, {k, m}) / 2 ** (d - 1)
    return N, dN


def _B_from_grads(dN: np.ndarray) -> np.ndarray:
    """dN: (..., nen, dim) shape function gradients -> B (..., nstrain, nen*dim)."""
    *lead, nen, dim = dN.shape
    B = np.zeros((*lead, n_strain(dim), nen * dim))
    if dim == 2:
        B[..., 0, 0::2] = dN[..., 0]
        B[..., 1, 1::2] = dN[..., 1]
        B[..., 2, 0::2] = dN[..., 1]
        B[..., 2, 1::2] = dN[..., 0]
    else:
        B[..., 0, 0::3] = dN[..., 0]
        B[..., 1, 1::3] = dN[..., 1]
        B[..., 2, 2::3] = dN[..., 2]
        B[..., 3, 0::3] = dN[..., 1]
        B[..., 3, 1::3] = dN[..., 0]
        B[..., 4, 1::3] = dN[..., 2]
        B[..., 4, 2::3] = dN[..., 1]
        B[..., 5, 0::3] = dN[..., 2]
        B[..., 5, 2::3] = dN[..., 0]
    return B


def shape_gradients(mesh: Mesh, points="gauss"):
    """Return (dN, w): dN (ne, ngp, nen, dim) physical gradients, w (ne, ngp) weights*|detJ|.

    points='gauss' -> stiffness integration points; 'centroid' -> one point at the element
    centre; 'accurate' -> higher-order rule; or a tuple (reference points, weights).
    """
    X = mesh.nodes[mesh.elements]  # (ne, nen, dim)
    ne = X.shape[0]
    if mesh.etype in ("tri3", "tet4") and isinstance(points, str):
        nen = X.shape[1]
        M = np.concatenate([np.ones((ne, nen, 1)), X], axis=2)  # rows: [1 x y (z)]
        Minv = np.linalg.inv(M)  # columns -> shape function coefficients
        dN = np.transpose(Minv[:, 1:, :], (0, 2, 1))  # (ne, nen, dim)
        vol = np.abs(np.linalg.det(M)) / (2.0 if mesh.etype == "tri3" else 6.0)
        if points == "accurate":
            pts, wts = quadrature(mesh.etype, "accurate")
            scale = 2.0 if mesh.etype == "tri3" else 6.0
            return np.broadcast_to(dN[:, None], (ne, len(wts)) + dN.shape[1:]), vol[:, None] * wts[None] * scale
        return dN[:, None], vol[:, None]
    if mesh.etype not in _TENSOR and mesh.etype not in _SIMPLEX:
        raise ValueError(f"shape_gradients not defined for {mesh.etype}")
    if isinstance(points, str):
        pts, wts = quadrature(mesh.etype, {"gauss": "stiffness"}.get(points, points))
    else:
        pts, wts = points
    _, dNr = reference_shape(mesh.etype, pts)                # (ngp, nen, dim)
    J = np.einsum("gna,end->egad", dNr, X)                    # (ne, ngp, dim, dim)
    detJ = np.linalg.det(J)
    if mesh.etype in _TENSOR:
        bad = np.flatnonzero(np.any(detJ <= 0, axis=1))
        if len(bad):
            raise ValueError(f"{len(bad)} {mesh.etype} element(s) with non-positive Jacobian (e.g. element "
                             f"{bad[0]}; check the node ordering or refine near curved boundaries)")
    else:  # the Jacobian must keep the orientation of the straight (corner) element
        d = mesh.dim
        orient = np.sign(np.linalg.det(X[:, 1:d + 1] - X[:, [0]]))
        bad = np.flatnonzero(np.any(detJ * orient[:, None] <= 0, axis=1))
        if len(bad):
            raise ValueError(f"{len(bad)} {mesh.etype} element(s) with degenerate or folded geometry "
                             f"(e.g. element {bad[0]}); refine the mesh near curved boundaries")
    Jinv = np.linalg.inv(J)
    dN = np.einsum("gna,egda->egnd", dNr, Jinv)
    return dN, np.abs(detJ) * np.asarray(wts)[None, :]


def element_B(mesh: Mesh, points="gauss"):
    dN, w = shape_gradients(mesh, points)
    return _B_from_grads(dN), w


def element_stiffness(mesh: Mesh, D: np.ndarray, thickness: float = 1.0) -> np.ndarray:
    """Element stiffness matrices (ne, nedof, nedof) for constitutive matrix D.

    For bar2, D is interpreted as the scalar E and thickness as the cross-section area
    (thickness may also be an array of per-element areas).
    """
    if mesh.etype == "bar2":
        return bar_stiffness(mesh, float(np.asarray(D).ravel()[0]), thickness)
    B, w = element_B(mesh)
    t = thickness if mesh.dim == 2 else 1.0
    return t * np.einsum("eg,egsi,st,egtj->eij", w, B, D, B, optimize=True)


def bar_stiffness(mesh: Mesh, E: float, area) -> np.ndarray:
    X = mesh.nodes[mesh.elements]
    d = X[:, 1] - X[:, 0]
    L = np.linalg.norm(d, axis=1)
    c = d / L[:, None]
    k = (E * np.broadcast_to(np.asarray(area, float), L.shape) / L)[:, None, None]
    cc = np.einsum("ei,ej->eij", c, c)
    top = np.concatenate([cc, -cc], axis=2)
    return k * np.concatenate([top, -top], axis=1)


def element_dofs(mesh: Mesh) -> np.ndarray:
    """(ne, nen*dim) global dof indices, node-major (u0x,u0y,u1x,...)."""
    d = mesh.dim
    return (mesh.elements[:, :, None] * d + np.arange(d)[None, None, :]).reshape(mesh.n_elements, -1)
