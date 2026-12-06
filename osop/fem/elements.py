# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Vectorised element kinematics: reference elements, quadrature, B matrices.

Supported: bar2 (2D/3D truss), tri3 (CST), tri6 (quadratic triangle), quad4 (bilinear,
2x2 Gauss), tet4 (linear tetrahedron) and tet10 (quadratic tetrahedron).
Voigt order: 2D (xx, yy, xy), 3D (xx, yy, zz, xy, yz, zx).
Node ordering of the quadratic elements follows VTK and CalculiX: corners first, then
the edge mid-nodes tri6 (01, 12, 20) and tet10 (01, 12, 02, 03, 13, 23).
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


def n_strain(dim: int) -> int:
    return 3 if dim == 2 else 6


def reference_nodes(etype: str) -> np.ndarray:
    """Node coordinates of the reference element (nen, dim)."""
    if etype == "quad4":
        return np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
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


_T3 = (np.array([[1 / 6, 1 / 6], [2 / 3, 1 / 6], [1 / 6, 2 / 3]]), np.full(3, 1 / 6))
_a, _b = 0.5854101966249685, 0.1381966011250105
_T4 = (np.array([[_b, _b, _b], [_a, _b, _b], [_b, _a, _b], [_b, _b, _a]]), np.full(4, 1 / 24))


def quadrature(etype: str, kind: str = "stiffness"):
    """Reference quadrature (points (nq, dim), weights (nq,)).

    kind='stiffness' integrates the element stiffness exactly (straight-sided elements);
    kind='centroid' is a single point; kind='accurate' is a higher-order rule for norms.
    """
    if kind == "centroid":
        if etype == "quad4":
            return np.zeros((1, 2)), np.array([4.0])
        d = _SIMPLEX[etype]
        return np.full((1, d), 1.0 / (d + 1)), np.array([1.0 / (2.0 if d == 2 else 6.0)])
    if etype == "quad4":
        if kind == "accurate":
            g, w = np.polynomial.legendre.leggauss(4)
            X, Y = np.meshgrid(g, g, indexing="ij")
            return np.column_stack([X.ravel(), Y.ravel()]), np.outer(w, w).ravel()
        return QUAD_GAUSS, np.ones(4)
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
    if mesh.etype not in ("quad4", "tri3", "tri6", "tet4", "tet10"):
        raise ValueError(f"shape_gradients not defined for {mesh.etype}")
    if isinstance(points, str):
        pts, wts = quadrature(mesh.etype, {"gauss": "stiffness"}.get(points, points))
    else:
        pts, wts = points
    _, dNr = reference_shape(mesh.etype, pts)                # (ngp, nen, dim)
    J = np.einsum("gna,end->egad", dNr, X)                    # (ne, ngp, dim, dim)
    detJ = np.linalg.det(J)
    if mesh.etype == "quad4":
        if np.any(detJ <= 0):
            raise ValueError("quad4 element with non-positive Jacobian (check node ordering)")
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
