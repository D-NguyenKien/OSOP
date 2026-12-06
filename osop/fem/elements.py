# Copyright (c) 2026 Dr. D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Vectorised element kinematics: B matrices and integration weights.

Supported: bar2 (2D/3D truss), tri3 (CST), quad4 (bilinear, 2x2 Gauss),
tet4 (linear tetrahedron).  Voigt order: 2D (xx, yy, xy), 3D (xx, yy, zz, xy, yz, zx).
"""
from __future__ import annotations

import numpy as np

from ..model import Mesh

_G = 1.0 / np.sqrt(3.0)
QUAD_GAUSS = np.array([[-_G, -_G], [_G, -_G], [_G, _G], [-_G, _G]])


def n_strain(dim: int) -> int:
    return 3 if dim == 2 else 6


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


def shape_gradients(mesh: Mesh, points: str = "gauss"):
    """Return (dN, w): dN (ne, ngp, nen, dim) physical gradients, w (ne, ngp) weights*detJ.

    points='gauss' -> integration points; 'centroid' -> a single point at element centre.
    """
    X = mesh.nodes[mesh.elements]  # (ne, nen, dim)
    ne = X.shape[0]
    if mesh.etype in ("tri3", "tet4"):
        nen = X.shape[1]
        M = np.concatenate([np.ones((ne, nen, 1)), X], axis=2)  # rows: [1 x y (z)]
        Minv = np.linalg.inv(M)  # columns -> shape function coefficients
        dN = np.transpose(Minv[:, 1:, :], (0, 2, 1))  # (ne, nen, dim)
        vol = np.abs(np.linalg.det(M)) / (2.0 if mesh.etype == "tri3" else 6.0)
        return dN[:, None], vol[:, None]
    if mesh.etype == "quad4":
        pts = QUAD_GAUSS if points == "gauss" else np.zeros((1, 2))
        wts = np.ones(len(pts)) if points == "gauss" else np.array([4.0])
        xi, eta = pts[:, 0], pts[:, 1]
        # dN/dxi, dN/deta at each point: (ngp, 4, 2)
        dNr = 0.25 * np.stack(
            [
                np.stack([-(1 - eta), -(1 - xi)], -1),
                np.stack([(1 - eta), -(1 + xi)], -1),
                np.stack([(1 + eta), (1 + xi)], -1),
                np.stack([-(1 + eta), (1 - xi)], -1),
            ],
            axis=1,
        )
        J = np.einsum("gna,end->egad", dNr, X)  # (ne, ngp, 2, 2)
        detJ = np.linalg.det(J)
        if np.any(detJ <= 0):
            raise ValueError("quad4 element with non-positive Jacobian (check node ordering)")
        Jinv = np.linalg.inv(J)
        dN = np.einsum("gna,egda->egnd", dNr, Jinv)
        return dN, detJ * wts[None, :]
    raise ValueError(f"shape_gradients not defined for {mesh.etype}")


def element_B(mesh: Mesh, points: str = "gauss"):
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
