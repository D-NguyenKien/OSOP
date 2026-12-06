# Copyright (c) 2026 Dr. D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Error norms against exact solutions."""
from __future__ import annotations

import numpy as np

from ..fem.elements import element_B, element_dofs
from ..model import Material, Mesh

TRI_Q = (np.array([[1 / 6, 1 / 6], [2 / 3, 1 / 6], [1 / 6, 2 / 3]]), np.full(3, 1 / 3))


def _quad_points(mesh: Mesh):
    """Physical quadrature points (ne, nq, dim), weights (ne, nq), FE stress evaluator."""
    X = mesh.nodes[mesh.elements]
    if mesh.etype == "tri3":
        s, w = TRI_Q
        N = np.column_stack([1 - s[:, 0] - s[:, 1], s[:, 0], s[:, 1]])
        pts = np.einsum("qn,end->eqd", N, X)
        area = mesh.measures()
        return pts, area[:, None] * w[None, :]
    if mesh.etype == "quad4":
        from ..fem.elements import QUAD_GAUSS
        xi, eta = QUAD_GAUSS[:, 0], QUAD_GAUSS[:, 1]
        N = 0.25 * np.column_stack([(1 - xi) * (1 - eta), (1 + xi) * (1 - eta),
                                    (1 + xi) * (1 + eta), (1 - xi) * (1 + eta)])
        pts = np.einsum("qn,end->eqd", N, X)
        _, w = element_B(mesh)
        return pts, w
    raise ValueError(mesh.etype)


def energy_error(mesh: Mesh, material: Material, u: np.ndarray, exact_stress) -> tuple[float, float]:
    """Return (||sigma - sigma_h||_E, ||sigma||_E) with ||s||_E^2 = t * int s^T C^-1 s dA."""
    D = material.D(mesh.dim)
    C = np.linalg.inv(D)
    B, wB = element_B(mesh)
    ue = u[element_dofs(mesh)]
    sig_h = np.einsum("st,egtj,ej->egs", D, B, ue)  # at B integration points
    pts, w = _quad_points(mesh)
    if sig_h.shape[1] == 1:
        sig_h = np.broadcast_to(sig_h, (pts.shape[0], pts.shape[1], sig_h.shape[2]))
    sig = exact_stress(pts.reshape(-1, mesh.dim)).reshape(sig_h.shape)
    e = sig - sig_h
    t = material.thickness
    err2 = t * np.einsum("eq,eqs,st,eqt->", w, e, C, e)
    ref2 = t * np.einsum("eq,eqs,st,eqt->", w, sig, C, sig)
    return float(np.sqrt(err2)), float(np.sqrt(ref2))


def convergence_rate(h, err, last: bool = True) -> float:
    """Slope of log(err) vs log(h): between the two finest meshes (asymptotic rate) by
    default, or least-squares over all meshes with last=False."""
    h, err = np.asarray(h, float), np.asarray(err, float)
    if last:
        return float(np.log(err[-2] / err[-1]) / np.log(h[-2] / h[-1]))
    return float(np.polyfit(np.log(h), np.log(err), 1)[0])
