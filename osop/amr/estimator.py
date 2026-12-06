# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""A-posteriori error estimation and design indicators for adaptive refinement."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from ..fem.elements import (_B_from_grads, element_B, element_dofs, error_rule, gauss_rule, quadrature,
                            reference_shape, shape_gradients)
from ..fem.post import nodal_average
from ..model import Material, Mesh


def _monomials(X: np.ndarray, p: int) -> np.ndarray:
    """Complete polynomial basis of degree p (1 or 2) at the points X (n, dim)."""
    d = X.shape[1]
    cols = [np.ones(len(X))] + [X[:, i] for i in range(d)]
    if p == 2:
        cols += [X[:, i] * X[:, j] for i in range(d) for j in range(i, d)]
    return np.column_stack(cols)


def _spr_sampling_rule(etype: str):
    """Superconvergent sampling points: reduced Gauss points (Barlow points) for quadratic
    quadrilaterals / hexahedra, the stiffness rule for quadratic simplices."""
    if etype in ("quad8", "quad9"):
        return gauss_rule(2, 2)
    if etype == "hex20":
        return gauss_rule(3, 2)
    return quadrature(etype)


def spr_recovery(mesh: Mesh, u: np.ndarray) -> np.ndarray:
    """Superconvergent patch recovery (Zienkiewicz-Zhu 1992) of the strain at every node.

    For each vertex, a complete quadratic polynomial is fitted (least squares) to the strains
    at the sampling points of the elements sharing the vertex and evaluated at all nodes of
    the patch; nodal values are averaged over the patches. Patches with too few or degenerate
    samples (typically at boundary vertices) are skipped, and nodes not covered by any
    quadratic patch use linear patch fits. Returns (n_nodes, n_strain).
    """
    d = mesh.dim
    pts, wr = _spr_sampling_rule(mesh.etype)
    N, _ = reference_shape(mesh.etype, pts)
    dN, _ = shape_gradients(mesh, points=(pts, wr))
    eps = np.einsum("egtj,ej->egt", _B_from_grads(dN), u[element_dofs(mesh)])   # (ne, nq, ns)
    xs = np.einsum("qn,end->eqd", N, mesh.nodes[mesh.elements])                  # sampling points
    ne, nc = mesh.n_elements, mesh.corner_elements.shape[1]
    A = sp.csr_matrix((np.ones(ne * nc), (mesh.corner_elements.ravel(), np.repeat(np.arange(ne), nc))),
                      shape=(mesh.n_nodes, ne))
    ns = eps.shape[2]
    acc = np.zeros((2, mesh.n_nodes, ns))
    cnt = np.zeros((2, mesh.n_nodes))
    n_terms = {p: _monomials(np.zeros((1, d)), p).shape[1] for p in (1, 2)}
    for v in np.unique(mesh.corner_elements):
        els = A.indices[A.indptr[v]:A.indptr[v + 1]]
        P, S = xs[els].reshape(-1, d), eps[els].reshape(-1, ns)
        c = mesh.nodes[v]
        hs = np.abs(P - c).max()
        nodes = np.unique(mesh.elements[els])
        for level, p in ((0, 2), (1, 1)):
            if len(P) < 2 * n_terms[p]:
                continue
            V = _monomials((P - c) / hs, p)
            sv = np.linalg.svd(V, compute_uv=False)
            if sv[-1] < 1e-3 * sv[0]:
                continue
            coef = np.linalg.lstsq(V, S, rcond=None)[0]
            acc[level, nodes] += _monomials((mesh.nodes[nodes] - c) / hs, p) @ coef
            cnt[level, nodes] += 1
            break
    out = acc[0] / np.maximum(cnt[0], 1)[:, None]
    miss = cnt[0] == 0
    out[miss] = acc[1, miss] / np.maximum(cnt[1, miss], 1)[:, None]
    still = miss & (cnt[1] == 0)
    if still.any():  # isolated nodes: plain averaging of the element values
        out[still] = nodal_average(mesh, eps.mean(axis=1))[still]
    return out


def zz_estimator(mesh: Mesh, material: Material, u: np.ndarray, scale: np.ndarray | None = None):
    """Zienkiewicz-Zhu type estimator (strain form).

    eta_e^2 = t * int_e (eps* - eps_h)^T (scale_e D) (eps* - eps_h) dV (t = thickness in 2D,
    1 in 3D). Equivalent to the classic stress form for homogeneous material; the strain form
    with stiffness-weighted recovery stays meaningful for SIMP density fields.
    Linear elements (tri3, quad4, tet4, hex8): nodal averaging recovery, eps* interpolated
    linearly. Quadratic elements (tri6, quad8, quad9, tet10, hex20): superconvergent patch
    recovery (`spr_recovery`), eps* interpolated with the quadratic shape functions.
    Returns (eta_e (ne,), recovered nodal stress for unit scale (nn, ns)).
    """
    if mesh.etype == "bar2":
        raise ValueError("the ZZ estimator needs continuum elements")
    s = np.ones(mesh.n_elements) if scale is None else np.asarray(scale)
    D = material.D(mesh.dim)
    if mesh.order == 2:
        eps_star = spr_recovery(mesh, u)
        pts, wr = error_rule(mesh.etype)
        N, _ = reference_shape(mesh.etype, pts)
        dN, w = shape_gradients(mesh, points=(pts, wr))
        eps_h = np.einsum("egtj,ej->egt", _B_from_grads(dN), u[element_dofs(mesh)])
        e = np.einsum("qn,ens->eqs", N, eps_star[mesh.elements]) - eps_h
        t = material.thickness if mesh.dim == 2 else 1.0
        eta2 = t * s * np.einsum("eq,eqs,st,eqt->e", w, e, D, e)
        return np.sqrt(np.maximum(eta2, 0.0)), eps_star @ D.T
    B, _ = element_B(mesh)
    ue = u[element_dofs(mesh)]
    eps_h = np.einsum("egtj,ej->egt", B, ue)  # (ne, ngp, ns)
    # stiffness-weighted recovery: void elements (s ~ 0) do not pollute the solid's field
    eps_star = nodal_average(mesh, eps_h.mean(axis=1), weights=mesh.measures() * s)
    pts, wr = error_rule(mesh.etype)
    N, _ = reference_shape(mesh.etype, pts)
    _, w = shape_gradients(mesh, points=(pts, wr))
    e_star_q = np.einsum("qn,ens->eqs", N, eps_star[mesh.elements])
    eh = np.broadcast_to(eps_h, e_star_q.shape) if eps_h.shape[1] == 1 else eps_h
    e = e_star_q - eh
    t = material.thickness if mesh.dim == 2 else 1.0
    eta2 = t * s * np.einsum("eq,eqs,st,eqt->e", w, e, D, e)
    return np.sqrt(np.maximum(eta2, 0.0)), eps_star @ D.T


def density_gradient_indicator(mesh: Mesh, xphys: np.ndarray) -> np.ndarray:
    """|grad rho| * h_e : density variation across an element (structure boundaries)."""
    rho_n = nodal_average(mesh, xphys)
    dN, _ = shape_gradients(mesh)
    grad = np.einsum("egnd,en->egd", dN, rho_n[mesh.elements]).mean(axis=1)
    return np.linalg.norm(grad, axis=1) * mesh.element_size()


def dorfler_mark(eta: np.ndarray, theta: float = 0.5) -> np.ndarray:
    """Smallest set of elements carrying a fraction theta of the total squared error."""
    order = np.argsort(eta)[::-1]
    cum = np.cumsum(eta[order] ** 2)
    k = int(np.searchsorted(cum, theta * cum[-1])) + 1
    mark = np.zeros(len(eta), bool)
    mark[order[:k]] = True
    return mark
