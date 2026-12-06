# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""A-posteriori error estimation and design indicators for adaptive refinement."""
from __future__ import annotations

import numpy as np

from ..fem.elements import element_B, element_dofs, error_rule, reference_shape, shape_gradients
from ..fem.post import nodal_average
from ..model import Material, Mesh


def zz_estimator(mesh: Mesh, material: Material, u: np.ndarray, scale: np.ndarray | None = None):
    """Zienkiewicz-Zhu type estimator with nodal-averaging recovery (strain form).

    eta_e^2 = t * int_e (eps* - eps_h)^T (scale_e D) (eps* - eps_h) dV, eps* P1-interpolated
    (t = thickness in 2D, 1 in 3D). Equivalent to the classic stress form for homogeneous
    material; the strain form with stiffness-weighted recovery stays meaningful for SIMP
    density fields. Linear elements: tri3, quad4 (2D) and tet4 (3D).
    Returns (eta_e (ne,), recovered nodal stress for unit scale (nn, ns)).
    """
    if mesh.etype not in ("tri3", "quad4", "tet4"):
        raise ValueError("ZZ estimator implemented for linear elements (tri3, quad4, tet4)")
    s = np.ones(mesh.n_elements) if scale is None else np.asarray(scale)
    D = material.D(mesh.dim)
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
