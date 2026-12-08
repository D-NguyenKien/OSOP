# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Linear (bifurcation) buckling analysis and buckling load factor sensitivities.

The prebuckling state u solves K u = F. Its stresses define the geometric (stress) stiffness

    K_sigma(u) = sum_e int_e G^T S(sigma) G dV,    (G^T S G)_{ai,bj} = dN_a/dx_k sigma_kl dN_b/dx_l delta_ij,

and the buckling load factors lambda (the load P = lambda F buckles) solve

    (K + lambda K_sigma) phi = 0.

They are computed as the largest eigenvalues mu = 1/lambda of  -K_sigma phi = mu K phi  (K is
positive definite on the free DOFs), with phi^T K phi = 1. Only positive load factors are
physical; a load that only produces tension has none.

Topology optimization (Ferrari, Sigmund & Guest 2021): the stiffness uses the SIMP scale
E_K = Emin + (1 - Emin) x^p, the geometric stiffness the stress scale E_G = x^p without Emin,
so that void elements carry no prestress and cannot buckle (no spurious modes). With
mu = -phi^T K_sigma phi, the sensitivity of a simple eigenvalue is

    dmu/dx_e = -E_G'(x_e) phi_e^T Ks0_e phi_e + E_K'(x_e) w_e^T K0_e u_e - mu E_K'(x_e) phi_e^T K0_e phi_e,

where Ks0_e is the element geometric stiffness of the unit-scale stress of u, and the adjoint
w solves K w = d(phi^T K_sigma phi)/du (the prestress depends on the design through u).
Then dlambda/dx = -lambda^2 dmu/dx.

Reference: F. Ferrari, O. Sigmund, J.K. Guest, "Topology optimization with linearized buckling
criteria in 250 lines of Matlab", Struct. Multidisc. Optim. 63 (2021) 3045-3066.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ..model import LoadCase, Material, Mesh
from .elements import _B_from_grads, shape_gradients
from .solver import Assembler, assemble_loads, dirichlet_dofs, solve_system


def _stress_tensor(s: np.ndarray, dim: int) -> np.ndarray:
    """Voigt stresses (..., ns) -> tensors (..., dim, dim)."""
    if dim == 2:
        xx, yy, xy = s[..., 0], s[..., 1], s[..., 2]
        return np.stack([np.stack([xx, xy], -1), np.stack([xy, yy], -1)], -2)
    xx, yy, zz, xy, yz, xz = (s[..., k] for k in range(6))
    return np.stack([np.stack([xx, xy, xz], -1), np.stack([xy, yy, yz], -1), np.stack([xz, yz, zz], -1)], -2)


def _voigt_work(A: np.ndarray, dim: int) -> np.ndarray:
    """Symmetric tensors A (..., dim, dim) -> a (..., ns) with sigma : A = sigma_voigt . a."""
    if dim == 2:
        return np.stack([A[..., 0, 0], A[..., 1, 1], 2 * A[..., 0, 1]], -1)
    return np.stack([A[..., 0, 0], A[..., 1, 1], A[..., 2, 2], 2 * A[..., 0, 1], 2 * A[..., 1, 2],
                     2 * A[..., 0, 2]], -1)


class GeometricStiffness:
    """Element geometric stiffness matrices and the derivatives needed for sensitivities.
    Continuum elements (tri3/6, quad4/8/9, tet4/10, hex8/20), stiffness quadrature."""

    def __init__(self, mesh: Mesh, material: Material, asm: Assembler | None = None):
        if mesh.etype == "bar2":
            raise ValueError("buckling analysis needs continuum elements")
        self.mesh, self.dim = mesh, mesh.dim
        self.asm = asm or Assembler(mesh, material)
        self.dN, w = shape_gradients(mesh)                          # (ne, nq, nen, d)
        self.w = w * (material.thickness if mesh.dim == 2 else 1.0)
        self.S = np.einsum("st,eqtj->eqsj", material.D(mesh.dim), _B_from_grads(self.dN))   # stress operator

    def stresses(self, u: np.ndarray) -> np.ndarray:
        """Unit-scale stresses at the integration points (ne, nq, ns)."""
        return np.einsum("eqsj,ej->eqs", self.S, u[self.asm.edofs])

    def element_matrices(self, u: np.ndarray) -> np.ndarray:
        """Ks0_e (ne, nedof, nedof) for the unit-scale stresses of u."""
        sig = _stress_tensor(self.stresses(u), self.dim)
        H = np.einsum("eq,eqak,eqkl,eqbl->eab", self.w, self.dN, sig, self.dN, optimize=True)
        d = self.dim
        ne, nen = H.shape[:2]
        Ke = np.zeros((ne, nen * d, nen * d))
        for i in range(d):
            Ke[:, i::d, i::d] = H
        return Ke

    def K(self, u: np.ndarray, scale: np.ndarray | None = None) -> sp.csr_matrix:
        Ke = self.element_matrices(u)
        if scale is not None:
            Ke = Ke * np.asarray(scale)[:, None, None]
        return self.asm.assemble(Ke)

    def mode_work(self, phi: np.ndarray) -> np.ndarray:
        """b_e (ne, nedof) with phi_e^T Ks0_e(u_e) phi_e = b_e . u_e (linear in the prestress u)."""
        # gradient of phi at the points: grad[e,q,k,i] = sum_a dN_a/dx_k phi_{a,i}
        grad = np.einsum("eqak,eai->eqki", self.dN,
                         phi[self.asm.edofs].reshape(self.mesh.n_elements, -1, self.dim))
        A = np.einsum("eqki,eqli->eqkl", grad, grad)
        return np.einsum("eq,eqsj,eqs->ej", self.w, self.S, _voigt_work(A, self.dim))


@dataclass
class BucklingResult:
    load_factors: np.ndarray          # lambda_1 <= lambda_2 <= ... (positive ones only)
    modes: np.ndarray                 # (n_dofs, n) buckling modes, phi^T K phi = 1
    u: np.ndarray                     # prebuckling displacements for the reference load


def buckling_eigen(K: sp.spmatrix, Kg: sp.spmatrix, fixed: np.ndarray, n_modes: int = 4, solver=None,
                   v0: np.ndarray | None = None):
    """Smallest positive load factors of (K + lambda Kg) phi = 0 with the DOFs ``fixed`` clamped.
    Returns (load factors, modes normalised to phi^T K phi = 1).

    ``solver`` (an osop.fem.linsolve.LinearSolver that has just solved with this ``K``) lends
    its direct factorization of K, so K is not factorized again. ``v0`` (full-length vector,
    e.g. the sum of the previous modes) starts the Lanczos iteration close to the wanted
    eigenvectors, which saves iterations in an optimization loop."""
    n = K.shape[0]
    free = np.setdiff1d(np.arange(n), fixed)
    be = None
    if solver is not None:
        from .linsolve import _Pardiso, _SuperLU
        _, (_, _), cand = solver._backend(K, fixed)
        if isinstance(cand, (_SuperLU, _Pardiso)):
            be = cand
    Kf = (solver._extract(K, free, solver._key(fixed), upper=False) if solver is not None
          else K[free][:, free]).tocsr()
    Af = -(Kg[free][:, free]).tocsr()
    if be is None:                                   # no direct factor at hand (or an iterative one)
        be = spla.splu(Kf.tocsc())
    Minv = spla.LinearOperator(Kf.shape, matvec=be.solve, dtype=float)
    k = min(n_modes, len(free) - 2)
    v0 = (np.cos(np.arange(len(free)) * 0.7071) + 1.0) if v0 is None or not np.any(v0[free]) else v0[free]
    try:
        # tol 1e-10 instead of machine precision: 30 % fewer Lanczos steps, eigenvalues equal to
        # 1e-13 relative (box of the robustness matrix)
        mu, V = spla.eigsh(Af, k=k, M=Kf, Minv=Minv, which="LA", v0=v0, tol=1e-10)
    except spla.ArpackNoConvergence as exc:
        mu, V = exc.eigenvalues, exc.eigenvectors
        if not np.any(mu > 0):
            raise ValueError("the load produces no compressive prestress (or the eigensolver did not "
                             "converge): no positive buckling load factor") from exc
    order = np.argsort(-mu)
    mu, V = mu[order], V[:, order]
    pos = mu > 0
    if not pos.any():
        raise ValueError("the load produces no compressive prestress: no positive buckling load factor")
    mu, V = mu[pos], V[:, pos]
    V = V / np.sqrt(np.einsum("ik,ik->k", V, Kf @ V))
    modes = np.zeros((n, V.shape[1]))
    modes[free] = V
    return 1.0 / mu, modes


def linear_buckling(mesh: Mesh, material: Material, loadcase: LoadCase, n_modes: int = 4) -> BucklingResult:
    """Linear buckling analysis: load factors and modes of the load case (reference load F)."""
    asm = Assembler(mesh, material)
    K = asm.K()
    F = assemble_loads(mesh, loadcase, material.thickness)
    fixed, values = dirichlet_dofs(mesh, loadcase.bcs)
    u = solve_system(K, F, fixed, values, nodes=mesh.nodes)
    gs = GeometricStiffness(mesh, material, asm)
    lam, modes = buckling_eigen(K, gs.K(u), fixed, n_modes)
    return BucklingResult(load_factors=lam, modes=modes, u=u)
