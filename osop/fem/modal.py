# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Mass matrices and natural-frequency (modal) analysis.

    K phi = lambda M phi,   lambda = omega^2,   f = omega / (2 pi),   phi^T M phi = 1

The consistent element mass matrix is M_e = rho t int N^T N dV (t = thickness in 2D), and for
bars M_e = rho A L / 6 [[2I, I], [I, 2I]]. The generalized eigenproblem is solved on the free
DOFs with a shift-invert Lanczos method (scipy.sparse.linalg.eigsh).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ..model import LoadCase, Material, Mesh
from .elements import quadrature, reference_shape, shape_gradients
from .solver import Assembler, dirichlet_dofs


def element_mass(mesh: Mesh, rho: float, thickness: float = 1.0) -> np.ndarray:
    """Consistent element mass matrices (ne, nedof, nedof)."""
    d = mesh.dim
    if mesh.etype == "bar2":
        X = mesh.nodes[mesh.elements]
        L = np.linalg.norm(X[:, 1] - X[:, 0], axis=1)
        m = rho * np.broadcast_to(np.asarray(thickness, float), L.shape) * L / 6.0
        I = np.eye(d)
        return m[:, None, None] * np.block([[2 * I, I], [I, 2 * I]])[None]
    # degree-4 rules (4 Gauss points per direction for quadrilaterals and hexahedra)
    # integrate N^T N exactly for the quadratic elements on straight-sided geometry
    pts, wts = quadrature(mesh.etype, "accurate")
    N, _ = reference_shape(mesh.etype, pts)                  # (nq, nen)
    _, jw = shape_gradients(mesh, points=(pts, wts))         # (ne, nq) weights * |detJ|
    t = thickness if d == 2 else 1.0
    Ms = rho * t * np.einsum("eq,qa,qb->eab", jw, N, N)      # scalar mass (ne, nen, nen)
    nen = N.shape[1]
    Me = np.zeros((mesh.n_elements, nen * d, nen * d))
    for c in range(d):
        Me[:, c::d, c::d] = Ms
    return Me


class MassAssembler:
    """M(scale) = sum_e scale_e * Me0, with the sparsity pattern of the stiffness assembler."""

    def __init__(self, mesh: Mesh, material: Material, asm: Assembler | None = None):
        self.asm = asm or Assembler(mesh, material)
        self.Me0 = element_mass(mesh, material.rho, material.thickness)

    def M(self, scale: np.ndarray | None = None) -> sp.csr_matrix:
        a = self.asm
        Me = self.Me0 if scale is None else self.Me0 * np.asarray(scale)[:, None, None]
        return a.assemble(Me)


@dataclass
class ModalResult:
    eigenvalues: np.ndarray          # lambda = omega^2
    frequencies: np.ndarray          # f = omega / (2 pi)
    modes: np.ndarray                # (n_dofs, n_modes), mass-normalised, zero on fixed DOFs

    @property
    def omegas(self) -> np.ndarray:
        return np.sqrt(np.maximum(self.eigenvalues, 0.0))


def solve_eigen(K: sp.spmatrix, M: sp.spmatrix, fixed: np.ndarray, n_modes: int = 6,
                sigma: float = 0.0, solver=None, v0: np.ndarray | None = None) -> ModalResult:
    """Lowest ``n_modes`` eigenpairs of K phi = lambda M phi with the DOFs ``fixed`` clamped.

    With ``sigma = 0`` and a ``solver`` (osop.fem.linsolve.LinearSolver) whose method is direct,
    the shift-invert operator uses that solver's factorization of K (PARDISO keeps its symbolic
    analysis between designs). ``v0`` (full-length vector, e.g. the sum of the previous
    modes) starts the iteration near the wanted eigenvectors."""
    n = K.shape[0]
    free = np.setdiff1d(np.arange(n), fixed)
    Kf = K[free][:, free].tocsc()
    Mf = M[free][:, free].tocsc()
    k = min(n_modes, len(free) - 1)
    if v0 is None or not np.any(v0[free]):
        v0 = np.cos(np.arange(len(free)) * 0.7071) + 1.0           # fixed start vector: reproducible runs
    else:
        v0 = v0[free]
    opinv = None
    if solver is not None and sigma == 0.0:
        from .linsolve import _Pardiso, _SuperLU
        _, _, be = solver._backend(K, fixed)
        if isinstance(be, (_SuperLU, _Pardiso)):
            opinv = spla.LinearOperator(Kf.shape, matvec=be.solve, dtype=float)
    lam, V = spla.eigsh(Kf, k=k, M=Mf, sigma=sigma, which="LM", v0=v0, OPinv=opinv)
    order = np.argsort(lam)
    lam, V = lam[order], V[:, order]
    V = V / np.sqrt(np.einsum("ik,ik->k", V, Mf @ V))      # mass normalisation
    modes = np.zeros((n, k))
    modes[free] = V
    return ModalResult(eigenvalues=lam, frequencies=np.sqrt(np.maximum(lam, 0.0)) / (2 * np.pi), modes=modes)


def modal_analysis(mesh: Mesh, material: Material, loadcase: LoadCase, n_modes: int = 6) -> ModalResult:
    """Natural frequencies and mode shapes of a structure clamped as in ``loadcase.bcs``.

    The material density ``rho`` must be positive. Loads are ignored.
    """
    if material.rho <= 0:
        raise ValueError("modal analysis needs a positive material density rho")
    asm = Assembler(mesh, material)
    mas = MassAssembler(mesh, material, asm)
    fixed, _ = dirichlet_dofs(mesh, loadcase.bcs)
    if len(fixed) == 0:
        raise ValueError("no Dirichlet boundary conditions: rigid-body modes are not supported")
    return solve_eigen(asm.K(), mas.M(), fixed, n_modes)
