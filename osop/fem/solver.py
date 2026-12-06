# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Linear elastostatic solver: assembly, loads, Dirichlet BCs, sparse solve."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ..model import DirichletBC, LoadCase, Material, Mesh, NodalLoad, TractionLoad
from .elements import element_dofs, element_stiffness


class Assembler:
    """Caches element matrices and sparsity pattern for repeated assembly.

    K(scale) = sum_e scale_e * Ke0  -- used by optimisation loops (SIMP, sizing).
    """

    def __init__(self, mesh: Mesh, material: Material, area=None):
        self.mesh = mesh
        self.material = material
        if mesh.etype == "bar2":
            self.Ke0 = element_stiffness(mesh, np.array([material.E]),
                                         material.thickness if area is None else area)
        else:
            self.Ke0 = element_stiffness(mesh, material.D(mesh.dim), material.thickness)
        self.edofs = element_dofs(mesh)
        nd = self.edofs.shape[1]
        self.rows = np.repeat(self.edofs, nd, axis=1).ravel()
        self.cols = np.tile(self.edofs, (1, nd)).ravel()
        self.n = mesh.n_dofs

    def K(self, scale: np.ndarray | None = None) -> sp.csr_matrix:
        Ke = self.Ke0 if scale is None else self.Ke0 * np.asarray(scale)[:, None, None]
        K = sp.coo_matrix((Ke.ravel(), (self.rows, self.cols)), shape=(self.n, self.n)).tocsr()
        K.sum_duplicates()
        return K


def _line_quadrature(n=2):
    p, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (p + 1), 0.5 * w  # on [0,1]


def _facet_rule(dim: int, nfn: int):
    """Boundary-facet shape functions N (nq, nfn), reference derivatives (nq, nfn, dim-1)
    and weights for line2/line3 (2D) and tri3/tri6 (3D) facets."""
    if dim == 2:
        s, w = _line_quadrature(3)
        if nfn == 2:
            N = np.stack([1 - s, s], axis=1)
            dN = np.stack([-np.ones_like(s), np.ones_like(s)], axis=1)
        elif nfn == 3:  # end, end, mid
            N = np.stack([(1 - s) * (1 - 2 * s), s * (2 * s - 1), 4 * s * (1 - s)], axis=1)
            dN = np.stack([4 * s - 3, 4 * s - 1, 4 - 8 * s], axis=1)
        else:
            raise ValueError("unsupported 2D facet")
        return N, dN[:, :, None], w
    from .elements import _T3, reference_shape, simplex_rule
    if nfn == 3:
        pts, w = _T3
        return (*reference_shape("tri3", pts), w)
    if nfn == 6:
        pts, w = simplex_rule(2, 3)
        return (*reference_shape("tri6", pts), w)
    raise ValueError("unsupported 3D facet")


def assemble_loads(mesh: Mesh, loadcase: LoadCase, thickness: float = 1.0) -> np.ndarray:
    dim = mesh.dim
    F = np.zeros(mesh.n_dofs)
    for ld in loadcase.loads:
        if isinstance(ld, NodalLoad):
            nodes = np.atleast_1d(ld.nodes)
            vec = np.asarray(ld.vector, float) / len(nodes)
            for c in range(dim):
                np.add.at(F, nodes * dim + c, vec[c])
        elif isinstance(ld, TractionLoad):
            fac = np.asarray(ld.facets)
            X = mesh.nodes[fac]  # (nf, nfn, dim)
            N, dNr, w = _facet_rule(dim, fac.shape[1])
            T = np.einsum("qna,fnd->fqda", dNr, X)  # tangent vectors (nf, nq, dim, dim-1)
            if dim == 2:
                jac = np.linalg.norm(T[..., 0], axis=2) * thickness
            else:
                jac = np.linalg.norm(np.cross(T[..., 0], T[..., 1]), axis=2)
            pts = np.einsum("qn,fnd->fqd", N, X)
            if callable(ld.traction):
                t = np.asarray(ld.traction(pts.reshape(-1, dim))).reshape(pts.shape)
            else:
                t = np.broadcast_to(np.asarray(ld.traction, float), pts.shape)
            fe = np.einsum("q,fq,qn,fqd->fnd", w, jac, N, t)  # (nf, nfn, dim)
            for c in range(dim):
                np.add.at(F, fac * dim + c, fe[..., c])
        else:
            raise TypeError(f"unknown load {type(ld)}")
    return F


def dirichlet_dofs(mesh: Mesh, bcs: list[DirichletBC]):
    dim = mesh.dim
    vals = {}
    for bc in bcs:
        nodes = np.atleast_1d(bc.nodes)
        if callable(bc.value):
            v = np.asarray(bc.value(mesh.nodes[nodes]), float).reshape(len(nodes), -1)
        else:
            v = np.full((len(nodes), len(bc.components)), float(bc.value))
        for j, c in enumerate(bc.components):
            for n, val in zip(nodes * dim + c, v[:, j if v.shape[1] > 1 else 0]):
                vals[int(n)] = val
    dofs = np.array(sorted(vals), dtype=np.int64)
    return dofs, np.array([vals[d] for d in dofs])


@dataclass
class FEResult:
    mesh: Mesh
    u: np.ndarray
    F: np.ndarray
    reactions: np.ndarray
    compliance: float
    stats: dict = field(default_factory=dict)

    @property
    def displacement(self) -> np.ndarray:
        return self.u.reshape(-1, self.mesh.dim)


def solve_system(K: sp.csr_matrix, F: np.ndarray, fixed: np.ndarray, values: np.ndarray,
                 method: str = "direct") -> np.ndarray:
    n = K.shape[0]
    u = np.zeros(n)
    u[fixed] = values
    free = np.setdiff1d(np.arange(n), fixed, assume_unique=False)
    Kff = K[free][:, free]
    rhs = F[free] - K[free][:, fixed] @ values
    if method == "direct":
        u[free] = spla.spsolve(Kff.tocsc(), rhs)
    elif method == "cg":
        d = Kff.diagonal()
        M = sp.diags(1.0 / d)
        sol, info = spla.cg(Kff, rhs, M=M, rtol=1e-10, maxiter=20 * len(free))
        if info != 0:
            raise RuntimeError(f"CG did not converge (info={info})")
        u[free] = sol
    else:
        raise ValueError(method)
    return u


def solve(mesh: Mesh, material: Material, loadcase: LoadCase, scale: np.ndarray | None = None,
          assembler: Assembler | None = None, method: str = "direct") -> FEResult:
    """Solve K u = F for one load case. `scale` multiplies element stiffness (e.g. SIMP)."""
    t0 = time.perf_counter()
    asm = assembler or Assembler(mesh, material)
    K = asm.K(scale)
    F = assemble_loads(mesh, loadcase, material.thickness)
    fixed, vals = dirichlet_dofs(mesh, loadcase.bcs)
    if len(fixed) == 0:
        raise ValueError("no Dirichlet boundary conditions: system is singular")
    t1 = time.perf_counter()
    u = solve_system(K, F, fixed, vals, method)
    t2 = time.perf_counter()
    R = K @ u - F
    reactions = np.zeros_like(R)
    reactions[fixed] = R[fixed]
    return FEResult(
        mesh=mesh, u=u, F=F, reactions=reactions, compliance=float(F @ u),
        stats={"n_dofs": int(mesh.n_dofs), "n_free": int(mesh.n_dofs - len(fixed)),
               "t_assemble": t1 - t0, "t_solve": t2 - t1},
    )
