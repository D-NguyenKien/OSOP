# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Linear elastostatic solver: assembly, loads, Dirichlet BCs, sparse solve."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ..model import DirichletBC, LoadCase, Material, Mesh, NodalLoad, PressureLoad, TractionLoad
from .elements import element_dofs, element_stiffness


def _csr(data, indices, indptr, n, m=None):
    """CSR matrix on the given index arrays, without copying or checking them (canonical:
    sorted indices, no duplicates). Matrices built this way share their pattern."""
    A = sp.csr_matrix((n, n if m is None else m))
    A.data, A.indices, A.indptr = data, indices, indptr
    A.has_sorted_indices = True
    A.has_canonical_format = True
    return A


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
        idx = np.int32 if mesh.n_dofs < 2**31 - 1 else np.int64   # halves the pattern memory
        self.rows = np.repeat(self.edofs.astype(idx), nd, axis=1).ravel()
        self.cols = np.tile(self.edofs.astype(idx), (1, nd)).ravel()
        self.n = mesh.n_dofs

    def _pattern(self):
        """CSR structure of the assembled matrix and, for every element-matrix entry, the index
        of the matrix entry it adds to. Built once; every assembly is then one bincount."""
        if getattr(self, "_csr", None) is None:
            n = self.n
            key = self.rows.astype(np.int64) * n + self.cols
            uniq, inv = np.unique(key, return_inverse=True)
            r = uniq // n
            indptr = np.zeros(n + 1, np.int64)
            np.add.at(indptr, r + 1, 1)
            indptr = np.cumsum(indptr)
            idx = np.int32 if len(uniq) < 2**31 - 1 and n < 2**31 - 1 else np.int64
            self._csr = (indptr.astype(idx), (uniq % n).astype(idx), inv.astype(idx).ravel(), len(uniq))
        return self._csr

    def assemble(self, Ke: np.ndarray) -> sp.csr_matrix:
        """Global matrix of element matrices Ke (ne, nedof, nedof) in the stiffness pattern
        (canonical CSR: sorted indices, no duplicates). All matrices assembled by one
        Assembler share the index arrays."""
        indptr, indices, inv, nnz = self._pattern()
        data = np.bincount(inv, weights=np.asarray(Ke, float).ravel(), minlength=nnz)
        return _csr(data, indices, indptr, self.n)

    def K(self, scale: np.ndarray | None = None) -> sp.csr_matrix:
        Ke = self.Ke0 if scale is None else self.Ke0 * np.asarray(scale)[:, None, None]
        K = self.assemble(Ke)
        # remember how the matrix was formed: the distributed solver (fem.mpi_solver) assembles
        # it again in parallel from the element scale factors instead of moving the matrix
        K._osop_asm, K._osop_scale = self, scale
        return K


def _line_quadrature(n=2):
    p, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (p + 1), 0.5 * w  # on [0,1]


def _facet_rule(dim: int, nfn: int):
    """Boundary-facet shape functions N (nq, nfn), reference derivatives (nq, nfn, dim-1)
    and weights for line2/line3 (2D) and tri3/tri6/quad4/quad8/quad9 (3D) facets."""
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
    from .elements import _T3, gauss_rule, reference_shape, simplex_rule
    if nfn in (4, 8, 9):
        pts, w = gauss_rule(2, 3)
        return (*reference_shape({4: "quad4", 8: "quad8", 9: "quad9"}[nfn], pts), w)
    if nfn == 3:
        pts, w = _T3
        return (*reference_shape("tri3", pts), w)
    if nfn == 6:
        pts, w = simplex_rule(2, 3)
        return (*reference_shape("tri6", pts), w)
    raise ValueError("unsupported 3D facet")


def _outward_sign(mesh: Mesh, X: np.ndarray) -> np.ndarray:
    """+1 / -1 per boundary facet (nodes X (nf, nfn, dim)) orienting the facet normal of
    _facet_rule outward: the owner element is the one with the nearest centroid."""
    from scipy.spatial import cKDTree
    c = X.mean(axis=1)
    _, owner = cKDTree(mesh.centroids()).query(c)
    d = c - mesh.centroids()[owner]
    if mesh.dim == 2:
        t = X[:, 1] - X[:, 0]
        n = np.stack([t[:, 1], -t[:, 0]], axis=1)
    else:
        n = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0])
    return np.where(np.einsum("fd,fd->f", n, d) >= 0, 1.0, -1.0)


def assemble_loads(mesh: Mesh, loadcase: LoadCase, thickness: float = 1.0) -> np.ndarray:
    dim = mesh.dim
    F = np.zeros(mesh.n_dofs)
    for ld in loadcase.loads:
        if isinstance(ld, NodalLoad):
            nodes = np.atleast_1d(ld.nodes)
            vec = np.asarray(ld.vector, float) / len(nodes)
            for c in range(dim):
                np.add.at(F, nodes * dim + c, vec[c])
        elif isinstance(ld, (TractionLoad, PressureLoad)):
            fac = np.asarray(ld.facets)
            X = mesh.nodes[fac]  # (nf, nfn, dim)
            N, dNr, w = _facet_rule(dim, fac.shape[1])
            T = np.einsum("qna,fnd->fqda", dNr, X)  # tangent vectors (nf, nq, dim, dim-1)
            if dim == 2:
                nvec = np.stack([T[..., 1, 0], -T[..., 0, 0]], axis=-1)
                jac = np.linalg.norm(nvec, axis=2) * thickness
            else:
                nvec = np.cross(T[..., 0], T[..., 1])
                jac = np.linalg.norm(nvec, axis=2)
            pts = np.einsum("qn,fnd->fqd", N, X)
            if isinstance(ld, PressureLoad):
                n = nvec / np.linalg.norm(nvec, axis=2, keepdims=True)
                n *= _outward_sign(mesh, X)[:, None, None]
                p = (np.asarray(ld.p(pts.reshape(-1, dim)), float).reshape(pts.shape[:2]) if callable(ld.p)
                     else np.full(pts.shape[:2], float(ld.p)))
                t = -p[..., None] * n
            elif callable(ld.traction):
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


def rigid_body_modes(nodes: np.ndarray) -> np.ndarray:
    """Rigid body modes (n_nodes*dim, 3 in 2D or 6 in 3D): translations and rotations about
    the centroid, node-major dof ordering. Near-null space for algebraic multigrid."""
    X = nodes - nodes.mean(axis=0)
    n, d = X.shape
    if d == 2:
        B = np.zeros((n, 2, 3))
        B[:, 0, 0] = 1
        B[:, 1, 1] = 1
        B[:, 0, 2], B[:, 1, 2] = -X[:, 1], X[:, 0]
    else:
        B = np.zeros((n, 3, 6))
        B[:, 0, 0] = B[:, 1, 1] = B[:, 2, 2] = 1
        B[:, 0, 3], B[:, 1, 3] = -X[:, 1], X[:, 0]      # about z
        B[:, 1, 4], B[:, 2, 4] = -X[:, 2], X[:, 1]      # about x
        B[:, 0, 5], B[:, 2, 5] = X[:, 2], -X[:, 0]      # about y
    return B.reshape(n * d, -1)


def pyamg_available() -> bool:
    try:
        import pyamg  # noqa: F401
        return True
    except ImportError:
        return False


def _pardiso() -> bool:
    from .linsolve import pardiso_available
    return pardiso_available()


def petsc_available() -> bool:
    try:
        from petsc4py import PETSc  # noqa: F401
        return True
    except Exception:  # not installed, or built for another Python
        return False


SOLVERS = ("auto", "direct", "superlu", "pardiso", "cg", "amg", "petsc")
# above these numbers of free DOF, method "auto" switches from the sparse direct solver to
# CG preconditioned by smoothed-aggregation AMG (fill-in of direct factorisation grows fast in 3D)
AUTO_DIRECT_LIMIT = {2: 400_000, 3: 30_000}


def _amg_cg(Kff, rhs, B, rtol, maxiter, info):
    import pyamg
    t0 = time.perf_counter()
    ml = pyamg.smoothed_aggregation_solver(Kff, B=B, strength=("symmetric", {"theta": 0.0}),
                                           smooth=("jacobi", {"omega": 4.0 / 3.0}), max_coarse=500)
    info["t_setup"] = time.perf_counter() - t0
    res = []
    sol, flag = spla.cg(Kff, rhs, M=ml.aspreconditioner(cycle="V"), rtol=rtol, maxiter=maxiter,
                        callback=lambda xk: res.append(1))
    info.update(iterations=len(res), levels=len(ml.levels), operator_complexity=float(ml.operator_complexity()))
    if flag != 0:
        raise RuntimeError(f"AMG-preconditioned CG did not converge in {maxiter} iterations")
    return sol


def _petsc_solve(Kff, rhs, B, rtol, maxiter, info):
    from petsc4py import PETSc
    K = Kff.tocsr()
    A = PETSc.Mat().createAIJ(size=K.shape, csr=(K.indptr.astype(PETSc.IntType),
                                                 K.indices.astype(PETSc.IntType), K.data))
    A.setOption(PETSc.Mat.Option.SYMMETRIC, True)
    if B is not None:  # rigid body modes as near-null space for GAMG
        vecs = []
        Q, _ = np.linalg.qr(B)
        for k in range(Q.shape[1]):
            v = A.createVecLeft()
            v.setArray(Q[:, k])
            vecs.append(v)
        A.setNearNullSpace(PETSc.NullSpace().create(vectors=vecs))
    ksp = PETSc.KSP().create()
    ksp.setOperators(A)
    ksp.setType("cg")
    ksp.getPC().setType("gamg")
    ksp.setTolerances(rtol=rtol, max_it=maxiter)
    b = A.createVecLeft()
    b.setArray(rhs)
    x = A.createVecRight()
    ksp.solve(b, x)
    info["iterations"] = int(ksp.getIterationNumber())
    if ksp.getConvergedReason() <= 0:
        raise RuntimeError(f"PETSc CG/GAMG did not converge (reason {ksp.getConvergedReason()})")
    return x.getArray().copy()


def solve_system(K: sp.csr_matrix, F: np.ndarray, fixed: np.ndarray, values: np.ndarray,
                 method: str = "direct", nodes: np.ndarray | None = None, rtol: float = 1e-10,
                 info: dict | None = None) -> np.ndarray:
    """Solve K u = F with prescribed values u[fixed] = values.

    method: 'direct' (sparse LU, SuperLU), 'cg' (Jacobi-preconditioned CG), 'amg' (CG preconditioned by
    smoothed-aggregation algebraic multigrid, pyamg, with the rigid body modes of `nodes` as
    near-null space), 'petsc' (PETSc CG + GAMG through petsc4py) or 'auto' (direct below
    AUTO_DIRECT_LIMIT free DOF, otherwise AMG when pyamg is installed). `info` receives the
    method used and the iteration counts.
    """
    if method not in SOLVERS:
        raise ValueError(f"method must be one of {SOLVERS}")
    info = {} if info is None else info
    n = K.shape[0]
    u = np.zeros(n)
    u[fixed] = values
    mask = np.ones(n, bool)
    mask[fixed] = False
    free = np.flatnonzero(mask)
    Kf = K[free]
    Kff = Kf[:, free]
    rhs = F[free] - Kf[:, fixed] @ values
    dim = nodes.shape[1] if nodes is not None else 3
    if method == "auto":
        if len(free) <= AUTO_DIRECT_LIMIT.get(dim, 30_000):
            method = "direct"
        else:
            method = "amg" if pyamg_available() else ("petsc" if petsc_available() else "direct")
    from .linsolve import PARDISO_MIN
    if method in ("superlu", "pardiso") or (method == "direct" and len(free) >= PARDISO_MIN and _pardiso()):
        from .linsolve import LinearSolver
        ls = LinearSolver("superlu" if method == "superlu" else "pardiso", nodes=nodes)
        u = ls.solve(K, F, fixed, values)
        info["method"] = ls.used
        return u
    info["method"] = method
    B = None
    if method in ("amg", "petsc") and nodes is not None and nodes.size == n:
        B = rigid_body_modes(nodes)[free]
    maxiter = max(1000, len(free) // 10)
    if method == "direct":
        # SuperLU with its default COLAMD ordering. Minimum degree on K + K^T gives less fill-in
        # but its ordering time is erratic on unstructured meshes (up to 50x slower), so it is not used.
        u[free] = spla.spsolve(Kff.tocsc(), rhs)
    elif method == "cg":
        d = Kff.diagonal()
        M = sp.diags(1.0 / d)
        it = []
        sol, flag = spla.cg(Kff, rhs, M=M, rtol=rtol, maxiter=20 * len(free), callback=lambda xk: it.append(1))
        info["iterations"] = len(it)
        if flag != 0:
            raise RuntimeError(f"CG did not converge (info={flag})")
        u[free] = sol
    elif method == "amg":
        if not pyamg_available():
            raise RuntimeError("method 'amg' needs pyamg: pip install pyamg (or osop[amg])")
        u[free] = _amg_cg(Kff.tocsr(), rhs, B, rtol, maxiter, info)
    else:
        if not petsc_available():
            raise RuntimeError("method 'petsc' needs petsc4py")
        u[free] = _petsc_solve(Kff, rhs, B, rtol, maxiter, info)
    return u


def solve(mesh: Mesh, material: Material, loadcase: LoadCase, scale: np.ndarray | None = None,
          assembler: Assembler | None = None, method: str = "direct", rtol: float = 1e-10) -> FEResult:
    """Solve K u = F for one load case. `scale` multiplies element stiffness (e.g. SIMP)."""
    t0 = time.perf_counter()
    asm = assembler or Assembler(mesh, material)
    K = asm.K(scale)
    F = assemble_loads(mesh, loadcase, material.thickness)
    fixed, vals = dirichlet_dofs(mesh, loadcase.bcs)
    if len(fixed) == 0:
        raise ValueError("no Dirichlet boundary conditions: system is singular")
    t1 = time.perf_counter()
    info = {}
    u = solve_system(K, F, fixed, vals, method, nodes=mesh.nodes, rtol=rtol, info=info)
    t2 = time.perf_counter()
    R = K @ u - F
    reactions = np.zeros_like(R)
    reactions[fixed] = R[fixed]
    return FEResult(
        mesh=mesh, u=u, F=F, reactions=reactions, compliance=float(F @ u),
        stats={"n_dofs": int(mesh.n_dofs), "n_free": int(mesh.n_dofs - len(fixed)),
               "t_assemble": t1 - t0, "t_solve": t2 - t1, "solver": info},
    )
