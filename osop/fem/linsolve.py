# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Linear solvers for repeated solves with the same sparsity pattern (optimization loops).

An optimization solves K(x) u = f once or more per iteration, with a stiffness matrix whose
values change a little from one iteration to the next and whose sparsity pattern never
changes. :class:`LinearSolver` exploits this:

* the factorization (direct methods) or the multigrid hierarchy (iterative methods) of a
  matrix is kept, so the adjoint solves of the same iteration (stress, buckling, Hessian)
  reuse it instead of factorizing again;
* the algebraic multigrid hierarchy is kept across iterations: the hierarchy of an earlier
  matrix is a good preconditioner for the current one; it is rebuilt only when the number of
  CG iterations has grown by ``rebuild_factor`` over the count right after the last setup;
* CG starts from the solution of the previous iteration (warm start).

Methods: ``superlu`` (SciPy SuperLU), ``pardiso`` (Intel MKL PARDISO, multithreaded, through
pypardiso), ``direct`` (PARDISO if installed, otherwise SuperLU), ``amg`` (CG with
smoothed-aggregation AMG, pyamg), ``petsc`` (PETSc CG with GAMG or hypre BoomerAMG),
``cg`` (Jacobi-preconditioned CG) and ``auto``: a direct solver up to
``AUTO_DIRECT_LIMIT`` free DOF, AMG above.

The method used by the optimizers is set for a block of code with :func:`configure`.
"""
from __future__ import annotations

import contextlib
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

METHODS = ("auto", "direct", "superlu", "pardiso", "amg", "petsc", "cg")
# "petsc" under mpiexec with more than one rank is the distributed solver of fem.mpi_solver
# above these numbers of free DOF, "auto" uses an AMG-preconditioned iterative solver; with
# PARDISO installed the direct solver stays efficient to larger 3D models (measured, see the
# technical report). For one solve, PARDISO's start-up pays off above PARDISO_MIN free DOF;
# in an optimization loop, where its symbolic analysis is reused, above PARDISO_MIN_LOOP.
AUTO_DIRECT_LIMIT = {2: 400_000, 3: 60_000}
AUTO_DIRECT_LIMIT_PARDISO = {2: 2_000_000, 3: 300_000}
PARDISO_MIN = 20_000
PARDISO_MIN_LOOP = 4_000

_DEFAULT = {"method": "auto", "rtol": 1e-8, "pc": "gamg"}


def pardiso_available() -> bool:
    try:
        import pypardiso  # noqa: F401
        return True
    except Exception:
        return False


def pyamg_available() -> bool:
    try:
        import pyamg  # noqa: F401
        return True
    except ImportError:
        return False


def petsc_available() -> bool:
    try:
        from petsc4py import PETSc  # noqa: F401
        return True
    except Exception:
        return False


def petsc_pc_available(pc: str) -> bool:
    """Whether the PETSc build has preconditioner `pc` (hypre needs a PETSc built with it)."""
    if not petsc_available():
        return False
    from petsc4py import PETSc
    p = PETSc.PC().create()
    try:
        p.setType(pc)
        return True
    except PETSc.Error:
        return False
    finally:
        p.destroy()


@contextlib.contextmanager
def configure(method: str | None = None, **opts):
    """Set the linear solver used by the optimizers inside the block, for example
    ``with configure("amg"): run_simp(...)``. Options: ``rtol`` (iterative methods),
    ``pc`` ('gamg' or 'hypre', PETSc only)."""
    old = dict(_DEFAULT)
    _DEFAULT["registry"] = []
    if method is not None:
        if method not in METHODS:
            raise ValueError(f"linear solver must be one of {METHODS}")
        _DEFAULT["method"] = method
    _DEFAULT.update({k: v for k, v in opts.items() if v is not None})
    try:
        yield
    finally:
        _DEFAULT.clear()
        _DEFAULT.update(old)


def current() -> dict:
    return {k: v for k, v in _DEFAULT.items() if k != "registry"}


def report() -> dict:
    """Totals of the solvers created inside the current :func:`configure` block: methods used,
    set-ups (factorizations or multigrid hierarchies), solves, CG iterations and times."""
    reg = _DEFAULT.get("registry", [])
    out = {"requested": _DEFAULT["method"], "methods": sorted({s.used for s in reg if s.used}),
           "setups": 0, "solves": 0, "iterations": 0, "t_setup_s": 0.0, "t_solve_s": 0.0}
    for s in reg:
        st = s.stats
        out["setups"] += st["setups"]
        out["solves"] += st["solves"]
        out["iterations"] += st["iterations"]
        out["t_setup_s"] += st["t_setup"]
        out["t_solve_s"] += st["t_solve"]
        for k in ("fallbacks", "direct_fallbacks", "ranks"):
            if k in st:
                out[k] = max(out.get(k, 0), st[k]) if k == "ranks" else out.get(k, 0) + st[k]
    out["t_setup_s"] = round(out["t_setup_s"], 2)
    out["t_solve_s"] = round(out["t_solve_s"], 2)
    return out


def resolve(method: str, n_free: int, dim: int, loop: bool = False) -> str:
    """The concrete method for 'auto' / 'direct'. Under MPI (more than one rank) 'auto' and
    'petsc' mean the distributed PETSc solver ('petsc-mpi')."""
    if method in ("auto", "petsc"):
        from .mpi_solver import mpi_size
        if mpi_size() > 1 and petsc_available():
            return "petsc-mpi"
    if method == "auto":
        limit = (AUTO_DIRECT_LIMIT_PARDISO if pardiso_available() else AUTO_DIRECT_LIMIT).get(dim, 60_000)
        if n_free <= limit:
            method = "direct"
        elif petsc_available():                  # compiled GAMG: faster than pyamg's Python CG
            method = "petsc"
        elif pyamg_available():
            method = "amg"
        else:
            method = "direct"
    if method == "direct":
        method = "pardiso" if (pardiso_available() and n_free >= (PARDISO_MIN_LOOP if loop else PARDISO_MIN)) \
            else "superlu"
    return method


# ------------------------------------------------------------------------------- back ends
class _SuperLU:
    def __init__(self, A):
        self.lu = spla.splu(A.tocsc())

    def solve(self, b, x0=None):
        return self.lu.solve(b)


_BLAS_LIMITED = []


def _limit_openblas():
    """Run NumPy's OpenBLAS on one thread once PARDISO is used. Idle OpenBLAS threads keep
    spinning after each dense operation and compete with MKL's threads: on 4 cores, a PARDISO
    solve inside an eigenvalue iteration took 0.11 s instead of 0.01 s. The dense operations
    of the optimizers are small, so one OpenBLAS thread costs nothing. Needs threadpoolctl."""
    if _BLAS_LIMITED:
        return
    _BLAS_LIMITED.append(None)
    try:
        from threadpoolctl import ThreadpoolController
        _BLAS_LIMITED[0] = ThreadpoolController().select(internal_api="openblas").limit(limits=1)
    except Exception:
        pass


class _Pardiso:
    """MKL PARDISO for a symmetric positive definite matrix (mtype 2, upper triangle).

    The symbolic analysis (fill-reducing ordering) depends only on the sparsity pattern; it is
    done once and kept, and a new matrix with the same pattern is only factorized numerically
    (PARDISO phase 22). In an optimization loop this makes a factorization 10-30 times faster
    than SuperLU's full factorization."""

    def __init__(self, A=None, upper=None):
        import pypardiso
        _limit_openblas()
        self.ps = pypardiso.PyPardisoSolver(mtype=2)
        self._pattern = None
        self._raw = hasattr(self.ps, "_call_pardiso") and hasattr(self.ps, "set_phase")
        if upper is None and A is not None:
            upper = sp.triu(A, format="csr")
            upper.sort_indices()
        if upper is not None:
            self.factor(upper)

    def factor(self, upper):
        """Numerical factorization of the upper triangle `upper` (canonical CSR)."""
        self.A = upper
        if not self._raw:                                  # public interface only
            self.ps.factorize(upper)
            return
        same = (self._pattern is not None and
                (self._pattern[0] is upper.indptr or (len(self._pattern[0]) == len(upper.indptr) and
                 np.array_equal(self._pattern[0], upper.indptr) and np.array_equal(self._pattern[1], upper.indices))))
        b = np.zeros((upper.shape[0], 1))
        self.ps._check_A(upper)
        self.ps.set_phase(22 if same else 12)              # numerical only / analysis + numerical
        self.ps._call_pardiso(upper, b)
        self._pattern = (upper.indptr, upper.indices)

    def solve(self, b, x0=None):
        b = np.ascontiguousarray(b, dtype=np.float64)
        if not self._raw:
            return self.ps.solve(self.A, b)
        self.ps.set_phase(33)
        x = self.ps._call_pardiso(self.A, b if b.ndim == 2 else b[:, None])
        return x if b.ndim == 2 else x[:, 0]

    def free(self):
        try:
            self.ps.free_memory(everything=True)
        except Exception:
            pass


class _CG:
    """CG with a preconditioner `M` (LinearOperator); counts iterations."""

    def __init__(self, A, M, rtol, maxiter):
        self.A, self.M, self.rtol, self.maxiter = A, M, rtol, maxiter
        self.last_iterations = 0

    def solve(self, b, x0=None):
        it = [0]

        def cb(xk):
            it[0] += 1
        x, flag = spla.cg(self.A, b, x0=x0, M=self.M, rtol=self.rtol, maxiter=self.maxiter, callback=cb)
        self.last_iterations = it[0]
        if flag != 0:
            raise RuntimeError(f"preconditioned CG did not converge in {self.maxiter} iterations")
        return x


def _rigid_modes(nodes, free):
    from .solver import rigid_body_modes
    return rigid_body_modes(nodes)[free]


class _Petsc:
    """PETSc CG with GAMG (rigid body modes as near-null space, symmetric SOR smoothing) or
    hypre BoomerAMG, on one process. The KSP is kept; for a new matrix GAMG reuses its
    aggregates and prolongators and recomputes the coarse operators and smoothers."""

    def __init__(self, pc, rtol, maxiter):
        from petsc4py import PETSc
        self.PETSc, self.pc, self.rtol, self.maxiter = PETSc, pc, rtol, maxiter
        self.ksp = None
        self.last_iterations = 0

    def _create(self):
        PETSc = self.PETSc
        self.ksp = PETSc.KSP().create(comm=PETSc.COMM_SELF)
        self.ksp.setType("cg")
        pc = self.ksp.getPC()
        pc.setType(self.pc)
        if self.pc == "hypre":
            pc.setHYPREType("boomeramg")
        else:
            prefix = f"osopls{id(self)}_"
            o = PETSc.Options()
            o[prefix + "pc_gamg_reuse_interpolation"] = True
            o[prefix + "mg_levels_ksp_type"] = "richardson"
            o[prefix + "mg_levels_pc_type"] = "sor"
            o[prefix + "mg_levels_ksp_max_it"] = 1
            self.ksp.setOptionsPrefix(prefix)
        self.ksp.setTolerances(rtol=self.rtol, max_it=self.maxiter)
        self.ksp.setInitialGuessNonzero(True)
        self.ksp.setFromOptions()

    def set(self, A, B, rebuild):
        PETSc = self.PETSc
        K = A.tocsr()
        M = PETSc.Mat().createAIJ(size=K.shape, csr=(K.indptr.astype(PETSc.IntType),
                                                     K.indices.astype(PETSc.IntType), K.data),
                                  comm=PETSc.COMM_SELF)
        M.setOption(PETSc.Mat.Option.SYMMETRIC, True)
        M.setOption(PETSc.Mat.Option.SPD, True)
        if B is not None and self.pc == "gamg":
            Q, _ = np.linalg.qr(B)
            vecs = []
            for k in range(Q.shape[1]):
                v = M.createVecLeft()
                v.setArray(Q[:, k])
                vecs.append(v)
            self.nullspace = PETSc.NullSpace().create(vectors=vecs, comm=PETSc.COMM_SELF)
        if getattr(self, "nullspace", None) is not None:
            M.setNearNullSpace(self.nullspace)
        if self.ksp is None or rebuild:
            if self.ksp is not None:
                self.ksp.destroy()
            self._create()
        self.ksp.setOperators(M)
        self.M = M

    def solve(self, b, x0=None):
        xb = self.M.createVecLeft()
        xb.setArray(np.ascontiguousarray(b))
        x = self.M.createVecRight()
        x.setArray(np.zeros(len(b)) if x0 is None else np.ascontiguousarray(x0))
        self.ksp.solve(xb, x)
        self.last_iterations = int(self.ksp.getIterationNumber())
        if self.ksp.getConvergedReason() <= 0:
            raise RuntimeError(f"PETSc CG did not converge (reason {self.ksp.getConvergedReason()})")
        return x.getArray().copy()


# ----------------------------------------------------------------------------- the solver
class LinearSolver:
    """Solves K u = F with prescribed values u[fixed] = values, for a sequence of matrices with
    one sparsity pattern. Use one instance per problem (load states, optimizer).

    The factor of the latest matrix is kept, keyed by the matrix object and the set of fixed
    DOF: further solves with the same `K` object (adjoints) reuse it. For ``amg`` and
    ``petsc`` the multigrid hierarchy is kept across matrices and rebuilt when CG needs more
    than ``rebuild_factor`` times the iterations it needed right after the last setup.
    ``stats`` counts setups, solves and iterations."""

    def __init__(self, method: str | None = None, nodes: np.ndarray | None = None, rtol: float | None = None,
                 rebuild_factor: float = 1.6, pc: str | None = None):
        cfg = current()
        self.method = method or cfg["method"]
        if self.method not in METHODS:
            raise ValueError(f"linear solver must be one of {METHODS}")
        self.rtol = float(rtol if rtol is not None else cfg["rtol"])
        self.pc = pc or cfg.get("pc", "gamg")
        self.nodes = nodes
        self.rebuild_factor = rebuild_factor
        self._fact = {}              # fixed key -> (K object id, backend)
        self._amg = {}               # fixed key -> [ml, iterations after setup]
        self._petsc = {}
        self._x0 = {}                # (fixed key, slot) -> previous solution
        self._mpi = {}
        self._sel = {}               # (fixed key, upper) -> entry selection of K[free][:, free]
        self._pardiso = {}           # fixed key -> _Pardiso (keeps the symbolic analysis)
        self.used = None
        self.stats = {"setups": 0, "solves": 0, "iterations": 0, "t_setup": 0.0, "t_solve": 0.0}
        if "registry" in _DEFAULT:
            _DEFAULT["registry"].append(self)

    # -- helpers
    @staticmethod
    def _key(fixed):
        f = np.asarray(fixed)
        return (len(f), hash(f.tobytes()))

    def _extract(self, K, free, key, upper):
        """K[free][:, free] (or its upper triangle) as canonical CSR. The positions of its
        entries in K.data are computed once per sparsity pattern; matrices of one Assembler
        share their index arrays, so later extractions are a single gather."""
        K = K.tocsr()
        ck = (key, upper)
        c = self._sel.get(ck)
        if c is None or not (c[0] is K.indices or (len(c[0]) == len(K.indices) and
                                                   np.array_equal(c[0], K.indices) and
                                                   np.array_equal(c[1], K.indptr))):
            B = sp.csr_matrix((np.arange(1, K.nnz + 1, dtype=float), K.indices, K.indptr), shape=K.shape)
            S = B[free][:, free]
            if upper:
                S = sp.triu(S, format="csr")
            S = S.tocsr()
            S.sort_indices()
            c = (K.indices, K.indptr, S.data.astype(np.int64) - 1, S.indptr, S.indices)
            self._sel[ck] = c
        from .solver import _csr
        return _csr(K.data[c[2]], c[4], c[3], len(free))

    def _backend(self, K, fixed):
        key = self._key(fixed)
        hit = self._fact.get(key)
        if hit is not None and hit[0] is K:
            return key, hit[1], hit[2]
        n = K.shape[0]
        mask = np.ones(n, bool)
        mask[fixed] = False
        free = np.flatnonzero(mask)
        dim = self.nodes.shape[1] if self.nodes is not None else 3
        m = resolve(self.method, len(free), dim, loop=True)
        self.used = m
        t0 = time.perf_counter()
        Kff = self._extract(K, free, key, upper=(m == "pardiso"))
        maxiter = max(1000, len(free) // 10)
        if m == "superlu":
            be = _SuperLU(Kff)
            self.stats["setups"] += 1
        elif m == "pardiso":
            # Kff is the upper triangle here; one PARDISO object per set of supports keeps the
            # symbolic analysis of the pattern
            be = self._pardiso.get(key)
            if be is None:
                be = self._pardiso[key] = _Pardiso()
            be.factor(Kff)
            self.stats["setups"] += 1
        elif m == "cg":
            be = _CG(Kff, sp.diags(1.0 / Kff.diagonal()), self.rtol, 20 * len(free))
        elif m == "amg":
            import pyamg
            st = self._amg.get(key)
            if st is None or st[2] is None or st[3]:
                B = _rigid_modes(self.nodes, free) if self.nodes is not None else None
                ml = pyamg.smoothed_aggregation_solver(Kff, B=B, strength=("symmetric", {"theta": 0.0}),
                                                       smooth=("jacobi", {"omega": 4.0 / 3.0}), max_coarse=500)
                st = [ml, None, ml.aspreconditioner(cycle="V"), False]
                self._amg[key] = st
                self.stats["setups"] += 1
            be = _CG(Kff, st[2], self.rtol, maxiter)
        else:  # petsc
            pb = self._petsc.get(key)
            if pb is None:
                pb = [_Petsc(self.pc, self.rtol, maxiter), None, True]
                self._petsc[key] = pb
            B = _rigid_modes(self.nodes, free) if (self.nodes is not None and pb[2]) else None
            pb[0].set(Kff, B, rebuild=pb[2])
            if pb[2]:
                self.stats["setups"] += 1
                pb[1] = None
            pb[2] = False
            be = pb[0]
        self.stats["t_setup"] += time.perf_counter() - t0
        self._fact[key] = (K, (free, Kff), be)
        return key, (free, Kff), be

    def _after_iterative(self, key, be):
        """Track CG iterations and schedule a rebuild of the hierarchy when they grow."""
        it = be.last_iterations
        self.stats["iterations"] += it
        store = self._amg if self.used == "amg" else self._petsc
        st = store.get(key)
        if st is None:
            return
        if st[1] is None:
            st[1] = max(it, 1)
        elif it > self.rebuild_factor * st[1] + 5:
            if self.used == "amg":
                st[3] = True
            else:
                st[2] = True

    def solve(self, K: sp.spmatrix, F: np.ndarray, fixed: np.ndarray, values: np.ndarray | None = None,
              slot=None) -> np.ndarray:
        """Solution with u[fixed] = values. `slot` names a right-hand side that recurs from
        one matrix to the next (a load case): its previous solution starts CG."""
        values = np.zeros(len(fixed)) if values is None else np.asarray(values, float)
        if getattr(K, "_osop_asm", None) is not None and self._mpi_wanted(K, fixed):
            return self._solve_mpi(K, F, fixed, values, slot)
        key, (free, _), be = self._backend(K, fixed)
        n = K.shape[0]
        u = np.zeros(n)
        u[fixed] = values
        rhs = F[free]
        if np.any(values):
            rhs = rhs - K[free][:, fixed] @ values
        x0 = self._x0.get((key, slot)) if slot is not None else None
        t0 = time.perf_counter()
        try:
            x = be.solve(rhs, x0)
        except RuntimeError:
            # an iterative solve failed: rebuild the hierarchy for this matrix and try once
            # more; if that fails too, use a direct factorization for this matrix
            if not isinstance(be, (_CG, _Petsc)):
                raise
            self.stats["fallbacks"] = self.stats.get("fallbacks", 0) + 1
            x = self._retry(K, fixed, key, rhs)
        self.stats["t_solve"] += time.perf_counter() - t0
        self.stats["solves"] += 1
        if isinstance(be, (_CG, _Petsc)) and self.used in ("amg", "petsc"):
            self._after_iterative(key, be)
        elif isinstance(be, _CG):
            self.stats["iterations"] += be.last_iterations
        if slot is not None:
            self._x0[(key, slot)] = x
        u[free] = x
        return u

    # -- distributed (MPI) path
    def _mpi_wanted(self, K, fixed):
        dim = self.nodes.shape[1] if self.nodes is not None else 3
        return resolve(self.method, K.shape[0] - len(fixed), dim) == "petsc-mpi"

    def _solve_mpi(self, K, F, fixed, values, slot):
        from .mpi_solver import MPISolver
        self.used = "petsc-mpi"
        key = self._key(fixed)
        ms = self._mpi.get(key)
        t0 = time.perf_counter()
        if ms is None or ms.asm is not K._osop_asm:
            ms = MPISolver(K._osop_asm, fixed, pc=self.pc, rtol=self.rtol, rebuild_factor=self.rebuild_factor)
            self._mpi[key] = ms
            self.stats["setups"] += 1
        ms.assemble(K._osop_scale)
        self.stats["t_setup"] += time.perf_counter() - t0
        rhs = np.array(F, float)
        if np.any(values):
            rhs = rhs - K[:, fixed] @ values
        t0 = time.perf_counter()
        it0 = ms.stats["iterations"]
        try:
            u = ms.solve(rhs, slot)
        except RuntimeError:
            self.stats["fallbacks"] = self.stats.get("fallbacks", 0) + 1
            ms._scale = None                       # re-assemble with a fresh preconditioner
            ms.assemble(K._osop_scale)
            try:
                u = ms.solve(rhs, None)
            except RuntimeError:
                self.stats["direct_fallbacks"] = self.stats.get("direct_fallbacks", 0) + 1
                d = LinearSolver("direct", nodes=self.nodes)
                return d.solve(K, F, fixed, values)
        self.stats["iterations"] += ms.stats["iterations"] - it0
        self.stats["t_solve"] += time.perf_counter() - t0
        self.stats["solves"] += 1
        self.stats["ranks"] = ms.size
        u[fixed] = values
        return u

    def _retry(self, K, fixed, key, rhs):
        if key in self._amg:
            self._amg[key][3] = True
        if key in self._petsc:
            self._petsc[key][2] = True
        self._fact.pop(key, None)
        _, (_, Kff), be = self._backend(K, fixed)
        try:
            return be.solve(rhs, None)
        except RuntimeError:
            d = _Pardiso(Kff) if pardiso_available() else _SuperLU(Kff)
            self._fact[key] = (K, self._fact[key][1], d)
            self.stats["direct_fallbacks"] = self.stats.get("direct_fallbacks", 0) + 1
            return d.solve(rhs)

    def solve_free(self, K, B, fixed):
        """Solve K_ff Z = B for the free DOF, B of shape (n_free, k) with dense columns. Many
        columns (exact Hessian) use a direct factor even when the method is iterative."""
        _, (_, Kff), be = self._backend(K, fixed)
        B = np.asarray(B)
        if not isinstance(be, (_SuperLU, _Pardiso)):
            if B.ndim == 2 and B.shape[1] > 4:
                be = _Pardiso(Kff) if pardiso_available() else _SuperLU(Kff)
            else:
                cols = [be.solve(B[:, j]) for j in range(B.shape[1])]
                self.stats["solves"] += B.shape[1]
                return np.column_stack(cols) if cols else np.zeros_like(B)
        self.stats["solves"] += 1
        return be.solve(B)

    def summary(self) -> dict:
        s = dict(self.stats)
        s["method"] = self.used or self.method
        s["t_setup"] = round(s["t_setup"], 3)
        s["t_solve"] = round(s["t_solve"], 3)
        return s
