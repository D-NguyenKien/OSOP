# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Distributed stiffness assembly and solve with PETSc and MPI.

Run OSOP under MPI, for example ``mpiexec -n 8 python -m osop.cli run project.json`` with
``"solver": {"method": "petsc"}``. Rank 0 runs OSOP as usual (geometry, mesh, optimizer,
filter, adaptive mesh, output); the other ranks wait in :func:`serve` and take part in every
linear solve:

* **set-up, once per mesh and set of supports.** Rank 0 orders the elements along a
  space-filling (Morton) curve, cuts them into one contiguous block per rank and numbers the
  nodes so that every rank owns the rows of the nodes of its elements. Each rank receives the
  element matrices of its block, its nodes' coordinates and the supported DOF, and creates the
  distributed matrix with a COO preallocation;
* **assembly, every iteration.** Rank 0 sends each rank the scale factors (densities) of its
  elements; the ranks form their element contributions and PETSc adds them into the
  distributed matrix (``MatSetValuesCOO``). Only one number per element travels;
* **solve.** PETSc CG preconditioned by GAMG (smoothed aggregation, rigid body modes as
  near-null space) or hypre BoomerAMG, in parallel; the preconditioner is reused across
  iterations and rebuilt when the CG iteration count grows (as in :mod:`.linsolve`).

Limits: rank 0 keeps the mesh, the design variables, the filter and all element matrices
(and also assembles a serial copy of the matrix that the response code uses), so the
model size is bounded by the memory of the first node. The sensitivity analysis, filter and
optimizer update are serial. A fully distributed code (TopOpt_in_PETSc, Aage et al. 2015)
removes these limits; see the technical report.
"""
from __future__ import annotations

import atexit

import numpy as np

_TAG = 77


def comm():
    from mpi4py import MPI
    return MPI.COMM_WORLD


_MPI_ENV = ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE", "MPI_LOCALNRANKS", "SLURM_NTASKS")


def launched_by_mpi() -> bool:
    """Whether this process was started by mpiexec / srun (checked without importing mpi4py,
    which would initialise MPI in every OSOP process)."""
    import os
    return any(int(os.environ.get(v, "1") or 1) > 1 for v in _MPI_ENV)


def mpi_size() -> int:
    """Number of MPI ranks (1 without MPI or mpi4py)."""
    if not launched_by_mpi():
        return 1
    try:
        return comm().Get_size()
    except Exception:  # noqa: BLE001 - mpi4py missing or MPI not initialised
        return 1


def mpi_rank() -> int:
    if not launched_by_mpi():
        return 0
    try:
        return comm().Get_rank()
    except Exception:  # noqa: BLE001
        return 0


def init():
    """Initialise PETSc on every rank at the same point. PetscInitialize is collective: all
    ranks must call it before any other collective call, so OSOP calls this at start-up when it
    runs under MPI (rank 0 and the workers alike)."""
    from petsc4py import PETSc  # noqa: F401
    comm().Barrier()
    # registered after petsc4py's own exit handler, so it runs first (atexit is LIFO): the
    # workers must be released before PETSc and MPI are finalised
    if mpi_rank() == 0 and not _REGISTERED[0]:
        atexit.register(stop_workers)
        _REGISTERED[0] = True


def morton_order(points: np.ndarray, bits: int = 10) -> np.ndarray:
    """Indices that sort `points` along a Z-order (Morton) curve: neighbours in space stay
    close in the order, so contiguous blocks are compact parts of the domain."""
    p = np.asarray(points, float)
    lo, hi = p.min(axis=0), p.max(axis=0)
    q = ((p - lo) / np.maximum(hi - lo, 1e-300) * (2 ** bits - 1)).astype(np.int64)
    code = np.zeros(len(p), np.int64)
    for b in range(bits):
        for d in range(p.shape[1]):
            code |= ((q[:, d] >> b) & 1) << (b * p.shape[1] + d)
    return np.argsort(code, kind="stable")


def partition(mesh_nodes: np.ndarray, elements: np.ndarray, n_parts: int):
    """Element blocks and a node numbering with contiguous ownership.

    Returns (element order, element block starts, node permutation new->old, node counts per
    part, old->new node map). A node belongs to the lowest part that has an element on it."""
    cent = mesh_nodes[elements].mean(axis=1)
    order = morton_order(cent)
    ne = len(order)
    starts = np.linspace(0, ne, n_parts + 1).round().astype(int)
    owner = np.full(len(mesh_nodes), n_parts, int)
    part_of = np.empty(ne, int)
    for r in range(n_parts):
        part_of[order[starts[r]:starts[r + 1]]] = r
    np.minimum.at(owner, elements.ravel(), np.repeat(part_of, elements.shape[1]))
    owner[owner == n_parts] = 0                         # nodes without elements
    # new numbering: by owner, then by first appearance in the element order
    first = np.full(len(mesh_nodes), np.iinfo(np.int64).max, np.int64)
    pos = np.repeat(np.arange(ne), elements.shape[1])
    np.minimum.at(first, elements[order].ravel(), pos)
    perm = np.lexsort((first, owner))                   # new -> old
    inv = np.empty_like(perm)
    inv[perm] = np.arange(len(perm))
    counts = np.bincount(owner, minlength=n_parts)
    return order, starts, perm, counts, inv


# ----------------------------------------------------------------------------- the ranks
class _Local:
    """State of one rank for one (mesh, supports) set-up."""

    def __init__(self, PETSc, cm, n_local, rows, cols, Ke, coords_local, fixed_global, dim, pc, rtol, maxiter):
        self.PETSc, self.Ke, self.dim, self.pc_type = PETSc, Ke, dim, pc
        A = PETSc.Mat().create(comm=cm)
        A.setSizes(((n_local, None), (n_local, None)))
        A.setType(PETSc.Mat.Type.AIJ)
        A.setPreallocationCOO(rows.astype(PETSc.IntType), cols.astype(PETSc.IntType))
        A.setOption(PETSc.Mat.Option.SYMMETRIC, True)
        A.setOption(PETSc.Mat.Option.SPD, True)
        self.A = A
        self.fixed = PETSc.IS().createGeneral(fixed_global.astype(PETSc.IntType), comm=cm)
        # rigid body modes of the owned nodes as near-null space (GAMG)
        self.B = None
        if pc == "gamg":
            from .solver import rigid_body_modes
            Bl = rigid_body_modes(coords_local)
            vecs = []
            for k in range(Bl.shape[1]):
                v = A.createVecLeft()
                v.setArray(Bl[:, k])
                vecs.append(v)
            # orthonormalise across ranks (GAMG wants an orthonormal basis)
            for i, v in enumerate(vecs):
                for w in vecs[:i]:
                    v.axpy(-v.dot(w), w)
                v.scale(1.0 / max(v.norm(), 1e-300))
            self.B = PETSc.NullSpace().create(vectors=vecs, comm=cm)
        self.ksp = PETSc.KSP().create(comm=cm)
        self.ksp.setType("cg")
        p = self.ksp.getPC()
        p.setType(pc)
        if pc == "hypre":
            p.setHYPREType("boomeramg")
        else:
            # keep the aggregates and prolongators of the first set-up; the coarse operators
            # and the smoothers (with their eigenvalue estimates) are recomputed for every
            # new matrix, which keeps the preconditioner positive definite as densities change
            p.setGAMGType("agg")
            opts = PETSc.Options()
            self.prefix = f"osop{id(self)}_"
            opts[self.prefix + "pc_gamg_reuse_interpolation"] = True
            # symmetric SOR smoothing: robust for the 1e9 stiffness contrast of SIMP designs
            # (Chebyshev smoothing with eigenvalue estimates gave an indefinite preconditioner)
            opts[self.prefix + "mg_levels_ksp_type"] = "richardson"
            opts[self.prefix + "mg_levels_pc_type"] = "sor"
            opts[self.prefix + "mg_levels_ksp_max_it"] = 1
            self.ksp.setOptionsPrefix(self.prefix)
        self.ksp.setTolerances(rtol=rtol, max_it=maxiter)
        self.ksp.setInitialGuessNonzero(True)
        self.ksp.setFromOptions()
        self.rebuild = True
        self.base_its = None
        self.x = A.createVecRight()

    def assemble(self, scale_local):
        vals = (self.Ke * scale_local[:, None, None]).ravel()
        self.A.setValuesCOO(vals, addv=self.PETSc.InsertMode.INSERT_VALUES)
        self.A.zeroRowsColumns(self.fixed, diag=1.0)
        if self.B is not None:
            self.A.setNearNullSpace(self.B)
        if self.rebuild:
            self.ksp.getPC().reset()                  # new aggregates and prolongators
            self.ksp.getPC().setType(self.pc_type)
        self.ksp.setOperators(self.A)
        self.rebuild = False

    def solve(self, b_local, x0_local):
        b = self.A.createVecLeft()
        b.setArray(b_local)
        self.x.setArray(x0_local)
        self.ksp.solve(b, self.x)
        its = int(self.ksp.getIterationNumber())
        reason = int(self.ksp.getConvergedReason())
        return self.x.getArray().copy(), its, reason


def _scatter(cm, data_parts, root=0):
    return cm.scatter(data_parts, root=root)


def _dispatch(cm, PETSc, states, msg, payload):
    """Executes one command on this rank (rank 0 included). Returns the rank's result."""
    op = msg[0]
    if op == "setup":
        key, dim, pc, rtol, maxiter = msg[1:]
        n_local, rows, cols, Ke, coords, fixed = payload
        states[key] = _Local(PETSc, cm, n_local, rows, cols, Ke, coords, fixed, dim, pc, rtol, maxiter)
        return None
    if op == "assemble":
        states[msg[1]].assemble(payload)
        return None
    if op == "rebuild":
        states[msg[1]].rebuild = True
        return None
    if op == "solve":
        b, x0 = payload
        return states[msg[1]].solve(b, x0)
    if op == "free":
        st = states.pop(msg[1], None)
        if st is not None:
            st.ksp.destroy()
            st.A.destroy()
        return None
    raise ValueError(op)


def serve():
    """Worker loop of ranks > 0: execute the commands of rank 0 until it sends 'stop'."""
    from petsc4py import PETSc
    cm = comm()
    states = {}
    while True:
        msg = cm.bcast(None, root=0)
        if msg[0] == "stop":
            for key in list(states):
                _dispatch(cm, PETSc, states, ("free", key), None)
            break
        payload = cm.scatter(None, root=0) if msg[0] in ("setup", "assemble", "solve") else None
        res = _dispatch(cm, PETSc, states, msg, payload)
        if msg[0] == "solve":
            cm.gather(res, root=0)


_STOPPED = [False]
_REGISTERED = [False]


_LIVE = []


def stop_workers():
    """Free the distributed objects on all ranks (collectively, in the same order) and end
    the worker loops. Registered with atexit on rank 0."""
    if mpi_size() > 1 and mpi_rank() == 0 and not _STOPPED[0]:
        for s in list(_LIVE):
            s.free()
        _STOPPED[0] = True
        comm().bcast(("stop",), root=0)


class MPISolver:
    """Rank-0 side of the distributed solve for one Assembler and one set of supported DOF.
    Matrices are passed as the per-element scale factors of the Assembler."""

    _next_key = [0]

    def __init__(self, asm, fixed, pc: str = "gamg", rtol: float = 1e-8, rebuild_factor: float = 1.6):
        from petsc4py import PETSc
        self.PETSc, self.cm = PETSc, comm()
        self.size = self.cm.Get_size()
        self.asm, self.pc, self.rtol, self.rebuild_factor = asm, pc, rtol, rebuild_factor
        self.states = {}
        mesh = asm.mesh
        d = mesh.dim if mesh.etype != "bar2" else mesh.nodes.shape[1]
        self.dim = d
        order, starts, perm, counts, inv = partition(mesh.nodes, mesh.elements, self.size)
        self.order, self.starts, self.perm, self.counts = order, starts, perm, counts
        # DOF maps: new dof = new node * d + component
        self.dof_new = (inv[:, None] * d + np.arange(d)).ravel()          # old dof -> new dof
        self.dof_offsets = np.concatenate([[0], np.cumsum(counts * d)])
        fixed = np.asarray(fixed)
        fixed_new = np.sort(self.dof_new[fixed])
        nd = asm.edofs.shape[1]
        parts = []
        for r in range(self.size):
            els = order[starts[r]:starts[r + 1]]
            ed = self.dof_new[asm.edofs[els]]
            rows = np.repeat(ed, nd, axis=1).ravel()
            cols = np.tile(ed, (1, nd)).ravel()
            lo, hi = self.dof_offsets[r], self.dof_offsets[r + 1]
            nodes_r = perm[lo // d:hi // d]
            f_r = fixed_new[(fixed_new >= lo) & (fixed_new < hi)]
            parts.append((int(hi - lo), rows, cols, asm.Ke0[els], mesh.nodes[nodes_r], f_r))
        self.key = MPISolver._next_key[0]
        MPISolver._next_key[0] += 1
        maxiter = max(1000, mesh.n_dofs // 10)
        self._call(("setup", self.key, d, pc, rtol, maxiter), parts)
        self.fixed = fixed
        self.base_its = None
        self.x0 = {}
        self.stats = {"setups": 1, "iterations": 0, "ranks": self.size}
        self._scale = None
        _LIVE.append(self)

    def _call(self, msg, parts):
        self.cm.bcast(msg, root=0)
        mine = self.cm.scatter(parts, root=0) if parts is not None else None
        res = _dispatch(self.cm, self.PETSc, self.states, msg, mine)
        if msg[0] == "solve":
            return self.cm.gather(res, root=0)
        return res

    def assemble(self, scale):
        scale = np.ones(len(self.order)) if scale is None else np.asarray(scale, float)
        if self._scale is not None and self._scale is scale:
            return
        parts = [scale[self.order[self.starts[r]:self.starts[r + 1]]] for r in range(self.size)]
        self._call(("assemble", self.key), parts)
        self._scale = scale

    def solve(self, rhs_full, slot=None):
        """Solution of the assembled system for a full-length right-hand side, with zero
        values at the supported DOF."""
        n = len(rhs_full)
        b = np.zeros(n)
        b[self.dof_new] = rhs_full
        b[self.dof_new[self.fixed]] = 0.0
        x0 = self.x0.get(slot, np.zeros(n)) if slot is not None else np.zeros(n)
        o = self.dof_offsets
        parts = [(b[o[r]:o[r + 1]], x0[o[r]:o[r + 1]]) for r in range(self.size)]
        res = self._call(("solve", self.key), parts)
        x = np.concatenate([r[0] for r in res])
        its, reason = res[0][1], res[0][2]
        self.stats["iterations"] += its
        if reason <= 0:
            self._call(("rebuild", self.key), None)
            raise RuntimeError(f"distributed PETSc CG did not converge (reason {reason})")
        if self.base_its is None:
            self.base_its = max(its, 1)
        elif its > self.rebuild_factor * self.base_its + 5:
            self._call(("rebuild", self.key), None)
            self.base_its = None
            self.stats["setups"] += 1
        if slot is not None:
            self.x0[slot] = x
        return x[self.dof_new]

    def free(self):
        if not _STOPPED[0] and self in _LIVE:
            self._call(("free", self.key), None)
            _LIVE.remove(self)

