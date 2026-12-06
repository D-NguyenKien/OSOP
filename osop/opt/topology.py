# Copyright (c) 2026 Dr. D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Topology optimisation: SIMP interpolation + density filter + Optimality Criteria (OC).

Works on any osop Mesh (structured quad grids, unstructured tri/quad/tet meshes),
which is what allows the mesh to change between cycles (adaptive optimisation).

    minimise   c(x) = F^T u(x)
    subject to sum(v_e * xphys_e) <= volfrac * sum(v_e),  K(xphys) u = F,  0 <= x <= 1
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

from ..fem.post import element_strain_energy
from ..fem.solver import Assembler, assemble_loads, dirichlet_dofs, solve_system
from ..model import LoadCase, Material, Mesh


@dataclass
class SIMPOptions:
    volfrac: float = 0.5
    penal: float = 3.0
    rmin: float = 1.5          # filter radius (length units)
    move: float = 0.2
    max_iter: int = 100
    tol: float = 0.01          # max density change for convergence
    Emin: float = 1e-9         # void stiffness ratio
    filter: str = "density"    # 'density' | 'sensitivity'
    verbose: bool = False


@dataclass
class TopologyProblem:
    mesh: Mesh
    material: Material
    loadcase: LoadCase
    passive_solid: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    passive_void: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))


@dataclass
class TopologyResult:
    mesh: Mesh
    x: np.ndarray
    xphys: np.ndarray
    u: np.ndarray
    compliance: float
    volume_fraction: float
    history: list
    converged: bool
    runtime_s: float

    @property
    def grayness(self) -> float:
        v = self.mesh.measures()
        return float((4 * self.xphys * (1 - self.xphys) * v).sum() / v.sum())


def filter_matrix(mesh: Mesh, rmin: float) -> sp.csr_matrix:
    """Volume-weighted linear 'hat' filter W, xphys = W x, rows sum to 1."""
    c = mesh.centroids()
    v = mesh.measures()
    tree = cKDTree(c)
    D = tree.sparse_distance_matrix(tree, rmin, output_type="coo_matrix")
    w = rmin - D.data
    H = sp.coo_matrix((w, (D.row, D.col)), shape=(len(c), len(c))).tocsr()
    H = H + sp.diags(np.full(len(c), rmin))  # diagonal (distance 0 is dropped by sparse_distance_matrix)
    H = H @ sp.diags(v)
    rows = np.asarray(H.sum(axis=1)).ravel()
    return (sp.diags(1.0 / rows) @ H).tocsr()


def oc_update(x, dc, dv, volume_of, target, move, fixed_mask):
    """Optimality-criteria update with bisection on the Lagrange multiplier."""
    l1, l2 = 1e-12, 1e12
    dc = np.minimum(dc, -1e-30)
    while (l2 - l1) / (l1 + l2) > 1e-6:
        lm = np.sqrt(l1 * l2)
        xn = np.clip(x * np.sqrt(-dc / (lm * dv)), np.maximum(0.0, x - move), np.minimum(1.0, x + move))
        xn[fixed_mask] = x[fixed_mask]
        if volume_of(xn) > target:
            l1 = lm
        else:
            l2 = lm
    return xn


def run_simp(problem: TopologyProblem, opts: SIMPOptions, x0: np.ndarray | None = None,
             callback=None) -> TopologyResult:
    t0 = time.perf_counter()
    mesh, mat = problem.mesh, problem.material
    ne = mesh.n_elements
    v = mesh.measures()
    Vtot = v.sum()
    asm = Assembler(mesh, mat)
    F = assemble_loads(mesh, problem.loadcase, mat.thickness)
    fixed, vals = dirichlet_dofs(mesh, problem.loadcase.bcs)
    W = filter_matrix(mesh, opts.rmin)
    solid = np.asarray(problem.passive_solid, dtype=int)
    void = np.asarray(problem.passive_void, dtype=int)
    fixed_mask = np.zeros(ne, bool)
    fixed_mask[solid] = fixed_mask[void] = True

    def physical(x):
        xp = W @ x if opts.filter == "density" else x.copy()
        xp[solid], xp[void] = 1.0, 0.0
        return xp

    def volume_of(x):
        return float(v @ physical(x))

    target = opts.volfrac * Vtot
    if x0 is None:
        x = np.full(ne, opts.volfrac)
    else:
        x = np.clip(np.asarray(x0, float).copy(), 0, 1)
    x[solid], x[void] = 1.0, 0.0

    history, converged = [], False
    p, Emin = opts.penal, opts.Emin
    u = np.zeros(mesh.n_dofs)
    for it in range(1, opts.max_iter + 1):
        xp = physical(x)
        scale = Emin + xp**p * (1 - Emin)
        u = solve_system(asm.K(scale), F, fixed, vals)
        ce = element_strain_energy(asm.Ke0, asm.edofs, u)
        c = float(F @ u)
        dc_p = -p * xp ** (p - 1) * (1 - Emin) * ce
        dc_p[fixed_mask] = 0.0
        if opts.filter == "density":
            dc = W.T @ dc_p
            dv = W.T @ v
        else:  # classic sensitivity filter
            dc = (W @ (x * dc_p)) / np.maximum(1e-3, x)
            dv = v.copy()
        dv = np.maximum(dv, 1e-30)
        xn = oc_update(x, dc, dv, volume_of, target, opts.move, fixed_mask)
        change = float(np.abs(xn - x).max())
        x = xn
        rec = {"iter": it, "compliance": c, "volume_fraction": volume_of(x) / Vtot, "change": change}
        history.append(rec)
        if opts.verbose:
            print(f"it {it:4d}  c={c:.6g}  vol={rec['volume_fraction']:.4f}  ch={change:.4f}")
        if callback:
            callback(rec, x)
        if change < opts.tol:
            converged = True
            break
    xp = physical(x)
    scale = Emin + xp**p * (1 - Emin)
    u = solve_system(asm.K(scale), F, fixed, vals)
    return TopologyResult(mesh=mesh, x=x, xphys=xp, u=u, compliance=float(F @ u),
                          volume_fraction=float(v @ xp / Vtot), history=history,
                          converged=converged, runtime_s=time.perf_counter() - t0)


def compliance_and_gradient(problem: TopologyProblem, opts: SIMPOptions, x: np.ndarray):
    """Compliance and its gradient w.r.t. design variables x (for verification)."""
    mesh, mat = problem.mesh, problem.material
    asm = Assembler(mesh, mat)
    F = assemble_loads(mesh, problem.loadcase, mat.thickness)
    fixed, vals = dirichlet_dofs(mesh, problem.loadcase.bcs)
    W = filter_matrix(mesh, opts.rmin)
    xp = W @ x
    scale = opts.Emin + xp**opts.penal * (1 - opts.Emin)
    u = solve_system(asm.K(scale), F, fixed, vals)
    ce = element_strain_energy(asm.Ke0, asm.edofs, u)
    dc_p = -opts.penal * xp ** (opts.penal - 1) * (1 - opts.Emin) * ce
    return float(F @ u), W.T @ dc_p
