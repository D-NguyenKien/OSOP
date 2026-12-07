# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Topology optimisation: SIMP interpolation + density filter (+ optional Heaviside
projection) with the Optimality Criteria (OC) update.

Works on any osop Mesh (structured quad grids, unstructured tri/quad/tet meshes, linear or
quadratic), which is what allows the mesh to change between cycles (adaptive optimisation).

    minimise   c(x) = sum_k w_k F_k^T u_k(x)      (one or several load cases)
    subject to sum(v_e * xphys_e) <= volfrac * sum(v_e),  K(xphys) u = F,  0 <= x <= 1

    x_tilde = W x                                   (density filter)
    xphys   = H_beta(x_tilde)                       (Heaviside projection, optional)
    H_beta(t) = (tanh(beta eta) + tanh(beta (t - eta))) / (tanh(beta eta) + tanh(beta (1 - eta)))

With projection, beta is increased by continuation (doubling every ``beta_interval``
iterations, or earlier when the design has converged for the current beta) up to
``beta_max``, which drives the design towards a crisp 0/1 layout. At ``beta_max`` the move
limit is halved, and convergence is measured on the physical densities or on a stationary
compliance.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

from ..fem.post import element_strain_energy
from ..fem.linsolve import LinearSolver
from ..fem.solver import Assembler, assemble_loads, dirichlet_dofs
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
    projection: bool = False   # Heaviside projection of the filtered densities
    beta: float = 1.0          # initial projection sharpness
    beta_max: float = 32.0     # final projection sharpness
    beta_interval: int = 40    # iterations between beta doublings
    eta: float = 0.5           # projection threshold
    ctol: float = 5e-4         # projection: also converged when the compliance spread over the last
                               # 10 iterations at beta_max is below ctol (relative)
    verbose: bool = False

    def __post_init__(self):
        if self.filter not in ("density", "sensitivity"):
            raise ValueError("filter must be 'density' or 'sensitivity'")
        if self.projection and self.filter != "density":
            raise ValueError("Heaviside projection requires filter='density'")


@dataclass
class TopologyProblem:
    """``loadcase`` is one LoadCase or a list of them; with several load cases the objective
    is the weighted sum of their compliances (``weights``, default 1 each)."""

    mesh: Mesh
    material: Material
    loadcase: LoadCase | list
    passive_solid: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    passive_void: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    weights: list | None = None

    @property
    def loadcases(self) -> list:
        return list(self.loadcase) if isinstance(self.loadcase, (list, tuple)) else [self.loadcase]


class LoadStates:
    """Assembled load vectors and boundary conditions of all load cases of a problem."""

    def __init__(self, problem: TopologyProblem):
        mesh, mat = problem.mesh, problem.material
        lcs = problem.loadcases
        w = np.ones(len(lcs)) if problem.weights is None else np.asarray(problem.weights, float)
        if len(w) != len(lcs):
            raise ValueError("one weight per load case is required")
        self.cases = [(float(wk), assemble_loads(mesh, lc, mat.thickness), *dirichlet_dofs(mesh, lc.bcs))
                      for wk, lc in zip(w, lcs)]
        # one solver for the whole optimization: keeps factorizations for the adjoint solves
        # of an iteration and the multigrid hierarchy across iterations (see fem.linsolve)
        self.solver = LinearSolver(nodes=mesh.nodes)

    def solve(self, K):
        """Returns (weighted compliance, [u_k])."""
        us = [self.solver.solve(K, F, fixed, vals, slot=k) for k, (_, F, fixed, vals) in enumerate(self.cases)]
        c = sum(w * float(F @ u) for (w, F, _, _), u in zip(self.cases, us))
        return c, us

    def energy(self, Ke0, edofs, us):
        """Weighted element strain energies sum_k w_k u_k,e^T Ke0 u_k,e."""
        return sum(w * element_strain_energy(Ke0, edofs, u) for (w, *_), u in zip(self.cases, us))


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
    H = H + sp.diags(np.full(len(c), float(rmin)))  # diagonal (distance 0 is dropped by sparse_distance_matrix)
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


def heaviside(xt: np.ndarray, beta: float, eta: float = 0.5):
    """Smooth Heaviside projection (Wang, Lazarov & Sigmund 2011) and its derivative."""
    den = np.tanh(beta * eta) + np.tanh(beta * (1.0 - eta))
    th = np.tanh(beta * (xt - eta))
    return (np.tanh(beta * eta) + th) / den, beta * (1.0 - th**2) / den


class DensityMap:
    """Design variables x -> physical densities xphys (filter, projection, passive sets)
    and the chain rule back to x."""

    def __init__(self, mesh: Mesh, opts: SIMPOptions, solid, void):
        self.opts = opts
        self.W = filter_matrix(mesh, opts.rmin)
        self.solid, self.void = np.asarray(solid, int), np.asarray(void, int)
        self.beta = opts.beta if opts.projection else None

    def physical(self, x: np.ndarray):
        """Returns (xphys, dxphys/dx_tilde)."""
        if self.opts.filter == "density":
            xt = self.W @ x
        else:
            xt = x.copy()
        if self.beta is not None:
            xp, dp = heaviside(xt, self.beta, self.opts.eta)
        else:
            xp, dp = xt, np.ones_like(xt)
        xp[self.solid], xp[self.void] = 1.0, 0.0
        dp[self.solid] = dp[self.void] = 0.0
        return xp, dp

    def backprop(self, g_phys: np.ndarray, dp: np.ndarray) -> np.ndarray:
        """Gradient w.r.t. x of a function whose gradient w.r.t. xphys is g_phys."""
        return self.W.T @ (g_phys * dp)


def run_simp(problem: TopologyProblem, opts: SIMPOptions, x0: np.ndarray | None = None,
             callback=None) -> TopologyResult:
    t0 = time.perf_counter()
    mesh, mat = problem.mesh, problem.material
    ne = mesh.n_elements
    v = mesh.measures()
    Vtot = v.sum()
    asm = Assembler(mesh, mat)
    loads = LoadStates(problem)
    dmap = DensityMap(mesh, opts, problem.passive_solid, problem.passive_void)
    solid, void = dmap.solid, dmap.void
    fixed_mask = np.zeros(ne, bool)
    fixed_mask[solid] = fixed_mask[void] = True

    def volume_of(x):
        return float(v @ dmap.physical(x)[0])

    target = opts.volfrac * Vtot
    if x0 is None:
        x = np.full(ne, opts.volfrac)
    else:
        x = np.clip(np.asarray(x0, float).copy(), 0, 1)
    x[solid], x[void] = 1.0, 0.0

    history, converged = [], False
    p, Emin = opts.penal, opts.Emin
    since_beta = 0
    move = opts.move
    for it in range(1, opts.max_iter + 1):
        xp, dp = dmap.physical(x)
        scale = Emin + xp**p * (1 - Emin)
        c, us = loads.solve(asm.K(scale))
        ce = loads.energy(asm.Ke0, asm.edofs, us)
        dc_p = -p * xp ** (p - 1) * (1 - Emin) * ce
        dc_p[fixed_mask] = 0.0
        if opts.filter == "density":
            dc = dmap.backprop(dc_p, dp)
            dv = dmap.backprop(v, dp)
        else:  # classic sensitivity filter
            dc = (dmap.W @ (x * dc_p)) / np.maximum(1e-3, x)
            dv = v.copy()
        xn = oc_update(x, dc, np.maximum(dv, 1e-30), volume_of, target, move, fixed_mask)
        if dmap.beta is None:
            change = float(np.abs(xn - x).max())
        else:  # with projection, variables in solid/void regions (H' ~ 0) may drift without
            # changing the design: measure convergence on the physical densities
            change = float(np.abs(dmap.physical(xn)[0] - xp).max())
        x = xn
        rec = {"iter": it, "compliance": c, "volume_fraction": volume_of(x) / Vtot, "change": change}
        if dmap.beta is not None:
            rec["beta"] = dmap.beta
        history.append(rec)
        if opts.verbose:
            print(f"it {it:4d}  c={c:.6g}  vol={rec['volume_fraction']:.4f}  ch={change:.4f}"
                  + (f"  beta={dmap.beta:g}" if dmap.beta is not None else ""))
        if callback:
            callback(rec, x)
        since_beta += 1
        final_beta = dmap.beta is None or dmap.beta >= opts.beta_max
        if final_beta and dmap.beta is not None and since_beta >= 10:
            last = np.array([h["compliance"] for h in history[-10:]])
            if (last.max() - last.min()) / last.mean() < opts.ctol:  # stationary objective
                converged = True
                break
        if change < opts.tol and final_beta:
            converged = True
            break
        if not final_beta and (since_beta >= opts.beta_interval or change < opts.tol):
            dmap.beta = min(2.0 * dmap.beta, opts.beta_max)  # continuation step
            since_beta = 0
            if dmap.beta >= opts.beta_max:
                move = 0.5 * opts.move  # damp oscillations of boundary elements at sharp projection
    xp, _ = dmap.physical(x)
    scale = Emin + xp**p * (1 - Emin)
    c, us = loads.solve(asm.K(scale))
    return TopologyResult(mesh=mesh, x=x, xphys=xp, u=us[0], compliance=c,
                          volume_fraction=float(v @ xp / Vtot), history=history,
                          converged=converged, runtime_s=time.perf_counter() - t0)


def compliance_and_gradient(problem: TopologyProblem, opts: SIMPOptions, x: np.ndarray,
                            beta: float | None = None):
    """Compliance and its gradient w.r.t. design variables x (for verification).

    With opts.projection, the projection sharpness is `beta` (default opts.beta).
    """
    mesh, mat = problem.mesh, problem.material
    asm = Assembler(mesh, mat)
    loads = LoadStates(problem)
    dmap = DensityMap(mesh, opts, problem.passive_solid, problem.passive_void)
    if opts.projection and beta is not None:
        dmap.beta = beta
    xp, dp = dmap.physical(x)
    scale = opts.Emin + xp**opts.penal * (1 - opts.Emin)
    c, us = loads.solve(asm.K(scale))
    ce = loads.energy(asm.Ke0, asm.edofs, us)
    dc_p = -opts.penal * xp ** (opts.penal - 1) * (1 - opts.Emin) * ce
    return c, dmap.backprop(dc_p, dp)
