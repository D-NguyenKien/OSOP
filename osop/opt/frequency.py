# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Topology optimization for the fundamental natural frequency (SIMP).

    maximise    lambda_1(xphys) = omega_1^2,   K(xphys) phi = lambda M(xphys) phi
    subject to  sum(v_e xphys_e) <= V*,   0 <= x <= 1,   xphys = H(W x)

Material interpolation (Du & Olhoff 2007): SIMP stiffness E = (Emin + (1 - Emin) x^p) E0 and a
mass that is linear in x except for low densities, where it drops faster, so that weak
low-density regions cannot form artificial local modes:

    rho(x) = x rho0                     for x > 0.1
    rho(x) = (c1 x^6 + c2 x^7) rho0     for x <= 0.1,  c1 = 6e5, c2 = -5e6 (C1-continuous)

Sensitivity of a simple eigenvalue with a mass-normalised mode phi:

    d lambda / d xphys_e = phi_e^T (dE/dx K0_e - lambda drho/dx M0_e) phi_e

When the lowest eigenvalues coalesce (relative gap below ``mode_tol``) the sensitivities of
the coalescing modes are averaged. The design is updated by a damped optimality-criteria
step, x_new = x (B_e / Lambda)^eta with B_e = max(d lambda/dx_e, eps) / (dV/dx_e), with
history-averaged sensitivities, move limits and bisection on Lambda for the volume. As for
compliance problems, a density filter and an optional Heaviside projection with
beta-continuation (osop.opt.topology.DensityMap) are applied. Non-structural point masses
(equipment carried by the structure) can be attached to nodes.

Reference: J. Du, N. Olhoff, "Topological design of freely vibrating continuum structures
for maximum values of simple and multiple eigenfrequencies and frequency gaps", Structural
and Multidisciplinary Optimization 34 (2007) 91-110.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from ..fem.linsolve import LinearSolver
from ..fem.modal import MassAssembler, solve_eigen
from ..fem.post import element_quad
from ..fem.solver import Assembler, dirichlet_dofs
from .topology import DensityMap, SIMPOptions, TopologyProblem

C1, C2 = 6e5, -5e6


@dataclass
class FrequencyOptions:
    volfrac: float = 0.5
    penal: float = 3.0
    rmin: float = 1.5                # filter radius (length units)
    move: float = 0.05               # move limit
    eta_oc: float = 0.3              # damping exponent of the OC update
    max_iter: int = 300
    tol: float = 5e-3                # convergence: max change of the physical densities
    ftol: float = 1e-4               # or relative change of omega_1 over 10 iterations
    Emin: float = 1e-9
    n_modes: int = 4                 # eigenpairs computed per iteration
    mode_tol: float = 0.02           # relative gap below which eigenvalues count as repeated
    projection: bool = False         # Heaviside projection of the filtered densities
    beta: float = 1.0
    beta_max: float = 16.0
    beta_interval: int = 50
    eta: float = 0.5                 # projection threshold
    aggregate: float = 0.0           # > 0: p-mean exponent of a smooth aggregate of the eigenvalues
    drop_tol: float = 0.2            # reject a step that lowers omega_1 by more than this fraction
    verbose: bool = False

    def __post_init__(self):
        if not 0.0 < self.volfrac <= 1.0:
            raise ValueError("volfrac must be in (0, 1]")
        if not 0.0 < self.eta_oc <= 1.0:
            raise ValueError("eta_oc must be in (0, 1]")


@dataclass
class FrequencyResult:
    mesh: object
    x: np.ndarray
    xphys: np.ndarray
    frequencies: np.ndarray          # natural frequencies of the final design (omega / 2 pi)
    modes: np.ndarray
    initial_frequencies: np.ndarray  # of the uniform initial design
    volume_fraction: float
    history: list
    converged: bool
    runtime_s: float

    @property
    def frequency(self) -> float:
        return float(self.frequencies[0])

    @property
    def omega(self) -> float:
        return float(2 * np.pi * self.frequencies[0])

    @property
    def grayness(self) -> float:
        v = self.mesh.measures()
        return float((4 * self.xphys * (1 - self.xphys) * v).sum() / v.sum())


def interpolation(x: np.ndarray, penal: float = 3.0, Emin: float = 1e-9):
    """Stiffness scale, its derivative, mass scale and its derivative (Du & Olhoff 2007)."""
    E = Emin + (1 - Emin) * x**penal
    dE = penal * (1 - Emin) * x ** (penal - 1)
    low = x <= 0.1
    rho = np.where(low, C1 * x**6 + C2 * x**7, x)
    drho = np.where(low, 6 * C1 * x**5 + 7 * C2 * x**6, 1.0)
    return E, dE, rho, drho


def point_mass_matrix(n_dofs: int, dim: int, point_masses) -> sp.dia_matrix:
    """Diagonal non-structural mass matrix; point_masses = [(node indices, mass), ...], each
    mass shared equally by its nodes and acting in every direction."""
    d = np.zeros(n_dofs)
    for nodes, mass in point_masses or []:
        nodes = np.atleast_1d(np.asarray(nodes, int))
        for c in range(dim):
            np.add.at(d, nodes * dim + c, float(mass) / len(nodes))
    return sp.diags(d)


class FrequencyModel:
    """Eigenvalues and their sensitivities with respect to the physical densities."""

    def __init__(self, problem: TopologyProblem, penal: float = 3.0, Emin: float = 1e-9, point_masses=None):
        mesh, mat = problem.mesh, problem.material
        if mat.rho <= 0:
            raise ValueError("frequency optimization needs a positive material density rho")
        self.penal, self.Emin = penal, Emin
        self.asm = Assembler(mesh, mat)
        self.mas = MassAssembler(mesh, mat, self.asm)
        self.fixed, _ = dirichlet_dofs(mesh, problem.loadcases[0].bcs)
        if len(self.fixed) == 0:
            raise ValueError("frequency optimization needs supports (boundary conditions)")
        self.Madd = point_mass_matrix(mesh.n_dofs, mesh.dim, point_masses)
        # the shift-invert eigensolver needs a direct factorization of K (PARDISO if installed)
        self.solver = LinearSolver("direct", nodes=mesh.nodes)
        self._modes = None

    def eigen(self, xp: np.ndarray, n_modes: int):
        E, dE, rho, drho = interpolation(xp, self.penal, self.Emin)
        K = self.asm.K(E)
        prev = self._modes
        r = solve_eigen(K, self.mas.M(rho) + self.Madd, self.fixed, n_modes, solver=self.solver,
                        v0=None if prev is None or prev.shape[0] != K.shape[0] else prev.sum(axis=1))
        self._modes = r.modes                                       # warm start of the next design
        return r, dE, drho

    def sensitivity(self, r, k: int, dE, drho) -> np.ndarray:
        pe = r.modes[self.asm.edofs, k]
        return (dE * element_quad(pe, self.asm.Ke0, pe)
                - r.eigenvalues[k] * drho * element_quad(pe, self.mas.Me0, pe))


def run_frequency(problem: TopologyProblem, opts: FrequencyOptions, point_masses=None,
                  callback=None, x0: np.ndarray | None = None) -> FrequencyResult:
    """Maximise the fundamental natural frequency for a given volume (SIMP, damped OC).

    ``problem.loadcase`` provides the supports (its loads are ignored); the material density
    ``rho`` must be positive. ``point_masses`` = [(node indices, mass), ...]. ``x0`` is an
    optional initial design (one value per element, e.g. transferred from a previous mesh).
    """
    t0 = time.perf_counter()
    mesh = problem.mesh
    ne = mesh.n_elements
    v = mesh.measures()
    Vtot = v.sum()
    model = FrequencyModel(problem, opts.penal, opts.Emin, point_masses)
    dmap = DensityMap(mesh, SIMPOptions(rmin=opts.rmin, projection=opts.projection, beta=opts.beta,
                                        beta_max=opts.beta_max, eta=opts.eta),
                      problem.passive_solid, problem.passive_void)
    fixed_mask = np.zeros(ne, bool)
    fixed_mask[dmap.solid] = fixed_mask[dmap.void] = True
    x = np.full(ne, opts.volfrac) if x0 is None else np.clip(np.asarray(x0, float).copy(), 0.0, 1.0)
    x[dmap.solid], x[dmap.void] = 1.0, 0.0
    target = opts.volfrac * Vtot
    history, converged, dl_old, f_init = [], False, None, None
    since_beta = 0
    move = opts.move
    acc = None                    # best accepted design of the current projection phase: (x, xp, dl, f1)
    n_rejected = 0
    for it in range(1, opts.max_iter + 1):
        xp, dp = dmap.physical(x)
        r, dE, drho = model.eigen(xp, opts.n_modes)
        lam = r.eigenvalues
        if f_init is None:
            f_init = r.frequencies.copy()
        rep = np.flatnonzero(lam <= lam[0] * (1 + opts.mode_tol))      # coalescing modes
        rejected = (acc is not None and since_beta > 0 and move > opts.move / 32
                    and r.frequencies[0] < (1 - opts.drop_tol) * acc[3])
        if rejected:
            # safeguard: omega_1 has dropped well below the best design of this projection phase
            # (a load path was cut, typically while beta is large): go back to that design and
            # continue with half the move limit
            n_rejected += 1
            move *= 0.5
            x, _, dl, _ = acc
            dp = dmap.physical(x)[1]
        else:
            if opts.aggregate > 0:      # smooth lower bound of lambda_1 over the computed modes
                lam_p = lam[lam > 0]
                agg = np.sum(lam_p ** -opts.aggregate) ** (-1.0 / opts.aggregate)
                wk = (agg / lam_p) ** (opts.aggregate + 1)
                dl = sum(wk[k] * model.sensitivity(r, k, dE, drho) for k in range(len(lam_p)) if wk[k] > 1e-6)
            else:
                dl = np.mean([model.sensitivity(r, k, dE, drho) for k in rep], axis=0)
            dl = dmap.backprop(dl, dp)
            if dl_old is not None:
                dl = 0.5 * (dl + dl_old)                                # history averaging
            dl_old = dl
            if acc is None or since_beta == 0 or r.frequencies[0] >= acc[3]:
                acc = (x.copy(), xp, dl, float(r.frequencies[0]))
            move = min(1.25 * move, opts.move)
        dv = np.maximum(dmap.backprop(v, dp), 1e-30)
        B = np.maximum(dl, 1e-3 * np.abs(dl).max()) / dv
        lo, hi = np.maximum(0.0, x - move), np.minimum(1.0, x + move)
        l1, l2 = 1e-30, 1e30
        while (l2 - l1) / (l1 + l2) > 1e-8:                              # bisection on Lambda
            lm = np.sqrt(l1 * l2)
            xn = np.clip(x * (B / lm) ** opts.eta_oc, lo, hi)
            xn[fixed_mask] = x[fixed_mask]
            if v @ dmap.physical(xn)[0] > target:
                l1 = lm
            else:
                l2 = lm
        change = float(np.abs(dmap.physical(xn)[0] - xp).max())
        x = xn
        rec = {"iter": it, "frequency": float(r.frequencies[0]), "omega": float(2 * np.pi * r.frequencies[0]),
               "frequency_2": float(r.frequencies[1]) if len(lam) > 1 else None,
               "multiplicity": int(len(rep)), "volume_fraction": float(v @ xp / Vtot), "change": change,
               "move": move, "rejected": bool(rejected)}
        if dmap.beta is not None:
            rec["beta"] = dmap.beta
        history.append(rec)
        if opts.verbose:
            print(f"it {it:4d}  f1={rec['frequency']:.6g}  f2={rec['frequency_2']:.6g}  ch={change:.4f}")
        if callback:
            callback(rec, x)
        since_beta += 1
        final_beta = dmap.beta is None or dmap.beta >= opts.beta_max
        if final_beta and since_beta >= 10 and not rejected:
            last = np.array([h["frequency"] for h in history[-10:]])
            if change < opts.tol or (last.max() - last.min()) / last.mean() < opts.ftol:
                converged = True
                break
        if not final_beta and since_beta >= opts.beta_interval:
            dmap.beta = min(2.0 * dmap.beta, opts.beta_max)              # continuation step
            since_beta = 0
    xp, _ = dmap.physical(x)
    r, _, _ = model.eigen(xp, opts.n_modes)
    if acc is not None and r.frequencies[0] < (1 - opts.drop_tol) * acc[3]:
        x, xp = acc[0], acc[1]                                           # the last step collapsed
        r, _, _ = model.eigen(xp, opts.n_modes)
    return FrequencyResult(mesh=mesh, x=x, xphys=xp, frequencies=r.frequencies, modes=r.modes,
                           initial_frequencies=f_init, volume_fraction=float(v @ xp / Vtot),
                           history=history, converged=converged, runtime_s=time.perf_counter() - t0)


def eigenvalue_and_gradient(problem: TopologyProblem, xphys: np.ndarray, mode: int = 0, penal: float = 3.0,
                            point_masses=None):
    """Eigenvalue lambda_mode and its gradient w.r.t. the physical densities (verification)."""
    model = FrequencyModel(problem, penal, point_masses=point_masses)
    r, dE, drho = model.eigen(np.asarray(xphys, float), mode + 2)
    return float(r.eigenvalues[mode]), model.sensitivity(r, mode, dE, drho)
