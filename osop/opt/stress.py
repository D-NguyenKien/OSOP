# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Stress-based topology optimization by BESO (p-norm von Mises stress with adjoint sensitivities).

    minimise    J(x) = (1 - w) c(x) / c0 + w PN(x) / PN0
    subject to  V(x) = V*,   K(x) u = F,   x_e in {xmin, 1}

c is the compliance, PN the p-norm of the element von Mises stresses of the solid elements
and c0, PN0 their values for the initial (full) design; w = ``stress_weight`` sets the
balance between stiffness and peak stress. The element stress is evaluated at the element
centre and relaxed by x^q (qp-approach):

    sigma_e = x_e^q * sqrt(s_e^T V s_e),   s_e = D B_e(centre) u_e,   PN = (sum_e sigma_e^P)^(1/P)

The p-norm (P = ``pnorm``) is a smooth approximation of the maximum stress; its sensitivity
is computed with the adjoint method (one extra solve per load case):

    dPN/dx_e = dPN/dsigma_e q x_e^(q-1) vm_e - p x_e^(p-1) lambda_e^T K0_e u_e,   K lambda = dPN/du

The design evolves with the soft-kill BESO scheme of osop.opt.beso, with the sensitivity
number alpha_e = x_e^(p-1) [(1 - w) u_e^T K0_e u_e / c0 + w max(lambda_e^T K0_e u_e, 0) / PN0] / v_e
(the stiffness part of -dJ/dx_e). The compliance term keeps every load path connected: a
pure p-norm objective (w = 1) gives almost no sensitivity to members far from the stress
peak and is therefore not recommended. Two safeguards make the scheme robust:

* negative stress terms (elements whose removal would lower the p-norm) are set to zero,
  so the stress term only ranks elements up; removal follows from the ranking;
* if the compliance grows by more than ``jump_tol`` (1.5x) in one iteration, a load path
  has been weakened: the step is rejected (the design returns to the previous one and the
  evolutionary ratio is halved, see ``beso_evolve``) and w is halved for the rest of the
  run (``rejected`` and ``stress_weight`` in the history).

With several load cases c and PN are weighted sums.

References: X. Huang, Y.M. Xie, Evolutionary Topology Optimization of Continuum Structures,
Wiley (2010); L. Xia, L. Zhang, Q. Xia, T. Shi, "Stress-based topology optimization using
bi-directional evolutionary structural optimization method", Computer Methods in Applied
Mechanics and Engineering 333 (2018) 356-370; C. Le, J. Norato, T. Bruns, C. Ha,
D. Tortorelli, "Stress-based topology optimization for continua", Struct. Multidisc. Optim.
41 (2010) 605-620.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from ..fem.elements import element_B
from ..fem.post import element_quad
from ..fem.solver import Assembler
from .beso import BESOOptions, beso_evolve
from .topology import LoadStates, TopologyProblem


@dataclass
class StressOptions(BESOOptions):
    pnorm: float = 8.0               # exponent P of the p-norm stress aggregate
    stress_weight: float = 0.5       # w in J = (1 - w) c / c0 + w PN / PN0
    jump_tol: float = 1.5            # compliance ratio between iterations that halves stress_weight
    clip: bool = True                # drop negative stress sensitivity terms
    q: float = 0.5                   # stress relaxation exponent (0 < q < penal)

    def __post_init__(self):
        super().__post_init__()
        if not 0.0 < self.q < self.penal:
            raise ValueError("the relaxation exponent q must satisfy 0 < q < penal")
        if self.pnorm < 1:
            raise ValueError("pnorm must be >= 1")
        if not 0.0 <= self.stress_weight <= 1.0:
            raise ValueError("stress_weight must be in [0, 1]")
        if self.jump_tol <= 1.0:
            raise ValueError("jump_tol must be > 1")


@dataclass
class StressResult:
    mesh: object
    x: np.ndarray
    xphys: np.ndarray
    u: np.ndarray
    von_mises: np.ndarray            # von Mises stress of the solid elements (0 in voids), load case 1
    max_von_mises: float             # maximum over the solid elements and all load cases
    pnorm_stress: float              # p-norm of the relaxed stresses of the solid elements
    compliance: float
    volume_fraction: float
    history: list
    converged: bool
    runtime_s: float

    @property
    def grayness(self) -> float:
        return 0.0


def von_mises_matrix(dim: int) -> np.ndarray:
    """V such that sigma_vm^2 = s^T V s (Voigt notation, engineering shear)."""
    if dim == 2:
        return np.array([[1.0, -0.5, 0.0], [-0.5, 1.0, 0.0], [0.0, 0.0, 3.0]])
    V = np.zeros((6, 6))
    V[:3, :3] = -0.5
    V[np.arange(3), np.arange(3)] = 1.0
    V[np.arange(3, 6), np.arange(3, 6)] = 3.0
    return V


class StressModel:
    """Relaxed element stresses, their p-norm and its adjoint sensitivity for a design x
    with stiffness scale x^penal."""

    def __init__(self, problem: TopologyProblem, penal: float = 3.0, q: float = 0.5, pnorm: float = 8.0,
                 Emin: float = 0.0):
        mesh, mat = problem.mesh, problem.material
        self.penal, self.q, self.pnorm, self.Emin = penal, q, pnorm, Emin
        self.asm = Assembler(mesh, mat)
        self.loads = LoadStates(problem)
        B, _ = element_B(mesh, points="centroid")
        self.S = np.einsum("st,etj->esj", mat.D(mesh.dim), B[:, 0])      # centre stress operator
        self.V = von_mises_matrix(mesh.dim)

    def evaluate(self, x: np.ndarray, gradient: bool = True, mask: np.ndarray | None = None):
        """Returns a dict with compliance, displacements, von Mises (unrelaxed), relaxed
        stresses, p-norms (one per load case), their weighted sum, its gradient ``grad`` and
        the stiffness part of the gradient per unit stiffness change ``g_k`` = lambda_e^T K0_e u_e.
        ``grads`` holds the gradient of each load case's p-norm separately.
        ``mask`` restricts the p-norm to a subset of the elements (e.g. the solid ones).
        The stiffness scale is Emin + (1 - Emin) x^penal."""
        p, q, P, Emin = self.penal, self.q, self.pnorm, self.Emin
        K = self.asm.K(Emin + (1 - Emin) * x**p)
        xq1 = np.zeros(len(x))                                         # x^(q-1), 0 for void
        pos = x > 0
        xq1[pos] = x[pos] ** (q - 1)
        c, us = self.loads.solve(K)
        m = np.ones(len(x), bool) if mask is None else np.asarray(mask, bool)
        out = {"compliance": c, "u": us, "vm": [], "sigma": [], "pn": [], "grad": np.zeros(len(x)),
               "g_k": np.zeros(len(x)), "grads": []}
        for (w, _, fixed, _), u in zip(self.loads.cases, us):
            ue = u[self.asm.edofs]
            s0 = np.einsum("esj,ej->es", self.S, ue)
            vm0 = np.sqrt(np.maximum(np.einsum("es,st,et->e", s0, self.V, s0), 1e-300))
            sig = np.where(m, x**q * vm0, 0.0)
            smax = sig.max()
            pn = smax * float(((sig / smax) ** P).sum() ** (1.0 / P))
            out["vm"].append(vm0)
            out["sigma"].append(sig)
            out["pn"].append(pn)
            if not gradient:
                continue
            dpn_ds = (sig / pn) ** (P - 1)                                 # dPN/dsigma_e
            dexp = dpn_ds * q * xq1 * vm0                                  # through the relaxation
            wgt = dpn_ds * x**q / vm0
            ge = np.einsum("et,etj->ej", (wgt[:, None] * s0) @ self.V, self.S)   # dPN/du_e
            rhs = np.bincount(self.asm.edofs.ravel(), weights=ge.ravel(), minlength=len(u))
            lam = self.loads.solver.solve(K, rhs, fixed)                  # adjoint (reuses the factor)
            gk = element_quad(lam[self.asm.edofs], self.asm.Ke0, ue)
            gcase = dexp - p * (1 - Emin) * x ** (p - 1) * gk
            out["grads"].append(gcase)
            out["grad"] += w * gcase
            out["g_k"] += w * gk
        out["objective"] = float(sum(w * pn for (w, *_), pn in zip(self.loads.cases, out["pn"])))
        return out


def loaded_elements(mesh, loads) -> np.ndarray:
    """Elements with a node that carries an applied force (any load case). Stress-based BESO
    keeps them solid: elements under a load often have a low stress, and removing them cuts
    the load off the structure."""
    dim = mesh.dim
    hit = np.zeros(mesh.n_nodes, bool)
    for _, F, _, _ in loads.cases:
        f = np.abs(np.asarray(F)[: mesh.n_nodes * dim]).reshape(-1, dim).max(axis=1)
        hit |= f > 1e-12 * max(f.max(), 1e-300)
    return np.flatnonzero(hit[mesh.elements].any(axis=1))


def run_stress_beso(problem: TopologyProblem, opts: StressOptions, callback=None) -> StressResult:
    """Stress-based topology optimization (weighted compliance and p-norm stress, BESO)."""
    t0 = time.perf_counter()
    mesh = problem.mesh
    v = mesh.measures()
    model = StressModel(problem, opts.penal, opts.q, opts.pnorm)

    ref = {}
    state = {"w": opts.stress_weight, "c_prev": None}

    def evaluate(solid, x):
        r = model.evaluate(x, mask=solid)
        c, pn = r["compliance"], r["objective"]
        if not ref:                                    # normalisation by the initial design
            ref.update(c=c, pn=pn)
        if state["c_prev"] is not None and c > opts.jump_tol * state["c_prev"]:
            # safeguard: the last step weakened a load path (compliance jump); lower the stress
            # weight so that the compliance term restores it
            state["w"] *= 0.5
        state["c_prev"] = c
        w = state["w"]
        J = (1 - w) * c / ref["c"] + w * pn / ref["pn"]
        # sensitivity number alpha_e = -dJ/dx_e / p (stiffness part, as in soft-kill BESO):
        # dc/dx_e = -p x^(p-1) u^T K0_e u,  dPN/dx_e = -p x^(p-1) lambda^T K0_e u.
        # Negative stress terms (elements whose removal would lower the p-norm) are set to zero:
        # removal is decided by the ranking, and negative values made BESO cut load paths.
        ce = model.loads.energy(model.asm.Ke0, model.asm.edofs, r["u"])
        gk = np.maximum(r["g_k"], 0.0) if opts.clip else r["g_k"]
        alpha = x ** (opts.penal - 1) * ((1 - w) * ce / ref["c"] + w * gk / ref["pn"])
        vmax = max(float(vm[solid].max()) for vm in r["vm"])
        return J, alpha / v, {"pnorm_stress": pn, "max_von_mises": vmax, "compliance": c, "stress_weight": w}

    keep = np.asarray(problem.passive_solid, int)
    if opts.stress_weight > 0:                         # weight 0: plain compliance BESO
        keep = np.union1d(keep, loaded_elements(mesh, model.loads))
    keep = np.setdiff1d(keep, problem.passive_void)
    solid, history, converged = beso_evolve(mesh, keep, problem.passive_void, opts,
                                            evaluate, "objective", callback,
                                            guard=None if opts.stress_weight == 0 else
                                            lambda a, b: b["compliance"] > opts.jump_tol * a["compliance"])
    x = np.where(solid, 1.0, opts.xmin)
    r = model.evaluate(x, gradient=False, mask=solid)
    return StressResult(mesh=mesh, x=x, xphys=solid.astype(float), u=r["u"][0],
                        von_mises=np.where(solid, r["vm"][0], 0.0),
                        max_von_mises=max(float(vm[solid].max()) for vm in r["vm"]),
                        pnorm_stress=r["objective"], compliance=r["compliance"],
                        volume_fraction=float(v[solid].sum() / v.sum()), history=history,
                        converged=converged, runtime_s=time.perf_counter() - t0)


def stress_pnorm_and_gradient(problem: TopologyProblem, x: np.ndarray, penal: float = 3.0, q: float = 0.5,
                              pnorm: float = 8.0, mask: np.ndarray | None = None):
    """p-norm stress and its gradient w.r.t. x (for verification against finite differences)."""
    r = StressModel(problem, penal, q, pnorm).evaluate(np.asarray(x, float), mask=mask)
    return r["objective"], r["grad"]
