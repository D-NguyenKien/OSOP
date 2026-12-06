# Copyright (c) 2026 Dr. D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Sizing optimisation of truss cross-sections (minimum weight, stress + displacement limits).

Analytic design sensitivities (direct differentiation) + SLSQP (scipy).
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from ..fem.elements import element_dofs
from ..fem.solver import Assembler, assemble_loads, dirichlet_dofs, solve_system
from ..model import LoadCase, Material, Mesh


@dataclass
class TrussSizingProblem:
    mesh: Mesh               # bar2 mesh
    material: Material       # E, rho
    loadcase: LoadCase
    stress_limit: float
    disp_limit: float | None = None
    A_min: float = 0.1
    A_max: float = 100.0


class TrussModel:
    def __init__(self, prob: TrussSizingProblem):
        self.p = prob
        m = prob.mesh
        self.asm = Assembler(m, prob.material, area=1.0)  # unit-area element matrices
        self.F = assemble_loads(m, prob.loadcase)
        self.fixed, self.vals = dirichlet_dofs(m, prob.loadcase.bcs)
        self.free = np.setdiff1d(np.arange(m.n_dofs), self.fixed)
        X = m.nodes[m.elements]
        d = X[:, 1] - X[:, 0]
        self.L = np.linalg.norm(d, axis=1)
        c = d / self.L[:, None]
        # sigma_e = T_e . u_e  with T_e = E/L [-c, c]
        self.T = prob.material.E / self.L[:, None] * np.concatenate([-c, c], axis=1)
        self.edofs = element_dofs(m)

    def weight(self, A):
        return float(self.p.material.rho * (A * self.L).sum())

    def analyse(self, A):
        K = self.asm.K(A)
        u = solve_system(K, self.F, self.fixed, self.vals)
        sig = np.einsum("ei,ei->e", self.T, u[self.edofs])
        return K, u, sig

    def sensitivities(self, A, K, u):
        """du/dA (ndof, ne) via direct method: K du/dA_i = -dK/dA_i u."""
        ne = len(A)
        rhs = np.zeros((K.shape[0], ne))
        Ke0 = self.asm.Ke0
        for i in range(ne):
            rhs[self.edofs[i], i] = -Ke0[i] @ u[self.edofs[i]]
        free = self.free
        Kff = K[free][:, free].tocsc()
        from scipy.sparse.linalg import splu
        lu = splu(Kff)
        du = np.zeros_like(rhs)
        du[free] = lu.solve(rhs[free])
        dsig = np.einsum("ei,eik->ek", self.T, du[self.edofs])
        return du, dsig


def solve_sizing(prob: TrussSizingProblem, A0=None, maxiter: int = 200) -> dict:
    t0 = time.perf_counter()
    tm = TrussModel(prob)
    ne = prob.mesh.n_elements
    A0 = np.full(ne, 10.0) if A0 is None else np.asarray(A0, float)
    sa, da = prob.stress_limit, prob.disp_limit
    cache = {}

    def state(A):
        key = A.tobytes()
        if key not in cache:
            K, u, sig = tm.analyse(A)
            du, dsig = tm.sensitivities(A, K, u)
            cache.clear()
            cache[key] = (u, sig, du, dsig)
        return cache[key]

    def cons(A):
        u, sig, _, _ = state(A)
        g = [1 - sig / sa, 1 + sig / sa]
        if da is not None:
            uf = u[tm.free]
            g += [1 - uf / da, 1 + uf / da]
        return np.concatenate(g)

    def cons_jac(A):
        _, _, du, dsig = state(A)
        J = [-dsig / sa, dsig / sa]
        if da is not None:
            J += [-du[tm.free] / da, du[tm.free] / da]
        return np.vstack(J)

    w0 = tm.weight(np.ones(ne))
    res = minimize(lambda A: tm.weight(A) / w0, A0, jac=lambda A: prob.material.rho * tm.L / w0,
                   method="SLSQP", bounds=[(prob.A_min, prob.A_max)] * ne,
                   constraints=[{"type": "ineq", "fun": cons, "jac": cons_jac}],
                   options={"maxiter": maxiter, "ftol": 1e-10})
    A = res.x
    _, u, sig = tm.analyse(A)
    return {
        "areas": A, "weight": tm.weight(A), "success": bool(res.success), "message": res.message,
        "n_iter": int(res.nit), "max_stress_ratio": float(np.abs(sig).max() / sa),
        "max_disp_ratio": float(np.abs(u[tm.free]).max() / da) if da else None,
        "stress": sig, "displacement": u, "runtime_s": time.perf_counter() - t0,
    }


def ten_bar_truss(P: float = 100.0, Lb: float = 360.0):
    """Classic 10-bar truss (kips, inches). Returns (mesh, material, loadcase)."""
    from ..model import DirichletBC, NodalLoad
    nodes = np.array([[2 * Lb, Lb], [2 * Lb, 0], [Lb, Lb], [Lb, 0], [0, Lb], [0, 0]], float)
    bars = np.array([[3, 5], [1, 3], [4, 6], [2, 4], [3, 4], [1, 2], [4, 5], [3, 6], [2, 3], [1, 4]]) - 1
    mesh = Mesh(nodes, bars, "bar2")
    mat = Material(E=1.0e4, nu=0.3, rho=0.1, thickness=1.0, name="aluminium (ksi, lb/in^3)")
    lc = LoadCase(bcs=[DirichletBC(np.array([4, 5]), (0, 1))],
                  loads=[NodalLoad(np.array([1]), np.array([0.0, -P])),
                         NodalLoad(np.array([3]), np.array([0.0, -P]))])
    return mesh, mat, lc
