# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Buckling load factors of a density design and their adjoint sensitivities.

Interpolation (Ferrari, Sigmund & Guest 2021): stiffness E_K = Emin + (1 - Emin) x^p, stress
(geometric stiffness) E_G = x^p. See osop.fem.buckling for the eigenproblem and the
sensitivity formula. Used by the gradient-based topology optimizer (osop.opt.gradient) as the
``buckling`` objective and constraint.
"""
from __future__ import annotations

import numpy as np

from ..fem.buckling import GeometricStiffness, buckling_eigen
from ..fem.linsolve import LinearSolver
from ..fem.solver import Assembler, assemble_loads, dirichlet_dofs
from .topology import TopologyProblem


class BucklingModel:
    """Buckling load factors of the first load case of ``problem`` for physical densities xp."""

    def __init__(self, problem: TopologyProblem, penal: float = 3.0, Emin: float = 1e-9):
        mesh, mat = problem.mesh, problem.material
        self.penal, self.Emin = penal, Emin
        self.asm = Assembler(mesh, mat)
        self.geo = GeometricStiffness(mesh, mat, self.asm)
        lc = problem.loadcases[0]
        self.F = assemble_loads(mesh, lc, mat.thickness)
        self.fixed, self.values = dirichlet_dofs(mesh, lc.bcs)
        if np.any(self.values != 0):
            raise ValueError("buckling responses need homogeneous supports")
        self.nodes = mesh.nodes
        self.solver = LinearSolver(nodes=mesh.nodes)

    def evaluate(self, xp: np.ndarray, n_modes: int = 4, gradient: bool = True) -> dict:
        p, Emin = self.penal, self.Emin
        EK = Emin + (1 - Emin) * xp ** p
        dEK = p * (1 - Emin) * xp ** (p - 1)
        EG, dEG = xp ** p, p * xp ** (p - 1)
        a = self.asm
        K = a.K(EK)
        u = self.solver.solve(K, self.F, self.fixed, self.values, slot=0)
        Ks0 = self.geo.element_matrices(u)                          # unit-scale prestress of u
        Kg = self._assemble(Ks0 * EG[:, None, None])
        lam, modes = buckling_eigen(K, Kg, self.fixed, n_modes)
        out = {"load_factors": lam, "modes": modes, "u": u}
        if not gradient:
            return out
        ue = u[a.edofs]
        grads = []
        for k in range(len(lam)):
            phi = modes[:, k]
            pe = phi[a.edofs]
            mu = 1.0 / lam[k]
            b = self.geo.mode_work(phi) * EG[:, None]               # d(phi^T Kg phi)/du_e
            rhs = np.zeros(len(u))
            np.add.at(rhs, a.edofs, b)
            w = self.solver.solve(K, rhs, self.fixed)
            we = w[a.edofs]
            dmu = (-dEG * np.einsum("ei,eij,ej->e", pe, Ks0, pe)
                   + dEK * np.einsum("ei,eij,ej->e", we, a.Ke0, ue)
                   - mu * dEK * np.einsum("ei,eij,ej->e", pe, a.Ke0, pe))
            grads.append(-lam[k] ** 2 * dmu)
        out["grads"] = grads
        return out

    def _assemble(self, Ke):
        import scipy.sparse as sp
        a = self.asm
        Kg = sp.coo_matrix((Ke.ravel(), (a.rows, a.cols)), shape=(a.n, a.n)).tocsr()
        Kg.sum_duplicates()
        return Kg


def buckling_and_gradient(problem: TopologyProblem, xp: np.ndarray, mode: int = 0, penal: float = 3.0,
                          Emin: float = 1e-9):
    """Load factor lambda_mode and its gradient w.r.t. the physical densities (verification)."""
    r = BucklingModel(problem, penal, Emin).evaluate(np.asarray(xp, float), mode + 2)
    return float(r["load_factors"][mode]), r["grads"][mode]
