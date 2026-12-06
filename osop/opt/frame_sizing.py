# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Sizing optimization of plane frames (minimum weight, stress and displacement limits).

    minimise    W(s) = rho * sum_i A_i(s_i) L_i
    subject to  |sigma_ik(s)| <= sigma_allow     (extreme fibres at both member ends)
                |u_j(s)| <= u_allow               (translational DOFs, optional)
                s_min <= s_i <= s_max

The member size s_i is the height of a rectangular section of fixed width or the diameter
of a solid round section (osop.fem.frame.Section). Sensitivities are analytic (direct
differentiation with one factorisation): with K(s) = sum_i (A_i Ka_i + I_i Ki_i),

    K du/ds_i = -(dA_i/ds_i Ka_i + dI_i/ds_i Ki_i) u,
    sigma = N/A +- M c/I = (na +- c m) . T u_e     (na, m: axial and bending rows of the
                                                    unit local stiffness, independent of A, I)

and the problem is solved by SLSQP.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import scipy.sparse.linalg as spla
from scipy.optimize import minimize

from ..fem.frame import Frame, frame_loads, frame_supports


@dataclass
class FrameSizingProblem:
    frame: Frame
    loads: list                      # [(node indices, (Fx, Fy[, Mz])), ...]
    supports: list                   # [(node indices, components), ...]
    stress_limit: float
    disp_limit: float | None = None
    s_min: float = 1.0
    s_max: float = 100.0


class FrameModel:
    def __init__(self, prob: FrameSizingProblem):
        fr = prob.frame
        self.p, self.fr = prob, fr
        self.F = frame_loads(fr, prob.loads)
        self.fixed = frame_supports(fr, prob.supports)
        self.free = np.setdiff1d(np.arange(fr.n_dofs), self.fixed)
        trans = np.zeros(fr.n_dofs, bool)
        trans[0::3] = trans[1::3] = True
        self.disp_dofs = np.flatnonzero(trans & np.isin(np.arange(fr.n_dofs), self.free))
        kaT = np.einsum("eij,ejk->eik", fr.ka_loc, fr.T)
        kiT = np.einsum("eij,ejk->eik", fr.ki_loc, fr.T)
        self.na = kaT[:, 3, :]                                    # N / A per u_e
        self.m1, self.m2 = -kiT[:, 2, :], kiT[:, 5, :]           # M / I at both ends per u_e

    def stress_rows(self, c):
        """(m, 4, 6) operators giving the 4 extreme-fibre stresses from u_e."""
        cc = c[:, None]
        return np.stack([self.na + cc * self.m1, self.na - cc * self.m1,
                         self.na + cc * self.m2, self.na - cc * self.m2], axis=1)

    def analyse(self, s, sensitivities: bool = True):
        fr = self.fr
        (A, I, c), (dA, dI, dc) = fr.section.properties(s)
        K = fr.K(A, I)
        Kff = K[self.free][:, self.free].tocsc()
        lu = spla.splu(Kff)
        u = np.zeros(fr.n_dofs)
        u[self.free] = lu.solve(self.F[self.free])
        ue = u[fr.edofs]
        R = self.stress_rows(c)
        sig = np.einsum("ekj,ej->ek", R, ue)                       # (m, 4)
        if not sensitivities:
            return u, sig, None, None
        m = fr.n_members
        rhs = np.zeros((fr.n_dofs, m))
        dKu = np.einsum("eij,ej->ei", dA[:, None, None] * fr.Ka + dI[:, None, None] * fr.Ki, ue)
        for i in range(m):
            rhs[fr.edofs[i], i] = -dKu[i]
        du = np.zeros_like(rhs)
        du[self.free] = lu.solve(rhs[self.free])
        dsig = np.einsum("ekj,ejn->ekn", R, du[fr.edofs])           # (m, 4, n_vars) implicit part
        explicit = np.stack([self.m1, -self.m1, self.m2, -self.m2], axis=1)   # d/dc
        expl = np.einsum("ekj,ej->ek", explicit, ue) * dc[:, None]
        idx = np.arange(m)
        dsig[idx, :, idx] += expl
        return u, sig, du, dsig


def solve_frame_sizing(prob: FrameSizingProblem, s0=None, maxiter: int = 200) -> dict:
    """Minimum-weight sizing of a plane frame (SLSQP, analytic sensitivities)."""
    t0 = time.perf_counter()
    fm = FrameModel(prob)
    fr = prob.frame
    m = fr.n_members
    s0 = np.full(m, 0.5 * (prob.s_min + prob.s_max)) if s0 is None else np.asarray(s0, float)
    sa, da = prob.stress_limit, prob.disp_limit
    cache = {}

    def state(s):
        key = s.tobytes()
        if key not in cache:
            cache.clear()
            cache[key] = fm.analyse(s)
        return cache[key]

    def cons(s):
        u, sig, _, _ = state(s)
        g = [1 - sig.ravel() / sa, 1 + sig.ravel() / sa]
        if da is not None:
            ud = u[fm.disp_dofs]
            g += [1 - ud / da, 1 + ud / da]
        return np.concatenate(g)

    def cons_jac(s):
        _, _, du, dsig = state(s)
        J = dsig.reshape(-1, m)
        out = [-J / sa, J / sa]
        if da is not None:
            out += [-du[fm.disp_dofs] / da, du[fm.disp_dofs] / da]
        return np.vstack(out)

    def weight_grad(s):
        _, (dA, _, _) = fr.section.properties(s)
        return fr.rho * dA * fr.L

    w0 = max(fr.weight(s0), 1e-300)
    res = minimize(lambda s: fr.weight(s) / w0, s0, jac=lambda s: weight_grad(s) / w0, method="SLSQP",
                   bounds=[(prob.s_min, prob.s_max)] * m,
                   constraints=[{"type": "ineq", "fun": cons, "jac": cons_jac}],
                   options={"maxiter": maxiter, "ftol": 1e-12})
    s = res.x
    u, sig, _, _ = fm.analyse(s, sensitivities=False)
    return {"sizes": s, "weight": fr.weight(s), "success": bool(res.success), "message": res.message,
            "n_iter": int(res.nit), "max_stress_ratio": float(np.abs(sig).max() / sa),
            "max_disp_ratio": float(np.abs(u[fm.disp_dofs]).max() / da) if da else None,
            "stress": sig, "displacement": u, "runtime_s": time.perf_counter() - t0}


def stepped_cantilever(n: int = 5, L: float = 500.0, P: float = 50e3, b: float = 50.0, E: float = 200e3,
                       rho: float = 7.85e-6, stress_limit: float = 160.0):
    """Cantilever of n prismatic segments with a tip load (N, mm). Returns (problem, exact optimum).

    The structure is statically determinate, so the minimum-weight design is fully stressed:
    the bending moment at the root end of segment i is M_i = P (L - x_i) and
    h_i = sqrt(6 M_i / (b sigma_allow)); W* = rho b sum h_i L / n.
    """
    from ..fem.frame import Section
    x = np.linspace(0.0, L, n + 1)
    nodes = np.column_stack([x, np.zeros(n + 1)])
    members = np.column_stack([np.arange(n), np.arange(1, n + 1)])
    fr = Frame(nodes, members, E, rho, Section("rectangle", b))
    prob = FrameSizingProblem(fr, loads=[(n, (0.0, -P))], supports=[(0, (0, 1, 2))],
                              stress_limit=stress_limit, s_min=1.0, s_max=1000.0)
    h = np.sqrt(6 * P * (L - x[:-1]) / (b * stress_limit))
    return prob, {"sizes": h, "weight": float(rho * b * (h * L / n).sum())}
