# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Shape optimisation with radial-basis-function (RBF) mesh morphing.

Design variables move control points on a boundary (here: radial offsets of a hole
boundary, interpolated by a clamped cubic spline in the polar angle).  The resulting
boundary displacement is propagated into the volume mesh with a thin-plate-spline RBF
interpolant (+ linear polynomial).  Mesh topology never changes, so objective and
constraints are smooth in the design variables.

Gradients of the p-norm stress objective J(u(d), X(d)) are computed by the semi-analytic
adjoint method (default, ``gradient="adjoint"``):

    K lambda = dJ/du,     dJ/dd_i = dJ/dd_i|_u - lambda^T (dK/dd_i u - dF/dd_i)

where the explicit derivatives at fixed u are central differences of element-level
quantities on the morphed meshes X(d +- h e_i). This needs one extra linear solve instead of
one solve per design variable (``gradient="fd"``); the agreement with central finite
differences is reported as ``gradient_check``.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize

from ..fem.post import element_stress, von_mises
from ..fem.solver import Assembler, assemble_loads, dirichlet_dofs, solve_system
from ..fem.elements import element_B, element_dofs
from ..model import Material, Mesh


def _tps(r):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(r > 0, r**2 * np.log(r), 0.0)


class RBFMorpher:
    """Linear map from centre displacements to node displacements (thin-plate spline)."""

    def __init__(self, centers: np.ndarray, points: np.ndarray, mirror: tuple = ()):
        """mirror: symmetry planes, e.g. ('x', 'y') -> mirrored copies of centres are added
        with mirrored displacements so the field is exactly symmetric."""
        self.n0 = len(centers)
        dim = centers.shape[1]
        pts, idx, sgn = [centers], [np.arange(len(centers))], [np.ones((len(centers), dim))]
        for ax in mirror:
            k = {"x": 0, "y": 1, "z": 2}[ax]
            for j in range(len(pts)):
                c2 = pts[j].copy()
                c2[:, k] *= -1
                s2 = sgn[j].copy()
                s2[:, k] *= -1
                pts.append(c2)
                idx.append(idx[j])
                sgn.append(s2)
        Call, self.idx, self.sgn = np.concatenate(pts), np.concatenate(idx), np.concatenate(sgn)
        # drop mirrored copies that coincide with existing centres (points on symmetry planes)
        _, keep = np.unique(np.round(Call, 10), axis=0, return_index=True)
        keep = np.sort(keep)
        Call, self.idx, self.sgn = Call[keep], self.idx[keep], self.sgn[keep]
        n, d = Call.shape
        A = _tps(np.linalg.norm(Call[:, None] - Call[None], axis=2))
        P = np.column_stack([np.ones(n), Call])
        M = np.block([[A, P], [P.T, np.zeros((d + 1, d + 1))]])
        Phi = _tps(np.linalg.norm(points[:, None] - Call[None], axis=2))
        Q = np.column_stack([np.ones(len(points)), points])
        E = np.hstack([Phi, Q]) @ np.linalg.inv(M)  # (npts, n+d+1)
        self.E = E[:, :n]  # only centre values (polynomial rhs is zero)

    def __call__(self, dc: np.ndarray) -> np.ndarray:
        """dc: (n0, dim) displacements of the original centres -> (npts, dim)."""
        return self.E @ (dc[self.idx] * self.sgn)


@dataclass
class HoleShapeProblem:
    """Optimise the shape of a hole (polar parametrisation) in a 2D mesh."""

    mesh: Mesh
    material: Material
    loadcase_fn: object            # callable(mesh) -> LoadCase  (loads may depend on geometry)
    hole: str = "hole"             # node set on the hole boundary
    fixed_sets: tuple = ("right", "top")  # boundaries that must not move
    slide_x0: str | None = "left"   # symmetry edge x=0 (nodes keep x=0)
    slide_y0: str | None = "bottom"  # symmetry edge y=0 (nodes keep y=0)
    center: tuple = (0.0, 0.0)
    n_ctrl: int = 6
    theta_range: tuple = (0.0, np.pi / 2)
    p_norm: float = 16.0
    keep_area: bool = True
    gradient: str = "adjoint"      # 'adjoint' (semi-analytic adjoint) or 'fd' (finite differences)
    history: list = field(default_factory=list)


def solve_hole_shape(prob: HoleShapeProblem, maxiter: int = 60, delta_max: float = 0.6) -> dict:
    t0 = time.perf_counter()
    m0 = prob.mesh
    X0 = m0.nodes.copy()
    c = np.asarray(prob.center)
    hole = m0.node_sets[prob.hole]
    rel = X0[hole] - c
    theta = np.arctan2(rel[:, 1], rel[:, 0])
    radial = rel / np.linalg.norm(rel, axis=1)[:, None]
    th_ctrl = np.linspace(*prob.theta_range, prob.n_ctrl)
    fixed = np.unique(np.concatenate([m0.node_sets[s] for s in prob.fixed_sets]))
    centers = np.concatenate([X0[hole], X0[fixed]])
    mirror = tuple(a for a, s in (("x", prob.slide_x0), ("y", prob.slide_y0)) if s)
    morph = RBFMorpher(centers, X0, mirror=mirror)
    sx0 = m0.node_sets[prob.slide_x0] if prob.slide_x0 else np.zeros(0, int)
    sy0 = m0.node_sets[prob.slide_y0] if prob.slide_y0 else np.zeros(0, int)
    near_hole = np.unique(np.flatnonzero(np.isin(m0.elements, hole).any(axis=1)))
    A0 = m0.measures().sum()

    def geometry(d):
        spl = CubicSpline(th_ctrl, d, bc_type=((1, 0.0), (1, 0.0)))
        dc = np.zeros_like(centers)
        dc[: len(hole)] = radial * spl(theta)[:, None]
        X = X0 + morph(dc)
        X[sx0, 0] = 0.0 if prob.slide_x0 else X[sx0, 0]
        X[sy0, 1] = 0.0 if prob.slide_y0 else X[sy0, 1]
        return Mesh(X, m0.elements, m0.etype, m0.node_sets, m0.facet_sets, m0.element_sets)

    cache = {}

    def evaluate(d):
        key = np.round(d, 14).tobytes()
        if key in cache:
            return cache[key]
        m = geometry(d)
        area = m.measures()
        if np.any(area <= 1e-12 * A0):
            out = (1e3, area.sum(), np.inf, m, None)
        else:
            lc = prob.loadcase_fn(m)
            asm = Assembler(m, prob.material)
            K = asm.K()
            u = solve_system(K, assemble_loads(m, lc, prob.material.thickness), *dirichlet_dofs(m, lc.bcs))
            vm = von_mises(element_stress(m, prob.material, u))[near_hole]
            pn = float((vm**prob.p_norm).mean() ** (1 / prob.p_norm))
            out = (pn, float(area.sum()), float(vm.max()), m, (K, u, lc))
        cache[key] = out
        return out

    d0 = np.zeros(prob.n_ctrl)
    f0, _, vmax0, *_ = evaluate(d0)
    h = 1e-5

    def pnorm_at(m, u):
        vm = von_mises(element_stress(m, prob.material, u))[near_hole]
        return float((vm**prob.p_norm).mean() ** (1 / prob.p_norm)), vm

    def residual(m, u):
        lc = prob.loadcase_fn(m)
        return Assembler(m, prob.material).K() @ u - assemble_loads(m, lc, prob.material.thickness)

    def adjoint_grad(d):
        """Semi-analytic adjoint gradient of the p-norm stress: one adjoint solve, and
        central differences of the element-level terms (no extra FE solves)."""
        J, _, _, m, (K, u, lc) = evaluate(d)
        P = prob.p_norm
        vm = von_mises(element_stress(m, prob.material, u))[near_hole]
        # dJ/du through the centre stresses s = D B_c u_e of the elements near the hole
        B, _ = element_B(m, points="centroid")
        S = np.einsum("st,etj->esj", prob.material.D(m.dim), B[near_hole].mean(axis=1))
        ue = u[element_dofs(m)[near_hole]]
        s0 = np.einsum("esj,ej->es", S, ue)
        Vm = np.array([[1.0, -0.5, 0.0], [-0.5, 1.0, 0.0], [0.0, 0.0, 3.0]])
        dJ_dvm = J ** (1 - P) * vm ** (P - 1) / len(vm)
        ge = np.einsum("et,etj->ej", ((dJ_dvm / np.maximum(vm, 1e-300))[:, None] * s0) @ Vm, S)
        rhs = np.zeros(len(u))
        np.add.at(rhs, element_dofs(m)[near_hole], ge)
        fixed, _ = dirichlet_dofs(m, lc.bcs)
        lam = solve_system(K, rhs, fixed, np.zeros(len(fixed)))
        g = np.zeros_like(d)
        for i in range(len(d)):
            dp, dm = d.copy(), d.copy()
            dp[i] += h
            dm[i] -= h
            mp, mm = geometry(dp), geometry(dm)
            dJ_part = (pnorm_at(mp, u)[0] - pnorm_at(mm, u)[0]) / (2 * h)
            dR = (residual(mp, u) - residual(mm, u)) / (2 * h)
            dR[fixed] = 0.0
            g[i] = dJ_part - lam @ dR
        return g

    def area_grad(d):
        g = np.zeros_like(d)
        for i in range(len(d)):
            dp, dm = d.copy(), d.copy()
            dp[i] += h
            dm[i] -= h
            g[i] = (geometry(dp).measures().sum() - geometry(dm).measures().sum()) / (2 * h)
        return g

    def grad(fun_idx, d):
        if prob.gradient == "adjoint":
            return adjoint_grad(d) if fun_idx == 0 else area_grad(d)
        base = evaluate(d)[fun_idx]
        g = np.zeros_like(d)
        for i in range(len(d)):
            dp = d.copy()
            dp[i] += h
            g[i] = (evaluate(dp)[fun_idx] - base) / h
        return g

    def gradient_check(d, step=1e-4):
        """Relative difference between the gradient used and central finite differences."""
        ga = grad(0, d)
        gf = np.array([(evaluate(d + step * e)[0] - evaluate(d - step * e)[0]) / (2 * step)
                       for e in np.eye(len(d))])
        return float(np.linalg.norm(ga - gf) / max(np.linalg.norm(gf), 1e-300))

    grad_err = gradient_check(d0) if prob.gradient == "adjoint" else None
    cons = []
    if prob.keep_area:
        cons.append({"type": "eq", "fun": lambda d: (evaluate(d)[1] - A0) / A0,
                     "jac": lambda d: grad(1, d) / A0})

    def cb(d):
        f, a, vmax, *_ = evaluate(d)
        prob.history.append({"iter": len(prob.history) + 1, "objective": f, "max_vm": vmax,
                             "area_change": (a - A0) / A0, "design": d.tolist()})

    res = minimize(lambda d: evaluate(d)[0] / f0, d0, jac=lambda d: grad(0, d) / f0,
                   method="SLSQP", bounds=[(-delta_max, delta_max)] * prob.n_ctrl,
                   constraints=cons, callback=cb, options={"maxiter": maxiter, "ftol": 1e-8})
    f, a, vmax, m, _ = evaluate(res.x)
    return {"design": res.x, "theta_ctrl": th_ctrl, "objective0": f0, "objective": f,
            "max_vm0": vmax0, "max_vm": vmax, "area_change": (a - A0) / A0, "mesh0": m0, "mesh": m,
            "success": bool(res.success), "message": res.message, "n_iter": int(res.nit),
            "history": prob.history, "gradient": prob.gradient, "gradient_check": grad_err,
            "runtime_s": time.perf_counter() - t0}
