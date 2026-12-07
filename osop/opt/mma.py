# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Method of Moving Asymptotes (MMA) and its globally convergent version (GCMMA).

Written for OSOP from the published descriptions of the methods:

- K. Svanberg (1987), The method of moving asymptotes - a new method for structural
  optimization. Int. J. Numer. Methods Eng. 24, 359-373.
- K. Svanberg (2002), A class of globally convergent optimization methods based on conservative
  convex separable approximations. SIAM J. Optim. 12, 555-573.
- K. Svanberg (2007), MMA and GCMMA - two methods for nonlinear optimization (technical note,
  KTH Stockholm).

Problem::

    minimize  f_0(x)   subject to  f_i(x) <= 0 (i = 1..m),  xmin <= x <= xmax

Every constraint gets an elastic variable y_i >= 0 with the cost c_i y_i + d_i y_i^2 / 2, so the
subproblems are always feasible (the "a_0 = 1, a_i = 0" form of the 2007 note; z = 0).

At the iterate x^k each function is replaced by the convex separable approximation

    f~_i(x) = r_i + sum_j [ p_ij / (U_j - x_j) + q_ij / (x_j - L_j) ]

with the moving asymptotes L < x^k < U, and

    p_ij = (U_j - x_j)^2 (1.001 (df_i/dx_j)^+ + 0.001 (df_i/dx_j)^- + rho_i / (xmax_j - xmin_j))

(q_ij likewise with (x_j - L_j)^2 and the roles of the + and - parts exchanged). MMA uses
rho_i = 1e-5; GCMMA increases rho_i in inner iterations until every approximation is
conservative at the new point, f~_i(x_new) >= f_i(x_new), which gives global convergence.

The convex subproblem is solved through its dual: for multipliers lambda >= 0 the minimizing
x_j has the closed form x_j = (sqrt(P_j) L_j + sqrt(Q_j) U_j) / (sqrt(P_j) + sqrt(Q_j)) (clipped
to the move limits) with P = p_0 + lambda^T p, Q = q_0 + lambda^T q, and the concave dual
function is maximized over the m multipliers with bound-constrained quasi-Newton iterations.
Equality constraints are linearized and get multipliers of either sign.
This is efficient when m is small (a few constraints) and n is large (element densities).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


@dataclass
class MMAOptions:
    move: float = 0.5          # move limit, fraction of xmax - xmin
    asyinit: float = 0.5       # initial asymptote distance, fraction of xmax - xmin
    asyincr: float = 1.2       # asymptote widening when the iterates move monotonically
    asydecr: float = 0.7       # asymptote narrowing when they oscillate
    albefa: float = 0.1        # the move limits stay this fraction away from the asymptotes
    raa0: float = 1e-5         # MMA: the rho of every approximation
    c: float = 1000.0          # linear cost of the elastic variables y_i
    d: float = 1.0             # quadratic cost of the elastic variables y_i
    max_inner: int = 15        # GCMMA: inner iterations per outer iteration
    eps_rho: float = 1e-6      # GCMMA: lower bound of the initial rho


def _approx(x, L, U, xmin, xmax, fval, dfval, rho):
    """p, q (rows: functions) and r of the approximations at x for the given rho per row."""
    span = xmax - xmin
    dp, dn = np.maximum(dfval, 0.0), np.maximum(-dfval, 0.0)
    reg = rho[:, None] / span[None, :]
    ux, xl = U - x, x - L
    p = ux ** 2 * (1.001 * dp + 0.001 * dn + reg)
    q = xl ** 2 * (0.001 * dp + 1.001 * dn + reg)
    r = fval - (p / ux + q / xl).sum(axis=1)
    return p, q, r


def _evaluate(p, q, r, x, L, U):
    return r + (p / (U - x) + q / (x - L)).sum(axis=1)


def _x_of(P, Q, L, U, alpha, beta, mu=None):
    """Minimizer of P/(U-x) + Q/(x-L) + mu x over [alpha, beta], per variable (P, Q >= 0)."""
    sP, sQ = np.sqrt(np.maximum(P, 0.0)), np.sqrt(np.maximum(Q, 0.0))
    den = sP + sQ
    x = np.where(den > 0, (sP * L + sQ * U) / np.where(den > 0, den, 1.0), 0.5 * (alpha + beta))
    x = np.clip(x, alpha, beta)
    if mu is None:
        return x
    # the derivative P/(U-x)^2 - Q/(x-L)^2 + mu increases with x: safeguarded Newton iterations
    lo, hi = alpha.copy(), beta.copy()
    for _ in range(60):
        ux, xl = U - x, x - L
        d1 = P / ux ** 2 - Q / xl ** 2 + mu
        d2 = 2 * P / ux ** 3 + 2 * Q / xl ** 3
        lo = np.where(d1 < 0, x, lo)
        hi = np.where(d1 > 0, x, hi)
        xn = x - d1 / np.maximum(d2, 1e-300)
        bad = (xn <= lo) | (xn >= hi) | ~np.isfinite(xn)
        xn = np.where(bad, 0.5 * (lo + hi), xn)
        if np.max(np.abs(xn - x) / (beta - alpha + 1e-300)) < 1e-13:
            x = xn
            break
        x = xn
    return np.clip(x, alpha, beta)


def solve_subproblem(p0, q0, r0, p, q, r, L, U, alpha, beta, c, d, lam0=None, a_eq=None, r_eq=None):
    """Minimize the approximate objective subject to the approximate constraints (with elastic
    variables) and alpha <= x <= beta. Optional equality constraints are linearized,
    r_eq + a_eq x = 0 (also with elastic variables, cost c|y| + d y^2 / 2), and get multipliers
    of either sign. Returns (x, y, multipliers): first the m inequality ones, then the equality ones."""
    m = p.shape[0]
    k = 0 if a_eq is None else a_eq.shape[0]
    cache = {}

    def primal(v):
        lam, nu = v[:m], v[m:]
        P, Q = p0 + lam @ p, q0 + lam @ q
        x = _x_of(P, Q, L, U, alpha, beta, nu @ a_eq if k else None)
        y = np.maximum(0.0, (lam - c[:m]) / d[:m])
        ye = np.sign(nu) * np.maximum(0.0, (np.abs(nu) - c[m:]) / d[m:]) if k else np.zeros(0)
        return x, y, ye, P, Q

    def neg_dual(v):
        key = v.tobytes()
        if key not in cache:
            lam, nu = v[:m], v[m:]
            x, y, ye, P, Q = primal(v)
            g = _evaluate(p, q, r, x, L, U) - y
            W = float((P / (U - x) + Q / (x - L)).sum() + r0 + lam @ r
                      + (c[:m] * y + 0.5 * d[:m] * y * y).sum() - lam @ y)
            if k:
                h = r_eq + a_eq @ x - ye
                W += float(nu @ (r_eq + a_eq @ x) + (c[m:] * np.abs(ye) + 0.5 * d[m:] * ye * ye).sum() - nu @ ye)
                g = np.r_[g, h]
            cache.clear()
            cache[key] = (-W, -g)
        return cache[key]

    if m + k == 0:
        return _x_of(p0, q0, L, U, alpha, beta), np.zeros(0), np.zeros(0)
    v0 = np.zeros(m + k) if lam0 is None or len(lam0) != m + k else np.asarray(lam0, float).copy()
    v0[:m] = np.maximum(v0[:m], 0.0)
    res = minimize(neg_dual, v0, jac=True, method="L-BFGS-B", bounds=[(0.0, None)] * m + [(None, None)] * k,
                   options={"maxiter": 500, "ftol": 1e-15, "gtol": 1e-10})
    v = res.x.copy()
    v[:m] = np.maximum(v[:m], 0.0)
    x, y, ye, _, _ = primal(v)
    return x, np.r_[y, ye], v


class MMA:
    """MMA (gcmma=False) or GCMMA (gcmma=True) for n variables and m constraints.

    Use :meth:`step`: it takes the current point with its function values and gradients and
    returns the next point. GCMMA needs a callback ``evaluate(x) -> (f0, f)`` (values only) for
    its inner iterations."""

    def __init__(self, xmin, xmax, m: int, gcmma: bool = False, opts: MMAOptions | None = None, meq: int = 0):
        self.xmin, self.xmax = np.asarray(xmin, float).copy(), np.asarray(xmax, float).copy()
        self.n, self.m, self.meq, self.gcmma = len(self.xmin), m, meq, gcmma
        self.o = opts or MMAOptions()
        self.k = 0
        self.xold1 = self.xold2 = None
        self.L = self.U = None
        self.lam = None
        self.inner_evaluations = 0

    def _asymptotes(self, x):
        o, span = self.o, self.xmax - self.xmin
        if self.k < 2:
            L, U = x - o.asyinit * span, x + o.asyinit * span
        else:
            s = (x - self.xold1) * (self.xold1 - self.xold2)
            gam = np.where(s > 0, o.asyincr, np.where(s < 0, o.asydecr, 1.0))
            L = x - gam * (self.xold1 - self.L)
            U = x + gam * (self.U - self.xold1)
            L = np.clip(L, x - 10.0 * span, x - 0.01 * span)
            U = np.clip(U, x + 0.01 * span, x + 10.0 * span)
        self.L, self.U = L, U
        alpha = np.maximum.reduce([self.xmin, L + o.albefa * (x - L), x - o.move * span])
        beta = np.minimum.reduce([self.xmax, U - o.albefa * (U - x), x + o.move * span])
        return L, U, alpha, beta

    def step(self, x, f0, df0, f, df, evaluate=None, h=None, dh=None):
        """One outer iteration from x (f0: objective, df0: its gradient (n,), f: constraint
        values (m,), df: their gradients (m, n); optional equality constraints h (meq,) = 0
        with gradients dh (meq, n), linearized in the subproblem). Returns the new point.
        GCMMA's conservativeness check covers the objective and the inequality constraints."""
        x = np.clip(np.asarray(x, float), self.xmin, self.xmax)
        f = np.atleast_1d(np.asarray(f, float))
        df = np.asarray(df, float).reshape(self.m, self.n)
        L, U, alpha, beta = self._asymptotes(x)
        o, span = self.o, self.xmax - self.xmin
        c = np.full(self.m + self.meq, o.c)
        d = np.full(self.m + self.meq, o.d)
        a_eq = r_eq = None
        if self.meq:
            a_eq = np.asarray(dh, float).reshape(self.meq, self.n)
            r_eq = np.atleast_1d(np.asarray(h, float)) - a_eq @ x
        fv = np.r_[f0, f]
        dfv = np.vstack([np.asarray(df0, float)[None, :], df])
        if not self.gcmma:
            rho = np.full(self.m + 1, o.raa0)
        else:
            rho = np.maximum(o.eps_rho, 0.1 / self.n * (np.abs(dfv) * span).sum(axis=1))
        for _ in range(o.max_inner if self.gcmma else 1):
            p, q, r = _approx(x, L, U, self.xmin, self.xmax, fv, dfv, rho)
            xn, _, lam = solve_subproblem(p[0], q[0], r[0], p[1:], q[1:], r[1:], L, U, alpha, beta, c, d,
                                          self.lam, a_eq, r_eq)
            if not self.gcmma:
                break
            if evaluate is None:
                raise ValueError("GCMMA needs evaluate(x) -> (f0, f)")
            g0, g = evaluate(xn)
            self.inner_evaluations += 1
            true = np.r_[g0, np.atleast_1d(g)]
            approx = _evaluate(p, q, r, xn, L, U)
            tol = 1e-10 * (1.0 + np.abs(true))
            viol = true > approx + tol
            if not viol.any():
                break
            dd = ((U - L) * (xn - x) ** 2 / ((U - xn) * (xn - L) * span)).sum()
            if dd <= 0:
                break
            delta = (true - approx) / dd
            rho = np.where(viol, np.minimum(1.1 * (rho + delta), 10.0 * rho), rho)
        self.lam = lam
        self.xold2, self.xold1 = self.xold1, x.copy()
        self.k += 1
        return xn


def mma_minimize(fun, x0, xmin, xmax, m: int, gcmma: bool = False, max_iter: int = 200,
                 xtol: float = 1e-6, ftol: float = 1e-9, opts: MMAOptions | None = None, callback=None,
                 meq: int = 0):
    """Minimize with MMA / GCMMA. ``fun(x) -> (f0, df0, f, df)`` with f (m,) <= 0 required and
    df (m, n); with meq > 0 equality constraints, ``fun(x) -> (f0, df0, f, df, h, dh)`` with
    h (meq,) = 0 required. Stops when the largest change of x (relative to xmax - xmin) is below xtol, or the
    objective changes by less than ftol (relative) while feasible, or after max_iter iterations.
    Returns a dict with x, f0, f, iterations, converged, evaluations."""
    solver = MMA(xmin, xmax, m, gcmma, opts, meq=meq)
    x = np.clip(np.asarray(x0, float), solver.xmin, solver.xmax)
    span = solver.xmax - solver.xmin
    call = (lambda xx: fun(xx)) if meq else (lambda xx: (*fun(xx), np.zeros(0), np.zeros((0, len(x)))))
    f0, df0, f, df, h, dh = call(x)
    evaluations, converged = 1, False

    def values(xx):
        nonlocal evaluations
        evaluations += 1
        v = call(xx)
        return v[0], v[2]

    for it in range(1, max_iter + 1):
        xn = solver.step(x, f0, df0, f, df, evaluate=values if gcmma else None, h=h, dh=dh)
        f0n, df0n, fn, dfn, h, dh = call(xn)
        evaluations += 1
        dx = float(np.max(np.abs(xn - x) / span)) if len(x) else 0.0
        df_rel = abs(f0n - f0) / max(abs(f0), 1e-30)
        x, f0, df0, f, df = xn, f0n, df0n, np.atleast_1d(fn), dfn
        if callback is not None:
            callback(it, x, f0, f)
        feasible = bool((f <= 1e-6).all() and (np.abs(h) <= 1e-6).all())
        if feasible and (dx < xtol or df_rel < ftol):
            converged = True
            break
    return {"x": x, "f0": float(f0), "f": np.atleast_1d(f), "h": np.atleast_1d(h), "iterations": it,
            "converged": converged, "evaluations": evaluations}
