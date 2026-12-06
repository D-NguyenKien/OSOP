# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Bi-directional Evolutionary Structural Optimization (BESO), soft-kill version.

Elements are either solid (x = 1) or soft void (x = xmin, stiffness xmin^p E). At each
iteration the target volume evolves by the evolutionary ratio ER towards the final volume
fraction, and elements are ranked by their filtered, history-averaged sensitivity numbers:
the highest-ranked elements are made solid until the target volume is reached. Elements can
therefore be removed *and* added back (bi-directional), with the volume of added elements
limited by AR_max.

    sensitivity number   alpha_e = x_e^(p-1) * (u_e^T K0_e u_e) / (2 v_e)   (strain energy density;
                         weighted sum over the load cases when there are several)
    filter               alpha~ = W alpha            (same mesh-independent filter as SIMP)
    history average      alpha_k = (alpha~_k + alpha_(k-1)) / 2
    convergence          volume reached and
                         |sum_{i<N} C_(k-i) - sum_{i<N} C_(k-N-i)| / sum_{i<N} C_(k-i) < tau, N = 5

Ranking by energy *density* and accumulating element *volumes* make the method valid on
unstructured and graded meshes (2D and 3D, linear or quadratic elements).

References: X. Huang, Y.M. Xie, "Convergent and mesh-independent solutions for the
bi-directional evolutionary structural optimization method", Finite Elements in Analysis and
Design 43 (2007) 1039-1049; X. Huang, Y.M. Xie, "Evolutionary Topology Optimization of
Continuum Structures", Wiley (2010).
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from ..fem.solver import Assembler
from .topology import LoadStates, TopologyProblem, TopologyResult, filter_matrix


@dataclass
class BESOOptions:
    volfrac: float = 0.5       # final volume fraction
    er: float = 0.02           # evolutionary ratio: volume change per iteration
    ar_max: float = 0.05       # maximum volume added per iteration (fraction of the total)
    rmin: float = 1.5          # filter radius (length units)
    penal: float = 3.0         # penalty of the soft-kill material model
    xmin: float = 1e-3         # design value of void elements
    tau: float = 1e-3          # convergence tolerance on the compliance history
    n_hist: int = 5            # N in the convergence criterion
    max_iter: int = 300
    verbose: bool = False

    def __post_init__(self):
        if not 0.0 < self.volfrac <= 1.0:
            raise ValueError("volfrac must be in (0, 1]")
        if not 0.0 < self.er < 1.0:
            raise ValueError("er must be in (0, 1)")
        if self.ar_max <= 0.0:
            raise ValueError("ar_max must be positive")


def _select_solid(alpha, v, free, solid_now, target_free_vol, ar_vol):
    """Solid set among the free elements: highest alpha first until target_free_vol, with
    the volume of newly added elements limited to ar_vol."""
    idx = np.flatnonzero(free)
    order = idx[np.argsort(-alpha[idx], kind="stable")]
    cum = np.cumsum(v[order])
    k = int(np.searchsorted(cum, target_free_vol - 1e-12 * cum[-1])) + 1
    new = np.zeros(len(alpha), bool)
    new[order[:min(k, len(order))]] = True
    added = new & ~solid_now
    if v[added].sum() > ar_vol:
        # keep only the best-ranked additions, then fill the target with current solids
        add = order[added[order]]
        keep_add = add[np.cumsum(v[add]) <= ar_vol]
        rest = order[solid_now[order]]
        remaining = target_free_vol - v[keep_add].sum()
        cum_r = np.cumsum(v[rest])
        kr = int(np.searchsorted(cum_r, remaining - 1e-12 * max(cum_r[-1], 1.0))) + 1 if len(rest) else 0
        new[:] = False
        new[keep_add] = True
        new[rest[:min(kr, len(rest))]] = True
    return new


def beso_evolve(mesh, passive_solid, passive_void, opts: BESOOptions, evaluate, objective_name: str,
                callback=None, guard=None):
    """Generic BESO loop shared by the compliance and stress formulations.

    ``evaluate(solid, x)`` analyses the design (x = 1 for solid, xmin for void elements) and
    returns ``(objective, alpha, extra)``: the objective value, the element sensitivity
    numbers per unit volume (elements with the highest values are kept solid) and a dict of
    additional values for the history. Convergence is checked on the objective history.

    ``guard(extra_accepted, extra)``, if given, can reject an evolution step (return True),
    for example when the compliance jumps because a load path was cut. The design then goes
    back to the last accepted one and the next step uses half the evolutionary ratio (at
    least er/16); the ratio grows back by 25% per accepted step.
    Returns (solid, history, converged).
    """
    ne = mesh.n_elements
    v = mesh.measures()
    Vtot = v.sum()
    W = filter_matrix(mesh, opts.rmin)
    passive_solid = np.asarray(passive_solid, int)
    passive_void = np.asarray(passive_void, int)
    free = np.ones(ne, bool)
    free[passive_solid] = free[passive_void] = False
    vol_fixed = v[passive_solid].sum()
    if opts.volfrac * Vtot < vol_fixed:
        raise ValueError("volfrac is smaller than the volume of the passive solid regions")

    solid = free.copy()                 # start from the full design domain
    solid[passive_solid] = True
    history, objs = [], []
    alpha_old = None
    vol = v[solid].sum() / Vtot
    converged = False
    er = opts.er
    acc = None                          # last accepted step: (solid, alpha, extra, vol)
    for it in range(1, opts.max_iter + 1):
        x = np.where(solid, 1.0, opts.xmin)
        obj, alpha, extra = evaluate(solid, x)
        rejected = bool(guard is not None and acc is not None and er > opts.er / 16 and guard(acc[2], extra))
        if rejected:
            solid, alpha, _, vol = acc
            alpha_old = alpha
            er *= 0.5
        else:
            objs.append(obj)
            alpha = W @ alpha
            if alpha_old is not None:
                alpha = 0.5 * (alpha + alpha_old)
            alpha_old = alpha
            acc = (solid.copy(), alpha, extra, vol)
            er = min(1.25 * er, opts.er)
        # volume evolution towards the target (both directions)
        if vol > opts.volfrac:
            vol_next = max(opts.volfrac, vol * (1.0 - er))
        else:
            vol_next = min(opts.volfrac, vol * (1.0 + er))
        target_free = vol_next * Vtot - vol_fixed
        solid_new = _select_solid(alpha, v, free, solid, target_free, opts.ar_max * Vtot)
        solid_new[passive_solid] = True
        n_changed = int((solid_new != solid).sum())
        solid = solid_new
        vol = v[solid].sum() / Vtot
        rec = {"iter": it, objective_name: obj, **extra, "volume_fraction": vol, "changed_elements": n_changed}
        if guard is not None:
            rec["rejected"] = rejected
        history.append(rec)
        if opts.verbose:
            print(f"it {it:4d}  {objective_name}={obj:.6g}  vol={vol:.4f}  changed={n_changed}")
        if callback:
            callback(rec, solid)
        N = opts.n_hist
        if not rejected and abs(vol - opts.volfrac) < 1e-3 and len(objs) >= 2 * N:
            a, b = sum(objs[-N:]), sum(objs[-2 * N:-N])
            if abs(a - b) / abs(a) < opts.tau:
                converged = True
                break
    return solid, history, converged


def run_beso(problem: TopologyProblem, opts: BESOOptions, callback=None) -> TopologyResult:
    """Minimum-compliance topology optimization by soft-kill BESO.

    Returns a TopologyResult whose `xphys` is the 0/1 solid indicator and `x` the design
    values used for the stiffness (1 or xmin).
    """
    t0 = time.perf_counter()
    mesh, mat = problem.mesh, problem.material
    v = mesh.measures()
    asm = Assembler(mesh, mat)
    loads = LoadStates(problem)
    p = opts.penal

    def evaluate(solid, x):
        c, us = loads.solve(asm.K(x**p))
        ce = loads.energy(asm.Ke0, asm.edofs, us)               # sum_k w_k u_k,e^T K0_e u_k,e
        return c, 0.5 * x ** (p - 1) * ce / v, {}               # strain-energy density

    solid, history, converged = beso_evolve(mesh, problem.passive_solid, problem.passive_void, opts,
                                            evaluate, "compliance", callback)
    x = np.where(solid, 1.0, opts.xmin)
    c, us = loads.solve(asm.K(x**p))
    return TopologyResult(mesh=mesh, x=x, xphys=solid.astype(float), u=us[0], compliance=c,
                          volume_fraction=float(v[solid].sum() / v.sum()), history=history,
                          converged=converged, runtime_s=time.perf_counter() - t0)
