# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Adaptive mesh refinement (AMR): size fields, remeshing, field transfer, adaptive loops.

Two drivers:
  * adaptive_fem       : error-driven AMR for a linear elastic analysis
  * adaptive_topology  : Adaptive Structural Optimisation - SIMP/OC with the mesh adapted
                         between optimisation cycles using a combined FEM-error + density-
                         gradient indicator, with design-field transfer and volume preservation.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from .. import mesh as M
from ..fem.post import nodal_average
from ..fem.solver import solve
from ..model import Material, Mesh
from ..opt.topology import SIMPOptions, TopologyProblem, run_simp
from .estimator import density_gradient_indicator, dorfler_mark, zz_estimator


# ----------------------------------------------------------------------------- utilities
def element_to_node_size(mesh: Mesh, h_elem: np.ndarray) -> np.ndarray:
    """Nodal target size = minimum over adjacent elements (keeps refined zones)."""
    hn = np.full(mesh.n_nodes, np.inf)
    for k in range(mesh.elements.shape[1]):
        np.minimum.at(hn, mesh.elements[:, k], h_elem)
    return hn


def remesh(spec: dict, old: Mesh, h_elem_target: np.ndarray, h_max: float, h_min: float,
           order: int = 1) -> Mesh:
    hn = np.clip(element_to_node_size(old, h_elem_target), h_min, h_max)
    return M.generate(spec, h=h_max, size_field=(old.linear(), hn), h_min=h_min, order=order)


def locate_points(mesh: Mesh, pts: np.ndarray, k: int = 12):
    """Find, for each point, the containing simplex of `mesh` (corner nodes; triangles or
    tetrahedra) and its barycentric coordinates.

    Candidates are the k elements with the nearest centroids; points outside the discretised
    domain (e.g. near curved boundaries) get the best candidate with barycentric coordinates
    clipped to the element. Returns (element index (n,), barycentric (n, dim+1)).
    """
    lin = mesh.linear()
    if lin.etype not in ("tri3", "tet4"):
        raise ValueError("point location needs a triangle or tetrahedron mesh")
    X = mesh.nodes[lin.elements]                                   # (ne, d+1, d)
    T = np.transpose(X[:, 1:] - X[:, [0]], (0, 2, 1))              # columns X_i - X_0
    Tinv = np.linalg.inv(T)
    k = min(k, mesh.n_elements)
    _, cand = cKDTree(lin.centroids()).query(pts, k=k)
    cand = cand.reshape(len(pts), k)
    lam = np.einsum("pkij,pkj->pki", Tinv[cand], pts[:, None, :] - X[cand, 0])
    bary = np.concatenate([1 - lam.sum(axis=2, keepdims=True), lam], axis=2)  # (n, k, d+1)
    best = np.argmax(bary.min(axis=2), axis=1)
    rows = np.arange(len(pts))
    b = np.clip(bary[rows, best], 0.0, None)
    return cand[rows, best], b / b.sum(axis=1, keepdims=True)


def transfer_element_field(old: Mesh, values: np.ndarray, new: Mesh) -> np.ndarray:
    """Interpolate an element field from `old` to the centroids of `new` (P1 reconstruction
    on the corner nodes; 2D and 3D)."""
    vn = nodal_average(old, values)
    el, b = locate_points(old, new.centroids())
    return np.einsum("pi,pi->p", b, vn[old.corner_elements[el]])


def preserve_volume(x: np.ndarray, v: np.ndarray, volfrac: float, fixed: np.ndarray) -> np.ndarray:
    """Shift free densities by a constant (bisection) so that sum(v x)/sum(v) = volfrac."""
    free = ~fixed
    target = volfrac * v.sum() - (v[fixed] * x[fixed]).sum()
    lo, hi = -1.0, 1.0
    for _ in range(100):
        mu = 0.5 * (lo + hi)
        if (v[free] * np.clip(x[free] + mu, 0, 1)).sum() > target:
            hi = mu
        else:
            lo = mu
    y = x.copy()
    y[free] = np.clip(x[free] + 0.5 * (lo + hi), 0, 1)
    return y


# ----------------------------------------------------------------------------- AMR for FEM
@dataclass
class AMROptions:
    target_rel_error: float = 0.02   # global relative energy error target
    max_cycles: int = 6
    h_min: float = 1e-3
    h_max: float = 1.0
    max_coarsen: float = 2.0
    max_refine: float = 0.3
    order: int = 1                   # 1: tri3/tet4, 2: tri6/tet10

    def __post_init__(self):
        if self.order not in (1, 2):
            raise ValueError("order must be 1 or 2")


def adaptive_fem(spec: dict, h0: float, material: Material, loadcase_fn, opts: AMROptions,
                 exact_error_fn=None) -> list[dict]:
    """Error-equidistribution AMR with triangles / tetrahedra of order p = opts.order
    (tri3/tet4 or tri6/tet10): h_new = h * (eta_target / eta_e)^(1 / (p + dim/2)).

    loadcase_fn(mesh) -> LoadCase.  exact_error_fn(mesh, u) -> (err, norm) optional (benchmarks).
    """
    mesh = M.generate(spec, h=h0, order=opts.order)
    hist = []
    for cyc in range(opts.max_cycles):
        t0 = time.perf_counter()
        lc = loadcase_fn(mesh)
        res = solve(mesh, material, lc)
        eta, _ = zz_estimator(mesh, material, res.u)
        energy = abs(res.compliance)
        est = float(np.sqrt((eta**2).sum()))
        rel = est / np.sqrt(energy + est**2)
        rec = {"cycle": cyc, "n_dofs": int(mesh.n_dofs), "n_elements": int(mesh.n_elements),
               "est_rel_error": float(rel), "compliance": float(res.compliance)}
        if exact_error_fn is not None:
            e, nrm = exact_error_fn(mesh, res.u)
            rec["exact_rel_error"] = e / nrm
            rec["effectivity"] = est / e
        rec["time_s"] = time.perf_counter() - t0
        rec["mesh"] = mesh
        rec["u"] = res.u
        hist.append(rec)
        if rel <= opts.target_rel_error or cyc == opts.max_cycles - 1:
            break
        eta_t = opts.target_rel_error * np.sqrt(energy + est**2) / np.sqrt(mesh.n_elements)
        # elements of order p: eta_e ~ h^(p + dim/2) (h^p energy error x sqrt of the element
        # measure) -> linear: exponent 1/2 in 2D and 2/5 in 3D; quadratic: 1/3 and 2/7
        factor = np.clip((eta_t / np.maximum(eta, 1e-300)) ** (1.0 / (opts.order + mesh.dim / 2.0)),
                         opts.max_refine, opts.max_coarsen)
        mesh = remesh(spec, mesh, mesh.element_size() * factor, opts.h_max, opts.h_min, opts.order)
    return hist


# ------------------------------------------------------------ Adaptive topology optimisation
@dataclass
class AdaptiveTopologyOptions:
    simp: SIMPOptions = field(default_factory=SIMPOptions)
    cycles: int = 3                 # number of remeshing cycles
    iters_per_cycle: int = 25       # SIMP iterations before each remesh
    final_iters: int = 150
    h_min: float = 0.5
    h_max: float = 4.0
    theta_error: float = 0.5        # Dorfler fraction for FEM-error marking
    grad_threshold: float = 0.15    # density jump across element triggering refinement
    void_threshold: float = 0.05    # void elements are coarsened


def adaptive_topology(spec: dict, h0: float, material: Material, loadcase_fn, passive_fn,
                      opts: AdaptiveTopologyOptions, verbose: bool = False, weights=None) -> dict:
    """Adaptive Structural Optimisation loop.

    loadcase_fn(mesh) -> LoadCase or list of LoadCase (weights: one per load case; the error
    estimator uses the first load case) ; passive_fn(mesh) -> (solid_idx, void_idx)
    Returns dict with final TopologyResult, per-cycle records and timings.
    """
    t_start = time.perf_counter()
    mesh = M.generate(spec, h=h0)
    x0 = None
    cycles = []
    so = opts.simp
    for cyc in range(opts.cycles + 1):
        last = cyc == opts.cycles
        solid, void = passive_fn(mesh)
        prob = TopologyProblem(mesh, material, loadcase_fn(mesh), solid, void, weights)
        o = SIMPOptions(**{**so.__dict__, "max_iter": opts.final_iters if last else opts.iters_per_cycle})
        res = run_simp(prob, o, x0=x0)
        scale = so.Emin + res.xphys**so.penal * (1 - so.Emin)
        eta, _ = zz_estimator(mesh, material, res.u, scale)
        est = float(np.sqrt((eta**2).sum()))
        rec = {"cycle": cyc, "n_elements": int(mesh.n_elements), "n_dofs": int(mesh.n_dofs),
               "iterations": len(res.history), "compliance": res.compliance,
               "volume_fraction": res.volume_fraction, "est_rel_error": est / np.sqrt(res.compliance + est**2),
               "grayness": res.grayness, "time_s": res.runtime_s}
        if verbose:
            print(rec)
        if last:
            cycles.append(rec)
            break
        # --- combined refinement indicator
        mark_err = dorfler_mark(eta, opts.theta_error)
        g = density_gradient_indicator(mesh, res.xphys)
        mark_des = g > opts.grad_threshold
        h = mesh.element_size()
        target = h.copy()
        refine = mark_err | mark_des
        target[refine] = h[refine] * 0.5
        coarsen = (~refine) & (res.xphys < opts.void_threshold)
        target[coarsen] = h[coarsen] * 2.0
        rec.update({"refined": int(refine.sum()), "marked_error": int(mark_err.sum()),
                    "marked_design": int(mark_des.sum()), "coarsened": int(coarsen.sum())})
        cycles.append(rec)
        t0 = time.perf_counter()
        new = remesh(spec, mesh, target, opts.h_max, opts.h_min)
        x_new = transfer_element_field(mesh, res.x, new)
        s_new, v_new = passive_fn(new)
        fixed = np.zeros(new.n_elements, bool)
        fixed[s_new] = fixed[v_new] = True
        x_new[s_new], x_new[v_new] = 1.0, 0.0
        x0 = preserve_volume(x_new, new.measures(), so.volfrac, fixed)
        rec["remesh_transfer_s"] = time.perf_counter() - t0
        mesh = new
    return {"result": res, "cycles": cycles, "runtime_s": time.perf_counter() - t_start}
