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


def mesh_edges(mesh: Mesh) -> np.ndarray:
    """Unique corner-node edges (n, 2) of a triangle or tetrahedron mesh."""
    el = mesh.linear().corner_elements
    k = el.shape[1]
    pairs = np.array([(i, j) for i in range(k) for j in range(i + 1, k)])
    e = np.sort(el[:, pairs].reshape(-1, 2), axis=1)
    return np.unique(e, axis=0)


def limit_gradation(mesh: Mesh, hn: np.ndarray, ratio: float = 1.4, max_sweeps: int = 200) -> np.ndarray:
    """Limit how fast the nodal target size grows away from small sizes (H-correction).

    Along every edge of length L the size may grow at most linearly, h_j <= h_i + (ratio - 1) L,
    so neighbouring elements differ in size by about ``ratio`` at most. Sizes are only ever
    reduced, so refined zones are kept. ``ratio <= 1`` or ``None`` disables the limit."""
    hn = np.asarray(hn, float).copy()
    if ratio is None or ratio <= 1.0:
        return hn
    E = mesh_edges(mesh)
    if not len(E):
        return hn
    L = np.linalg.norm(mesh.nodes[E[:, 0]] - mesh.nodes[E[:, 1]], axis=1)
    g = (ratio - 1.0) * L
    for _ in range(max_sweeps):
        old = hn.copy()
        np.minimum.at(hn, E[:, 1], hn[E[:, 0]] + g)
        np.minimum.at(hn, E[:, 0], hn[E[:, 1]] + g)
        if np.allclose(hn, old, rtol=1e-10, atol=0):
            break
    return hn


def remesh(spec: dict, old: Mesh, h_elem_target: np.ndarray, h_max: float, h_min: float,
           order: int = 1, gradation: float | None = 1.4) -> Mesh:
    """New mesh following the element target sizes of `old`, with the size gradation limited
    (see :func:`limit_gradation`) and the element quality optimised (3D)."""
    hn = np.clip(element_to_node_size(old, h_elem_target), h_min, h_max)
    hn = np.clip(limit_gradation(old.linear(), hn, gradation), h_min, h_max)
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
    gradation: float = 1.4           # max. growth of the target size between neighbours (None: off)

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
               "est_rel_error": float(rel), "compliance": float(res.compliance), **M.quality_summary(mesh)}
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
        mesh = remesh(spec, mesh, mesh.element_size() * factor, opts.h_max, opts.h_min, opts.order,
                      opts.gradation)
    return hist


# ------------------------------------------------------------ Adaptive topology optimisation
TOPOLOGY_AMR_METHODS = ("simp", "frequency", "nlp")


@dataclass
class AdaptiveTopologyOptions:
    simp: SIMPOptions = field(default_factory=SIMPOptions)
    cycles: int = 3                 # number of remeshing cycles
    iters_per_cycle: int = 25       # iterations before each remesh (NLP: outer loops, default 3)
    final_iters: int = 150          # iterations on the final mesh (NLP: the outer loops of `nlp`)
    h_min: float = 0.5
    h_max: float = 4.0
    theta_error: float = 0.5        # Dorfler fraction for FEM-error marking
    grad_threshold: float = 0.15    # density jump across element triggering refinement
    void_threshold: float = 0.05    # void elements are coarsened
    gradation: float = 1.4          # max. growth of the target size between neighbours (None: off)
    method: str = "simp"            # 'simp' (compliance, OC), 'frequency' (OC) or 'nlp' (MMA / GCMMA / IPOPT / SLSQP)
    frequency: object = None        # FrequencyOptions for method 'frequency'
    nlp: object = None              # NLPOptions for method 'nlp' (any objective and constraints)

    def __post_init__(self):
        if self.method not in TOPOLOGY_AMR_METHODS:
            raise ValueError(f"method must be one of {TOPOLOGY_AMR_METHODS}")
        if self.method == "frequency" and self.frequency is None:
            from ..opt.frequency import FrequencyOptions
            self.frequency = FrequencyOptions()
        if self.method == "nlp" and self.nlp is None:
            raise ValueError("method 'nlp' needs NLPOptions in `nlp`")
        if self.cycles < 0:
            raise ValueError("cycles must be >= 0")


def _optimise(prob: TopologyProblem, opts: AdaptiveTopologyOptions, x0, last: bool, point_masses=None):
    """One optimisation stage on the current mesh. Returns (result, design x, physical density,
    displacement or mode shape for the error estimator, its energy, record entries, volume
    fraction to preserve on the next mesh)."""
    from ..fem.solver import Assembler
    if opts.method == "simp":
        so = opts.simp
        o = SIMPOptions(**{**so.__dict__, "max_iter": opts.final_iters if last else opts.iters_per_cycle})
        res = run_simp(prob, o, x0=x0)
        rec = {"iterations": len(res.history), "compliance": res.compliance}
        return res, res.x, res.xphys, res.u, res.compliance, rec, so.volfrac, so
    if opts.method == "frequency":
        from ..opt.frequency import interpolation, run_frequency
        fo = opts.frequency
        o = type(fo)(**{**fo.__dict__, "max_iter": opts.final_iters if last else opts.iters_per_cycle})
        res = run_frequency(prob, o, point_masses=point_masses, x0=x0)
        rec = {"iterations": len(res.history), "frequency": float(res.frequency),
               "frequencies": res.frequencies.tolist()}
        lam = float((2 * np.pi * res.frequencies[0]) ** 2)
        return res, res.x, res.xphys, res.modes[:, 0], lam, rec, fo.volfrac, fo
    from ..opt.gradient import run_nlp_topology
    from ..opt.topology import LoadStates
    no = opts.nlp
    outer = no.outer if last else (opts.iters_per_cycle if opts.iters_per_cycle <= 10 else 3)
    o = type(no)(**{**no.__dict__, "outer": outer})
    res = run_nlp_topology(prob, o, point_masses=point_masses, x0=x0)
    rec = {"iterations": sum(1 for h in res.history if "iter" in h), "objective_value": res.objective_value,
           "feasible": res.feasible, **{k: v for k, v in res.responses.items() if not isinstance(v, list)}}
    if no.objective == "frequency" or not prob.loadcases[0].loads:
        from ..opt.frequency import FrequencyModel
        r, _, _ = FrequencyModel(prob, no.penal, no.Emin, point_masses).eigen(res.xphys, 1)
        field_, energy = r.modes[:, 0], float(r.eigenvalues[0])
    else:
        K = Assembler(prob.mesh, prob.material).K(no.Emin + (1 - no.Emin) * res.xphys ** no.penal)
        energy, us = LoadStates(prob).solve(K)
        field_ = us[0]
    vol = next((float(c["limit"]) for c in no.constraints if c["type"] == "volume"),
               res.responses["volume_fraction"])
    return res, res.x, res.xphys, field_, float(energy), rec, vol, no


def adaptive_topology(spec: dict, h0: float, material: Material, loadcase_fn, passive_fn,
                      opts: AdaptiveTopologyOptions, verbose: bool = False, weights=None,
                      point_masses_fn=None) -> dict:
    """Adaptive Structural Optimisation loop.

    loadcase_fn(mesh) -> LoadCase or list of LoadCase (weights: one per load case; the error
    estimator uses the first load case, or the first mode shape for frequency problems);
    passive_fn(mesh) -> (solid_idx, void_idx); point_masses_fn(mesh) -> point masses
    (frequency responses). ``opts.method`` selects the optimizer of every stage: SIMP-OC for
    compliance, the frequency OC of osop.opt.frequency, or the general NLP of
    osop.opt.gradient (stress, frequency, compliance and volume objectives and constraints).
    Returns dict with the final result, per-cycle records and timings.
    """
    t_start = time.perf_counter()
    mesh = M.generate(spec, h=h0)
    x0 = None
    cycles = []
    for cyc in range(opts.cycles + 1):
        last = cyc == opts.cycles
        solid, void = passive_fn(mesh)
        lw = None if opts.method == "frequency" or (opts.method == "nlp" and opts.nlp.objective == "frequency") \
            else weights
        prob = TopologyProblem(mesh, material, loadcase_fn(mesh), solid, void, lw)
        pm = point_masses_fn(mesh) if point_masses_fn else None
        res, x, xphys, fld, energy, info, volfrac, mo = _optimise(prob, opts, x0, last, pm)
        scale = mo.Emin + xphys ** mo.penal * (1 - mo.Emin)
        eta, _ = zz_estimator(mesh, material, fld, scale)
        est = float(np.sqrt((eta**2).sum()))
        rec = {"cycle": cyc, "n_elements": int(mesh.n_elements), "n_dofs": int(mesh.n_dofs), **info,
               "volume_fraction": float(mesh.measures() @ xphys / mesh.measures().sum()),
               "est_rel_error": est / np.sqrt(abs(energy) + est**2),
               "grayness": float(np.mean(4 * xphys * (1 - xphys))), "time_s": res.runtime_s,
               **M.quality_summary(mesh)}
        if verbose:
            print(rec)
        if last:
            cycles.append(rec)
            break
        # --- combined refinement indicator
        mark_err = dorfler_mark(eta, opts.theta_error)
        g = density_gradient_indicator(mesh, xphys)
        mark_des = g > opts.grad_threshold
        h = mesh.element_size()
        target = h.copy()
        refine = mark_err | mark_des
        target[refine] = h[refine] * 0.5
        coarsen = (~refine) & (xphys < opts.void_threshold)
        target[coarsen] = h[coarsen] * 2.0
        rec.update({"refined": int(refine.sum()), "marked_error": int(mark_err.sum()),
                    "marked_design": int(mark_des.sum()), "coarsened": int(coarsen.sum())})
        cycles.append(rec)
        t0 = time.perf_counter()
        new = remesh(spec, mesh, target, opts.h_max, opts.h_min, gradation=opts.gradation)
        x_new = transfer_element_field(mesh, x, new)
        s_new, v_new = passive_fn(new)
        fixed = np.zeros(new.n_elements, bool)
        fixed[s_new] = fixed[v_new] = True
        x_new[s_new], x_new[v_new] = 1.0, 0.0
        x0 = preserve_volume(x_new, new.measures(), volfrac, fixed)
        rec["remesh_transfer_s"] = time.perf_counter() - t0
        mesh = new
    return {"result": res, "cycles": cycles, "runtime_s": time.perf_counter() - t_start}
