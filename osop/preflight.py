# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Checks before a topology optimization runs: is the stress limit attainable, are there stress
singularities, and how long and how much memory will the run take.

:func:`preflight` analyses the solid part once (one factorization, which also gives the memory of
the direct solver) and, for problems with a stress limit, runs a short compliance-only design
on the same mesh. It returns plain-language warnings and estimates; nothing is changed.

For the gradient-based methods the time of one iteration is measured with the run's own response
model on the starting mesh. On the robustness matrix the run-time estimate was within a factor
of 1.5 of the measured time for SIMP and the gradient-based methods (0.45-1.4); for OC with a
frequency objective and for BESO it is an upper bound, since they usually stop early.
"""
from __future__ import annotations

import os
import time

import numpy as np
import scipy.sparse.linalg as spla

from .fem import element_stress, von_mises
from .fem.solver import Assembler, assemble_loads, dirichlet_dofs

# solves per optimizer iteration (one load case); the eigenvalue responses cost several
# factorizations per iteration (shift-invert Lanczos), the adjoints of stress / buckling one more each
_SOLVES = {"compliance": 1.0, "volume": 1.0, "stress": 2.0, "frequency": 3.0, "buckling": 8.0}
# gradient-based methods: response evaluations per iteration (GCMMA's inner loops evaluate the
# responses again) and growth of the evaluation time with the number of DOF
NLP_EVALS_PER_ITER = {"mma": 1.0, "gcmma": 1.6, "ipopt": 1.3, "slsqp": 1.1}
P_NLP = 1.0
# share of the iteration limit (outer x inner_iter) the gradient-based runs used, fitted on the
# robustness matrix (4 parts, 25 runs; measured / estimated time 0.64-1.53 for the static
# responses): loops stop early when they converge. Bound formulations (frequency objective,
# buckling) run to their limits; the frequency objective also costs more per iteration on the
# refined meshes (mode switching), 1.5 matched the L-bracket and the three runs past 600 s.
NLP_ITER_FRACTION = {"static": 0.57, "frequency_constraint": 0.4, "bound": 1.0, "frequency_objective": 1.5}


def _facet_measure(nodes: np.ndarray, f: np.ndarray) -> float:
    if f.size == 0:
        return 0.0
    if nodes.shape[1] == 2:
        return float(np.linalg.norm(nodes[f[:, 1]] - nodes[f[:, 0]], axis=1).sum())
    a, b, c = nodes[f[:, 0]], nodes[f[:, 1]], nodes[f[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    if f.shape[1] >= 4 and f.shape[1] != 6:                 # quadrilateral facets: two triangles
        d = nodes[f[:, 3]]
        area += 0.5 * np.linalg.norm(np.cross(c - a, d - a), axis=1)
    return float(area.sum())


def _boundary_facets(mesh) -> tuple[np.ndarray, np.ndarray]:
    """Boundary facets (corner nodes) of a linear triangle or tetrahedron mesh and the element of each."""
    lin = mesh.linear() if mesh.order > 1 else mesh
    E = lin.elements
    if lin.etype == "tri3":
        loc = [(0, 1), (1, 2), (2, 0)]
    elif lin.etype == "tet4":
        loc = [(0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2)]
    else:
        return np.zeros((0, lin.dim), int), np.zeros(0, int)
    F = np.vstack([E[:, list(c)] for c in loc])
    owner = np.tile(np.arange(len(E)), len(loc))
    key = np.sort(F, axis=1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    once = cnt[inv.ravel()] == 1
    return F[once], owner[once]


def concave_nodes(mesh, angle_deg: float = 60.0) -> np.ndarray:
    """Nodes on sharp re-entrant (concave) corners (2D) or edges (3D) of the boundary, where the
    elastic stress is singular. Two boundary facets that meet at more than ``angle_deg`` (normals)
    with a concave turn mark a corner; a fillet resolved by the mesh turns in smaller steps (a 90
    degree fillet over two or more facets: 45 degrees or less) and is not marked. Triangle /
    tetrahedron meshes only (empty otherwise)."""
    F, owner = _boundary_facets(mesh)
    if len(F) == 0:
        return np.zeros(0, int)
    X = mesh.nodes
    cen_el = (mesh.linear() if mesh.order > 1 else mesh).centroids()[owner]
    if mesh.dim == 2:
        t = X[F[:, 1]] - X[F[:, 0]]
        n = np.column_stack([t[:, 1], -t[:, 0]])
    else:
        n = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]])
    cf = X[F].mean(axis=1)
    n = n / np.linalg.norm(n, axis=1, keepdims=True)
    n *= np.where(((cf - cen_el) * n).sum(axis=1) < 0, -1.0, 1.0)[:, None]     # outward
    # facet pairs sharing a vertex (2D) or an edge (3D)
    k = mesh.dim - 1
    pairs = {}
    for i, f in enumerate(F):
        subs = [(int(v),) for v in f] if k == 1 else [tuple(sorted((int(f[a]), int(f[b]))))
                                                         for a, b in ((0, 1), (1, 2), (2, 0))]
        for s in subs:
            pairs.setdefault(s, []).append(i)
    cosmax = np.cos(np.radians(angle_deg))
    out = set()
    for s, fs in pairs.items():
        if len(fs) != 2:
            continue
        i, j = fs
        if n[i] @ n[j] > cosmax:
            continue                                            # nearly flat
        if (cf[j] - cf[i]) @ n[i] > 1e-12 * np.ptp(X):          # facet j lies outside facet i's plane: concave
            out.update(s)
    return np.array(sorted(out), int)


def free_rigid_motions(mesh, fixed_dofs: np.ndarray) -> list[str]:
    """Rigid-body motions (translations, rotations) that the supports leave free, for each
    connected piece of the mesh: ``["x translation", ...]`` (empty if every piece is held).

    A motion is free when it is a combination of the rigid modes of a piece that vanishes on
    all the supported degrees of freedom of that piece."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    dim = mesh.dim
    el = mesh.elements
    ne, k = el.shape
    A = sp.csr_matrix((np.ones(ne * k), (np.repeat(np.arange(ne), k), el.ravel())), shape=(ne, mesh.n_nodes))
    ncomp, lab = connected_components(A.T @ A, directed=False)
    used = np.zeros(mesh.n_nodes, bool)
    used[el.ravel()] = True
    fixed = np.zeros(mesh.n_nodes * dim, bool)
    fixed[np.asarray(fixed_dofs, int)] = True
    names = ["x translation", "y translation"] + (["z translation", "rotation about x", "rotation about y",
                                                   "rotation about z"] if dim == 3 else ["rotation"])
    out = []
    for c in np.unique(lab[used]):
        nodes = np.flatnonzero((lab == c) & used)
        X = mesh.nodes[nodes] - mesh.nodes[nodes].mean(axis=0)
        scale = max(np.abs(X).max(), 1e-30)
        X = X / scale
        n = len(nodes)
        modes = []
        for d in range(dim):                                         # translations
            m = np.zeros((n, dim)); m[:, d] = 1.0; modes.append(m)
        if dim == 2:
            modes.append(np.column_stack([-X[:, 1], X[:, 0]]))
        else:
            for a in range(3):                                       # rotations about x, y, z
                w = np.zeros(3); w[a] = 1.0; modes.append(np.cross(w, X))
        R = np.stack([m.ravel() for m in modes], axis=1)            # (n*dim, n_modes)
        rows = fixed[(nodes[:, None] * dim + np.arange(dim)).ravel()]
        Rf = R[rows]
        if Rf.shape[0] == 0:
            free = list(range(R.shape[1]))
        else:                                      # null space of Rf from the small Gram matrix
            ev, V = np.linalg.eigh(Rf.T @ Rf)
            null = V[:, ev < 1e-12 * max(ev.max(), 1.0)].T
            if len(null):                          # name the free motions: pivoted QR picks
                from scipy.linalg import qr        # independent rigid modes of the null space
                free = sorted(int(i) for i in qr(null, pivoting=True)[2][: len(null)])
            else:
                free = []
        if free:
            where = "" if ncomp == 1 else f" (piece with {n} nodes)"
            out += [names[i] + where for i in free]
    return out


def _memory_bytes(nnz: int) -> float:
    return 12.0 * nnz          # values (8) + row indices (4) of the LU factors


def _solver_memory(ls, K, n_free: int) -> float:
    """Memory of the linear solver after one solve: PARDISO reports its factor memory (iparm 15-17,
    in KB); for the iterative solvers, the matrix and a multigrid hierarchy of about twice its
    size."""
    from .fem.linsolve import _Pardiso
    for entry in ls._fact.values():
        be = entry[2]
        if isinstance(be, _Pardiso):
            ip = be.ps.iparm
            kb = max(float(ip[14]), float(ip[15]) + float(ip[16]))
            if kb > 0:
                return kb * 1024.0
    nnz_ff = K.nnz * n_free / max(K.shape[0], 1)
    return 3.0 * _memory_bytes(nnz_ff)


def _available_memory() -> float | None:
    try:
        return float(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (ValueError, OSError, AttributeError):
        return None


def _iterations(opt: dict, method: str, objective: str, adaptive: dict | None) -> tuple[float, float]:
    """(iterations on intermediate meshes, iterations on the final mesh); upper bounds, since
    OC, BESO and the frequency OC stop early when they converge."""
    if method in ("simp", "beso"):
        default = 100 if method == "simp" and objective != "frequency" else 300
        final = float(opt.get("max_iter", default))
        inter = 0.0
        if adaptive:
            final = float(adaptive.get("final_iters", 150))
            inter = adaptive.get("cycles", 3) * float(adaptive.get("iters_per_cycle", 25))
        return inter, final
    from .opt.gradient import NLPOptions
    kinds = {c["type"] for c in opt.get("constraints", [])}
    o = NLPOptions(objective=objective, constraints=[{"type": t, "limit": 1.0} for t in kinds or {"volume"}],
                   **{k: opt[k] for k in ("outer", "inner_iter") if k in opt})
    per_outer = float(o.inner_iter)
    final = o.outer * per_outer
    inter = adaptive.get("cycles", 3) * adaptive.get("iters_per_cycle", 3) * per_outer if adaptive else 0.0
    return inter, final


def _time_nlp_iteration(project: dict, mesh, mat, lcs, opt: dict, method: str) -> float:
    """Seconds of one evaluation of all responses and gradients of the gradient-based optimizer
    (state, adjoint and eigenvalue solves, sensitivities, filter) on ``mesh``, measured with the
    run's own response model: a first evaluation sets up the solvers, the second is timed."""
    from .fem import linsolve
    from .opt.gradient import _Responses
    from .opt.topology import TopologyProblem
    from .workflow import _nlp_options, _passive_fn, _point_masses, load_case_weights
    no = _nlp_options({k: v for k, v in opt.items() if k != "adaptive"}, method)
    s, v = _passive_fn(opt)(mesh)
    prob = TopologyProblem(mesh, mat, lcs, s, v, None if no.objective == "frequency" else load_case_weights(project))
    sv = project.get("solver", {})
    with linsolve.configure(sv.get("method", "auto"), rtol=sv.get("rtol"), pc=sv.get("pc")):
        resp = _Responses(prob, no, _point_masses(opt.get("point_masses"), mesh))
        x = np.full(resp.n, 0.5)
        if resp.bound:
            x[-1] = 0.5
        resp._scaled(x)
        ts = time.perf_counter()
        x[: resp.ne] = 0.45
        resp._scaled(x)
        return time.perf_counter() - ts


def preflight(project: dict, mesh=None, quick_design: bool = True, budget_s: float = 60.0) -> dict:
    """Checks before a topology optimization. Returns ``{"warnings": [...], "notes": [...],
    "estimate": {...}, "stress": {...}}``; every warning is a sentence for the user."""
    from .workflow import (_passive_fn, _topology_kind, adaptive_setting, build_loadcase_fn,
                           build_material, build_mesh)
    t0 = time.perf_counter()
    opt = project.get("optimization") or {}
    warnings, notes = [], []
    mesh = mesh if mesh is not None else build_mesh(project)
    mat = build_material(project)
    lcs = build_loadcase_fn(project)(mesh)
    lc = lcs[0] if isinstance(lcs, (list, tuple)) else lcs
    objective, method = _topology_kind(opt)
    cons = opt.get("constraints", [])
    kinds = {c["type"] for c in cons}

    # -- one analysis of the solid part: time, memory, stresses
    K = Assembler(mesh, mat).K()
    fixed, values = dirichlet_dofs(mesh, lc.bcs)
    mask = np.ones(K.shape[0], bool)
    mask[fixed] = False
    free = np.flatnonzero(mask)
    F = assemble_loads(mesh, lc)
    rigid = free_rigid_motions(mesh, fixed)
    if rigid:
        warnings.append("The supports do not hold the part: it can move as a rigid body (free: " + ", ".join(rigid)
                        + "). The stiffness matrix is singular; add supports (boundary_conditions) so that every "
                        "piece is held in all directions.")
        return {"warnings": warnings, "notes": notes, "estimate": {}, "stress": {}, "singular": True,
                "time_s": time.perf_counter() - t0}
    ts = time.perf_counter()
    # solve with the solver the run will use (a direct factorization is out of reach for the
    # largest models, so the check must not insist on one)
    from .fem import linsolve
    sv = project.get("solver", {})
    lmethod = linsolve.resolve(sv.get("method", "auto"), len(free), mesh.dim, loop=True)
    if lmethod == "petsc-mpi":
        lmethod = "petsc"
    try:
        if lmethod == "superlu":
            lu = spla.splu(K[free][:, free].tocsc())
            u = np.zeros(K.shape[0])
            u[fixed] = values
            u[free] = lu.solve(F[free] - K[free][:, fixed] @ values)
            mem_factor = _memory_bytes(lu.L.nnz + lu.U.nnz)
        else:
            ls = linsolve.LinearSolver(lmethod, nodes=mesh.nodes, rtol=1e-8)
            u = ls.solve(K, F, fixed, values)
            mem_factor = _solver_memory(ls, K, len(free))
    except RuntimeError as exc:
        warnings.append("The stiffness matrix of the solid part is singular: the supports do not prevent "
                        f"rigid-body motion, or the part is in several pieces ({exc}).")
        return {"warnings": warnings, "notes": notes, "estimate": {}, "stress": {}, "singular": True,
                "time_s": time.perf_counter() - t0}
    t_solve = time.perf_counter() - ts
    if t_solve < 2.0:
        # the first solve includes start-up costs (imports, thread pools, symbolic analysis
        # caches) that dominate on small models: time a second, fresh solve instead
        ts = time.perf_counter()
        if lmethod == "superlu":
            spla.splu(K[free][:, free].tocsc()).solve(F[free])
        else:
            linsolve.LinearSolver(lmethod, nodes=mesh.nodes, rtol=1e-8).solve(K, F, fixed, values)
        t_solve = min(t_solve, time.perf_counter() - ts)
    vm = von_mises(element_stress(mesh, mat, u))
    stress = {"solid_max": float(vm.max()), "solid_p99": float(np.percentile(vm, 99))}

    # -- singularities: point loads / supports on few nodes, stress peak at a concave edge or a load / support
    h = float(project.get("mesh", {}).get("h", np.cbrt(mesh.measures().mean()) * 1.5))
    for kind, items in (("load", project.get("loads", [])), ("support", project.get("boundary_conditions", []))):
        for it in items:
            sets = it.get("set")
            for s in ([sets] if isinstance(sets, str) else sets or []):
                nn = len(mesh.node_sets.get(s, []))
                meas = _facet_measure(mesh.nodes, mesh.facet_sets[s]) if s in mesh.facet_sets else 0.0
                small = meas < (h ** (mesh.dim - 1)) * 1.5
                if nn and (nn <= 3 or small):
                    warnings.append(f"The {kind} on '{s}' acts on {nn} node(s) / a region smaller than about one "
                                    f"element: a point {kind}. Its stress is singular (it grows when the mesh is "
                                    "refined), so a stress limit cannot be met there; spread it over a larger face "
                                    "or keep that region solid (passive_solid) and outside the stress check.")
    near = None
    if "stress" in kinds or objective == "stress":
        top = np.argsort(vm)[-max(3, len(vm) // 200):]                 # top 0.5 % of the elements
        conn = (mesh.linear() if mesh.order > 1 else mesh).elements[top]
        cav = set(concave_nodes(mesh).tolist())
        loaded = set()
        for it in project.get("loads", []) + project.get("boundary_conditions", []):
            sets = it.get("set")
            for s in ([sets] if isinstance(sets, str) else sets or []):
                loaded.update(mesh.node_sets.get(s, []).tolist())
        at_edge = np.mean([bool(cav & set(e)) for e in conn.tolist()])
        at_bc = np.mean([bool(loaded & set(e)) for e in conn.tolist()])
        if at_edge > 0.3:
            near = "re-entrant corner"
            warnings.append("The highest stresses of the solid part are at a sharp re-entrant corner or edge. "
                            "The elastic stress there is singular: it keeps growing as the mesh is refined, which "
                            "makes a stress limit mesh-dependent and can make it unattainable. Round the corner "
                            "(fillet) in the CAD model if possible.")
        elif at_bc > 0.3:
            near = "load or support"
            warnings.append("The highest stresses of the solid part are next to a load or a support, where the "
                            "stress depends on how the load is applied and on the mesh. Consider keeping that "
                            "region solid (passive_solid).")
    stress["peak_location"] = near

    # -- is the stress limit attainable?
    limit = next((float(c["limit"]) for c in cons if c["type"] == "stress"), None)
    vol = next((float(c["limit"]) for c in cons if c["type"] == "volume"), opt.get("volfrac"))
    if limit is not None:
        stress["limit"] = limit
        stress["unattainable"] = bool(limit < stress["solid_p99"])
        if limit < stress["solid_p99"]:
            warnings.append(f"The stress limit {limit:.4g} is below the stress of the SOLID part ({stress['solid_p99']:.4g}, "
                            "99th percentile): even with all material the limit is exceeded, so the problem is "
                            "almost certainly infeasible. Raise the limit, reduce the load or enlarge the part.")
        elif quick_design and vol and t_solve * 30 < budget_s:
            from .opt.stress import StressModel
            from .opt.topology import SIMPOptions, TopologyProblem, run_simp
            s, v = _passive_fn(opt)(mesh)
            prob = TopologyProblem(mesh, mat, lcs, s, v)
            rmin = float(opt.get("rmin", 2.0 * h))
            r = run_simp(prob, SIMPOptions(volfrac=float(vol), rmin=rmin, max_iter=30))
            sig = StressModel(prob, 3.0, 0.5, 8.0, Emin=1e-9).evaluate(r.xphys, gradient=False)["sigma"]
            sc = float(max(np.max(x) for x in sig))
            stress["compliance_design_max"] = sc
            ratio = limit / sc
            if ratio < 0.5:
                warnings.append(f"The minimum-compliance design at V = {vol:g} reaches a von Mises stress of {sc:.4g}; "
                                f"the limit {limit:.4g} asks for {100 * (1 - ratio):.0f}% less. Such large reductions often "
                                "end infeasible or need much more material: expect a difficult run, or raise the "
                                "volume limit.")
            elif ratio < 1:
                notes.append(f"The minimum-compliance design reaches {sc:.4g}; the stress limit {limit:.4g} is active "
                             f"(a {100 * (1 - ratio):.0f}% reduction): the constraint shapes the design.")
            else:
                notes.append(f"The minimum-compliance design already meets the stress limit ({sc:.4g} <= {limit:.4g}): "
                             "the stress constraint will probably be inactive.")

    # -- buckling with linear tetrahedra: the load factors converge slowly with the mesh
    if ("buckling" in kinds or objective == "buckling") and mesh.etype in ("tet4", "tri3"):
        notes.append("Buckling with linear elements: the load factors fall as the mesh is refined (on the "
                     "robustness L-bracket, solid part: 1082 at h = 4, 762 at h = 2, 708 at h = 1.5). A design "
                     "that meets the buckling limit on a coarse mesh may not meet it on a finer one; check the "
                     "result with a finer mesh or quadratic elements (mesh.order 2).")

    # -- time and memory
    ad = adaptive_setting(project)
    a = ad["options"] if ad["used"] else None
    inter, final = _iterations(opt, method, objective, a)
    per = max(_SOLVES.get(objective, 1.0), max((_SOLVES.get(k, 1.0) for k in kinds), default=1.0))
    if method == "gcmma":
        per *= 2.0
    n_lc = len(lcs) if isinstance(lcs, (list, tuple)) else 1
    per *= n_lc
    h_mesh = float(project.get("mesh", {}).get("h", h))
    # growth of the solve time with the DOF: SuperLU's fill grows fast in 3D; PARDISO (analysis
    # reused) and the multigrid solvers grow almost linearly at the sizes of these runs
    p = 1.4 if (mesh.dim == 3 and lmethod == "superlu" and not linsolve.pardiso_available()) else 1.0
    # Calibrated on measured runs (robustness matrix, examples): the final adaptive mesh has
    # about 1.5 (h / h_min)^(dim-1) times the DOF of the uniform mesh, the intermediate meshes
    # about 0.45 times that; besides the solves, an iteration costs about c_iter seconds per DOF
    # (filter, sensitivities, update; more for the NLP methods).
    if a:
        grow = float(np.clip(1.5 * (h_mesh / float(a.get("h_min", h_mesh / 2))) ** (mesh.dim - 1), 1.0, 12.0))
        g_inter = max(0.45 * grow, 0.3)
    else:
        grow = g_inter = 1.0
    nlp = method not in ("simp", "beso")
    c_iter = 2e-5 * (2.0 if nlp else 0.2 if method == "beso" else 1.0)
    dof = float(mesh.n_dofs)

    t_eval = None
    if nlp and t_solve * per < budget_s / 6:
        # measure one evaluation of the run's own responses (solves, eigenvalues, adjoints,
        # sensitivities, filter) instead of modelling it from the solve time
        try:
            t_eval = _time_nlp_iteration(project, mesh, mat, lcs, opt, method)
        except Exception:
            t_eval = None

    def t_iter(g):
        if t_eval is not None:
            if objective == "frequency":
                frac = NLP_ITER_FRACTION["frequency_objective"]
            elif objective == "buckling" or "buckling" in kinds:
                frac = NLP_ITER_FRACTION["bound"]
            elif "frequency" in kinds:
                frac = NLP_ITER_FRACTION["frequency_constraint"]
            else:
                frac = NLP_ITER_FRACTION["static"]
            return frac * NLP_EVALS_PER_ITER.get(method, 1.0) * t_eval * g ** P_NLP
        return per * t_solve * g ** p + c_iter * dof * g

    t_inter = inter * t_iter(g_inter)
    t_final = final * t_iter(grow)
    est_time = t_inter + t_final
    est_mem = mem_factor * grow ** 1.5
    avail = _available_memory()
    estimate = {"dof": int(mesh.n_dofs), "solve_s": round(t_solve, 4), "solves_per_iteration": per,
                "evaluation_s": None if t_eval is None else round(t_eval, 4), "mesh_growth": round(grow, 3),
                "mesh_growth_intermediate": round(g_inter, 3), "iterations_intermediate": int(inter),
                "iterations_final": int(final),
                "iterations": int(inter + final), "time_s": round(est_time, 1),
                "upper_bound": not nlp,      # OC and BESO usually converge before the iteration limit
                "time_range_s": [round(est_time / 2, 1), round(est_time * 2, 1)],
                "memory_mb": round(est_mem / 2 ** 20, 1), "linear_solver": lmethod,
                "available_memory_mb": None if avail is None else round(avail / 2 ** 20)}
    if avail is not None and est_mem > 0.7 * avail:
        warnings.append(f"The linear solver ({lmethod}) will need about {est_mem / 2 ** 30:.1f} GB, close to or above the free "
                        f"memory ({avail / 2 ** 30:.1f} GB): use a coarser mesh (mesh.h), or solver.method 'petsc' (iterative, also in parallel with mpiexec).")
    if est_time > 900:
        def _fmt(t):
            return f"{t / 3600:.1f} h" if t >= 3600 else f"{t / 60:.0f} min"
        what = "at most about" if not nlp else "about"
        tips = ["a coarser mesh (mesh.h)"]
        if a:
            tips.append('a uniform mesh ("adaptive": false) or fewer adaptive cycles')
        if nlp:
            tips.append('fewer outer loops ("outer") or fewer iterations ("inner_iter")')
        warnings.append(f"Estimated run time {what} {_fmt(est_time)} (range {_fmt(est_time / 2)} to "
                        f"{_fmt(est_time * 2)}). For a first look, use " + ", ".join(tips) + ".")
    return {"warnings": warnings, "notes": notes, "estimate": estimate, "stress": stress,
            "time_s": round(time.perf_counter() - t0, 2)}
