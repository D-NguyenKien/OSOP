# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Gradient-based topology optimization with a general nonlinear programming solver.

The density-based (SIMP) problem

    minimise    f(x)
    subject to  g_j(x) <= 0,   j = 1..m,   0 <= x_e <= 1,

is handed to IPOPT (interior point, Wachter & Biegler 2006, through cyipopt) with
limited-memory quasi-Newton Hessians, or to SciPy's SLSQP for small problems. Unlike the
Optimality Criteria and BESO, this allows any combination of objective and constraints,
including hard (local) stress constraints and the bound formulation of eigenvalue problems.

Responses (all with analytic adjoint sensitivities, chained through the density filter and
the optional Heaviside projection):

==============  ==========================================  =================================
name            objective                                   constraint {"type", "limit"}
==============  ==========================================  =================================
``volume``      volume fraction                             V / limit - 1 <= 0
``compliance``  weighted compliance c / c0                  c / limit - 1 <= 0
``stress``      p-norm von Mises stress                     c_n PN_k / limit - 1 <= 0 (each case)
``frequency``   max beta, beta <= lambda_i / lambda_0       1 - lambda_i / lambda_lim <= 0
``buckling``    max beta, beta <= P_i / P_0                 1 - P_i / limit <= 0
==============  ==========================================  =================================

Stress: qp-relaxed centroid von Mises stresses sigma_e = x_e^q sqrt(s_e^T V s_e) of all
elements, aggregated by the p-norm PN (osop.opt.stress.StressModel). The p-norm differs from
the maximum, so the constraint uses the adaptive normalisation of Le et al. (2010):
c_n = max(sigma) / PN is updated after every outer loop (damped), which makes the constraint
converge to max(sigma) <= limit.

Frequency: the bound formulation (Du & Olhoff 2007) maximises an extra variable beta with
beta <= lambda_i / lambda_0 for all computed eigenvalues, so repeated eigenvalues and mode
switching are handled without non-differentiability. A frequency constraint (limit in Hz,
consistent units) requires every computed eigenvalue to stay above (2 pi f)^2.

Buckling: linear buckling load factors P_i of the first load case (osop.opt.buckling; the
geometric stiffness uses the stress interpolation x^p without Emin, so void elements cannot
buckle). The objective maximises the lowest load factor with the same bound formulation; the
constraint keeps the ``n_modes`` lowest load factors above ``limit`` (a factor on the applied
load, e.g. 2 = buckling safety factor 2).

The run is split into ``outer`` loops of at most ``inner_iter`` solver iterations, each
warm-started from the previous design: the projection sharpness is doubled (continuation)
and the stress normalisation updated between them.

IPOPT is an optional dependency (Eclipse Public License 2.0, COIN-OR); install it with
``pip install cyipopt`` after installing the Ipopt library (e.g. ``apt install
coinor-libipopt-dev liblapack-dev libblas-dev`` or ``conda install -c conda-forge cyipopt``).
OSOP only calls it; no IPOPT code is part of OSOP.

References: A. Wachter, L.T. Biegler, Math. Program. 106 (2006) 25-57; C. Le, J. Norato,
T. Bruns, C. Ha, D. Tortorelli, Struct. Multidisc. Optim. 41 (2010) 605-620; J. Du,
N. Olhoff, Struct. Multidisc. Optim. 34 (2007) 91-110.
"""
from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass, field

import numpy as np

from ..fem.solver import Assembler
from .buckling import BucklingModel
from .frequency import FrequencyModel
from .stress import StressModel
from .topology import DensityMap, LoadStates, SIMPOptions, TopologyProblem

OBJECTIVES = ("compliance", "volume", "stress", "frequency", "buckling")
CONSTRAINTS = ("volume", "compliance", "stress", "frequency", "buckling")
BOUND_OBJECTIVES = ("frequency", "buckling")      # max-min eigenvalue problems (bound formulation)
SOLVERS = ("ipopt", "mma", "gcmma", "slsqp")


def ipopt_available() -> bool:
    try:
        import cyipopt  # noqa: F401
    except ImportError:
        return False
    return True


@dataclass
class NLPOptions:
    objective: str = "compliance"
    constraints: list = field(default_factory=lambda: [{"type": "volume", "limit": 0.5}])
    penal: float = 3.0
    rmin: float = 1.5                # density filter radius (length units)
    Emin: float = 1e-9
    projection: bool = False         # Heaviside projection with continuation over the outer loops
    beta: float = 1.0
    beta_max: float = 8.0
    eta: float = 0.5
    pnorm: float = 8.0               # stress aggregation exponent
    q: float = 0.5                   # stress relaxation exponent
    n_modes: int = 4                 # eigenvalues used by the frequency responses
    outer: int | None = None         # outer loops (default 5; volume objective 8; frequency 20)
    inner_iter: int | None = None    # solver iterations per outer loop (default 100; volume 60; frequency 30)
    tol: float = 1e-5                # solver tolerance (scaled problem)
    scale: float = 1.0               # extra factor on the automatically scaled objective and constraints
    move: float | None = None        # move limit on the densities per outer loop (default: none;
                                     # 0.2 for the volume objective, 0.1 for the frequency objective)
    outer_tol: float = 1e-3          # stop when the mean density change between loops is below this
    solver: str = "ipopt"            # 'ipopt', 'mma', 'gcmma' or 'slsqp' (dense; small problems only)
    hessian: str = "lbfgs"           # IPOPT Hessian: 'lbfgs' (limited-memory quasi-Newton) or 'exact'
                                     # (compliance and volume functions only; dense, a few thousand elements)
    x0: float | None = None          # initial uniform density (default: volume limit or 0.5)
    fallback: str | None = "mma"     # IPOPT only: solver that repeats and continues an outer loop
                                     # in which IPOPT fails (restoration failure, error, exception)
    verbose: bool = False

    def __post_init__(self):
        if self.objective not in OBJECTIVES:
            raise ValueError(f"objective must be one of {OBJECTIVES}")
        # the bound formulation needs short outer loops with a trust region: eigenvalues
        # switch order and a long interior-point run drifts far from feasibility
        # Minimum volume drives densities to zero, where a large step can cut a load path that
        # the stress constraint then cannot restore: it also works in shorter loops with a move limit.
        freq, vol = self.objective in BOUND_OBJECTIVES, self.objective == "volume"
        if self.outer is None:
            self.outer = 20 if freq else 8 if vol else 5
        if self.inner_iter is None:
            self.inner_iter = 30 if freq else 60 if vol else 100
        if self.move is None and (freq or vol):
            self.move = 0.1 if freq else 0.2
        if self.move is not None and not 0 < self.move <= 1:
            raise ValueError("move must be in (0, 1]")
        if self.solver not in SOLVERS:
            raise ValueError(f"solver must be one of {SOLVERS}")
        if self.fallback not in (None, "mma", "gcmma"):
            raise ValueError("fallback must be 'mma', 'gcmma' or None")
        if self.hessian not in ("lbfgs", "exact"):
            raise ValueError("hessian must be 'lbfgs' or 'exact'")
        types = []
        for c in self.constraints:
            if c.get("type") not in CONSTRAINTS:
                raise ValueError(f"constraint type must be one of {CONSTRAINTS}, got {c.get('type')!r}")
            if not float(c.get("limit", 0)) > 0:
                raise ValueError(f"constraint {c['type']!r} needs a positive 'limit'")
            types.append(c["type"])
        if self.objective in types:
            raise ValueError(f"'{self.objective}' cannot be both objective and constraint")
        if self.objective in ("compliance", "stress", "frequency", "buckling") and "volume" not in types:
            raise ValueError(f"objective '{self.objective}' needs a volume constraint")
        if self.objective == "volume" and not types:
            raise ValueError("objective 'volume' needs at least one constraint (e.g. stress)")
        if not 0 < self.q < self.penal:
            raise ValueError("q must satisfy 0 < q < penal")
        if self.hessian == "exact":
            if self.solver != "ipopt":
                raise ValueError("the exact Hessian is used by IPOPT only")
            if not set(types) | {self.objective} <= {"compliance", "volume"}:
                raise ValueError("the exact Hessian is available for compliance and volume functions only; "
                                 "use hessian='lbfgs' for stress, frequency and buckling")


@dataclass
class NLPResult:
    mesh: object
    x: np.ndarray
    xphys: np.ndarray
    objective: str
    objective_value: float           # unscaled value (frequency: omega_1 in rad per time unit)
    responses: dict                  # volume_fraction, compliance, max_von_mises, frequencies, ...
    constraints: list                # [{type, limit, value, satisfied}]
    history: list
    converged: bool
    messages: list
    runtime_s: float

    @property
    def grayness(self) -> float:
        return float(np.mean(4 * self.xphys * (1 - self.xphys)))

    @property
    def feasible(self) -> bool:
        return all(c["satisfied"] for c in self.constraints)


class _Responses:
    """All responses and their gradients with respect to the design vector z (= x, plus the
    bound variable beta for the frequency objective), cached per design."""

    def __init__(self, problem: TopologyProblem, opts: NLPOptions, point_masses=None):
        self.problem, self.opts = problem, opts
        mesh = problem.mesh
        self.ne = mesh.n_elements
        self.v = mesh.measures()
        self.Vtot = self.v.sum()
        self.dmap = DensityMap(mesh, SIMPOptions(rmin=opts.rmin, projection=opts.projection, beta=opts.beta,
                                                 beta_max=opts.beta_max, eta=opts.eta),
                               problem.passive_solid, problem.passive_void)
        kinds = {opts.objective} | {c["type"] for c in opts.constraints}
        self.need_stress = "stress" in kinds
        self.need_static = bool(kinds & {"compliance", "stress"})
        self.need_eigen = "frequency" in kinds
        self.need_buckling = "buckling" in kinds
        if self.need_stress:
            self.smodel = StressModel(problem, opts.penal, opts.q, opts.pnorm, Emin=opts.Emin)
            self.asm, self.loads = self.smodel.asm, self.smodel.loads
        elif self.need_static:
            self.asm, self.loads = Assembler(mesh, problem.material), LoadStates(problem)
        if self.need_eigen:
            self.fmodel = FrequencyModel(problem, opts.penal, opts.Emin, point_masses)
        if self.need_buckling:
            self.bmodel = BucklingModel(problem, opts.penal, opts.Emin)
        self.bound = opts.objective in BOUND_OBJECTIVES
        self.bound_key = "lam0" if opts.objective == "frequency" else "P0"
        self.n = self.ne + (1 if self.bound else 0)
        self.cnorm = None                # stress normalisation per load case
        self.fscale, self.gscale = None, None
        self.ref = {}                    # c0, PN0, lambda0 for scaling
        self._key, self._val = None, None
        self.n_evals = 0

    # ------------------------------------------------------------------ raw responses
    def analyse(self, x: np.ndarray) -> dict:
        o = self.opts
        xp, dp = self.dmap.physical(x)
        out = {"xp": xp, "dp": dp, "volume": float(self.v @ xp / self.Vtot), "dvolume": self.v / self.Vtot}
        if self.need_stress:
            r = self.smodel.evaluate(xp)
            ce = self.loads.energy(self.asm.Ke0, self.asm.edofs, r["u"])
            out.update(compliance=r["compliance"], u=r["u"],
                       dcompliance=-o.penal * (1 - o.Emin) * xp ** (o.penal - 1) * ce,
                       pn=r["pn"], dpn=r["grads"], sigma=r["sigma"],
                       max_von_mises=max(float(s.max()) for s in r["sigma"]))
        elif self.need_static:
            c, us = self.loads.solve(self.asm.K(o.Emin + (1 - o.Emin) * xp ** o.penal))
            ce = self.loads.energy(self.asm.Ke0, self.asm.edofs, us)
            out.update(compliance=c, u=us, dcompliance=-o.penal * (1 - o.Emin) * xp ** (o.penal - 1) * ce)
        if self.need_eigen:
            r, dE, drho = self.fmodel.eigen(xp, o.n_modes)
            out.update(eigenvalues=r.eigenvalues, frequencies=r.frequencies,
                       deig=[self.fmodel.sensitivity(r, k, dE, drho) for k in range(len(r.eigenvalues))])
        if self.need_buckling:
            rb = self.bmodel.evaluate(xp, o.n_modes)
            out.update(load_factors=rb["load_factors"], dload=rb["grads"])
        self.n_evals += 1
        return out

    def at(self, z: np.ndarray) -> dict:
        key = z.tobytes()
        if key != self._key:
            self._key, self._val = key, self._scaled(z)
        return self._val

    # ------------------------------------------------------------------ scaled NLP functions
    def _scaled(self, z: np.ndarray) -> dict:
        o, ne = self.opts, self.ne
        x = z[:ne]
        a = self.analyse(x)
        bp = lambda g: self.dmap.backprop(g, a["dp"])                    # noqa: E731
        ref = self.ref
        if "c0" not in ref and "compliance" in a:
            ref["c0"] = a["compliance"]
        if "pn0" not in ref and "pn" in a:
            ref["pn0"] = float(max(a["pn"]))
        if "lam0" not in ref and "eigenvalues" in a:
            ref["lam0"] = float(a["eigenvalues"][0])
        if "P0" not in ref and "load_factors" in a:
            ref["P0"] = float(a["load_factors"][0])
        if self.need_stress and self.cnorm is None:
            self.cnorm = np.ones(len(a["pn"]))
        f, df = 0.0, np.zeros(self.n)
        if o.objective == "compliance":
            f, df[:ne] = a["compliance"] / ref["c0"], bp(a["dcompliance"]) / ref["c0"]
        elif o.objective == "volume":
            f, df[:ne] = a["volume"], bp(a["dvolume"])
        elif o.objective == "stress":
            w = [wk for wk, *_ in self.loads.cases]
            f = sum(wk * cn * pn for wk, cn, pn in zip(w, self.cnorm, a["pn"])) / ref["pn0"]
            df[:ne] = bp(sum(wk * cn * g for wk, cn, g in zip(w, self.cnorm, a["dpn"]))) / ref["pn0"]
        else:                                                                # frequency, buckling: max beta
            f, df[ne] = -z[ne], -1.0
        g, dg, eq = [], [], []
        if self.bound:
            if o.objective == "frequency":
                vals, dvals, r0 = a["eigenvalues"], a["deig"], ref["lam0"]
            else:
                vals, dvals, r0 = a["load_factors"], a["dload"], ref["P0"]
            self.opts_modes = vals
            for lam, dl in zip(vals, dvals):                                 # beta - lambda_i / lambda0 <= 0
                row = np.zeros(self.n)
                row[:ne], row[ne] = -bp(dl) / r0, 1.0
                g.append(z[ne] - lam / r0)
                dg.append(row)
                eq.append(False)
        for c in o.constraints:
            lim = float(c["limit"])
            n0 = len(g)
            if c["type"] == "volume":
                g.append(a["volume"] / lim - 1.0)
                dg.append(np.r_[bp(a["dvolume"]) / lim, np.zeros(self.n - ne)])
            elif c["type"] == "compliance":
                g.append(a["compliance"] / lim - 1.0)
                dg.append(np.r_[bp(a["dcompliance"]) / lim, np.zeros(self.n - ne)])
            elif c["type"] == "stress":
                for cn, pn, gr in zip(self.cnorm, a["pn"], a["dpn"]):
                    g.append(cn * pn / lim - 1.0)
                    dg.append(np.r_[bp(cn * gr) / lim, np.zeros(self.n - ne)])
            elif c["type"] == "buckling":                                    # load factors >= limit
                for P, dP in zip(a["load_factors"], a["dload"]):
                    g.append(1.0 - P / lim)
                    dg.append(np.r_[-bp(dP) / lim, np.zeros(self.n - ne)])
            else:                                                            # frequency, Hz
                lam_lim = (2 * np.pi * lim) ** 2
                for lam, dl in zip(a["eigenvalues"], a["deig"]):
                    g.append(1.0 - lam / lam_lim)
                    dg.append(np.r_[-bp(dl) / lam_lim, np.zeros(self.n - ne)])
            eq += [self._is_equality(c)] * (len(g) - n0)
        self.equality = np.array(eq, bool)
        g, dg = np.array(g), np.array(dg).reshape(len(g), self.n)
        if self.fscale is None:              # automatic scaling at the initial design (kept fixed)
            self.fscale, self.gscale = self._auto_scale(df, dg)
        fs, gs = o.scale * self.fscale, o.scale * self.gscale
        return {"f": fs * float(f), "df": fs * df, "g": gs * g, "dg": gs[:, None] * dg, "a": a}

    # ------------------------------------------------------------------ exact Hessian
    def hessian(self, z: np.ndarray, obj_factor: float, lagrange: np.ndarray) -> np.ndarray:
        """Exact Hessian of the scaled Lagrangian obj_factor f + sum_j lagrange_j g_j (compliance
        and volume functions), dense (n, n).

        Compliance c = sum_k w_k F_k^T u_k with E = Emin + (1 - Emin) xp^p:
            d2c/dxp_e dxp_f = 2 sum_k w_k g_ke^T K^-1 g_kf - delta_ef E''_e u_ke^T K0_e u_ke,
            g_ke = E'_e K0_e u_ke (scattered).
        Chain rule through the projection xp = P(xt) and the density filter xt = W x:
            H_x = W^T [diag(P') H_xp diag(P') + diag(P'' df/dxp)] W."""
        o, ne = self.opts, self.ne
        e = self.at(z)
        a = e["a"]
        fs, gs = o.scale * self.fscale, o.scale * self.gscale
        # weights of the compliance and volume functions in the scaled Lagrangian
        wc, wv = 0.0, 0.0
        if o.objective == "compliance":
            wc += obj_factor * fs / self.ref["c0"]
        else:
            wv += obj_factor * fs
        for j, c in enumerate(o.constraints):
            lim = float(c["limit"])
            if c["type"] == "compliance":
                wc += lagrange[j] * gs[j] / lim
            else:
                wv += lagrange[j] * gs[j] / lim
        xp, dp = a["xp"], a["dp"]
        H = np.zeros((ne, ne))
        gphys = wv * a["dvolume"]
        if wc != 0.0 and "u" in a:
            import scipy.sparse as sp
            import scipy.sparse.linalg as spla
            p, Emin = o.penal, o.Emin
            dE = p * (1 - Emin) * xp ** (p - 1)
            d2E = p * (p - 1) * (1 - Emin) * xp ** (p - 2)
            K = self.asm.K(Emin + (1 - Emin) * xp ** p)
            asm = self.asm
            nd = asm.edofs.shape[1]
            for (w, _, fixed, _), u in zip(self.loads.cases, a["u"]):
                free = np.setdiff1d(np.arange(K.shape[0]), fixed)
                pos = -np.ones(K.shape[0], int)
                pos[free] = np.arange(len(free))
                ue = u[asm.edofs]
                ge = dE[:, None] * np.einsum("eij,ej->ei", asm.Ke0, ue)          # (ne, nd)
                rows = pos[asm.edofs].ravel()
                cols = np.repeat(np.arange(ne), nd)
                keep = rows >= 0
                G = sp.csc_matrix((ge.ravel()[keep], (rows[keep], cols[keep])), shape=(len(free), ne))
                lu = spla.splu(K[free][:, free].tocsc())
                Z = lu.solve(G.toarray())
                ce = np.einsum("ei,ei->e", ue, np.einsum("eij,ej->ei", asm.Ke0, ue))
                H += w * wc * (2.0 * (G.T @ Z) - np.diag(d2E * ce))
            gphys = gphys + wc * a["dcompliance"]
        d2p = self._projection_d2(z[:ne])
        Hp = dp[:, None] * H * dp[None, :] + np.diag(d2p * gphys)
        W = self.dmap.W
        return np.asarray((W.T @ (W.T @ Hp.T).T))

    def _projection_d2(self, x: np.ndarray) -> np.ndarray:
        """Second derivative of the physical density with respect to the filtered density."""
        dm = self.dmap
        if dm.beta is None:
            d2 = np.zeros(len(x))
        else:
            xt = dm.W @ x
            b, eta = dm.beta, dm.opts.eta
            den = np.tanh(b * eta) + np.tanh(b * (1.0 - eta))
            th = np.tanh(b * (xt - eta))
            d2 = -2.0 * b * b * th * (1.0 - th ** 2) / den
        d2[dm.solid] = d2[dm.void] = 0.0
        return d2

    def bound_values(self, a: dict) -> np.ndarray:
        """Eigenvalues bounded by beta: squared circular frequencies or buckling load factors."""
        return a["eigenvalues"] if self.opts.objective == "frequency" else a["load_factors"]

    def _is_equality(self, c: dict) -> bool:
        """Volume constraints of the frequency objective are equalities by default: with the
        Du-Olhoff mass interpolation, low densities have a higher stiffness-to-mass ratio than
        solid material, and an inequality lets the optimizer remove mass instead of placing it."""
        default = c["type"] == "volume" and self.opts.objective == "frequency"
        return bool(c.get("equality", default))

    def _auto_scale(self, df, dg):
        """Scale every function so that its largest derivative with respect to the densities
        is one. The eigenvalue bounds of the frequency objective share one factor, which also
        scales the objective (-beta)."""
        ne = self.ne
        tiny = 1e-30
        gs = np.array([1.0 / max(np.abs(row[:ne]).max(), tiny) for row in dg]) if len(dg) else np.zeros(0)
        if self.bound:
            nb = len(self.opts_modes)
            common = gs[:nb].min()
            gs[:nb] = common
            return common, gs
        return 1.0 / max(np.abs(df[:ne]).max(), tiny), gs


class _IpoptAdapter:
    def __init__(self, resp: _Responses, history: list, outer: int):
        self.r, self.history, self.outer = resp, history, outer

    def objective(self, z):
        return self.r.at(z)["f"]

    def gradient(self, z):
        return self.r.at(z)["df"]

    def constraints(self, z):
        return self.r.at(z)["g"]

    def jacobian(self, z):
        return self.r.at(z)["dg"].ravel()

    def hessianstructure(self):
        return np.tril_indices(self.r.n)

    def hessian(self, z, lagrange, obj_factor):
        H = self.r.hessian(z, obj_factor, lagrange)
        return H[np.tril_indices(self.r.n)]

    def intermediate(self, alg_mod, iter_count, obj_value, inf_pr, inf_du, mu, d_norm, regularization_size,
                     alpha_du, alpha_pr, ls_trials):
        self.history.append({"outer": self.outer, "iter": int(iter_count), "objective": float(obj_value),
                             "infeasibility": float(inf_pr), "dual_infeasibility": float(inf_du)})
        return True


def _solve_ipopt(resp, z0, lb, ub, opts, history, outer, warm=None):
    import cyipopt
    m = len(resp.at(z0)["g"])
    cl = np.where(resp.equality, 0.0, -1e20)
    nlp = cyipopt.Problem(n=resp.n, m=m, problem_obj=_IpoptAdapter(resp, history, outer), lb=lb, ub=ub,
                          cl=cl, cu=np.zeros(m))
    hess = (("hessian_approximation", "exact"),) if opts.hessian == "exact" else \
        (("hessian_approximation", "limited-memory"), ("limited_memory_max_history", 10))
    for k, val in (*hess, ("max_iter", opts.inner_iter), ("tol", opts.tol), ("acceptable_tol", 10 * opts.tol),
                   ("mu_strategy", "adaptive"), ("print_level", 5 if opts.verbose else 0), ("sb", "yes"),
                   ("bound_relax_factor", 0.0), ("nlp_scaling_method", "none")):
        nlp.add_option(k, val)
    if warm is not None:
        # continue from the previous outer loop: keep the multipliers and a small barrier
        # parameter instead of pushing the (nearly 0/1) design back into the interior
        for k, val in (("warm_start_init_point", "yes"), ("mu_init", 1e-5), ("warm_start_bound_push", 1e-9),
                       ("warm_start_bound_frac", 1e-9), ("warm_start_slack_bound_push", 1e-9),
                       ("warm_start_slack_bound_frac", 1e-9), ("warm_start_mult_bound_push", 1e-9)):
            nlp.add_option(k, val)
        z, info = nlp.solve(z0, lagrange=warm["mult_g"], zl=warm["mult_x_L"], zu=warm["mult_x_U"])
    else:
        z, info = nlp.solve(z0)
    msg = info["status_msg"]
    _solve_ipopt.last_info = info
    _solve_ipopt.last_status = int(info["status"])
    return np.clip(z, lb, ub), (msg.decode() if isinstance(msg, bytes) else str(msg)), info["status"] in (0, 1)


# IPOPT return codes that are a normal end of an outer loop: solved, solved to acceptable level,
# maximum iterations, maximum CPU time, user stop
IPOPT_NORMAL_STATUS = (0, 1, -1, -4, 5)


def _solve_slsqp(resp, z0, lb, ub, opts, history, outer, warm=None):
    from scipy.optimize import minimize

    def cb(z):
        e = resp.at(z)
        history.append({"outer": outer, "iter": len(history), "objective": e["f"],
                        "infeasibility": float(max(0.0, e["g"].max(initial=0.0)))})

    resp.at(z0)
    eq, ineq = resp.equality, ~resp.equality
    cons = [{"type": "ineq", "fun": lambda z: -resp.at(z)["g"][ineq], "jac": lambda z: -resp.at(z)["dg"][ineq]}]
    if eq.any():
        cons.append({"type": "eq", "fun": lambda z: resp.at(z)["g"][eq], "jac": lambda z: resp.at(z)["dg"][eq]})
    res = minimize(lambda z: resp.at(z)["f"], z0, jac=lambda z: resp.at(z)["df"], method="SLSQP",
                   bounds=list(zip(lb, ub)), constraints=cons,
                   options={"maxiter": opts.inner_iter, "ftol": opts.tol}, callback=cb)
    return np.clip(res.x, lb, ub), str(res.message), bool(res.success)


MMA_KKT_STEP = 1e-3     # an MMA loop stops when no variable moves more than this (and it is feasible)
# Step limit of MMA in topology optimization, as a fraction of the variable range of a loop
# (the outer move limit, or [0, 1]). On the stress-constrained L-bracket (h = 4) the general
# default 0.5 of Svanberg (2007) oscillated in the minimum-volume problem once the projection
# was sharp (V = 0.44-0.51, IPOPT 0.395); 0.25 gave V = 0.396 there and the same compliance as
# IPOPT with the stress constraint (26.30). Smaller initial asymptote distances (0.2-0.3)
# improved the first problem but cost 4% compliance in the second.
MMA_MOVE, MMA_ASYINIT = 0.25, 0.5


def _solve_mma(resp, z0, lb, ub, opts, history, outer, warm=None):
    """At most ``inner_iter`` MMA (or GCMMA) iterations (osop.opt.mma). Equality constraints are
    linearized in each subproblem. The bound variable beta of the frequency and buckling
    objectives has the upper bound 1e3 in the NLP; MMA scales its asymptotes and move limit with
    the variable range, so beta gets a working range of [0, 2 max(beta0, 0.1)] in each loop.
    The objective is rescaled to |f| = 10 at the start of each loop, the range for which
    the elastic-variable cost c = 1000 of the subproblems is designed (Svanberg 2007)."""
    from .mma import MMA, MMAOptions
    lb, ub = lb.copy(), ub.copy()
    if resp.bound:
        ub[resp.ne] = min(ub[resp.ne], 2.0 * max(z0[resp.ne], 0.1))
    z = np.clip(z0, lb, ub)
    e = resp.at(z)
    eq = resp.equality.copy()
    free = lb < ub
    fs = 10.0 / max(abs(e["f"]), 1e-12)
    o = MMAOptions(move=MMA_MOVE, asyinit=MMA_ASYINIT)
    solver = MMA(lb[free], ub[free], int((~eq).sum()), gcmma=opts.solver == "gcmma", opts=o, meq=int(eq.sum()))

    def values(zf):
        zz = z.copy()
        zz[free] = zf
        ee = resp.at(zz)
        return fs * ee["f"], ee["g"][~eq]

    ok, msg = False, f"maximum number of {opts.solver.upper()} iterations ({opts.inner_iter}) reached"
    for it in range(opts.inner_iter):
        g, dg = e["g"], e["dg"]
        zf = solver.step(z[free], fs * e["f"], fs * e["df"][free], g[~eq], dg[~eq][:, free],
                         evaluate=values if solver.gcmma else None, h=g[eq], dh=dg[eq][:, free])
        step = float(np.abs(zf - z[free]).max()) if free.any() else 0.0
        z = z.copy()
        z[free] = zf
        e = resp.at(z)
        infeas = float(max(0.0, e["g"][~eq].max(initial=0.0), np.abs(e["g"][eq]).max(initial=0.0)))
        history.append({"outer": outer, "iter": it, "objective": e["f"], "infeasibility": infeas})
        if step < MMA_KKT_STEP and infeas < 1e-4:
            ok, msg = True, f"{opts.solver.upper()} converged: largest change {step:.1e} after {it + 1} iterations"
            break
    return z, msg, ok


def _report(resp, z, opts):
    """Physical responses, objective value and constraint status of the design z."""
    e = resp._scaled(z)
    a = e["a"]
    rsp = {"volume_fraction": a["volume"]}
    for key in ("compliance", "max_von_mises"):
        if key in a:
            rsp[key] = float(a[key])
    if "pn" in a:
        rsp["pnorm_stress"] = [float(p) for p in a["pn"]]
    if "frequencies" in a:
        rsp["frequencies"] = a["frequencies"].tolist()
    if "load_factors" in a:
        rsp["load_factors"] = a["load_factors"].tolist()
    if opts.objective == "compliance":
        val = rsp["compliance"]
    elif opts.objective == "volume":
        val = rsp["volume_fraction"]
    elif opts.objective == "stress":
        val = rsp["max_von_mises"]
    elif opts.objective == "buckling":
        val = float(a["load_factors"][0])
    else:
        val = float(np.sqrt(a["eigenvalues"][0]))
    cons = []
    for c in opts.constraints:
        lim = float(c["limit"])
        if c["type"] == "volume":
            value = rsp["volume_fraction"]
            sat = value <= lim * (1 + 1e-3) and (not resp._is_equality(c) or value >= lim * (1 - 1e-3))
        elif c["type"] == "compliance":
            value = rsp["compliance"]
            sat = value <= lim * (1 + 1e-3)
        elif c["type"] == "stress":
            value = rsp["max_von_mises"]
            sat = value <= lim * (1 + 0.05)          # the p-norm is a smooth estimate of the maximum
        elif c["type"] == "buckling":
            value = float(a["load_factors"][0])
            sat = value >= lim * (1 - 1e-3)
        else:
            value = float(a["frequencies"][0])
            sat = value >= lim * (1 - 1e-3)
        cons.append({"type": c["type"], "limit": lim, "value": float(value), "satisfied": bool(sat)})
    return a, rsp, float(val), cons


X0_MARGIN = 0.01        # a given initial design is moved this far inside the bounds [0, 1]


def run_nlp_topology(problem: TopologyProblem, opts: NLPOptions, point_masses=None,
                     x0: np.ndarray | None = None) -> NLPResult:
    """Density-based topology optimization with IPOPT (or SLSQP): any objective of OBJECTIVES
    with any combination of CONSTRAINTS. See the module docstring."""
    if opts.solver == "ipopt" and not ipopt_available():
        raise ImportError("IPOPT is not installed: install the Ipopt library and 'pip install cyipopt' "
                          "(see the documentation), or use solver='slsqp' for small problems")
    t0 = time.perf_counter()
    resp = _Responses(problem, opts, point_masses)
    ne = resp.ne
    vol_lim = next((float(c["limit"]) for c in opts.constraints if c["type"] == "volume"), None)
    if x0 is not None:     # e.g. a design transferred to a new mesh: start strictly inside the
        # bounds, because the relaxed stress x^q has an unbounded derivative at x = 0
        x = np.clip(np.asarray(x0, float).copy(), X0_MARGIN, 1.0 - X0_MARGIN)
    else:
        x = np.full(ne, opts.x0 if opts.x0 is not None else (vol_lim if vol_lim is not None else 0.5))
    x[resp.dmap.solid], x[resp.dmap.void] = 1.0, 0.0
    lb, ub = np.zeros(resp.n), np.ones(resp.n)
    if resp.bound:
        resp.ref[resp.bound_key] = float(resp.bound_values(resp.analyse(x))[0])
        z = np.r_[x, 0.9]                                                    # beta / lambda0
        ub[ne] = 1e3
    else:
        z = x
    history, messages, converged = [], [], False
    best = None                                                              # (score, z, outer)
    solve = {"ipopt": _solve_ipopt, "slsqp": _solve_slsqp, "mma": _solve_mma, "gcmma": _solve_mma}[opts.solver]
    warm = None
    for k in range(opts.outer):
        z_old = z.copy()
        resp._key = None                                                     # options changed: re-evaluate
        lo, hi = lb.copy(), ub.copy()
        if opts.move is not None:                                            # trust region on the densities
            lo[:ne] = np.maximum(0.0, z[:ne] - opts.move)
            hi[:ne] = np.minimum(1.0, z[:ne] + opts.move)
        if resp.bound:                                                       # feasible start for beta
            lam = resp.bound_values(resp.analyse(z[:ne]))
            z[ne] = 0.999 * lam.min() / resp.ref[resp.bound_key]
            if opts.move is not None:
                warm = None                                                  # the bounds changed
        if solve is _solve_ipopt:
            z_start = z.copy()
            try:
                z_new, msg, ok = solve(resp, z, lo, hi, opts, history, k, warm)
                failed = _solve_ipopt.last_status not in IPOPT_NORMAL_STATUS or not np.isfinite(z_new).all()
            except Exception as exc:
                if opts.fallback is None:
                    raise
                z_new, msg, ok, failed = z, f"IPOPT error: {exc}", False, True
            if failed and opts.fallback is not None:
                # repeat this loop from its start with MMA and keep MMA for the rest of the run
                history.append({"outer_summary": {"outer": k, "fallback": opts.fallback, "ipopt_message": msg}})
                if opts.verbose:
                    print(f"outer {k}: IPOPT failed ({msg}); continuing with {opts.fallback.upper()}")
                messages.append(f"IPOPT failed ({msg}); switched to {opts.fallback.upper()}")
                opts = dataclasses.replace(opts, solver=opts.fallback, hessian="lbfgs")
                resp.opts = opts
                solve = _solve_mma
                resp._key = None
                z, msg, ok = solve(resp, z_start, lo, hi, opts, history, k)
            else:
                z = z_new
                warm = _solve_ipopt.last_info
        else:
            z, msg, ok = solve(resp, z, lo, hi, opts, history, k, warm)
        messages.append(msg)
        change = float(np.abs(resp.dmap.physical(z[:ne])[0] - resp.dmap.physical(z_old[:ne])[0]).mean())
        info = {"outer": k, "message": msg, "change": change}
        if resp.dmap.beta is not None:
            info["beta"] = resp.dmap.beta
        if resp.need_stress:                                                 # adaptive normalisation
            a = resp.analyse(z[:ne])
            new = np.array([s.max() / pn for s, pn in zip(a["sigma"], a["pn"])])
            info["stress_normalisation"] = new.tolist()
            cn_change = float(np.abs(new / resp.cnorm - 1).max())
            resp.cnorm = new if k == 0 else 0.5 * (resp.cnorm + new)
        else:
            cn_change = 0.0
        if opts.verbose:
            print(f"outer {k}: {msg}; change {change:.4f}")
        history.append({"outer_summary": info})
        final_beta = resp.dmap.beta is None or resp.dmap.beta >= opts.beta_max
        if final_beta:
            _, _, val_k, cons_k = _report(resp, z, opts)
            score = val_k if opts.objective == "frequency" else -val_k
            if all(c["satisfied"] for c in cons_k) and (best is None or score > best[0]):
                best = (score, z.copy(), k)
        if ok and final_beta and change < opts.outer_tol and cn_change < 1e-2 and k >= 1:
            converged = True
            break
        if resp.dmap.beta is not None and not final_beta:
            resp.dmap.beta = min(2 * resp.dmap.beta, opts.beta_max)
    # final report: the last design if converged, otherwise the best feasible design found at the
    # final projection sharpness (non-converged outer loops can oscillate, e.g. between modes)
    if not converged and best is not None:
        z = best[1]
        history.append({"outer_summary": {"returned_outer": best[2]}})
    x = z[:ne]
    a, rsp, val, cons = _report(resp, z, opts)
    return NLPResult(mesh=problem.mesh, x=x, xphys=a["xp"], objective=opts.objective, objective_value=float(val),
                     responses=rsp, constraints=cons, history=history, converged=converged, messages=messages,
                     runtime_s=time.perf_counter() - t0)


def nlp_gradient_check(problem: TopologyProblem, opts: NLPOptions, x: np.ndarray, n_checks: int = 5,
                       h: float = 1e-6, seed: int = 0, point_masses=None) -> float:
    """Largest relative error of the scaled objective and constraint gradients against central
    finite differences at the design x (verification)."""
    resp = _Responses(problem, opts, point_masses)
    z = np.r_[x, 0.5] if resp.bound else np.asarray(x, float)
    if resp.bound:
        resp.ref[resp.bound_key] = float(resp.bound_values(resp.analyse(x))[0])
    e = resp._scaled(z)
    rng = np.random.default_rng(seed)
    free = np.setdiff1d(np.arange(resp.ne), np.r_[resp.dmap.solid, resp.dmap.void])
    err = 0.0
    for i in rng.choice(free, n_checks, replace=False):
        d = np.zeros_like(z)
        d[i] = h
        ep, em = resp._scaled(z + d), resp._scaled(z - d)
        fd_f = (ep["f"] - em["f"]) / (2 * h)
        fd_g = (ep["g"] - em["g"]) / (2 * h)
        err = max(err, abs(fd_f - e["df"][i]) / max(np.abs(e["df"]).max(), 1e-30))
        for j in range(len(fd_g)):
            err = max(err, abs(fd_g[j] - e["dg"][j, i]) / max(np.abs(e["dg"][j]).max(), 1e-30))
    return float(err)


__all__ = ["NLPOptions", "NLPResult", "run_nlp_topology", "nlp_gradient_check", "ipopt_available"]
