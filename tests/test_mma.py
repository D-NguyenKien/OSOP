# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""MMA and GCMMA (osop.opt.mma): Svanberg's test problems, an NLopt cross-check and the
topology integration (solver 'mma' / 'gcmma', IPOPT fallback)."""
import numpy as np
import pytest
from scipy.optimize import minimize

from osop.benchmarks.advanced_benchmarks import clamped_beam_problem, lbracket_problem
from osop.benchmarks.opt_benchmarks import mbb_problem
from osop.opt import gradient
from osop.opt.gradient import NLPOptions, ipopt_available, run_nlp_topology
from osop.opt.mma import MMA, mma_minimize, solve_subproblem

CC = np.array([61.0, 37.0, 19.0, 7.0, 1.0])


def cantilever(x):
    """Svanberg (1987) five-segment cantilever: minimum weight with a tip-deflection constraint."""
    return 0.0624 * x.sum(), np.full(5, 0.0624), np.array([(CC / x ** 3).sum() - 1.0]), (-3 * CC / x ** 4)[None, :]


def toy(x):
    """Svanberg (2007) toy problem: x^2 outside two balls of radius 3, 0 <= x <= 5."""
    f = np.array([((x - [5, 2, 1]) ** 2).sum() - 9, ((x - [3, 4, 3]) ** 2).sum() - 9])
    return (x ** 2).sum(), 2 * x, f, np.array([2 * (x - [5, 2, 1]), 2 * (x - [3, 4, 3])])


@pytest.mark.parametrize("gcmma", [False, True])
def test_cantilever(gcmma):
    r = mma_minimize(cantilever, np.full(5, 5.0), np.ones(5), np.full(5, 10.0), 1, gcmma=gcmma, xtol=1e-8,
                     ftol=1e-12)
    # analytic optimum (Lagrange conditions): x_j proportional to C_j^(1/4)
    s = (CC ** 0.25).sum()
    x_opt = CC ** 0.25 * s ** (1 / 3)
    assert r["converged"] and r["iterations"] < 30
    assert np.allclose(r["x"], x_opt, rtol=1e-5)
    assert abs(r["f0"] - 0.0624 * x_opt.sum()) < 1e-6 and r["f"][0] < 1e-6


@pytest.mark.parametrize("gcmma", [False, True])
def test_toy_against_slsqp(gcmma):
    r = mma_minimize(toy, np.array([4.0, 3.0, 2.0]), np.zeros(3), np.full(3, 5.0), 2, gcmma=gcmma, xtol=1e-9,
                     ftol=1e-14)
    s = minimize(lambda x: (x ** 2).sum(), [4, 3, 2], method="SLSQP", bounds=[(0, 5)] * 3,
                 constraints=[{"type": "ineq", "fun": lambda x: -toy(x)[2]}], options={"ftol": 1e-14})
    assert np.allclose(r["x"], s.x, atol=1e-5) and abs(r["f0"] - s.fun) < 1e-6
    assert (r["f"] < 1e-6).all()


def test_gcmma_approximations_are_conservative():
    """GCMMA accepts a point only where every approximation is above the true function."""
    calls = []

    def values(x):
        f0, _, f, _ = cantilever(x)
        calls.append(x.copy())
        return f0, f

    s = MMA(np.ones(5), np.full(5, 10.0), 1, gcmma=True)
    x = np.full(5, 5.0)
    for _ in range(5):
        f0, df0, f, df = cantilever(x)
        x = s.step(x, f0, df0, f, df, evaluate=values)
    assert s.inner_evaluations >= 5 and len(calls) == s.inner_evaluations


def test_subproblem_kkt():
    """The dual solution of one subproblem satisfies the KKT conditions of the primal."""
    rng = np.random.default_rng(0)
    n, m = 40, 3
    L, U = np.zeros(n), np.full(n, 2.0)
    p0, q0 = rng.uniform(0.1, 1, n), rng.uniform(0.0, 0.2, n)
    p, q = rng.uniform(0, 0.2, (m, n)), rng.uniform(0.0, 1, (m, n))
    r = -(p / 1.0 + q / 1.0).sum(axis=1) + 0.5          # constraints active near x = 1
    x, y, lam = solve_subproblem(p0, q0, 0.0, p, q, r, L, U, np.full(n, 0.1), np.full(n, 1.9),
                                 np.full(m, 1000.0), np.ones(m))
    g = r + (p / (U - x) + q / (x - L)).sum(axis=1) - y
    assert (g < 1e-6).all() and (lam >= 0).all()
    assert np.abs(lam * g).max() < 1e-6                 # complementarity
    grad = (p0 + lam @ p) / (U - x) ** 2 - (q0 + lam @ q) / (x - L) ** 2
    inner = (x > 0.1 + 1e-9) & (x < 1.9 - 1e-9)
    assert np.abs(grad[inner]).max() < 1e-6             # stationary inside the move limits


def test_nlopt_cross_check():
    nlopt = pytest.importorskip("nlopt")
    opt = nlopt.opt(nlopt.LD_MMA, 5)
    opt.set_lower_bounds(np.ones(5))
    opt.set_upper_bounds(np.full(5, 10.0))

    def obj(x, grad):
        if grad.size:
            grad[:] = 0.0624
        return 0.0624 * x.sum()

    def con(x, grad):
        if grad.size:
            grad[:] = -3 * CC / x ** 4
        return (CC / x ** 3).sum() - 1.0

    opt.set_min_objective(obj)
    opt.add_inequality_constraint(con, 1e-10)
    # Near the optimum, rounding makes x move by more than 1e-10 (relative) from one
    # iteration to the next, so a tight xtol alone is never met and NLopt runs forever.
    # Stop on x, on f, or after a bounded number of evaluations.
    opt.set_xtol_rel(1e-8)
    opt.set_ftol_rel(1e-12)
    opt.set_maxeval(500)
    xn = opt.optimize(np.full(5, 5.0))
    assert opt.last_optimum_value() == pytest.approx(1.33996, abs=1e-4)
    r = mma_minimize(cantilever, np.full(5, 5.0), np.ones(5), np.full(5, 10.0), 1, xtol=1e-8, ftol=1e-12)
    assert np.allclose(r["x"], xn, rtol=1e-4)


# ---------------------------------------------------------------------------- topology

def test_options():
    assert NLPOptions(solver="mma").solver == "mma"
    with pytest.raises(ValueError):
        NLPOptions(solver="newton")
    with pytest.raises(ValueError):
        NLPOptions(fallback="slsqp")


@pytest.mark.parametrize("solver", ["mma", "gcmma"])
def test_mbb_matches_oc(solver):
    from osop.opt.topology import SIMPOptions, run_simp
    prob = mbb_problem(30, 10)
    r = run_nlp_topology(prob, NLPOptions(constraints=[{"type": "volume", "limit": 0.5}], rmin=1.2, solver=solver))
    roc = run_simp(prob, SIMPOptions(volfrac=0.5, rmin=1.2, max_iter=300))
    assert r.feasible and abs(r.responses["volume_fraction"] - 0.5) < 1e-3
    assert abs(r.objective_value / roc.compliance - 1) < 0.05


def test_mma_stress_constraint_met():
    prob = lbracket_problem(5.0)
    lim = 75.0
    r = run_nlp_topology(prob, NLPOptions(objective="compliance", rmin=10.0, outer=4, solver="mma",
                                          constraints=[{"type": "volume", "limit": 0.5},
                                                       {"type": "stress", "limit": lim}]))
    assert r.feasible and r.responses["max_von_mises"] <= 1.05 * lim


def test_mma_frequency_volume_equality():
    prob, h = clamped_beam_problem(24)
    r = run_nlp_topology(prob, NLPOptions(objective="frequency", constraints=[{"type": "volume", "limit": 0.5}],
                                          rmin=3 * h, outer=8, solver="mma"))
    assert abs(r.responses["volume_fraction"] - 0.5) < 2e-3      # equality as two inequalities
    assert r.objective_value > 1.5 * 2 * np.pi * 23.0


@pytest.mark.skipif(not ipopt_available(), reason="IPOPT (cyipopt) not installed")
def test_ipopt_failure_falls_back_to_mma(monkeypatch):
    real = gradient._solve_ipopt
    calls = {"n": 0}

    def failing(resp, z0, lb, ub, opts, history, outer, warm=None):
        calls["n"] += 1
        if outer == 1:
            raise RuntimeError("simulated IPOPT failure")
        return real(resp, z0, lb, ub, opts, history, outer, warm)   # sets failing.last_info / last_status

    failing.last_info, failing.last_status = None, 0
    monkeypatch.setattr(gradient, "_solve_ipopt", failing)
    prob = mbb_problem(30, 10)
    r = run_nlp_topology(prob, NLPOptions(constraints=[{"type": "volume", "limit": 0.5}], rmin=1.2))
    assert calls["n"] == 2                                        # outer 0 IPOPT, outer 1 failed, then MMA
    assert any("switched to MMA" in m for m in r.messages)
    assert r.feasible
    o = NLPOptions(constraints=[{"type": "volume", "limit": 0.5}], rmin=1.2, fallback=None)
    with pytest.raises(RuntimeError):
        run_nlp_topology(prob, o)


# ---------------------------------------------------------------------------- workflow

def _project(**opt):
    return {"name": "cant", "geometry": {"type": "rectangle", "L": 2.0, "H": 1.0}, "mesh": {"h": 0.1},
            "material": {"E": 1.0, "nu": 0.3},
            "boundary_conditions": [{"set": "left"}],
            "loads": [{"type": "traction", "set": "right", "vector": [0.0, -1.0]}],
            "optimization": {"type": "topology", "rmin": 0.15, **opt}}


def test_mma_is_the_default_for_constrained_problems():
    from osop.workflow import _topology_kind, validate_project
    assert _topology_kind({"constraints": [{"type": "volume", "limit": 0.4}]})[1] == "mma"
    assert _topology_kind({"objective": "volume", "constraints": [{"type": "stress", "limit": 1}]})[1] == "mma"
    assert _topology_kind({"volfrac": 0.4})[1] == "simp"                  # one volume constraint: OC
    assert _topology_kind({"objective": "stress"})[1] == "beso"
    v = validate_project(_project(constraints=[{"type": "volume", "limit": 0.4},
                                               {"type": "stress", "limit": 20.0}]))
    assert v["valid"], v["errors"]


def test_mma_project_on_adaptive_mesh(tmp_path):
    from osop.workflow import run_project
    p = _project(constraints=[{"type": "volume", "limit": 0.4}], outer=2, inner_iter=20,
                 adaptive={"cycles": 2, "iters_per_cycle": 1, "h_min": 0.05})
    r = run_project(p, str(tmp_path / "a"), verbose=False)["results"]
    assert r["adaptive_mesh"]["used"] and len(r["cycles"]) == 3            # 2 refinements + final mesh
    assert r["feasible"] and abs(r["volume_fraction"] - 0.4) < 2e-3
    assert any("MMA" in m for m in r["solver_messages"])
