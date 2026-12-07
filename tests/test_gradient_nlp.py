# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Gradient-based topology optimization with IPOPT / SLSQP (osop.opt.gradient)."""
import numpy as np
import pytest

from osop.benchmarks import load_all
from osop.benchmarks.advanced_benchmarks import clamped_beam_problem, lbracket_problem
from osop.benchmarks.opt_benchmarks import mbb_problem
from osop.opt.gradient import NLPOptions, ipopt_available, nlp_gradient_check, run_nlp_topology
from osop.workflow import validate_project

REG = load_all()
needs_ipopt = pytest.mark.skipif(not ipopt_available(), reason="IPOPT (cyipopt) not installed")


@pytest.mark.parametrize("objective,constraints,projection", [
    ("compliance", [{"type": "volume", "limit": 0.4}, {"type": "stress", "limit": 50}], False),
    ("volume", [{"type": "stress", "limit": 50}, {"type": "compliance", "limit": 40}], True),
    ("stress", [{"type": "volume", "limit": 0.4}], False),
])
def test_static_gradients(objective, constraints, projection):
    prob = lbracket_problem(5.0)
    o = NLPOptions(objective=objective, constraints=constraints, rmin=10.0, projection=projection, beta=4)
    x = np.random.default_rng(0).uniform(0.3, 0.9, prob.mesh.n_elements)
    assert nlp_gradient_check(prob, o, x) < 1e-4


@pytest.mark.parametrize("objective,constraints", [
    ("frequency", [{"type": "volume", "limit": 0.5}]),
    ("volume", [{"type": "frequency", "limit": 40.0}]),
])
def test_eigen_gradients(objective, constraints):
    prob, h = clamped_beam_problem(20)
    o = NLPOptions(objective=objective, constraints=constraints, rmin=3 * h)
    x = np.random.default_rng(1).uniform(0.3, 0.9, prob.mesh.n_elements)
    assert nlp_gradient_check(prob, o, x) < 1e-4


def test_options_validation():
    with pytest.raises(ValueError):
        NLPOptions(objective="weight")
    with pytest.raises(ValueError):
        NLPOptions(objective="compliance", constraints=[{"type": "stress", "limit": 1}])   # no volume
    with pytest.raises(ValueError):
        NLPOptions(objective="volume", constraints=[])
    with pytest.raises(ValueError):
        NLPOptions(objective="volume", constraints=[{"type": "volume", "limit": 0.3}])
    with pytest.raises(ValueError):
        NLPOptions(constraints=[{"type": "volume", "limit": -1}])
    with pytest.raises(ValueError):
        NLPOptions(constraints=[{"type": "mass", "limit": 1}])
    with pytest.raises(ValueError):
        NLPOptions(solver="newton")
    o = NLPOptions(objective="frequency", constraints=[{"type": "volume", "limit": 0.5}])
    assert (o.outer, o.inner_iter, o.move) == (20, 30, 0.1)
    assert (NLPOptions().outer, NLPOptions().inner_iter, NLPOptions().move) == (5, 100, None)
    o = NLPOptions(objective="volume", constraints=[{"type": "stress", "limit": 1}])
    assert (o.outer, o.inner_iter, o.move) == (8, 60, 0.2)


def test_slsqp_small_problem():
    prob = mbb_problem(16, 6)
    r = run_nlp_topology(prob, NLPOptions(constraints=[{"type": "volume", "limit": 0.5}], rmin=1.2,
                                          solver="slsqp", outer=1, inner_iter=200))
    assert abs(r.responses["volume_fraction"] - 0.5) < 1e-3
    it = [h["objective"] for h in r.history if "iter" in h]
    assert r.feasible and it[-1] < 0.8 * it[0]


@needs_ipopt
def test_ipopt_mbb_matches_oc():
    from osop.opt.topology import SIMPOptions, run_simp
    prob = mbb_problem(30, 10)
    r = run_nlp_topology(prob, NLPOptions(constraints=[{"type": "volume", "limit": 0.5}], rmin=1.2))
    roc = run_simp(prob, SIMPOptions(volfrac=0.5, rmin=1.2, max_iter=300))
    assert r.feasible and abs(r.objective_value / roc.compliance - 1) < 0.08


@needs_ipopt
def test_ipopt_stress_constraint_met():
    prob = lbracket_problem(5.0)
    lim = 0.75
    r = run_nlp_topology(prob, NLPOptions(objective="compliance", rmin=10.0, outer=4,
                                          constraints=[{"type": "volume", "limit": 0.5},
                                                       {"type": "stress", "limit": lim * 100}]))
    assert r.feasible
    assert r.responses["max_von_mises"] <= 1.05 * lim * 100
    assert r.constraints[1]["type"] == "stress" and r.constraints[1]["satisfied"]


@needs_ipopt
def test_ipopt_frequency_volume_equality():
    prob, h = clamped_beam_problem(24)
    r = run_nlp_topology(prob, NLPOptions(objective="frequency", constraints=[{"type": "volume", "limit": 0.5}],
                                          rmin=3 * h, outer=8))
    assert abs(r.responses["volume_fraction"] - 0.5) < 2e-3      # equality by default
    assert r.objective_value > 1.5 * 2 * np.pi * 23.0             # well above the uniform design


@needs_ipopt
@pytest.mark.parametrize("name", ["opt_ipopt_mbb"])
def test_ipopt_benchmarks_quick(name):
    r = REG[name].run(level="quick")
    assert r["passed"], r["metrics"]


@pytest.mark.slow
@needs_ipopt
@pytest.mark.parametrize("name", ["opt_ipopt_stress_lbracket", "opt_ipopt_frequency_beam"])
def test_ipopt_benchmarks_quick_slow(name):
    r = REG[name].run(level="quick")
    assert r["passed"], r["metrics"]


def test_project_validation():
    base = {"geometry": {"type": "rectangle", "L": 10, "H": 2}, "material": {"E": 1, "nu": 0.3, "rho": 1.0},
            "boundary_conditions": [{"set": "left"}], "mesh": {"h": 1},
            "loads": [{"type": "force", "set": "right", "vector": [0, -1]}]}
    ok = validate_project({**base, "optimization": {"type": "topology", "method": "slsqp", "objective": "volume",
                                                     "constraints": [{"type": "stress", "limit": 5}]}})
    assert ok["valid"], ok["errors"]
    assert validate_project({**base, "optimization": {"type": "topology", "method": "slsqp", "volfrac": 0.4,
                                                       "constraints": [{"type": "stress", "limit": 5}]}})["valid"]
    bad = [{"type": "topology", "method": "slsqp", "objective": "volume", "constraints": []},
           {"type": "topology", "method": "slsqp", "objective": "mass", "volfrac": 0.4},
           {"type": "topology", "method": "slsqp", "volfrac": 0.4, "hessian": "newton"},
           {"type": "topology", "method": "slsqp", "volfrac": 0.4,
            "constraints": [{"type": "stress", "limit": 0}]}]
    for opt in bad:
        assert not validate_project({**base, "optimization": opt})["valid"], opt
    nomass = {**base, "material": {"E": 1, "nu": 0.3}}
    assert not validate_project({**nomass, "optimization": {"type": "topology", "method": "slsqp",
                                                            "objective": "frequency", "volfrac": 0.5}})["valid"]
    w = validate_project({**base, "optimization": {"type": "topology", "method": "slsqp", "volfrac": 0.4,
                                                    "er": 0.02}})
    assert w["valid"] and any("er" in m for m in w["warnings"])
