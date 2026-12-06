# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Linear buckling, buckling / 3D / adaptive topology optimization and the exact IPOPT Hessian."""
import numpy as np
import pytest

from osop import mesh as M
from osop.amr.adapt import AdaptiveTopologyOptions, adaptive_topology
from osop.benchmarks.opt_benchmarks import mbb_problem
from osop.fem.buckling import GeometricStiffness, linear_buckling
from osop.model import DirichletBC, LoadCase, Material, NodalLoad, TractionLoad
from osop.opt.buckling import buckling_and_gradient
from osop.opt.frequency import FrequencyOptions, eigenvalue_and_gradient, run_frequency
from osop.opt.gradient import NLPOptions, _Responses, ipopt_available, nlp_gradient_check, run_nlp_topology
from osop.opt.stress import stress_pnorm_and_gradient
from osop.opt.topology import TopologyProblem
from osop.workflow import run_project, validate_project

needs_ipopt = pytest.mark.skipif(not ipopt_available(), reason="IPOPT (cyipopt) not installed")


def _column(h=0.25, order=1, E=1000.0, b=0.5, L=10.0):
    m = M.generate({"type": "rectangle", "L": b, "H": L}, h=h, quad=True, order=order)
    lc = LoadCase([DirichletBC(m.node_sets["bottom"], (0, 1))],
                  [TractionLoad(m.facet_sets["top"], np.array([0.0, -1.0 / b]))])
    return m, lc


def _fd(fun, x, g, idx, h=1e-6):
    err = 0.0
    for i in idx:
        xp, xm = x.copy(), x.copy()
        xp[i] += h
        xm[i] -= h
        err = max(err, abs((fun(xp) - fun(xm)) / (2 * h) - g[i]) / np.abs(g).max())
    return err


# ------------------------------------------------------------------ linear buckling
def test_euler_column_quad8():
    m, lc = _column(h=0.5, order=2)
    r = linear_buckling(m, Material(E=1000.0, nu=0.0), lc, 3)
    pcr = np.pi ** 2 * 1000.0 * (0.5 ** 3 / 12) / (4 * 10.0 ** 2)
    assert abs(r.load_factors[0] / pcr - 1) < 0.01
    assert abs(r.load_factors[1] / r.load_factors[0] / 9 - 1) < 0.03
    K = None
    phi = r.modes[:, 0]
    from osop.fem.solver import Assembler
    K = Assembler(m, Material(E=1000.0, nu=0.0)).K()
    assert abs(phi @ K @ phi - 1) < 1e-8


def test_euler_column_hex20_square_section():
    m = M.quadratic(M.structured_hex(10, 1, 1, 10.0, 0.5, 0.5))
    lc = LoadCase([DirichletBC(m.node_sets["left"], (0, 1, 2))],
                  [TractionLoad(m.facet_sets["right"], np.array([-4.0, 0.0, 0.0]))])
    r = linear_buckling(m, Material(E=1000.0, nu=0.0), lc, 3)
    pcr = np.pi ** 2 * 1000.0 * (0.5 ** 4 / 12) / (4 * 10.0 ** 2)
    assert abs(r.load_factors[0] / pcr - 1) < 0.01
    assert abs(r.load_factors[1] / r.load_factors[0] - 1) < 1e-6     # two equal bending modes


def test_geometric_stiffness_symmetric_and_tension_has_no_buckling():
    m, lc = _column(h=1.0)
    mat = Material(E=1000.0, nu=0.3)
    gs = GeometricStiffness(m, mat)
    u = np.random.default_rng(0).normal(size=m.n_dofs)
    Kg = gs.K(u)
    assert abs(Kg - Kg.T).max() < 1e-12 * abs(Kg).max()
    # mode_work: phi^T Kg(u) phi is linear in u with coefficient b
    phi = np.random.default_rng(1).normal(size=m.n_dofs)
    b = gs.mode_work(phi)
    assert np.isclose(phi @ Kg @ phi, np.sum(b * u[gs.asm.edofs]))
    tension = LoadCase(lc.bcs, [TractionLoad(m.facet_sets["top"], np.array([0.0, 2.0]))])
    with pytest.raises(ValueError):
        linear_buckling(m, mat, tension, 2)


@pytest.mark.parametrize("kind", ["quad4", "tri6", "hex8"])
def test_buckling_sensitivities(kind):
    if kind == "hex8":
        m = M.structured_hex(8, 2, 2, 4.0, 1.0, 1.0)
        lc = LoadCase([DirichletBC(m.node_sets["left"], (0, 1, 2))],
                      [TractionLoad(m.facet_sets["right"], np.array([-1.0, 0.0, 0.0]))])
    else:
        m = M.generate({"type": "rectangle", "L": 2, "H": 8}, h=0.5, quad=kind == "quad4",
                       order=2 if kind == "tri6" else 1)
        lc = LoadCase([DirichletBC(m.node_sets["bottom"], (0, 1))],
                      [TractionLoad(m.facet_sets["top"], np.array([0.0, -1.0]))])
    prob = TopologyProblem(m, Material(E=100.0, nu=0.3), lc)
    x = np.random.default_rng(2).uniform(0.4, 1.0, m.n_elements)
    _, g = buckling_and_gradient(prob, x)
    idx = list(np.argsort(-np.abs(g))[:2]) + list(np.random.default_rng(3).choice(m.n_elements, 2))
    assert _fd(lambda y: buckling_and_gradient(prob, y)[0], x, g, idx) < 1e-4


def test_nlp_buckling_gradients():
    m, lc = _column(h=0.4)
    prob = TopologyProblem(m, Material(E=100.0, nu=0.3), lc)
    x = np.random.default_rng(0).uniform(0.3, 0.9, m.n_elements)
    for o in (NLPOptions(objective="buckling", constraints=[{"type": "volume", "limit": 0.5}], rmin=0.6),
              NLPOptions(objective="compliance", constraints=[{"type": "volume", "limit": 0.5},
                                                              {"type": "buckling", "limit": 0.1}],
                         rmin=0.6, projection=True, beta=4)):
        assert nlp_gradient_check(prob, o, x) < 1e-4


# ------------------------------------------------------------------ 3D stress and frequency
def test_3d_stress_and_eigenvalue_sensitivities():
    m = M.structured_hex(8, 3, 3, 4.0, 1.5, 1.5)
    lc = LoadCase([DirichletBC(m.node_sets["left"], (0, 1, 2))],
                  [TractionLoad(m.facet_sets["right"], np.array([0.0, 0.0, -1.0]))])
    prob = TopologyProblem(m, Material(E=1.0, nu=0.3, rho=1.0), lc)
    x = np.random.default_rng(1).uniform(0.3, 0.9, m.n_elements)
    _, g = stress_pnorm_and_gradient(prob, x)
    idx = list(np.argsort(-np.abs(g))[:3])
    assert _fd(lambda y: stress_pnorm_and_gradient(prob, y)[0], x, g, idx) < 1e-5
    _, gl = eigenvalue_and_gradient(prob, x)
    idx = list(np.argsort(-np.abs(gl))[:3])
    assert _fd(lambda y: eigenvalue_and_gradient(prob, y)[0], x, gl, idx) < 1e-5


def test_l_bracket_3d_geometry():
    m = M.generate({"type": "l_bracket_3d", "L": 100, "a": 40, "pad": 8, "T": 10}, h=8.0)
    assert m.dim == 3
    assert abs(m.measures().sum() - (100 ** 2 - 60 ** 2) * 10) < 1e-6 * 64000
    assert {"top", "load", "front", "back"} <= set(m.node_sets)
    assert abs(m.measures()[m.element_sets["pad"]].sum() - 8 * 8 * 10) < 1e-6 * 640


def test_initial_designs_are_used():
    m = M.generate({"type": "rectangle", "L": 4, "H": 1}, h=0.25, quad=True)
    lc = LoadCase([DirichletBC(np.r_[m.node_sets["left"], m.node_sets["right"]], (0, 1))], [])
    prob = TopologyProblem(m, Material(E=1.0, nu=0.3, rho=1.0), lc)
    x0 = np.random.default_rng(0).uniform(0.2, 0.8, m.n_elements)
    r = run_frequency(prob, FrequencyOptions(volfrac=0.5, rmin=0.5, max_iter=1), x0=x0)
    v = m.measures()
    assert r.history[0]["volume_fraction"] == pytest.approx(float(v @ x0 / v.sum()), abs=0.05)


# ------------------------------------------------------------------ adaptive topology optimization
def test_adaptive_frequency_topology():
    def lcf(m):
        return LoadCase([DirichletBC(np.r_[m.node_sets["left"], m.node_sets["right"]], (0, 1))], [])

    def pmf(m):
        return [(np.array([int(np.argmin(np.linalg.norm(m.nodes - [2.0, 0.5], axis=1)))]), 0.5)]

    out = adaptive_topology({"type": "rectangle", "L": 4.0, "H": 1.0}, 0.4, Material(E=1e3, nu=0.3, rho=1.0), lcf,
                            lambda m: (np.zeros(0, int), np.zeros(0, int)),
                            AdaptiveTopologyOptions(method="frequency", frequency=FrequencyOptions(volfrac=0.5, rmin=0.3),
                                                    cycles=1, iters_per_cycle=15, final_iters=20, h_min=0.1, h_max=0.4),
                            point_masses_fn=pmf)
    c0, c1 = out["cycles"]
    assert c1["n_elements"] > c0["n_elements"]
    assert abs(c1["volume_fraction"] - 0.5) < 0.02
    assert c1["frequency"] > 0


def test_adaptive_options_validation():
    with pytest.raises(ValueError):
        AdaptiveTopologyOptions(method="beso")
    with pytest.raises(ValueError):
        AdaptiveTopologyOptions(method="nlp")


@needs_ipopt
def test_adaptive_nlp_stress_topology():
    def lcf(m):
        return LoadCase([DirichletBC(m.node_sets["top"], (0, 1))], [NodalLoad(m.node_sets["load"], np.array([0, -100.0]))])

    no = NLPOptions(objective="compliance", constraints=[{"type": "volume", "limit": 0.5},
                                                         {"type": "stress", "limit": 80.0}], rmin=8.0, outer=2,
                    inner_iter=30)
    out = adaptive_topology({"type": "l_bracket", "L": 100, "a": 40, "pad": 8}, 10.0, Material(E=70e3, nu=0.3), lcf,
                            lambda m: (m.element_sets["pad"], np.zeros(0, int)),
                            AdaptiveTopologyOptions(method="nlp", nlp=no, cycles=1, iters_per_cycle=1,
                                                    h_min=4.0, h_max=10.0))
    assert out["cycles"][1]["n_elements"] > out["cycles"][0]["n_elements"]
    assert "max_von_mises" in out["cycles"][1]


# ------------------------------------------------------------------ exact Hessian
def test_exact_hessian_matches_finite_differences():
    prob = mbb_problem(10, 4)
    for o in (NLPOptions(objective="compliance", constraints=[{"type": "volume", "limit": 0.5}], rmin=1.5,
                         projection=True, beta=4, hessian="exact"),
              NLPOptions(objective="volume", constraints=[{"type": "compliance", "limit": 50.0}], rmin=1.5,
                         hessian="exact")):
        r = _Responses(prob, o)
        z = np.random.default_rng(1).uniform(0.3, 0.9, r.n)
        lam = np.random.default_rng(2).uniform(0.5, 2.0, len(r.at(z)["g"]))
        H = r.hessian(z, 0.7, lam)
        assert np.abs(H - H.T).max() < 1e-12 * np.abs(H).max()
        for i in (0, 7, 23):
            d = np.zeros(r.n)
            d[i] = 1e-6
            gp, gm = r._scaled(z + d), r._scaled(z - d)
            fd = (0.7 * (gp["df"] - gm["df"]) + lam @ (gp["dg"] - gm["dg"])) / 2e-6
            assert np.abs(fd - H[:, i]).max() < 1e-5 * np.abs(H).max()


def test_exact_hessian_option_checks():
    with pytest.raises(ValueError):
        NLPOptions(objective="compliance", constraints=[{"type": "volume", "limit": 0.5},
                                                        {"type": "stress", "limit": 1.0}], hessian="exact")
    with pytest.raises(ValueError):
        NLPOptions(hessian="newton")
    with pytest.raises(ValueError):
        NLPOptions(solver="slsqp", hessian="exact")


@needs_ipopt
def test_ipopt_with_exact_hessian():
    prob = mbb_problem(15, 5)
    r1 = run_nlp_topology(prob, NLPOptions(rmin=0.375, hessian="exact"))
    r2 = run_nlp_topology(prob, NLPOptions(rmin=0.375))
    assert r1.feasible and abs(r1.objective_value / r2.objective_value - 1) < 0.05


# ------------------------------------------------------------------ project files
BASE_COLUMN = {"name": "column", "geometry": {"type": "rectangle", "L": 0.5, "H": 10.0}, "mesh": {"h": 0.25, "quad": True},
               "material": {"E": 1000.0, "nu": 0.0},
               "boundary_conditions": [{"set": "bottom"}],
               "loads": [{"type": "traction", "set": "top", "vector": [0.0, -2.0]}]}


def test_buckling_analysis_project(tmp_path):
    res = run_project({**BASE_COLUMN, "analysis": {"type": "buckling", "n_modes": 3}}, str(tmp_path))
    pcr = np.pi ** 2 * 1000.0 * (0.5 ** 3 / 12) / (4 * 100.0)
    assert abs(res["results"]["critical_load_factor"] / pcr - 1) < 0.05
    assert (tmp_path / "results.vtu").exists()


def test_project_validation_of_new_options():
    nlp = {"type": "topology", "method": "ipopt", "objective": "compliance",
           "constraints": [{"type": "volume", "limit": 0.4}, {"type": "buckling", "limit": 2.0}]}
    v = validate_project({**BASE_COLUMN, "optimization": nlp})
    assert v["valid"] == ipopt_available()
    v = validate_project({**BASE_COLUMN, "mesh": {"h": 0.25},
                          "optimization": {**nlp, "constraints": [{"type": "volume", "limit": 0.4}],
                                           "hessian": "exact", "adaptive": {"cycles": 1}}})
    assert not v["warnings"]
    assert v["valid"] == ipopt_available()
    base_f = {**BASE_COLUMN, "mesh": {"h": 0.25}, "material": {"E": 1000.0, "nu": 0.3, "rho": 1.0}, "loads": [],
              "optimization": {"type": "topology", "objective": "frequency", "volfrac": 0.5,
                               "adaptive": {"cycles": 1, "h_min": 0.1}}}
    assert validate_project(base_f)["valid"]
    bad = {**BASE_COLUMN, "optimization": {"type": "topology", "method": "beso", "adaptive": {"cycles": 1}}}
    assert not validate_project(bad)["valid"]
    bad = {**base_f, "optimization": {**base_f["optimization"], "adaptive": {"cycles": 1, "nonsense": 1}}}
    assert not validate_project(bad)["valid"]
