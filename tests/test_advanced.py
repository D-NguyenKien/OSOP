# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Modal analysis, plane frames, multiple load cases, stress-based and frequency topology
optimization, adjoint shape gradients and the project-file integration of these features."""
import json
import os

import numpy as np
import pytest

from osop import mesh as M
from osop.benchmarks import load_all
from osop.fem.frame import Frame, Section, frame_loads, frame_supports, solve_frame
from osop.fem.modal import element_mass, modal_analysis
from osop.model import DirichletBC, LoadCase, Material, NodalLoad
from osop.opt.frame_sizing import FrameModel, FrameSizingProblem, solve_frame_sizing, stepped_cantilever
from osop.opt.frequency import FrequencyOptions, eigenvalue_and_gradient, run_frequency
from osop.opt.shape_rbf import HoleShapeProblem, solve_hole_shape
from osop.opt.beso import BESOOptions, run_beso
from osop.opt.stress import StressOptions, run_stress_beso, stress_pnorm_and_gradient
from osop.opt.topology import LoadStates, SIMPOptions, TopologyProblem, compliance_and_gradient
from osop.workflow import run_project, validate_project

REG = load_all()
EXAMPLES = os.path.join(os.path.dirname(__file__), "..", "examples")


def _fd(f, x, i, h):
    d = np.zeros_like(x)
    d[i] = h
    return (f(x + d) - f(x - d)) / (2 * h)


# --------------------------------------------------------------------------- modal analysis
@pytest.mark.parametrize("etype", ["tri3", "quad4", "tri6", "tet4"])
def test_element_mass_total(etype):
    if etype == "tet4":
        m = M.generate({"type": "box", "L": 2, "W": 1, "H": 1}, h=0.5)
    else:
        m = M.generate({"type": "rectangle", "L": 2, "H": 1}, h=0.3, quad=etype == "quad4",
                       order=2 if etype == "tri6" else 1)
    Me = element_mass(m, rho=3.0, thickness=0.5)
    vol = m.measures().sum() * (0.5 if m.dim == 2 else 1.0)
    # sum of one translational block = total mass
    total = Me[:, 0::m.dim, 0::m.dim].sum()
    assert np.isclose(total, 3.0 * vol, rtol=1e-12)


def test_modal_cantilever_euler_bernoulli():
    L, H, E, rho = 100.0, 5.0, 1.0e3, 1.0
    m = M.generate({"type": "rectangle", "L": L, "H": H}, h=1.25, quad=True)
    r = modal_analysis(m, Material(E, 0.3, rho=rho), LoadCase([DirichletBC(m.node_sets["left"], (0, 1))]), 3)
    f1 = 1.875104**2 / (2 * np.pi * L**2) * np.sqrt(E * H**3 / 12 / (rho * H))
    assert abs(r.frequencies[0] / f1 - 1) < 0.02
    M_ = r.modes[:, 0]
    assert np.all(np.diff(r.frequencies) > 0) and np.isfinite(M_).all()


def test_modal_needs_density():
    m = M.generate({"type": "rectangle", "L": 2, "H": 1}, h=0.5)
    with pytest.raises(ValueError):
        modal_analysis(m, Material(1.0, 0.3), LoadCase([DirichletBC(m.node_sets["left"], (0, 1))]))


# --------------------------------------------------------------------------- plane frames
@pytest.mark.parametrize("name", ["fem_modal_cantilever", "fem_frame_beams", "opt_frame_sizing",
                                  "opt_multiload_symmetry", "opt_stress_lbracket", "opt_frequency_beam"])
def test_advanced_benchmarks_quick(name):
    r = REG[name].run(level="quick")
    assert r["passed"], r["metrics"]


def test_frame_sizing_fully_stressed_cantilever():
    prob, exact = stepped_cantilever(n=4)
    r = solve_frame_sizing(prob)
    assert r["success"]
    assert np.allclose(r["sizes"], exact["sizes"], rtol=1e-5)
    assert np.isclose(r["weight"], exact["weight"], rtol=1e-7)


def test_frame_sizing_sensitivities():
    nodes = np.array([[0, 0], [0, 3], [4, 3], [4, 0]], float)
    fr = Frame(nodes, np.array([[0, 1], [1, 2], [2, 3]]), 200e3, 1.0, Section("rectangle", b=0.2))
    p = FrameSizingProblem(fr, [(1, (5.0, -3.0, 1.0)), (2, (0.0, -8.0))], [(0, (0, 1, 2)), (3, (0, 1))],
                           stress_limit=1.0)
    fm = FrameModel(p)
    s = np.array([0.3, 0.4, 0.35])
    u, sig, du, dsig = fm.analyse(s)
    for i in range(3):
        fd_sig = _fd(lambda z: fm.analyse(z, False)[1], s, i, 1e-6)
        fd_u = _fd(lambda z: fm.analyse(z, False)[0], s, i, 1e-6)
        assert np.allclose(dsig[:, :, i], fd_sig, rtol=1e-5, atol=1e-6 * np.abs(dsig).max())
        assert np.allclose(du[:, i], fd_u, rtol=1e-5, atol=1e-6 * np.abs(du).max())


def test_frame_validation():
    with pytest.raises(ValueError):
        Section("hexagon")
    with pytest.raises(ValueError):
        Frame(np.zeros((2, 2)), np.array([[0, 1]]), 1.0)
    fr = Frame(np.array([[0, 0], [1, 0]], float), np.array([[0, 1]]), 1.0)
    with pytest.raises(ValueError):
        solve_frame(fr, np.ones(1), frame_loads(fr, [(1, (0, 1))]), frame_supports(fr, []))


# --------------------------------------------------------------------------- multiple load cases
def _cantilever(nx=20, ny=10):
    m = M.structured_quad(nx, ny, 2.0, 1.0)
    tip = m.nodes_where(lambda x: np.isclose(x[:, 0], 2.0) & np.isclose(x[:, 1], 0.5))
    bc = [DirichletBC(m.node_sets["left"], (0, 1))]
    return m, [LoadCase(bc, [NodalLoad(tip, np.array([0.0, -1.0]))]),
               LoadCase(bc, [NodalLoad(tip, np.array([1.0, 0.5]))])]


def test_weighted_compliance_and_gradient():
    m, lcs = _cantilever()
    mat = Material(1.0, 0.3)
    opts = SIMPOptions(rmin=0.25)
    x = np.random.default_rng(0).uniform(0.3, 0.9, m.n_elements)
    c2, g2 = compliance_and_gradient(TopologyProblem(m, mat, lcs, weights=[0.3, 2.0]), opts, x)
    ca, ga = compliance_and_gradient(TopologyProblem(m, mat, lcs[0]), opts, x)
    cb, gb = compliance_and_gradient(TopologyProblem(m, mat, lcs[1]), opts, x)
    assert np.isclose(c2, 0.3 * ca + 2.0 * cb)
    assert np.allclose(g2, 0.3 * ga + 2.0 * gb)
    with pytest.raises(ValueError):
        LoadStates(TopologyProblem(m, mat, lcs, weights=[1.0]))


# --------------------------------------------------------------------------- stress
def test_stress_adjoint_gradient():
    m, lcs = _cantilever(16, 8)
    prob = TopologyProblem(m, Material(1.0, 0.3), lcs[0])
    x = np.random.default_rng(1).uniform(0.4, 1.0, m.n_elements)
    _, g = stress_pnorm_and_gradient(prob, x, q=0.5, pnorm=6)
    for i in (3, 40, 77, 101):
        fd = _fd(lambda z: stress_pnorm_and_gradient(prob, z, q=0.5, pnorm=6)[0], x, i, 1e-5)
        assert abs(fd - g[i]) < 1e-5 * np.abs(g).max()


def test_stress_beso_weight_zero_is_compliance_beso():
    m = M.generate({"type": "l_bracket", "L": 100, "a": 40, "pad": 10}, h=5.0, quad=True)
    lc = LoadCase([DirichletBC(m.node_sets["top"], (0, 1))], [NodalLoad(m.node_sets["load"], np.array([0, -1.0]))])
    prob = TopologyProblem(m, Material(1.0, 0.3), lc, passive_solid=m.element_sets["pad"])
    r0 = run_stress_beso(prob, StressOptions(volfrac=0.5, rmin=12.0, stress_weight=0.0, max_iter=120))
    rb = run_beso(prob, BESOOptions(volfrac=0.5, rmin=12.0, max_iter=120))
    assert np.array_equal(r0.xphys, rb.xphys) and np.isclose(r0.compliance, rb.compliance)
    r1 = run_stress_beso(prob, StressOptions(volfrac=0.5, rmin=12.0, stress_weight=0.5, max_iter=120))
    assert abs(r1.volume_fraction - 0.5) < 5e-3
    assert np.all(r1.xphys[m.element_sets["pad"]] == 1.0)
    assert np.isfinite(r1.max_von_mises) and r1.history[-1]["objective"] > 0


def test_stress_options_validation():
    with pytest.raises(ValueError):
        StressOptions(q=4.0)
    with pytest.raises(ValueError):
        StressOptions(stress_weight=1.5)
    with pytest.raises(ValueError):
        StressOptions(pnorm=0.5)


# --------------------------------------------------------------------------- frequency
def _clamped(nx=40):
    m = M.generate({"type": "rectangle", "L": 8.0, "H": 1.0}, h=8.0 / nx, quad=True)
    lc = LoadCase([DirichletBC(np.concatenate([m.node_sets["left"], m.node_sets["right"]]), (0, 1))])
    return TopologyProblem(m, Material(1e7, 0.3, rho=1.0), lc)


def test_eigenvalue_sensitivity():
    prob = _clamped(20)
    x = np.random.default_rng(2).uniform(0.05, 1.0, prob.mesh.n_elements)
    c = np.hypot(prob.mesh.nodes[:, 0] - 4, prob.mesh.nodes[:, 1] - 0.5)
    pm = [(np.array([int(np.argmin(c))]), 0.5)]
    _, g = eigenvalue_and_gradient(prob, x, point_masses=pm)
    for i in (5, 60, 123):
        fd = _fd(lambda z: eigenvalue_and_gradient(prob, z, point_masses=pm)[0], x, i, 1e-6)
        assert abs(fd - g[i]) < 1e-4 * np.abs(g).max()


def test_frequency_optimization_raises_omega():
    prob = _clamped(30)
    r = run_frequency(prob, FrequencyOptions(volfrac=0.5, rmin=0.8, max_iter=40))
    assert abs(r.volume_fraction - 0.5) < 1e-3
    assert r.frequency > 1.5 * r.initial_frequencies[0]
    with pytest.raises(ValueError):
        run_frequency(TopologyProblem(prob.mesh, Material(1.0, 0.3), prob.loadcase), FrequencyOptions())


# --------------------------------------------------------------------------- adjoint shape
def test_shape_adjoint_matches_fd():
    from osop.benchmarks.opt_benchmarks import biaxial_hole_loadcase
    m = M.generate({"type": "plate_with_hole", "W": 10, "H": 10, "R": 1}, h=1.5,
                   refine=[{"near": "hole", "size": 0.1, "dist": 3.0}])
    ra = solve_hole_shape(HoleShapeProblem(m, Material(1.0, 0.3), biaxial_hole_loadcase(), n_ctrl=4), maxiter=5)
    rf = solve_hole_shape(HoleShapeProblem(m, Material(1.0, 0.3), biaxial_hole_loadcase(), n_ctrl=4,
                                           gradient="fd"), maxiter=5)
    assert ra["gradient_check"] < 1e-4
    assert abs(ra["objective"] - rf["objective"]) < 1e-3 * rf["objective"]


# --------------------------------------------------------------------------- project files
NEW_EXAMPLES = ["bracket_multiload", "lbracket_stress", "beam_frequency", "beam_modal", "portal_frame_sizing"]


@pytest.mark.parametrize("name", NEW_EXAMPLES)
def test_new_examples_validate(name):
    with open(os.path.join(EXAMPLES, name + ".json")) as f:
        res = validate_project(json.load(f))
    assert res["valid"], res["errors"]


def test_run_modal_and_frame_projects(tmp_path):
    for name in ("beam_modal", "portal_frame_sizing"):
        with open(os.path.join(EXAMPLES, name + ".json")) as f:
            p = json.load(f)
        if name == "beam_modal":
            p["mesh"]["h"] = 2.5
        s = run_project(p, str(tmp_path / name), verbose=False)
        if name == "beam_modal":
            assert len(s["results"]["frequencies"]) == 6
            assert (tmp_path / name / "mode_1.png").exists()
        else:
            assert s["results"]["success"] and s["results"]["max_stress_ratio"] <= 1 + 1e-6
            assert (tmp_path / name / "frame.png").exists()


def test_project_validation_errors():
    base = {"geometry": {"type": "rectangle", "L": 10, "H": 2}, "material": {"E": 1, "nu": 0.3},
            "boundary_conditions": [{"set": "left"}], "mesh": {"h": 1}}
    ld = [{"type": "force", "set": "right", "vector": [0, -1]}]
    lcs = [{"loads": ld}, {"loads": [{"type": "force", "set": "right", "vector": [1, 0]}], "weight": 2}]
    topo = {"type": "topology"}
    assert validate_project({**base, "load_cases": lcs, "optimization": topo})["valid"]
    assert not validate_project({**base, "load_cases": lcs})["valid"]                        # analysis
    assert not validate_project({**base, "loads": ld, "load_cases": lcs, "optimization": topo})["valid"]
    assert not validate_project({**base, "load_cases": [{"loads": [{"type": "force", "set": "nope",
                                                                    "vector": [0, 1]}]}],
                                 "optimization": topo})["valid"]
    assert validate_project({**base, "loads": ld, "optimization": {**topo, "objective": "stress"}})["valid"]
    assert not validate_project({**base, "loads": ld,
                                 "optimization": {**topo, "objective": "stress", "method": "simp"}})["valid"]
    assert not validate_project({**base, "optimization": {**topo, "objective": "frequency"}})["valid"]  # rho
    rho = {"E": 1, "nu": 0.3, "rho": 1.0}
    assert validate_project({**base, "material": rho, "optimization": {**topo, "objective": "frequency",
                                                                       "point_masses": [{"at": [5, 1], "mass": 1}]}})["valid"]
    assert not validate_project({**base, "material": rho, "optimization": {**topo, "objective": "frequency",
                                                                           "point_masses": [{"at": [5], "mass": 1}]}})["valid"]
    assert not validate_project({**base, "optimization": {**topo, "objective": "weight"}})["valid"]
    assert validate_project({**base, "material": rho, "analysis": {"type": "modal"}})["valid"]
    assert not validate_project({**base, "analysis": {"type": "modal"}})["valid"]             # rho
    assert not validate_project({**base, "analysis": {"type": "buckling"}})["valid"]
    assert not validate_project({**base, "loads": ld, "optimization": {"type": "frame_sizing"}})["valid"]
    frame = {"geometry": {"type": "frame", "nodes": [[0, 0], [1, 0]], "members": [[0, 1]],
                          "node_sets": {"a": [0], "b": [1]}},
             "material": {"E": 1.0, "rho": 1.0}, "boundary_conditions": [{"set": "a", "components": [0, 1, 2]}],
             "loads": [{"type": "force", "set": "b", "vector": [0, -1]}]}
    assert validate_project(frame)["valid"]
    assert not validate_project({**frame, "loads": [{"type": "force", "set": "c", "vector": [0, 1]}]})["valid"]
    assert not validate_project({**frame, "boundary_conditions": [{"set": "a", "components": [3]}]})["valid"]
    assert not validate_project({**frame, "optimization": {"type": "topology"}})["valid"]
    assert validate_project({**frame, "optimization": {"type": "frame_sizing", "stress_limit": 1}})["valid"]


def test_l_bracket_geometry_sets():
    m = M.generate({"type": "l_bracket", "L": 100, "a": 40, "pad": 8}, h=4.0, quad=True)
    assert {"pad", "design", "domain"} <= set(m.element_sets)
    assert {"top", "right", "load", "inner_h", "inner_v"} <= set(m.node_sets)
    assert np.isclose(m.measures().sum(), 100**2 - 60**2)
    assert np.isclose(m.measures()[m.element_sets["pad"]].sum(), 64.0)
