# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Heat conduction, thermal stress, dynamics, hyperelasticity, plasticity and large-model solvers."""
import numpy as np
import pytest

from osop import mesh as M
from osop.benchmarks import load_all
from osop.fem.dynamics import harmonic_response, modal_reference, newmark, rayleigh_coefficients
from osop.fem.nonlinear import NonlinearOptions, _assemble, _Hyperelastic, _Plastic, solve_hyperelastic, solve_plastic
from osop.fem.solver import assemble_loads, petsc_available, pyamg_available, rigid_body_modes, solve
from osop.fem.thermal import (Convection, FixedTemperature, HeatFlux, ThermalCase, solve_heat,
                              solve_heat_transient, solve_thermal_stress, thermal_element_stress)
from osop.model import DirichletBC, LoadCase, Material, PressureLoad, TractionLoad
from osop.workflow import run_project, validate_project

REG = load_all()


@pytest.mark.parametrize("name", ["fem_heat_conduction", "fem_transient_heat", "fem_thermal_stress",
                                  "fem_dynamics", "fem_hyperelastic"])
def test_physics_benchmarks_quick(name):
    r = REG[name].run(level="quick")
    assert r["passed"], r["metrics"]


@pytest.mark.slow
@pytest.mark.parametrize("name", ["fem_plasticity", "fem_large_model_solvers"])
def test_physics_benchmarks_quick_slow(name):
    r = REG[name].run(level="quick")
    assert r["passed"] is not False, r["metrics"]


def test_heat_needs_conductivity_and_boundary():
    m = M.structured_quad(4, 2, 1.0, 0.5)
    with pytest.raises(ValueError):
        solve_heat(m, Material(E=1, nu=0.3), ThermalCase([FixedTemperature(m.node_sets["left"], 1.0)]))
    with pytest.raises(ValueError):
        solve_heat(m, Material(E=1, nu=0.3, k=1.0), ThermalCase([], [HeatFlux(m.facet_sets["left"], 1.0)]))


def test_heat_energy_balance():
    """Steady state: heat entering through the flux boundary leaves by convection."""
    m = M.quadratic(M.structured_quad(10, 4, 2.0, 1.0))
    mat = Material(E=1, nu=0.3, k=3.0)
    r = solve_heat(m, mat, ThermalCase([], [HeatFlux(m.facet_sets["left"], 2.0),
                                            Convection(m.facet_sets["right"], 5.0, 10.0)]))
    right = m.node_sets["right"]
    assert np.allclose(r.T[right], 10.0 + 2.0 / 5.0)
    assert np.allclose(r.flux(mat)[:, 0], 2.0)


def test_transient_reaches_steady_state():
    m = M.quadratic(M.structured_quad(10, 1, 1.0, 0.1))
    mat = Material(E=1, nu=0.3, k=1.0, rho=1.0, cp=1.0)
    case = ThermalCase([FixedTemperature(m.node_sets["left"], 0.0), FixedTemperature(m.node_sets["right"], 1.0)])
    tr = solve_heat_transient(m, mat, case, 0.0, 0.05, 100, save_every=50)
    assert len(tr.times) == 3 and np.allclose(tr.T[-1], m.nodes[:, 0], atol=1e-6)
    with pytest.raises(ValueError):
        solve_heat_transient(m, mat, case, 0.0, 0.1, 1, theta=1.5)


def test_thermal_stress_plane_strain_constrained():
    m = M.quadratic(M.structured_quad(3, 3, 1.0, 1.0))
    mat = Material(E=100.0, nu=0.25, alpha=2e-3, plane="strain")
    allb = np.unique(np.concatenate([np.ravel(f) for f in m.facet_sets.values()]))
    T = np.full(m.n_nodes, 15.0)
    r = solve_thermal_stress(m, mat, LoadCase(bcs=[DirichletBC(allb, (0, 1))]), T, T_ref=5.0)
    s = thermal_element_stress(m, mat, r.u, T, 5.0)
    assert np.allclose(s[:, :2], -100.0 * 2e-3 * 10 / (1 - 2 * 0.25))


def test_newmark_static_limit_and_validation():
    """A slowly ramped load with heavy damping gives the static solution."""
    m = M.quadratic(M.structured_quad(6, 1, 6.0, 1.0))
    mat = Material(E=1000.0, nu=0.3, rho=1.0)
    lc = LoadCase(bcs=[DirichletBC(m.node_sets["left"], (0, 1))],
                  loads=[TractionLoad(m.facet_sets["right"], np.array([0.0, -1.0]))])
    w, _, _ = modal_reference(m, mat, lc)
    a0, a1 = rayleigh_coefficients(1.0, w[0] / (2 * np.pi), w[3] / (2 * np.pi))
    T1 = 2 * np.pi / w[0]
    r = newmark(m, mat, lc, T1 / 20, 400, amplitude=lambda t: min(t / (5 * T1), 1.0), damping=(a0, a1))
    us = solve(m, mat, lc).u
    assert np.abs(r.u[-1] - us).max() < 1e-3 * np.abs(us).max()
    with pytest.raises(ValueError):
        newmark(m, mat, lc, 0.1, 1, beta=0.1)
    with pytest.raises(ValueError):
        newmark(m, Material(E=1000.0, nu=0.3), lc, 0.1, 1)
    h = harmonic_response(m, mat, lc, [0.0])
    assert np.allclose(h.U[0].real, us)


@pytest.mark.parametrize("model", ["hyper", "plastic"])
def test_consistent_tangents(model):
    m = M.quadratic(M.structured_quad(2, 2, 1.0, 1.0))
    mat = Material(E=10.0, nu=0.3, plane="strain", sigma_y=0.05, H=1.0)
    mdl = _Hyperelastic(m, mat) if model == "hyper" else _Plastic(m, mat)
    st = mdl.initial_state() if model == "plastic" else None
    rng = np.random.default_rng(0)
    u = rng.normal(size=m.n_dofs) * 0.03
    f, K = _assemble(m, mdl.edofs, *mdl.evaluate(u, st)[:2])
    du = rng.normal(size=m.n_dofs)
    h = 1e-6
    fp, _ = _assemble(m, mdl.edofs, *mdl.evaluate(u + h * du, st)[:2])
    fm, _ = _assemble(m, mdl.edofs, *mdl.evaluate(u - h * du, st)[:2])
    assert np.abs((fp - fm) / (2 * h) - K @ du).max() < 1e-6 * np.abs(K @ du).max()


def test_small_load_matches_linear():
    m = M.quadratic(M.structured_quad(8, 2, 4.0, 1.0))
    mat = Material(E=1000.0, nu=0.3, plane="strain", sigma_y=1e6)
    lc = LoadCase(bcs=[DirichletBC(m.node_sets["left"], (0, 1))],
                  loads=[TractionLoad(m.facet_sets["right"], np.array([0.0, -1e-3]))])
    ul = solve(m, mat, lc).u
    for fn in (solve_hyperelastic, solve_plastic):
        r = fn(m, mat, lc, NonlinearOptions(n_steps=1))
        assert r.converged and np.abs(r.u[-1] - ul).max() < 1e-4 * np.abs(ul).max()
    with pytest.raises(ValueError):
        solve_plastic(m, Material(E=1000.0, nu=0.3, sigma_y=1.0), lc)            # plane stress
    with pytest.raises(ValueError):
        NonlinearOptions(n_steps=0)


def test_pressure_load_resultant():
    m = M.generate({"type": "ring", "a": 1.0, "b": 2.0}, h=0.3, order=2)
    F = assemble_loads(m, LoadCase(loads=[PressureLoad(m.facet_sets["outer"], 3.0)]))
    assert np.allclose(F.reshape(-1, 2).sum(0), [-6.0, -6.0], atol=1e-6)
    F = assemble_loads(m, LoadCase(loads=[PressureLoad(m.facet_sets["inner"], 3.0)]))
    assert np.allclose(F.reshape(-1, 2).sum(0), [3.0, 3.0], atol=1e-6)


@pytest.mark.skipif(not pyamg_available(), reason="pyamg not installed")
def test_amg_and_auto_solvers():
    m = M.structured_hex(8, 3, 3, 4.0, 1.0, 1.0)
    mat = Material(E=100.0, nu=0.3)
    lc = LoadCase(bcs=[DirichletBC(m.node_sets["left"], (0, 1, 2))],
                  loads=[TractionLoad(m.facet_sets["right"], np.array([0.0, 0.0, -1.0]))])
    ud = solve(m, mat, lc).u
    for meth in ("amg", "cg", "auto"):
        r = solve(m, mat, lc, method=meth)
        assert np.abs(r.u - ud).max() < 1e-7 * np.abs(ud).max()
    assert solve(m, mat, lc, method="auto").stats["solver"]["method"] == "direct"
    B = rigid_body_modes(m.nodes)
    from osop.fem.solver import Assembler
    assert np.abs(Assembler(m, mat).K() @ B).max() < 1e-9
    with pytest.raises(ValueError):
        solve(m, mat, lc, method="lu")


@pytest.mark.skipif(not petsc_available(), reason="petsc4py not installed")
def test_petsc_solver():
    m = M.structured_hex(8, 3, 3, 4.0, 1.0, 1.0)
    mat = Material(E=100.0, nu=0.3)
    lc = LoadCase(bcs=[DirichletBC(m.node_sets["left"], (0, 1, 2))],
                  loads=[TractionLoad(m.facet_sets["right"], np.array([0.0, 0.0, -1.0]))])
    ud = solve(m, mat, lc).u
    r = solve(m, mat, lc, method="petsc")
    assert r.stats["solver"]["method"] == "petsc"
    assert np.abs(r.u - ud).max() < 1e-7 * np.abs(ud).max()


BASE = {"geometry": {"type": "ring", "a": 1.0, "b": 2.0}, "mesh": {"h": 0.3, "order": 2},
        "material": {"E": 1000.0, "nu": 0.3, "plane": "strain", "k": 1.0, "alpha": 1e-3, "rho": 1.0, "cp": 1.0,
                     "sigma_y": 5.0}}


@pytest.mark.parametrize("analysis,extra", [
    ({"type": "heat"}, {"thermal": {"temperatures": [{"set": "inner", "value": 10.0}],
                                    "loads": [{"type": "convection", "set": "outer", "h": 1.0}]}}),
    ({"type": "transient_heat", "dt": 0.05, "n_steps": 4, "save_every": 2},
     {"thermal": {"temperatures": [{"set": "inner", "value": 10.0}]}}),
    ({"type": "thermal_stress"}, {"thermal": {"temperatures": [{"set": "inner", "value": 10.0},
                                                               {"set": "outer", "value": 0.0}]},
                                  "boundary_conditions": [{"set": "left", "components": [0]},
                                                          {"set": "bottom", "components": [1]}]}),
    ({"type": "dynamic", "dt": 0.01, "n_steps": 5, "amplitude": {"type": "ramp", "t_ramp": 0.02}},
     {"boundary_conditions": [{"set": "left", "components": [0]}, {"set": "bottom", "components": [1]}],
      "loads": [{"type": "pressure", "set": "inner", "value": 1.0}]}),
    ({"type": "harmonic", "frequencies": {"min": 0.0, "max": 5.0, "n": 3}, "loss_factor": 0.01},
     {"boundary_conditions": [{"set": "left", "components": [0]}, {"set": "bottom", "components": [1]}],
      "loads": [{"type": "pressure", "set": "inner", "value": 1.0}]}),
    ({"type": "nonlinear", "model": "plastic", "n_steps": 3},
     {"boundary_conditions": [{"set": "left", "components": [0]}, {"set": "bottom", "components": [1]}],
      "loads": [{"type": "pressure", "set": "inner", "value": 4.0}]}),
])
def test_project_physics(analysis, extra, tmp_path):
    p = {**BASE, "name": analysis["type"], "analysis": analysis, **extra}
    v = validate_project(p)
    assert v["valid"], v["errors"]
    out = run_project(p, str(tmp_path), verbose=False)
    assert (tmp_path / "results.vtu").exists() and out["results"]


def test_project_physics_validation():
    bad = [
        {**BASE, "analysis": {"type": "heat"}},                                           # no thermal section
        {**BASE, "analysis": {"type": "transient_heat"}, "thermal": {"temperatures": []}},
        {**BASE, "analysis": {"type": "dynamic", "dt": 0.1}, "boundary_conditions": [{"set": "left"}]},
        {**BASE, "analysis": {"type": "harmonic"}, "boundary_conditions": [{"set": "left"}]},
        {**BASE, "analysis": {"type": "nonlinear", "model": "creep"}, "boundary_conditions": [{"set": "left"}]},
        {**BASE, "analysis": {"type": "heat"}, "thermal": {"temperatures": [{"set": "nowhere", "value": 1}]}},
        {**BASE, "analysis": {"type": "static"}, "boundary_conditions": [{"set": "left"}],
         "loads": [{"type": "pressure", "set": "inner"}]},
    ]
    for p in bad:
        assert not validate_project(p)["valid"], p
