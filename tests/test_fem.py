# Copyright (c) 2026 Dr. D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""FEM verification (runs the Benchmark Hub entries in quick mode)."""
import numpy as np
import pytest

from osop import mesh as M
from osop.benchmarks import REGISTRY
from osop.fem import solve
from osop.io import ccx_available
from osop.model import DirichletBC, LoadCase, Material, NodalLoad


@pytest.mark.parametrize("name", ["fem_patch_test", "fem_cantilever_timoshenko", "fem_kirsch_plate"])
def test_fem_benchmarks(name):
    r = REGISTRY[name].run(level="quick")
    assert r["passed"], r["metrics"]


@pytest.mark.skipif(not ccx_available(), reason="CalculiX not installed")
def test_crosscheck_calculix():
    r = REGISTRY["fem_crosscheck_calculix"].run(level="quick")
    assert r["passed"], r["metrics"]


@pytest.mark.slow
def test_3d_cantilever():
    assert REGISTRY["fem_3d_cantilever"].run(level="quick")["passed"]


def test_equilibrium_reactions():
    m = M.generate({"type": "bracket"}, h=4.0)
    lc = LoadCase(bcs=[DirichletBC(np.concatenate([m.node_sets["bolt1"], m.node_sets["bolt2"]]), (0, 1))],
                  loads=[NodalLoad(m.node_sets["load"], np.array([300.0, -1000.0]))])
    r = solve(m, Material(70e3, 0.33, thickness=8), lc)
    R = r.reactions.reshape(-1, 2).sum(0)
    assert np.allclose(R, [-300.0, 1000.0], rtol=1e-8)


def test_bar_element_axial():
    from osop.model import Mesh
    m = Mesh(np.array([[0.0, 0.0], [2.0, 0.0]]), np.array([[0, 1]]), "bar2")
    lc = LoadCase(bcs=[DirichletBC(np.array([0]), (0, 1)), DirichletBC(np.array([1]), (1,))],
                  loads=[NodalLoad(np.array([1]), np.array([10.0, 0.0]))])
    r = solve(m, Material(E=100.0, nu=0.3, thickness=0.5), lc)
    assert r.u[2] == pytest.approx(10 * 2 / (100 * 0.5))


def test_cg_matches_direct():
    m = M.generate({"type": "plate_with_hole", "W": 4, "H": 4, "R": 1}, h=0.3)
    lc = LoadCase(bcs=[DirichletBC(m.node_sets["left"], (0,)), DirichletBC(m.node_sets["bottom"], (1,))],
                  loads=[NodalLoad(m.node_sets["right"], np.array([1.0, 0.0]))])
    mat = Material(1.0, 0.3)
    assert np.allclose(solve(m, mat, lc).u, solve(m, mat, lc, method="cg").u, rtol=1e-6, atol=1e-9)
