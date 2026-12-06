# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Optimisation (sizing, RBF shape, SIMP-OC) and adaptive mesh refinement."""
import numpy as np
import pytest

from osop import mesh as M
from osop.amr.adapt import preserve_volume, transfer_element_field
from osop.amr.estimator import dorfler_mark, zz_estimator
from osop.benchmarks import load_all
from osop.fem import solve
from osop.model import Material
from osop.opt.shape_rbf import RBFMorpher
from osop.opt.topology import filter_matrix

REG = load_all()


@pytest.mark.parametrize("name", ["opt_mbb_simp", "opt_mbb_beso_heaviside", "opt_sizing_10bar",
                                  "opt_rbf_hole_shape", "amr_kirsch", "amr_kirsch_3d"])
def test_opt_benchmarks_quick(name):
    r = REG[name].run(level="quick")
    assert r["passed"], r["metrics"]


@pytest.mark.slow
def test_adaptive_topology_quick():
    r = REG["amr_topology_bracket"].run(level="quick")
    assert r["passed"], r["metrics"]


def test_filter_rows_sum_to_one():
    m = M.generate({"type": "bracket"}, h=4.0)
    W = filter_matrix(m, 6.0)
    assert np.allclose(np.asarray(W.sum(axis=1)).ravel(), 1.0)


def test_rbf_morph_interpolates_and_is_symmetric():
    rng = np.random.default_rng(1)
    c = rng.uniform(0.1, 1, (12, 2))
    pts = np.vstack([c, rng.uniform(0, 1, (30, 2)), [[0.0, 0.5], [0.5, 0.0]]])
    mor = RBFMorpher(c, pts, mirror=("x", "y"))
    d = rng.normal(size=(12, 2))
    out = mor(d)
    assert np.allclose(out[:12], d, atol=1e-8)
    assert abs(out[-2, 0]) < 1e-8 and abs(out[-1, 1]) < 1e-8  # symmetry planes


def test_transfer_and_volume_preservation():
    spec = {"type": "rectangle", "L": 2, "H": 1}
    a = M.generate(spec, h=0.1)
    b = M.generate(spec, h=0.07)
    f = lambda x: 0.2 + 0.5 * x[:, 0] / 2  # noqa: E731  linear field is transferred exactly
    xb = transfer_element_field(a, f(a.centroids()), b)
    interior = (b.centroids()[:, 0] > 0.15) & (b.centroids()[:, 0] < 1.85)
    assert np.allclose(xb[interior], f(b.centroids())[interior], atol=1e-2)
    v = b.measures()
    y = preserve_volume(xb, v, 0.4, np.zeros(b.n_elements, bool))
    assert (v @ y) / v.sum() == pytest.approx(0.4, abs=1e-6)


def test_zz_estimator_zero_for_linear_field():
    m = M.generate({"type": "rectangle", "L": 2, "H": 1}, h=0.2)
    from osop.model import DirichletBC, LoadCase
    bnodes = np.unique(np.concatenate(list(m.facet_sets.values())))
    lc = LoadCase(bcs=[DirichletBC(bnodes, (0, 1), value=lambda x: np.column_stack([1e-3 * x[:, 0], -3e-4 * x[:, 1]]))])
    r = solve(m, Material(1.0, 0.3), lc)
    eta, _ = zz_estimator(m, Material(1.0, 0.3), r.u)
    assert eta.max() < 1e-12


def test_dorfler_marking():
    eta = np.array([10.0, 1.0, 1.0, 1.0])
    assert dorfler_mark(eta, 0.5).tolist() == [True, False, False, False]


def test_topology_3d_tet4_runs():
    from osop.model import DirichletBC, LoadCase, TractionLoad
    from osop.opt.topology import SIMPOptions, TopologyProblem, run_simp
    m = M.generate({"type": "box", "L": 10, "W": 2, "H": 5}, h=1.0)
    lc = LoadCase(bcs=[DirichletBC(m.node_sets["xmin"], (0, 1, 2))],
                  loads=[TractionLoad(m.facet_sets["xmax"], np.array([0, 0, -1.0]))])
    r = run_simp(TopologyProblem(m, Material(1.0, 0.3), lc), SIMPOptions(volfrac=0.3, rmin=1.5, max_iter=10))
    assert abs(r.volume_fraction - 0.3) < 1e-4
    assert r.compliance < r.history[0]["compliance"]
