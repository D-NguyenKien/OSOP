# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Quadratic elements (tri6, tet10), Heaviside projection, BESO, and 3D adaptive refinement."""
import numpy as np
import pytest

from osop import mesh as M
from osop.amr.adapt import AdaptiveTopologyOptions, adaptive_topology, locate_points, transfer_element_field
from osop.amr.estimator import zz_estimator
from osop.fem import solve
from osop.fem.elements import quadrature, reference_nodes, reference_shape
from osop.model import DirichletBC, LoadCase, Material, NodalLoad, TractionLoad
from osop.opt.beso import BESOOptions, run_beso
from osop.opt.topology import SIMPOptions, TopologyProblem, heaviside
from osop.workflow import validate_project


@pytest.mark.parametrize("etype", ["tri3", "tri6", "quad4", "tet4", "tet10"])
def test_shape_functions_partition_of_unity_and_kronecker(etype):
    ref = reference_nodes(etype)
    N, dN = reference_shape(etype, ref)
    assert np.allclose(N, np.eye(len(ref)))                      # N_i(x_j) = delta_ij
    pts, _ = quadrature(etype, "accurate")
    N, dN = reference_shape(etype, pts)
    assert np.allclose(N.sum(axis=1), 1.0)
    assert np.allclose(dN.sum(axis=1), 0.0)


@pytest.mark.parametrize("spec,h,etype", [({"type": "plate_with_hole", "W": 3, "H": 2, "R": 0.7}, 0.3, "tri6"),
                                          ({"type": "bracket3d"}, 8.0, "tet10")])
def test_quadratic_mesh_measures_curved_geometry(spec, h, etype):
    m = M.generate(spec, h=h, order=2)
    assert m.etype == etype and m.order == 2
    exact = (3 * 2 - np.pi * 0.7**2 / 4) if etype == "tri6" else 120 * 60 * 8 - 3 * np.pi * 25 * 8
    # isoparametric quadratic elements follow the curved holes much better than the corners
    assert abs(m.measures().sum() - exact) / exact < 1e-4
    assert abs(m.measures().sum() - exact) < 0.2 * abs(m.linear().measures().sum() - exact)


def test_quadratic_traction_total_force():
    m = M.generate({"type": "bracket3d"}, h=8.0, order=2)
    t = np.array([0.0, -2.0, 0.5])
    lc = LoadCase(bcs=[DirichletBC(m.node_sets["bolt1"], (0, 1, 2))], loads=[TractionLoad(m.facet_sets["load"], t)])
    r = solve(m, Material(70e3, 0.33), lc)
    area = 2 * np.pi * 5 * 8  # cylindrical hole surface
    assert np.allclose(r.F.reshape(-1, 3).sum(axis=0), t * area, rtol=1e-3)


def test_quadratic_quad_mesh_types():
    m8 = M.generate({"type": "rectangle", "L": 2, "H": 1}, h=0.5, quad=True, order=2)
    m9 = M.generate({"type": "rectangle", "L": 2, "H": 1}, h=0.5, quad=True, order=2, serendipity=False)
    assert m8.etype == "quad8" and m9.etype == "quad9"


def _bracket_problem(h=3.0):
    m = M.generate({"type": "bracket"}, h=h)
    lc = LoadCase(bcs=[DirichletBC(np.concatenate([m.node_sets["bolt1"], m.node_sets["bolt2"]]), (0, 1))],
                  loads=[NodalLoad(m.node_sets["load"], np.array([0.0, -1000.0]))])
    return TopologyProblem(m, Material(70e3, 0.33, thickness=8.0), lc, passive_solid=m.element_sets["rings"])


def test_beso_unstructured_mesh_volume_passive_and_bidirectional():
    prob = _bracket_problem()
    added = []
    r = run_beso(prob, BESOOptions(volfrac=0.4, rmin=4.0),
                 callback=lambda rec, solid: added.append(solid.copy()))
    assert r.converged
    assert abs(r.volume_fraction - 0.4) < 2e-3          # volume of whole (unequal) elements
    assert np.all(r.xphys[prob.passive_solid] == 1.0)   # passive rings stay solid
    assert set(np.unique(r.xphys)) <= {0.0, 1.0}        # crisp 0/1 design
    # bi-directional: some elements removed earlier are added back later
    readded = any((~a & b).any() for a, b in zip(added[:-1], added[1:]))
    assert readded
    # history: monotone volume evolution down to the target
    vols = [h["volume_fraction"] for h in r.history]
    assert vols[0] < 1.0 and min(vols) >= 0.4 - 2e-3


def test_beso_options_validation():
    with pytest.raises(ValueError):
        BESOOptions(er=0.0)
    with pytest.raises(ValueError):
        BESOOptions(volfrac=1.5)


def test_heaviside_derivative():
    t = np.linspace(0, 1, 11)
    for beta in (1.0, 8.0, 32.0):
        h, dh = heaviside(t, beta)
        fd = (heaviside(t + 1e-7, beta)[0] - heaviside(t - 1e-7, beta)[0]) / 2e-7
        assert np.allclose(dh, fd, rtol=1e-5, atol=1e-6)
        assert np.isclose(h[0], 0.0) and np.isclose(h[-1], 1.0)


def test_simp_options_validation():
    with pytest.raises(ValueError):
        SIMPOptions(projection=True, filter="sensitivity")


def test_locate_points_3d_linear_field_exact():
    old = M.generate({"type": "box", "L": 4, "W": 2, "H": 1}, h=0.6)
    new = M.generate({"type": "box", "L": 4, "W": 2, "H": 1}, h=0.4)
    f = lambda X: 1.0 + X[:, 0] - 2 * X[:, 1] + 3 * X[:, 2]  # noqa: E731
    el, b = locate_points(old, new.centroids())
    v = np.einsum("pi,pi->p", b, f(old.nodes)[old.corner_elements[el]])
    assert np.allclose(v, f(new.centroids()), atol=1e-12)
    vals = np.full(old.n_elements, 0.3)
    assert np.allclose(transfer_element_field(old, vals, new), 0.3)


def test_zz_estimator_tet4_zero_for_linear_field():
    m = M.generate({"type": "box", "L": 2, "W": 1, "H": 1}, h=0.4)
    u = (m.nodes @ np.array([[1e-3, 2e-3, 0], [0, -1e-3, 5e-4], [1e-3, 0, 2e-3]]).T).ravel()
    eta, _ = zz_estimator(m, Material(1.0, 0.3), u)
    assert eta.max() < 1e-12


@pytest.mark.slow
def test_adaptive_topology_3d():
    spec = {"type": "box", "L": 40, "W": 10, "H": 10}

    def lcf(m):
        tip = m.nodes_where(lambda X: np.isclose(X[:, 0], 40) & (X[:, 2] < 3))
        return LoadCase(bcs=[DirichletBC(m.node_sets["xmin"], (0, 1, 2))],
                        loads=[NodalLoad(tip, np.array([0, 0, -1.0]))])

    out = adaptive_topology(spec, 5.0, Material(1.0, 0.3), lcf, lambda m: (np.zeros(0, int), np.zeros(0, int)),
                            AdaptiveTopologyOptions(simp=SIMPOptions(volfrac=0.3, rmin=4.0),
                                                    cycles=1, iters_per_cycle=10, final_iters=20, h_min=2.0, h_max=6.0))
    assert out["result"].mesh.dim == 3
    assert abs(out["result"].volume_fraction - 0.3) < 1e-3
    assert out["cycles"][1]["n_elements"] > out["cycles"][0]["n_elements"]


def test_validate_new_options():
    base = {"geometry": {"type": "rectangle", "L": 10, "H": 2}, "material": {"E": 1, "nu": 0.3},
            "boundary_conditions": [{"set": "left"}], "loads": [{"type": "force", "set": "right", "vector": [0, -1]}]}
    assert validate_project({**base, "mesh": {"h": 1, "order": 2}})["valid"]
    assert validate_project({**base, "mesh": {"h": 1, "order": 2, "quad": True}})["valid"]
    assert not validate_project({**base, "mesh": {"h": 1, "order": 2, "quad": True,
                                                  "adaptive": {"target_rel_error": 0.1}}})["valid"]
    assert validate_project({**base, "mesh": {"h": 1, "adaptive": {"target_rel_error": 0.1}}})["valid"]
    assert validate_project({**base, "optimization": {"type": "topology", "projection": True}})["valid"]
    assert validate_project({**base, "optimization": {"type": "topology", "method": "beso", "er": 0.03}})["valid"]
    assert not validate_project({**base, "optimization": {"type": "topology", "method": "x"}})["valid"]
    assert not validate_project({**base, "optimization": {"type": "topology", "method": "beso",
                                                          "adaptive": {"cycles": 1}}})["valid"]
