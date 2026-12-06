# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Quadrilateral and hexahedral elements: quad8, quad9, hex8, hex20."""
import numpy as np
import pytest

from osop import mesh as M
from osop.fem import solve
from osop.fem.elements import quadrature, reference_nodes, reference_shape
from osop.fem.modal import element_mass
from osop.io import write_vtu
from osop.model import DirichletBC, LoadCase, Material, Mesh, TractionLoad

TYPES = ["quad4", "quad8", "quad9", "hex8", "hex20"]


@pytest.mark.parametrize("etype", TYPES)
def test_shape_functions(etype):
    R = reference_nodes(etype)
    N, _ = reference_shape(etype, R)
    assert np.allclose(N, np.eye(len(R)))                      # Kronecker delta
    p = np.random.default_rng(0).uniform(-0.9, 0.9, (6, R.shape[1]))
    N, dN = reference_shape(etype, p)
    assert np.allclose(N.sum(1), 1) and np.allclose(dN.sum(1), 0)
    h = 1e-6
    for k in range(R.shape[1]):
        e = np.eye(R.shape[1])[k] * h
        fd = (reference_shape(etype, p + e)[0] - reference_shape(etype, p - e)[0]) / (2 * h)
        assert np.allclose(fd, dN[..., k], atol=1e-8)
    # the isoparametric map reproduces the reference coordinates
    assert np.allclose(N @ R, p)
    assert np.isclose(quadrature(etype)[1].sum(), 2.0 ** R.shape[1])


def _distorted(dim):
    m = M.structured_quad(4, 3, 2.0, 1.5) if dim == 2 else M.structured_hex(3, 2, 2, 2.0, 1.5, 1.0)
    X = m.nodes.copy()
    lo, hi = X.min(0), X.max(0)
    inner = np.all((X > lo + 1e-9) & (X < hi - 1e-9), axis=1)
    X[inner] += 0.08 * np.random.default_rng(1).uniform(-1, 1, (inner.sum(), dim))
    return Mesh(X, m.elements, m.etype, m.node_sets, m.facet_sets)


@pytest.mark.parametrize("etype", TYPES)
def test_linear_patch_and_measures(etype):
    dim = 2 if etype.startswith("quad") else 3
    m = _distorted(dim)
    vol = m.measures().sum()
    if etype not in ("quad4", "hex8"):
        m = M.quadratic(m, serendipity=etype != "quad9")
    assert m.etype == etype
    assert np.isclose(m.measures().sum(), vol)
    A = np.random.default_rng(2).normal(size=(dim, dim)) * 1e-3
    bnd = np.unique(np.concatenate([np.ravel(f) for f in m.facet_sets.values()]))
    r = solve(m, Material(E=10.0, nu=0.3), LoadCase(bcs=[DirichletBC(bnd, tuple(range(dim)),
                                                                      value=lambda x: x @ A.T)]))
    assert np.abs(r.displacement - m.nodes @ A.T).max() < 1e-12


@pytest.mark.parametrize("etype", TYPES)
def test_mass_and_traction(etype):
    dim = 2 if etype.startswith("quad") else 3
    m = _distorted(dim)
    if etype not in ("quad4", "hex8"):
        m = M.quadratic(m, serendipity=etype != "quad9")
    Me = element_mass(m, rho=2.0)
    total = Me[:, 0::dim, 0::dim].sum()
    assert np.isclose(total, 2.0 * m.measures().sum())
    # uniform traction on the right face: resultant = traction x face area
    lc = LoadCase(bcs=[DirichletBC(m.node_sets["left"], tuple(range(dim)))],
                  loads=[TractionLoad(m.facet_sets["right"], np.r_[1.0, np.zeros(dim - 1)])])
    r = solve(m, Material(E=10.0, nu=0.3), lc)
    area = 1.5 if dim == 2 else 1.5 * 1.0
    assert np.isclose(r.F.reshape(-1, dim)[:, 0].sum(), area)


def test_quadratic_conversion_sets():
    m = M.quadratic(M.structured_hex(2, 2, 2, 1, 1, 1))
    assert m.etype == "hex20" and m.n_nodes == 27 + 54
    assert m.facet_sets["top"].shape == (4, 8)
    assert len(m.node_sets["top"]) == 9 + 12
    q9 = M.quadratic(M.structured_quad(2, 2, 1, 1), serendipity=False)
    assert q9.etype == "quad9" and q9.n_nodes == 25 and len(q9.node_sets["left"]) == 5
    with pytest.raises(ValueError):
        M.quadratic(M.structured_hex(1, 1, 1, 1, 1, 1), serendipity=False)


@pytest.mark.parametrize("kw,etype", [({}, "quad4"), ({"order": 2}, "quad8"),
                                      ({"order": 2, "serendipity": False}, "quad9")])
def test_gmsh_quadrilaterals(kw, etype, tmp_path):
    m = M.generate({"type": "plate_with_hole", "W": 3.0, "H": 2.0, "R": 0.7}, h=0.4, quad=True, **kw)
    assert m.etype == etype
    exact = 6.0 - np.pi * 0.49 / 4
    assert abs(m.measures().sum() - exact) < (1e-4 if etype != "quad4" else 1e-2)
    write_vtu(str(tmp_path / "m.vtu"), m)


@pytest.mark.parametrize("order,etype", [(1, "hex8"), (2, "hex20")])
def test_gmsh_hexahedra(order, etype):
    m = M.generate({"type": "box", "L": 2.0, "W": 1.0, "H": 1.0}, h=0.5, quad=True, order=order)
    assert m.etype == etype
    assert np.isclose(m.measures().sum(), 2.0)
    assert m.facet_sets["xmax"].shape[1] == (4 if order == 1 else 8)
    with pytest.raises(ValueError):
        M.generate({"type": "box", "L": 2.0, "W": 1.0, "H": 1.0}, h=0.5, quad=True, order=2, serendipity=False)


def test_quadratic_quads_beat_quad4():
    """Cantilever, same number of DOF: quad8 is far more accurate than quad4 in bending."""
    from osop.benchmarks.analytic import TimoshenkoCantilever
    ex = TimoshenkoCantilever()
    mat = Material(E=ex.E, nu=ex.nu)
    errs = {}
    for etype, (nx, ny) in (("quad4", (16, 4)), ("quad8", (8, 2))):
        m = M.structured_quad(nx, ny, ex.L, ex.D)
        if etype == "quad8":
            m = M.quadratic(m)
        m.nodes[:, 1] -= ex.D / 2
        r = solve(m, mat, LoadCase(bcs=[DirichletBC(m.node_sets["left"], (0, 1), value=ex.displacement)],
                                   loads=[TractionLoad(m.facet_sets["right"], ex.end_traction)]))
        tip = int(np.argmin(np.hypot(m.nodes[:, 0] - ex.L, m.nodes[:, 1])))
        errs[etype] = abs(r.displacement[tip, 1] / ex.tip_deflection - 1)
    assert errs["quad8"] < 1e-3 < errs["quad4"]
