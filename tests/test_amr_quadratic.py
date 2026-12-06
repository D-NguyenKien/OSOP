# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Error estimation and adaptive refinement with quadratic elements."""
import numpy as np
import pytest

from osop import mesh as M
from osop.amr.adapt import AMROptions, adaptive_fem
from osop.amr.estimator import spr_recovery, zz_estimator
from osop.benchmarks.analytic import kirsch_stress
from osop.benchmarks.errors import energy_error
from osop.benchmarks.fem_benchmarks import _bending_field, kirsch_problem
from osop.fem import solve
from osop.model import DirichletBC, LoadCase, Material
from osop.workflow import validate_project

MAT = Material(1.0, 0.3)


@pytest.mark.parametrize("etype", ["tri6", "quad8", "quad9", "tet10", "hex20"])
def test_spr_exact_for_linear_strain(etype):
    """A quadratic displacement field (linear strain) is recovered exactly: estimator ~ 0."""
    if etype == "tri6":
        m = M.generate({"type": "rectangle", "L": 3.0, "H": 2.0}, h=0.5, order=2)
    elif etype == "tet10":
        m = M.generate({"type": "box", "L": 2.0, "W": 1.0, "H": 1.0}, h=0.5, order=2)
    elif etype == "hex20":
        m = M.quadratic(M.structured_hex(4, 3, 3, 2.0, 1.5, 1.0))
    else:
        m = M.quadratic(M.structured_quad(6, 4, 3.0, 2.0), serendipity=etype == "quad8")
    u, _ = _bending_field(MAT, m.dim)
    uu = u(m.nodes).ravel()
    eps = spr_recovery(m, uu)
    x, y = m.nodes[:, 0], m.nodes[:, 1]
    assert np.allclose(eps[:, 0], y, atol=1e-9)              # eps_xx = a y / E
    eta, _ = zz_estimator(m, MAT, uu)
    assert np.sqrt((eta ** 2).sum()) < 1e-9


def test_zz_quadratic_effectivity():
    spec = {"type": "plate_with_hole", "W": 5, "H": 5, "R": 1}
    m = M.generate(spec, h=0.25, order=2)
    r = solve(m, MAT, kirsch_problem(0, mesh=m)[1])
    e, _ = energy_error(m, MAT, r.u, kirsch_stress)
    eta, _ = zz_estimator(m, MAT, r.u)
    assert 0.8 < np.sqrt((eta ** 2).sum()) / e < 1.25


def test_adaptive_tri6_reduces_error():
    spec = {"type": "plate_with_hole", "W": 5, "H": 5, "R": 1}
    hist = adaptive_fem(spec, 1.0, MAT, lambda m: kirsch_problem(0, mesh=m)[1],
                        AMROptions(target_rel_error=2e-3, max_cycles=3, order=2, h_max=2.0),
                        lambda m, u: energy_error(m, MAT, u, kirsch_stress))
    assert hist[-1]["mesh"].etype == "tri6"
    assert hist[-1]["exact_rel_error"] < 0.25 * hist[0]["exact_rel_error"]
    with pytest.raises(ValueError):
        AMROptions(order=3)


def test_project_validation_adaptive_quadratic():
    base = {"geometry": {"type": "rectangle", "L": 10, "H": 2}, "material": {"E": 1, "nu": 0.3},
            "boundary_conditions": [{"set": "left"}],
            "loads": [{"type": "force", "set": "right", "vector": [0, -1]}]}
    assert validate_project({**base, "mesh": {"h": 1, "order": 2, "adaptive": {"max_cycles": 2}}})["valid"]
    assert not validate_project({**base, "mesh": {"h": 1, "quad": True, "adaptive": {}}})["valid"]
    assert validate_project({**base, "mesh": {"h": 1, "quad": True, "order": 2}})["valid"]
    assert not validate_project({**base, "mesh": {"h": 1, "quad": True, "order": 2, "serendipity": 1}})["valid"]
