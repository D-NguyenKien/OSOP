# Copyright (c) 2026 Dr. D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""CAD geometry and meshing."""
import numpy as np
import pytest

from osop import geometry, mesh as M


@pytest.mark.parametrize("spec,dim", [
    ({"type": "rectangle", "L": 2, "H": 1}, 2),
    ({"type": "plate_with_hole", "W": 4, "H": 3, "R": 1}, 2),
    ({"type": "plate_with_hole", "W": 4, "H": 3, "R": 1, "quarter": False}, 2),
    ({"type": "bracket"}, 2),
    ({"type": "box", "L": 3, "W": 1, "H": 1}, 3),
    ({"type": "bracket3d"}, 3),
])
def test_builders_mesh(spec, dim):
    m = M.generate(spec, h=0.5 if dim == 2 and spec["type"] != "bracket" else 5.0)
    assert m.dim == dim
    assert m.n_elements > 0
    assert np.all(m.measures() > 0)
    for name, f in m.facet_sets.items():
        assert len(f) > 0, name


def test_mesh_area_matches_geometry():
    m = M.generate({"type": "plate_with_hole", "W": 4, "H": 3, "R": 1}, h=0.05)
    assert m.measures().sum() == pytest.approx(12 - np.pi / 4, rel=1e-3)


def test_bracket_regions_and_holes():
    m = M.generate({"type": "bracket"}, h=3.0)
    assert set(m.element_sets) == {"design", "rings"}
    assert len(m.element_sets["design"]) + len(m.element_sets["rings"]) == m.n_elements
    c = m.nodes[m.node_sets["bolt1"]]
    assert np.allclose(np.hypot(c[:, 0] - 12, c[:, 1] - 12), 5.0, atol=1e-6)


def test_quad_mesh_is_all_quads_ccw():
    m = M.generate({"type": "bracket"}, h=4.0, quad=True)
    assert m.etype == "quad4"
    assert np.all(m.measures() > 0)


def test_local_refinement_increases_density():
    a = M.generate({"type": "plate_with_hole", "W": 5, "H": 5, "R": 1}, h=0.5)
    b = M.generate({"type": "plate_with_hole", "W": 5, "H": 5, "R": 1}, h=0.5,
                   refine=[{"near": "hole", "size": 0.05, "dist": 1.0}])
    assert len(b.node_sets["hole"]) > 3 * len(a.node_sets["hole"])


def test_step_roundtrip(tmp_path):
    p = str(tmp_path / "bracket.step")
    geometry.export_step({"type": "bracket3d"}, p)
    spec = {"type": "cad_file", "path": p, "groups": {"bottom": {"bbox": [0, 0, 0, 120, 60, 0]}}}
    m = M.generate(spec, h=6.0)
    assert m.etype == "tet4"
    assert "bottom" in m.facet_sets
    vol = m.measures().sum()
    assert vol == pytest.approx(120 * 60 * 8 - 3 * np.pi * 25 * 8, rel=2e-2)


def test_size_field_background_mesh():
    spec = {"type": "rectangle", "L": 2, "H": 1}
    m0 = M.generate(spec, h=0.25)
    sizes = np.where(m0.nodes[:, 0] < 1.0, 0.04, 0.25)
    m1 = M.generate(spec, h=0.25, size_field=(m0, sizes))
    left = (m1.centroids()[:, 0] < 0.9).sum()
    right = (m1.centroids()[:, 0] > 1.1).sum()
    assert left > 5 * right
