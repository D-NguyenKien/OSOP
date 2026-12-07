# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Design export to STEP / STL (osop.export)."""
import json
import os

import numpy as np
import pytest

from osop import mesh as M
from osop.cli import main as cli_main
from osop.export import (ExportOptions, _region_measure, _simplices, design_contours, design_surface,
                         export_design, mesh_volume, nodal_density, read_stl, step_volume, surface_check,
                         write_faceted_step, write_stl)
from osop.io import read_vtu, write_vtu
from osop.workflow import run_project, validate_project


def ring_density(mesh, r_in=0.25, r_out=0.45, centre=(0.5, 0.5)):
    """Solid annulus (2D) or thick spherical shell (3D) as a 0/1 element density."""
    d = np.linalg.norm(mesh.centroids() - np.asarray(centre + (0.5,) * (mesh.dim - 2))[: mesh.dim], axis=1)
    return np.where((d >= r_in) & (d <= r_out), 1.0, 1e-3)


@pytest.mark.parametrize("etype", ["quad4", "tri3"])
def test_region_measure_matches_extraction_2d(etype):
    m = M.structured_quad(30, 30, 1.0, 1.0) if etype == "quad4" else M.structured_tri(30, 30, 1.0, 1.0)
    x = ring_density(m)
    P, vals, simp = _simplices(m, nodal_density(m, x))
    for iso in (0.3, 0.5, 0.7):
        _, _, _, _, info = design_contours(m, x, ExportOptions(iso=iso, smooth=0, min_part=0))
        assert abs(_region_measure(P, vals, simp, iso) - info["area"]) < 5e-3 * info["area"]   # crossing clamp


def test_contours_2d_annulus_one_part_one_hole(tmp_path):
    m = M.structured_quad(40, 40, 1.0, 1.0)
    x = ring_density(m)
    r = export_design(m, x, str(tmp_path / "ring"), ExportOptions(), thickness=0.1)
    assert r.n_parts == 1 and r.n_holes == 1
    assert abs(r.volume_fraction / r.design_volume_fraction - 1) < 0.02     # 0/1 design
    exact = np.pi * (0.45 ** 2 - 0.25 ** 2)
    assert abs(r.area / exact - 1) < 0.03
    # the STEP face read back and meshed (OpenCASCADE's own integration over B-spline
    # boundaries is approximate, by several percent, so the geometry is checked by meshing)
    fm = M.generate({"type": "cad_file", "path": r.files["step_2d"]}, h=0.01, order=2)
    assert abs(fm.measures().sum() / r.area - 1) < 2e-3                    # the face itself is accurate
    assert os.path.getsize(r.files["step"]) > 0                             # extruded solid (STL below)
    V, F = read_stl(r.files["stl"])
    assert surface_check(F)["oriented"] and mesh_volume(V, F) > 0
    assert surface_check(F)["closed"] and abs(abs(mesh_volume(V, F)) / r.volume - 1) < 1e-2   # chords


def test_small_islands_are_removed():
    m = M.structured_quad(40, 20, 2.0, 1.0)
    c = m.centroids()
    x = np.where(c[:, 0] < 1.0, 1.0, 1e-3)
    x[np.all(np.abs(c - [1.6, 0.5]) < 0.075, axis=1)] = 1.0          # 3 x 3 element island
    _, _, _, keep, info = design_contours(m, x, ExportOptions(iso=0.5, min_part=0.01))
    assert info["n_parts"] == 1 and info["n_removed"] == 1


@pytest.mark.parametrize("kind", ["hex8", "tet4"])
def test_surface_3d_watertight_and_volume(kind, tmp_path):
    if kind == "hex8":
        m = M.structured_hex(14, 14, 14, 1.0, 1.0, 1.0)
    else:
        m = M.generate({"type": "box", "L": 1.0, "W": 1.0, "H": 1.0}, h=0.08)
    x = ring_density(m)                    # spherical shell, cut by the box faces
    V, F, info = design_surface(m, x, ExportOptions(iso=0.5, smooth=0, min_part=0))
    chk = surface_check(F)
    assert chk["closed"] and chk["oriented"]
    P, vals, simp = _simplices(m, nodal_density(m, x))
    assert abs(mesh_volume(V, F) / _region_measure(P, vals, simp, 0.5) - 1) < 2e-3
    r = export_design(m, x, str(tmp_path / "shell"), ExportOptions())
    assert r.watertight and abs(r.volume_fraction / r.design_volume_fraction - 1) < 0.02
    Vs, Fs = read_stl(r.files["stl"])
    assert surface_check(Fs)["closed"] and abs(mesh_volume(Vs, Fs) / r.volume - 1) < 1e-5


def test_faceted_step_roundtrip(tmp_path):
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
    F = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    assert abs(mesh_volume(V, F) - 1 / 6) < 1e-12
    p = write_faceted_step(str(tmp_path / "tet.step"), V, F)
    assert abs(step_volume(p) - 1 / 6) < 1e-9
    s = write_stl(str(tmp_path / "tet.stl"), V, F)
    V2, F2 = read_stl(s)
    assert len(V2) == 4 and surface_check(F2)["oriented"]


def test_smoothing_keeps_vertices_on_their_edges():
    """Constrained smoothing: the smoothed STL can be meshed (no self-intersection)."""
    m = M.structured_hex(12, 6, 6, 2.0, 1.0, 1.0)
    c = m.centroids()
    x = np.where(np.abs(c[:, 1] - 0.5 - 0.3 * np.sin(3 * c[:, 0])) < 0.2, 1.0, 1e-3)
    V, F, _ = design_surface(m, x, ExportOptions(smooth=30))
    assert surface_check(F)["closed"]


def test_export_from_project_and_cli(tmp_path):
    project = {"name": "cant", "geometry": {"type": "rectangle", "L": 2.0, "H": 1.0}, "mesh": {"h": 0.05, "quad": True},
               "material": {"E": 1.0, "nu": 0.3, "thickness": 0.2},
               "boundary_conditions": [{"set": "left"}],
               "loads": [{"type": "traction", "set": "right", "vector": [0.0, -1.0]}],
               "optimization": {"type": "topology", "volfrac": 0.4, "rmin": 0.1, "max_iter": 60,
                                "export": {"formats": ["step", "stl"]}}}
    assert validate_project(project)["valid"]
    res = run_project(project, str(tmp_path / "run"), verbose=False)
    ex = res["results"]["export"]
    assert ex["watertight"] and set(ex["files"]) == {"step", "step_2d", "stl"}
    assert abs(ex["volume"] / (ex["area"] * 0.2) - 1) < 1e-9          # extruded by the material thickness
    for f in ex["files"].values():
        assert (tmp_path / "run" / f).exists()
    cli_main(["export", str(tmp_path / "run"), "-f", "stl", "--iso", "0.5", "-o", str(tmp_path / "cli_design")])
    assert (tmp_path / "cli_design.stl").exists()
    bad = {**project, "optimization": {**project["optimization"], "export": {"format": "stl"}}}
    assert not validate_project(bad)["valid"]
    bad = {**project, "optimization": {**project["optimization"], "export": {"formats": ["iges"]}}}
    assert not validate_project(bad)["valid"]


def test_read_vtu_roundtrip(tmp_path):
    m = M.structured_hex(3, 2, 2, 3.0, 2.0, 2.0)
    x = np.linspace(0, 1, m.n_elements)
    p = write_vtu(str(tmp_path / "r.vtu"), m, point_data={"u": np.ones((m.n_nodes, 3))}, cell_data={"density": x})
    m2, pd, cd = read_vtu(p)
    assert m2.etype == "hex8" and np.allclose(m2.nodes, m.nodes) and np.array_equal(m2.elements, m.elements)
    assert np.allclose(cd["density"], x) and pd["u"].shape == (m.n_nodes, 3)


def test_stl_file_geometry_is_meshed(tmp_path):
    m = M.structured_hex(10, 10, 10, 1.0, 1.0, 1.0)
    r = export_design(m, ring_density(m), str(tmp_path / "s"), ExportOptions(formats=("stl",)))
    vm = M.generate({"type": "stl_file", "path": r.files["stl"]}, h=0.1)
    assert vm.etype == "tet4" and abs(vm.measures().sum() / r.volume - 1) < 1e-6


def test_export_options_validation():
    with pytest.raises(ValueError):
        ExportOptions(iso=1.5)
    with pytest.raises(ValueError):
        ExportOptions(formats=("obj",))
    with pytest.raises(ValueError):
        export_design(M.structured_quad(4, 4, 1, 1), np.full(16, 1e-3), "/tmp/never", ExportOptions(iso=0.5))
