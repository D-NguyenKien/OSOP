# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Adaptive mesh as the default of topology optimization, and how to switch it off."""
import json

import pytest

from osop.cli import main as cli_main
from osop.workflow import adaptive_setting, run_project, validate_project


def project(**opt):
    return {"name": "cant", "geometry": {"type": "rectangle", "L": 2.0, "H": 1.0}, "mesh": {"h": 0.1},
            "material": {"E": 1.0, "nu": 0.3},
            "boundary_conditions": [{"set": "left"}],
            "loads": [{"type": "traction", "set": "right", "vector": [0.0, -1.0]}],
            "optimization": {"type": "topology", "volfrac": 0.4, "rmin": 0.15, "max_iter": 20, **opt}}


def test_default_is_adaptive_with_sizes_from_h():
    ad = adaptive_setting(project())
    assert ad["used"] and ad["requested"] == "default"
    o = ad["options"]
    assert o["h0"] == pytest.approx(0.2) and o["h_min"] == pytest.approx(0.05) and o["h_max"] == pytest.approx(0.4)
    assert o["cycles"] == 3 and o["final_iters"] == 20
    v = validate_project(project())
    assert v["valid"] and v["adaptive_mesh"]["used"]


@pytest.mark.parametrize("opt, mesh, why", [
    ({"adaptive": False}, {}, "switched off"),
    ({"method": "beso"}, {}, "BESO"),
    ({"objective": "stress"}, {}, "BESO"),
    ({}, {"quad": True}, "quadrilateral"),
    ({}, {"order": 2}, "linear elements"),
])
def test_uniform_mesh_when_off_or_not_available(opt, mesh, why):
    p = project(**opt)
    p["mesh"].update(mesh)
    ad = adaptive_setting(p)
    assert not ad["used"] and why in ad["reason"]
    v = validate_project(p)
    assert v["valid"] and not v["adaptive_mesh"]["used"]


def test_explicit_request_where_not_available_is_an_error():
    assert not validate_project(project(method="beso", adaptive=True))["valid"]
    p = project(adaptive=True)
    p["mesh"]["quad"] = True
    assert not validate_project(p)["valid"]
    assert not validate_project(project(adaptive="yes"))["valid"]


def test_explicit_options_keep_h_as_start_size():
    o = adaptive_setting(project(adaptive={"cycles": 1, "h_min": 0.04}))["options"]
    assert o["h0"] == pytest.approx(0.1) and o["h_max"] == pytest.approx(0.1) and o["h_min"] == 0.04


def test_run_records_choice_and_cli_switch(tmp_path):
    p = project(adaptive={"cycles": 1, "iters_per_cycle": 5, "final_iters": 10})
    r = run_project(p, str(tmp_path / "a"), verbose=False)["results"]
    assert r["adaptive_mesh"]["used"] and len(r["cycles"]) == 2
    f = tmp_path / "p.json"
    f.write_text(json.dumps(project()))
    cli_main(["run", str(f), "-q", "--no-adaptive", "-o", str(tmp_path / "u")])
    r = json.loads((tmp_path / "u" / "results.json").read_text())["results"]
    assert not r["adaptive_mesh"]["used"] and "cycles" not in r
    assert json.loads((tmp_path / "u" / "project.json").read_text())["optimization"]["adaptive"] is False
