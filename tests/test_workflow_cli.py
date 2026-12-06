# Copyright (c) 2026 Dr. D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Integration: project file -> CLI -> result folder with provenance."""
import json
import os

from osop.cli import main


def test_cli_run_fem(tmp_path):
    out = str(tmp_path / "run")
    main(["run", "examples/bracket_fem.json", "-o", out, "-q"])
    res = json.load(open(os.path.join(out, "results.json")))
    assert res["results"]["max_von_mises"] > 0
    assert res["provenance"]["osop_version"]
    assert os.path.exists(os.path.join(out, "results.vtu"))


def test_cli_run_sizing(tmp_path):
    out = str(tmp_path / "truss")
    main(["run", "examples/truss10_sizing.json", "-o", out, "-q"])
    res = json.load(open(os.path.join(out, "results.json")))
    assert abs(res["results"]["weight"] - 5060.85) < 1.0


def test_cli_topology_small(tmp_path):
    p = json.load(open("examples/bracket_topology_uniform.json"))
    p["mesh"]["h"] = 4.0
    p["optimization"]["max_iter"] = 15
    path = tmp_path / "p.json"
    path.write_text(json.dumps(p))
    out = str(tmp_path / "topo")
    main(["run", str(path), "-o", out, "-q"])
    res = json.load(open(os.path.join(out, "results.json")))
    assert abs(res["results"]["volume_fraction"] - 0.4) < 1e-3
    assert os.path.exists(os.path.join(out, "design.png"))


def test_cli_cad_and_bench_list(tmp_path, capsys):
    main(["cad", "examples/bracket_cad.json", "-o", str(tmp_path / "b.step")])
    assert os.path.getsize(tmp_path / "b.step") > 1000
    main(["bench", "list"])
    assert "amr_topology_bracket" in capsys.readouterr().out
