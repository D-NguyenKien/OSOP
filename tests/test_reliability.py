# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Reliability features: pre-flight checks, plain-language diagnosis, automatic retry with
fallbacks, and the quality / gradation control of adaptive 3D remeshing."""
import copy
import json
import subprocess
import sys

import numpy as np
import pytest

from osop import diagnose
from osop import mesh as M
from osop.amr.adapt import limit_gradation, remesh
from osop.model import Mesh
from osop.preflight import concave_nodes, preflight
from osop.workflow import RunError, run_project

BASE = {"name": "c", "geometry": {"type": "rectangle", "L": 2.0, "H": 1.0}, "mesh": {"h": 0.1},
        "material": {"E": 1.0, "nu": 0.3},
        "boundary_conditions": [{"set": "left"}],
        "loads": [{"type": "traction", "set": "right", "vector": [0.0, -1.0]}],
        "optimization": {"type": "topology", "rmin": 0.15, "outer": 2, "inner_iter": 20,
                         "constraints": [{"type": "volume", "limit": 0.4}]}}


def _project(**opt):
    p = copy.deepcopy(BASE)
    p["optimization"].update(opt)
    return p


# ----------------------------------------------------------------------------- mesh quality
def test_element_quality_equilateral_and_degenerate():
    tri = Mesh(np.array([[0, 0], [1, 0], [0.5, np.sqrt(3) / 2], [2, 0], [1, 1e-9]]),
               np.array([[0, 1, 2], [0, 3, 4]]), "tri3")
    q = M.element_quality(tri)
    assert q[0] == pytest.approx(1.0) and q[1] < 1e-6
    tet = Mesh(np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1.0]]), np.array([[0, 1, 2, 3]]), "tet4")
    assert M.element_quality(tet)[0] == pytest.approx(1.0)
    s = M.quality_summary(tri)
    assert s["n_poor"] == 1 and s["q_min"] < 1e-6


def test_limit_gradation_bounds_growth():
    # chain of nodes 1 apart: a size 0.1 at one end may grow by at most 0.4 per unit length
    n = 20
    nodes = np.column_stack([np.arange(n, dtype=float), np.zeros(n)])
    nodes = np.vstack([nodes, nodes + [0.5, 1.0]])
    el = np.array([[i, i + 1, n + i] for i in range(n - 1)] + [[i + 1, n + i + 1, n + i] for i in range(n - 1)])
    m = Mesh(nodes, el, "tri3")
    hn = np.full(2 * n, 10.0)
    hn[0] = 0.1
    g = limit_gradation(m, hn, 1.4)
    assert g[0] == 0.1 and np.all(g <= hn)
    assert g[5] == pytest.approx(0.1 + 0.4 * 5)        # linear growth along the chain
    E = np.array([[a, b] for e in el for a, b in ((e[0], e[1]), (e[1], e[2]), (e[0], e[2]))])
    L = np.linalg.norm(nodes[E[:, 0]] - nodes[E[:, 1]], axis=1)
    assert np.all(np.abs(g[E[:, 0]] - g[E[:, 1]]) <= 0.4 * L + 1e-12)
    assert np.array_equal(limit_gradation(m, hn, None), hn)


def test_remesh_3d_graded_and_good_quality():
    spec = {"type": "box", "L": 20.0, "H": 10.0, "W": 10.0}
    m0 = M.generate(spec, h=3.0)
    t = m0.element_size()
    c = m0.centroids()
    t[c[:, 0] < 4] *= 0.25                         # abrupt refinement at one end
    m = remesh(spec, m0, t, 4.0, 0.5)
    q = M.quality_summary(m)
    assert q["n_poor"] == 0 and q["q_mean"] > 0.75
    # the graded mesh has elements of intermediate size away from the refined end
    h = m.element_size()
    x = m.centroids()[:, 0]
    assert h[x < 3].mean() < h[(x > 6) & (x < 9)].mean() < h[x > 15].mean()


# ------------------------------------------------------------------------------- pre-flight
def test_concave_nodes_l_shape():
    m = M.generate({"type": "l_bracket", "L": 1.0, "a": 0.4}, h=0.1)
    idx = concave_nodes(m)
    assert len(idx) >= 1
    # the re-entrant corner of the L-bracket is at (a, a) from the top-left: check one
    # detected node is far from the outer (convex) corners
    corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    d = np.linalg.norm(m.nodes[idx][:, None] - corners[None], axis=2).min(axis=1)
    assert d.max() > 0.2


def test_preflight_estimate_and_stress_warning():
    p = _project(constraints=[{"type": "volume", "limit": 0.4}, {"type": "stress", "limit": 0.5}])
    r = preflight(p)
    e = r["estimate"]
    assert e["dof"] > 0 and e["time_s"] > 0 and e["memory_mb"] > 0 and e["iterations"] > 0
    assert r["stress"]["unattainable"]                  # the solid part already exceeds 0.5
    assert any("stress limit" in w for w in r["warnings"])


def test_preflight_singular_supports():
    p = _project()
    p["boundary_conditions"] = [{"set": "left", "components": [0]}]   # no y support: rigid motion
    r = preflight(p)
    assert r["singular"] and any("y translation" in w for w in r["warnings"])
    p["boundary_conditions"] = [{"set": "left", "components": [1]}]  # x free
    assert "x translation" in preflight(p)["warnings"][0]
    p["boundary_conditions"] = [{"set": "left"}]
    assert not preflight(p).get("singular")


def test_free_rigid_motions_3d_and_pieces():
    from osop.preflight import free_rigid_motions
    m = M.structured_hex(2, 1, 1, 2.0, 1.0, 1.0)
    left = np.flatnonzero(np.isclose(m.nodes[:, 0], 0))
    assert free_rigid_motions(m, (left[:, None] * 3 + np.arange(3)).ravel()) == []
    # one node pinned in all directions: the three rotations stay free
    assert len(free_rigid_motions(m, np.arange(3))) == 3
    # two separate pieces, only the first one held
    m2 = Mesh(np.vstack([m.nodes, m.nodes + [5, 0, 0]]), np.vstack([m.elements, m.elements + m.n_nodes]), "hex8")
    free = free_rigid_motions(m2, (left[:, None] * 3 + np.arange(3)).ravel())
    assert len(free) == 6 and all("piece" in f for f in free)


# -------------------------------------------------------------------------------- diagnosis
@pytest.mark.parametrize("msg,code", [
    ("Restoration phase failed", "ipopt_restoration"),
    ("Matrix is exactly singular", "singular"),
    ("Unable to allocate 12.0 GiB", "memory"),
    ("ARPACK error -1: No convergence", "eigen"),
    ("something else", "unknown")])
def test_explain_error(msg, code):
    d = diagnose.explain_error(RuntimeError(msg))
    assert d["code"] == code and d["message"] and d["advice"]


def test_explain_infeasible_and_violation():
    res = {"constraints": [{"type": "stress", "value": 1.2, "limit": 1.0, "satisfied": False},
                           {"type": "frequency", "value": 90.0, "limit": 100.0, "satisfied": False},
                           {"type": "volume", "value": 0.3, "limit": 0.4, "satisfied": True}]}
    assert diagnose.violation(res) == pytest.approx(0.2)
    d = diagnose.explain_infeasible(res)
    assert "20.0%" in d["message"] and "10.0% short" in d["message"]


def test_fallback_order():
    p = _project(method="ipopt")
    labels = [lab for lab, _ in diagnose.fallbacks(p, {"code": "infeasible"}, [])]
    assert labels == ["method MMA", "uniform mesh (adaptive off)", "method GCMMA"]
    p = _project(method="mma")
    labels = [lab for lab, _ in diagnose.fallbacks(p, {"code": "memory"}, [])]
    assert labels[0].startswith("coarser mesh")
    out = diagnose.fallbacks(p, {"code": "infeasible"}, ["uniform mesh (adaptive off)"])
    assert [lab for lab, _ in out] == ["method GCMMA"] and out[0][1]["optimization"]["method"] == "gcmma"


# ------------------------------------------------------------------------------------ retry
def test_retry_keeps_best_attempt(tmp_path, monkeypatch):
    import osop.workflow as W
    calls = []

    def fake(project, outdir, verbose=True):
        from pathlib import Path
        outdir = Path(outdir)
        calls.append(project["optimization"]["method"])
        v = {"ipopt": 0.5}.get(project["optimization"]["method"], 0.0)
        res = {"feasible": v == 0, "constraints": [{"type": "stress", "value": 1 + v, "limit": 1.0,
                                                    "satisfied": v == 0}]}
        outdir.mkdir(parents=True, exist_ok=True)
        (outdir / "results.json").write_text(json.dumps(res))
        return {"results": res, "outdir": str(outdir)}

    monkeypatch.setattr(W, "_run_once", fake)
    p = _project(preflight=False, adaptive=False)
    p["optimization"]["method"] = "ipopt"
    s = W.run_project(p, str(tmp_path / "out"), verbose=False)
    r = s["results"]
    assert calls == ["ipopt", "mma"]
    assert r["feasible"] and r["returned_attempt"] == 2
    assert [a["outcome"].split()[0] for a in r["attempts"]] == ["infeasible", "ok"]
    saved = json.loads((tmp_path / "out" / "results.json").read_text())
    assert saved["results"]["returned_attempt"] == 2


def test_retry_unattainable_stress_is_not_retried(tmp_path):
    p = _project(constraints=[{"type": "volume", "limit": 0.4}, {"type": "stress", "limit": 0.5}])
    s = run_project(p, str(tmp_path / "out"), verbose=False)
    r = s["results"]
    assert not r["feasible"]
    assert len(r["attempts"]) == 1                       # retries skipped: limit below the solid part
    assert r["diagnosis"]["code"] == "infeasible" and r["preflight"]["warnings"]


def test_run_error_on_failure(tmp_path, monkeypatch):
    import osop.workflow as W

    def boom(project, outdir, verbose=True):
        raise np.linalg.LinAlgError("Matrix is exactly singular")

    monkeypatch.setattr(W, "_run_once", boom)
    with pytest.raises(RunError) as ei:
        W.run_project(_project(preflight=False, method="ipopt"), str(tmp_path / "o"), verbose=False)
    assert ei.value.diagnosis["code"] == "singular" and len(ei.value.attempts) >= 2


def test_cli_plain_message_on_failure(tmp_path):
    p = _project(retry=0)
    p["boundary_conditions"] = []                      # nothing supported: singular
    f = tmp_path / "p.json"
    f.write_text(json.dumps(p))
    r = subprocess.run([sys.executable, "-m", "osop.cli", "run", str(f), "-o", str(tmp_path / "o")],
                       capture_output=True, text=True)
    assert r.returncode == 2
    assert "could not complete" in r.stderr and "Traceback" not in r.stderr
    assert "rigid body" in r.stderr and "What to do" in r.stderr
