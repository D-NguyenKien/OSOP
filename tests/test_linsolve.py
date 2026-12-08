# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Reusable linear solvers of the optimization loops (osop.fem.linsolve) and the distributed
PETSc/MPI solver (osop.fem.mpi_solver)."""
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

from osop import mesh as M
from osop.fem import linsolve
from osop.fem.linsolve import LinearSolver, petsc_available, pyamg_available, pardiso_available
from osop.fem.solver import Assembler, solve_system
from osop.model import Material


def _box_system(h=4.0):
    m = M.generate({"type": "box", "L": 40.0, "H": 10.0, "W": 10.0}, h=h)
    asm = Assembler(m, Material(E=1.0, nu=0.3))
    c = m.centroids()
    x = np.where(np.abs(c[:, 1] - 5) > 2.5, 1.0, 1e-3)
    left = np.flatnonzero(np.isclose(m.nodes[:, 0], 0))
    fixed = (left[:, None] * 3 + np.arange(3)).ravel()
    F = np.zeros(m.n_dofs)
    F[3 * np.flatnonzero(np.isclose(m.nodes[:, 0], 40)) + 1] = -1.0
    return m, asm, x, fixed, F


METHODS = ["superlu", "cg"] + (["pardiso"] if pardiso_available() else []) + \
          (["amg"] if pyamg_available() else []) + (["petsc"] if petsc_available() else [])


@pytest.mark.parametrize("method", METHODS)
def test_methods_agree_with_direct(method):
    m, asm, x, fixed, F = _box_system()
    K = asm.K(x)
    u0 = solve_system(K, F, fixed, np.zeros(len(fixed)), "superlu")
    s = LinearSolver(method, nodes=m.nodes, rtol=1e-10)
    u = s.solve(K, F, fixed, slot=0)
    assert np.abs(u - u0).max() <= 1e-6 * np.abs(u0).max()
    u2 = s.solve(K, 2 * F, fixed)               # second right-hand side, same matrix
    assert np.abs(u2 - 2 * u0).max() <= 1e-6 * np.abs(u0).max()


def test_factor_reused_for_same_matrix():
    m, asm, x, fixed, F = _box_system()
    s = LinearSolver("superlu", nodes=m.nodes)
    K = asm.K(x)
    s.solve(K, F, fixed)
    s.solve(K, -F, fixed)                       # adjoint: no new factorization
    assert s.stats["setups"] == 1 and s.stats["solves"] == 2
    s.solve(asm.K(x * 0.9), F, fixed)           # a new matrix is factorized
    assert s.stats["setups"] == 2


@pytest.mark.skipif(not pyamg_available(), reason="pyamg not installed")
def test_amg_hierarchy_kept_across_matrices():
    m, asm, x, fixed, F = _box_system()
    s = LinearSolver("amg", nodes=m.nodes, rtol=1e-8)
    for k in range(4):
        s.solve(asm.K(x * (1 + 0.02 * k)), F, fixed, slot=0)
    assert s.stats["setups"] == 1               # small changes: no rebuild


def test_auto_resolution(monkeypatch):
    monkeypatch.setattr(linsolve, "pardiso_available", lambda: False)
    assert linsolve.resolve("auto", 1000, 3) == "superlu"
    assert linsolve.resolve("direct", 10 ** 6, 3) == "superlu"
    monkeypatch.setattr(linsolve, "pardiso_available", lambda: True)
    assert linsolve.resolve("direct", 1000, 3) == "superlu"          # small: SuperLU is faster
    assert linsolve.resolve("direct", 10_000, 3) == "superlu"
    assert linsolve.resolve("direct", 10_000, 3, loop=True) == "pardiso"   # analysis reused
    assert linsolve.resolve("auto", 100_000, 3) == "pardiso"
    monkeypatch.setattr(linsolve, "petsc_available", lambda: True)
    assert linsolve.resolve("auto", 10 ** 6, 3) == "petsc"


def test_configure_and_report():
    m, asm, x, fixed, F = _box_system()
    with linsolve.configure("superlu"):
        s = LinearSolver(nodes=m.nodes)
        assert s.method == "superlu"
        s.solve(asm.K(x), F, fixed)
        rep = linsolve.report()
    assert rep["methods"] == ["superlu"] and rep["solves"] == 1
    assert linsolve.current()["method"] == "auto"                    # restored after the block
    with pytest.raises(ValueError):
        with linsolve.configure("nonsense"):
            pass


def test_partition_contiguous_ownership():
    from osop.fem.mpi_solver import partition
    m = M.generate({"type": "box", "L": 40.0, "H": 10.0, "W": 10.0}, h=4.0)
    order, starts, perm, counts, inv = partition(m.nodes, m.elements, 3)
    assert sorted(order) == list(range(m.n_elements)) and starts[-1] == m.n_elements
    assert counts.sum() == m.n_nodes and np.array_equal(perm[inv], np.arange(m.n_nodes))
    # every element's nodes are owned by its own part or a lower one
    offs = np.concatenate([[0], np.cumsum(counts)])
    owner = np.searchsorted(offs, inv, side="right") - 1
    for r in range(3):
        els = order[starts[r]:starts[r + 1]]
        assert owner[m.elements[els]].max() <= r


@pytest.mark.skipif(not petsc_available(), reason="petsc4py not installed")
def test_mpi_solver_single_rank():
    from osop.fem.mpi_solver import MPISolver
    m, asm, x, fixed, F = _box_system()
    u0 = solve_system(asm.K(x), F, fixed, np.zeros(len(fixed)), "superlu")
    s = MPISolver(asm, fixed, rtol=1e-10)
    s.assemble(x)
    u = s.solve(F, 0)
    assert np.abs(u - u0).max() <= 1e-6 * np.abs(u0).max()
    s.free()


def _mpi_ready():
    if shutil.which("mpiexec") is None or not petsc_available():
        return False
    try:
        import mpi4py  # noqa: F401
    except ImportError:
        return False
    return True


@pytest.mark.skipif(not _mpi_ready(), reason="needs mpiexec, mpi4py and petsc4py")
def test_mpiexec_run_matches_serial(tmp_path):
    p = {"name": "m", "geometry": {"type": "box", "L": 30.0, "H": 10.0, "W": 10.0}, "mesh": {"h": 3.0},
         "material": {"E": 1.0, "nu": 0.3}, "boundary_conditions": [{"set": "xmin"}],
         "loads": [{"type": "traction", "set": "xmax", "vector": [0.0, -1.0, 0.0]}],
         "solver": {"method": "petsc", "rtol": 1e-10},
         "optimization": {"type": "topology", "method": "simp", "volfrac": 0.4, "rmin": 4.0, "max_iter": 8,
                          "adaptive": False, "export": False, "preflight": False}}
    fp = tmp_path / "p.json"
    fp.write_text(json.dumps(p))
    cmd = ["mpiexec", "-n", "2"]
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        cmd += ["--allow-run-as-root", "--oversubscribe"]
    # a clean environment: once petsc4py is imported, this process is an MPI singleton whose
    # variables (set at C level) would confuse a child mpiexec
    env = {k: v for k, v in os.environ.items() if not k.startswith(("OMPI_", "PMIX_", "PMI_"))}
    r = subprocess.run(cmd + [sys.executable, "-m", "osop.cli", "run", str(fp), "-o", str(tmp_path / "par"), "-q"],
                       capture_output=True, text=True, timeout=600, env=env)
    assert r.returncode == 0, r.stderr[-2000:]
    par = json.loads((tmp_path / "par" / "results.json").read_text())["results"]
    assert par["linear_solver"]["methods"] == ["petsc-mpi"] and par["linear_solver"]["ranks"] == 2
    p["solver"] = {"method": "superlu"}
    fp.write_text(json.dumps(p))
    r = subprocess.run([sys.executable, "-m", "osop.cli", "run", str(fp), "-o", str(tmp_path / "ser"), "-q"],
                       capture_output=True, text=True, timeout=600)
    ser = json.loads((tmp_path / "ser" / "results.json").read_text())["results"]
    assert par["compliance"] == pytest.approx(ser["compliance"], rel=1e-6)


def test_pattern_assembly_matches_coo():
    import scipy.sparse as sp
    m, asm, x, fixed, F = _box_system()
    K = asm.K(x)
    ref = sp.coo_matrix(((asm.Ke0 * x[:, None, None]).ravel(), (asm.rows, asm.cols)), shape=K.shape).tocsr()
    assert abs(K - ref).max() <= 1e-12 * abs(ref).max()
    assert asm.K(x * 2).indices is K.indices                 # one pattern shared by all matrices


@pytest.mark.parametrize("method", ["superlu"] + (["pardiso"] if pardiso_available() else []))
def test_new_matrix_same_pattern(method):
    """The direct solvers keep the symbolic analysis; every new matrix must be solved exactly."""
    m, asm, x, fixed, F = _box_system()
    s = LinearSolver(method, nodes=m.nodes)
    rng = np.random.default_rng(1)
    for k in range(3):
        xs = x * rng.uniform(0.5, 1.5, len(x))
        K = asm.K(xs)
        u = s.solve(K, F, fixed, slot=0)
        u0 = solve_system(K, F, fixed, np.zeros(len(fixed)), "superlu")
        assert np.abs(u - u0).max() <= 1e-8 * np.abs(u0).max()
    assert s.stats["setups"] == 3
