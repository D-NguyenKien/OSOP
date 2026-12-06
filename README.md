# OSOP – Open Structural Optimization Platform

[![CI](https://github.com/D-NguyenKien/OSOP/actions/workflows/ci.yml/badge.svg)](https://github.com/D-NguyenKien/OSOP/actions/workflows/ci.yml)

**An open, adaptive and AI-ready computational platform for structural optimization in mechanical and automotive engineering.**

OSOP connects the whole design chain in one reproducible workflow:

```
CAD  →  Mesh  →  FEM  →  Optimization  →  Adaptive Mesh Refinement  →  Results
```

OSOP is developed by Dr. D. Nguyen Kien, a lecturer at the School of Mechanical and Automotive Engineering, Hanoi University of Industry (HaUI), Hanoi, Vietnam.

| | |
|---|---|
| **Author** | **D. Nguyen Kien** |
| **Affiliation** | School of Mechanical and Automotive Engineering, Hanoi University of Industry (HaUI), Hanoi, Vietnam |
| **Email** | d.nguyenkien@haui.edu.vn or nkdung@hotmail.com |
| **ORCID** | [0000-0002-6406-1158](https://orcid.org/0000-0002-6406-1158) |
| **Version** | 0.3.0 (development version) |
| **Copyright** | © 2026 D. Nguyen Kien |
| **License** | MIT – see [LICENSE](LICENSE) |

> The copyright of OSOP belongs to the author, D. Nguyen Kien, who is currently working at
> Hanoi University of Industry (HaUI), Hanoi, Vietnam.

---

## Key features

- **Optimization-first.** The finite element core is the analysis engine of the design loop.
- **CAD and meshing.** Parametric geometry on the OpenCASCADE kernel, STEP/IGES/BREP import and STEP export, and 2D/3D meshing with Gmsh (tri3, quad4, tet4). Supports local refinement and background size fields.
- **Verified FEM.** Linear elastostatics with bar2, tri3, quad4 and tet4 elements and vectorised sparse assembly. Verified against analytical solutions and the CalculiX solver.
- **Optimization methods:**
  - topology optimization (SIMP + density filter + Optimality Criteria) on any mesh, 2D or 3D;
  - sizing optimization of trusses (SLSQP with analytic sensitivities);
  - shape optimization by radial-basis-function (RBF) mesh morphing.
- **Adaptive Structural Optimization.** The ZZ error estimator and the density-gradient indicator drive remeshing inside the topology optimization loop, with design-field transfer and volume preservation.
- **Benchmark Hub.** Standard problems with pass/fail criteria and a reproducibility record for every run (versions, parameters, timings).
- **Automation.** JSON project files with validation, a command-line interface and a Python API.
- **AI-ready.** An MCP server lets AI assistants (Claude Desktop, Claude Code, IDE agents) set up, validate, run and inspect models through controlled tools.
- **Continuous integration.** Tests, quick benchmarks and the documentation build run on every push (Python 3.10–3.13).

## Installation

```bash
git clone https://github.com/D-NguyenKien/OSOP.git osop && cd osop
pip install -e .                 # numpy, scipy, matplotlib, gmsh
pip install -e ".[dev,mcp]"      # optional: tests and the MCP server
pytest -q -m "not slow"          # fast test suite
pytest -q                        # all 37 tests, a few minutes
```

On Linux, Gmsh needs a few system libraries. On Ubuntu/Debian:
`apt-get install libglu1-mesa libxcursor1 libxinerama1 libxft2`.
CalculiX (`ccx`) is optional. It is only used by the solver cross-check benchmark.

## Quick start

```bash
osop about                                         # author and copyright notice
osop validate examples/bracket_fem.json            # check a project without solving it
osop run examples/bracket_fem.json                 # 2D FEM analysis of an automotive bracket
osop run examples/bracket3d_fem.json               # 3D FEM analysis (tet4)
osop run examples/bracket_topology_adaptive.json   # adaptive topology optimization (~45 s)
osop run examples/hole_shape_rbf.json              # RBF shape optimization
osop run examples/truss10_sizing.json              # sizing of the classic 10-bar truss
osop cad examples/bracket_cad.json -o bracket.step # export parametric geometry to STEP
osop mesh '{"type": "bracket"}' -s 3 -o mesh.png   # mesh a geometry
osop bench list                                    # list the Benchmark Hub
osop bench run -o benchmark_results                # run all benchmarks (~3 min)
```

Every `osop run` writes a self-contained result folder:

| File | Content |
|---|---|
| `project.json` | the exact input of the run |
| `results.json` | results, convergence history, log and provenance (OSOP and library versions, parameters, timings, author) |
| `results.vtu` | fields for visualisation in ParaView |
| `*.png` | stress field, optimized design, final mesh |

### Project file

```json
{
  "name": "bracket_topology_adaptive",
  "geometry": {"type": "bracket"},
  "mesh": {"h": 4.0},
  "material": {"E": 70000, "nu": 0.33, "thickness": 8.0},
  "boundary_conditions": [{"set": ["bolt1", "bolt2"], "components": [0, 1]}],
  "loads": [{"type": "force", "set": "load", "vector": [0, -1000]}],
  "optimization": {
    "type": "topology", "volfrac": 0.4, "rmin": 3.0, "passive_solid": ["rings"],
    "adaptive": {"cycles": 3, "iters_per_cycle": 25, "final_iters": 150, "h_min": 0.75, "h_max": 4.0}
  }
}
```

### Python API

```python
import numpy as np
from osop import mesh
from osop.model import Material, LoadCase, DirichletBC, NodalLoad
from osop.fem import solve
from osop.opt.topology import TopologyProblem, SIMPOptions, run_simp

m = mesh.generate({"type": "bracket"}, h=2.0)            # CAD (OpenCASCADE) + Gmsh
mat = Material(E=70e3, nu=0.33, thickness=8.0)
lc = LoadCase(bcs=[DirichletBC(np.r_[m.node_sets["bolt1"], m.node_sets["bolt2"]], (0, 1))],
              loads=[NodalLoad(m.node_sets["load"], np.array([0, -1000.0]))])

print(solve(m, mat, lc).compliance)                      # linear static FEM
result = run_simp(TopologyProblem(m, mat, lc, passive_solid=m.element_sets["rings"]),
                  SIMPOptions(volfrac=0.4, rmin=3.0))    # SIMP-OC topology optimization
```

## Documentation

The user documentation is in [`docs/`](docs/index.md): installation, quick start, five tutorials, a user guide (project file, geometry and meshing, analysis, optimization, adaptive refinement, CLI, Python API), the MCP guide, the Benchmark Hub and an API reference generated from the source code. It reads directly on GitHub, or can be built as a website:

```bash
pip install -e ".[docs]"
mkdocs serve          # http://127.0.0.1:8000
```

## AI agents (MCP server)

```bash
pip install -e ".[mcp]"
claude mcp add osop -e OSOP_WORKSPACE=$HOME/osop_workspace -- osop-mcp   # Claude Code
```

Tools: `list_capabilities`, `list_examples`, `get_example`, `validate_project`, `mesh_geometry`, `run_project`, `list_runs`, `get_run_results`, `list_benchmarks`, `run_benchmark`, `about`. All output stays in the workspace, CAD files are read only from the workspace, and model size is limited by `OSOP_MCP_MAX_DOFS`. See [docs/ai-agents-mcp.md](docs/ai-agents-mcp.md).

## Verification (Benchmark Hub)

All 10 benchmarks pass. Details and figures are in [`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md).

| Benchmark | Reference | OSOP result |
|---|---|---|
| Patch test (tri3, quad4, tet4) | exact linear field | error ~1e-15 |
| Cantilever, Timoshenko–Goodier | exact elasticity solution | tip deflection error 0.18%; energy-norm convergence rate 1.00 |
| Plate with hole (Kirsch) | exact solution, Kt = 3 | Kt = 2.89 on the finest mesh; rate 1.00 |
| Cross-check with CalculiX | same mesh and loads | 3D difference 3.7e-7 |
| 10-bar truss sizing | 5060.8 lb (literature) | 5060.85 lb |
| RBF hole shape, biaxial 1:2 | ellipse with axis ratio 2, peak stress 3 | axis ratio 2.18, peak stress 5.03 → 3.28 |
| AMR, Kirsch problem | uniform refinement | 5.1× fewer DOF for the same exact error |
| Adaptive topology optimization, bracket | uniform fine mesh | same compliance (+0.05%) with 61% of the DOF, 2.6× faster |

## Repository layout

| Path | Content |
|---|---|
| `osop/model.py` | common data model: Mesh, Material, boundary conditions, loads |
| `osop/geometry.py` | parametric OpenCASCADE geometry, CAD import/export, named boundary groups |
| `osop/mesh.py` | Gmsh meshing, local refinement, background size fields |
| `osop/fem/` | elements, sparse assembly, loads, solvers, post-processing |
| `osop/opt/` | topology (SIMP-OC), sizing (truss), shape (RBF morphing) |
| `osop/amr/` | error estimation, marking, remeshing, field transfer, adaptive loops |
| `osop/benchmarks/` | analytical solutions, benchmark definitions, provenance |
| `osop/workflow.py`, `osop/cli.py` | project workflow, validation and command-line interface |
| `osop/mcp_server.py` | MCP server for AI agents |
| `osop/io.py`, `osop/viz.py` | VTU/JSON/CalculiX export, plotting |
| `examples/` | ready-to-run project files |
| `tests/` | automated tests (CAD/mesh, FEM, optimization, AMR, workflow, MCP) |
| `docs/`, `mkdocs.yml` | user documentation, technical report, benchmark results and figures |
| `.github/workflows/ci.yml` | continuous integration |

## Planned work

- FreeCAD workbench (graphical user interface)
- Quadratic elements (tri6, tet10)
- 3D adaptive mesh refinement
- Heaviside projection and the MMA optimizer
- BESO and level-set methods
- Adjoint sensitivities for shape optimization
- A C++/PETSc back end for large models

## How to cite

If you use OSOP in your research, please cite it. Citation metadata is provided in [`CITATION.cff`](CITATION.cff); GitHub's **"Cite this repository"** button exports it as APA or BibTeX.

> Nguyen Kien, D. (2026). *OSOP – Open Structural Optimization Platform* (Version 0.3.0) [Computer software].
> https://github.com/D-NguyenKien/OSOP

```bibtex
@software{NguyenKien_OSOP_2026,
  author  = {Nguyen Kien, D.},
  title   = {{OSOP - Open Structural Optimization Platform}},
  version = {0.3.0},
  year    = {2026},
  url     = {https://github.com/D-NguyenKien/OSOP},
  license = {MIT}
}
```

## Copyright and license

Copyright © 2026 D. Nguyen Kien.

The copyright belongs to the author, who is currently working at Hanoi University of Industry (HaUI), Hanoi, Vietnam.

OSOP is released under the **MIT License**; see [LICENSE](LICENSE). Third-party components keep their own licenses: NumPy, SciPy, Matplotlib, Gmsh (GPL-2.0-or-later), OpenCASCADE and CalculiX.

## Contact

D. Nguyen Kien – d.nguyenkien@haui.edu.vn or nkdung@hotmail.com – ORCID: [0000-0002-6406-1158](https://orcid.org/0000-0002-6406-1158)
School of Mechanical and Automotive Engineering, Hanoi University of Industry (HaUI), Hanoi, Vietnam
