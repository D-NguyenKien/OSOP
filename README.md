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
| **Version** | 0.12.0 |
| **Copyright** | © 2026 D. Nguyen Kien |
| **License** | MIT – see [LICENSE](LICENSE) |

> The copyright of OSOP belongs to the author, D. Nguyen Kien, who is currently working at
> Hanoi University of Industry (HaUI), Hanoi, Vietnam.

---

## Key features

- **Optimization-first.** The finite element core is the analysis engine of the design loop.
- **CAD and meshing.** Parametric geometry on the OpenCASCADE kernel, STEP/IGES/BREP import and STEP export, and 2D/3D meshing with Gmsh: linear (tri3, quad4, tet4, hex8) and quadratic (tri6, tet10, quad8, quad9, hex20) elements, with curved mid-nodes on the CAD geometry. Supports local refinement and background size fields.
- **Verified FEM.** Linear elastostatics with bar2, tri3, tri6, quad4, quad8, quad9, tet4, tet10, hex8 and hex20 elements (isoparametric), plane Euler–Bernoulli frames, and vectorised sparse assembly; modal analysis (consistent mass, shift-invert Lanczos) and linear buckling (geometric stiffness). Verified against analytical solutions (including higher-order patch tests and beam theory) and the CalculiX solver.
- **Multiphysics and nonlinear analysis.** Steady and transient heat conduction (flux, convection, sources), thermal stress, structural dynamics (Newmark time integration, harmonic response with Rayleigh or structural damping), geometrically nonlinear hyperelasticity (total Lagrangian, neo-Hookean) and J2 plasticity (return mapping, consistent tangent), each verified against analytical solutions.
- **Large models.** The optimization loops keep one linear solver for the whole run: factorizations are reused for adjoint solves and multigrid hierarchies across iterations. Solvers: SuperLU, Intel MKL PARDISO (multithreaded, optional), CG with algebraic multigrid (PETSc GAMG or pyamg, optional), chosen automatically by model size. With `mpiexec`, PETSc assembles and solves the stiffness matrix in parallel over MPI ranks. See [Linear solvers and large models](docs/user-guide/solvers.md).
- **Optimization methods:**
  - topology optimization (SIMP + density filter, optional Heaviside projection with β-continuation) with the Optimality Criteria, and bi-directional evolutionary structural optimization (BESO, soft-kill), on any mesh, 2D or 3D, for one or **several load cases**;
  - **stress-based** topology optimization (BESO, p-norm von Mises stress with adjoint sensitivities) and **frequency** topology optimization (maximum fundamental eigenfrequency, SIMP), in 2D and 3D;
  - **gradient-based topology optimization with several constraints** with OSOP's own **MMA / GCMMA** (Method of Moving Asymptotes, written from Svanberg's papers; the default for constrained problems) or the open-source **IPOPT** optimizer (optional, with MMA as fallback): any of compliance, volume, stress, frequency or **buckling** load factor as objective, with hard volume, compliance, stress, frequency and buckling constraints, a limited-memory or exact Hessian, in 2D and 3D;
  - sizing optimization of trusses and **plane frames** (SLSQP with analytic sensitivities);
  - shape optimization by radial-basis-function (RBF) mesh morphing with **adjoint** gradients.
- **Adaptive Structural Optimization (on by default).** Topology optimization runs on an adaptive mesh unless `"adaptive": false` (or `osop run --no-adaptive`) asks for a uniform one. The ZZ error estimator and the density-gradient indicator drive remeshing of the CAD geometry inside the topology optimization loop (compliance, frequency and IPOPT with stress constraints), in 2D and 3D, with design-field transfer and volume preservation. Error-driven adaptive analysis is also available on its own, with linear or quadratic elements (superconvergent patch recovery).
- **Reliability.** Before a topology optimization starts, pre-flight checks warn about stress limits that cannot be met, stress singularities at sharp corners or point loads, supports that leave the part free to move, and the expected run time and memory. A failed or infeasible run is retried with fallbacks (MMA, uniform mesh, GCMMA, coarser mesh) and explained in plain words. Adaptive 3D remeshing limits the size gradation and optimises the element quality. A robustness test matrix (3D parts, including a STEP file, × methods × constraints) measures the success rate and run time.
- **Design export.** Optimized topology designs are exported as STEP (2D: extruded solid with B-spline edges; 3D: faceted solid) and as closed, consistently oriented STL for CAD and 3D printing, with a volume-preserving threshold and smoothing. Exported files can be meshed again and re-analysed.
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
pytest -q                        # all 100 tests, a few minutes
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
osop run examples/bracket_topology_adaptive.json   # adaptive topology optimization + STEP/STL (~50 s)
osop run examples/bracket_topology_heaviside.json      # SIMP + Heaviside projection: crisp 0/1 design
osop run examples/bracket_topology_beso.json           # BESO: solid/void design
osop run examples/bracket3d_quadratic.json        # 3D analysis with quadratic tetrahedra (tet10)
osop run examples/plate_hole_3d_adaptive.json     # 3D error-driven adaptive analysis
osop run examples/hole_shape_rbf.json              # RBF shape optimization
osop run examples/truss10_sizing.json              # sizing of the classic 10-bar truss
osop run examples/bracket_multiload.json           # topology optimization for two load cases
osop run examples/lbracket_stress.json             # stress-based topology optimization (L-bracket)
osop run examples/beam_frequency.json              # maximum fundamental frequency of a beam
osop run examples/beam_modal.json                  # modal analysis (natural frequencies)
osop run examples/portal_frame_sizing.json         # minimum-weight sizing of a portal frame
osop run examples/lbracket_stress_mma.json         # hard stress constraint with OSOP's MMA, adaptive mesh (no extra dependency)
osop run examples/lbracket_stress_ipopt.json       # the same with IPOPT on a uniform quad mesh (needs cyipopt)
osop run examples/column_buckling.json             # linear buckling of a column (Euler load)
osop run examples/column_buckling_ipopt.json       # buckling-constrained topology optimization (needs cyipopt)
osop run examples/lbracket3d_stress.json           # 3D stress-based topology optimization
osop run examples/lbracket3d_adaptive.json         # 3D topology optimization on the default adaptive mesh + STEP/STL (~4 min)
osop run examples/bracket_topology_uniform.json --no-adaptive  # switch the adaptive mesh off
osop run examples/beam_frequency_adaptive.json     # adaptive frequency topology optimization
osop cad examples/bracket_cad.json -o bracket.step # export parametric geometry to STEP
osop export results/bracket_topology_heaviside     # export an optimized design to STEP and STL
osop mesh '{"type": "bracket"}' -s 3 -o mesh.png   # mesh a geometry
osop bench list                                    # list the Benchmark Hub
osop bench run -o benchmark_results                # run all benchmarks (~40 min)
```

Every `osop run` writes a self-contained result folder:

| File | Content |
|---|---|
| `project.json` | the exact input of the run |
| `results.json` | results, convergence history, log and provenance (OSOP and library versions, parameters, timings, author) |
| `results.vtu` | fields for visualisation in ParaView |
| `*.png` | stress field, optimized design, final mesh |
| `design.step`, `design.stl` | exported design (with `"export"` in the optimization) |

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
    "adaptive": {"cycles": 3, "iters_per_cycle": 25, "final_iters": 150, "h_min": 0.75, "h_max": 4.0},
    "export": {"formats": ["step", "stl"]}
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

All 39 benchmarks pass. Details and figures are in [`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md).

| Benchmark | Reference | OSOP result |
|---|---|---|
| Patch tests (all 10 solid elements) | exact linear / quadratic field | error ~1e-15 to 1e-13 |
| Cantilever, Timoshenko–Goodier | exact elasticity solution | quad4 tip error 0.18%, energy rate 1.00; tri6 / quad8 / quad9 tip error ~1e-6, energy rate 1.91 / 2.00 / 2.00 (theory 2) |
| Plate with hole (Kirsch) | exact solution, Kt = 3 | Kt = 2.89 on the finest mesh; rate 1.00 |
| Cross-check with CalculiX | same mesh and loads | 3D difference: tet4 3.7e-7, tet10 2.2e-7, hex8 2.8e-7, hex20 2.2e-7 |
| 3D cantilever, beam theory | Timoshenko beam | tet10 on the coarsest mesh 0.9%, hex20 with one element through the thickness 2.0%; tet4 and hex8 need much finer meshes |
| Large 3D model (107 163 DOF) | sparse direct solver | AMG-preconditioned CG: 19 iterations, 5.0 s instead of 357 s; PETSc GAMG 5.4 s; same solution |
| Heat conduction | exact solutions (cylinder, flux, convection, source) | cylinder: max error 1.2e-5 (tri6), heat rate 3e-7; others exact |
| Transient conduction | Fourier series, mode decay | Crank–Nicolson rate 2.00, backward Euler 0.97; step response error 0.2% |
| Thermal stress | free expansion, full constraint, thermal bending | exact to round-off |
| Dynamics, cantilever | exact modal superposition | Newmark rate 1.97; step load amplification 1.96; harmonic response error 2e-10 |
| Large-deflection cantilever (elastica) | Mattiasson (1981), P L²/EI up to 10 | tip displacement error < 1e-4 L |
| J2 plasticity: uniaxial cycle, thick cylinder (Hill) | exact stress path; plastic radius, limit pressure | stress path exact; plastic radius within 0.1%; equilibrium up to 99.94% of the limit pressure |
| MBB beam, SIMP + Heaviside projection vs BESO | same optimum, crisp design | BESO within 0.2% of SIMP + Heaviside in 61 vs 162 iterations; projected grayness 4e-4 |
| 10-bar truss sizing | 5060.8 lb (literature) | 5060.85 lb |
| RBF hole shape, biaxial 1:2 | ellipse with axis ratio 2, peak stress 3 | axis ratio 2.18, peak stress 5.03 → 3.28; adjoint gradient error 4.7e-6 |
| Modal analysis, cantilever | Euler–Bernoulli frequencies | f1 error 0.08% (quad4) |
| Plane frame element | closed-form beam and frame results | error ~1e-12 |
| Frame sizing, stepped cantilever | closed-form fully stressed design | weight error 2e-14 |
| Two mirrored load cases | symmetric design | asymmetry 6e-10 |
| Stress-based topology, L-bracket | minimum-compliance BESO design | peak von Mises 94.6 → 70.2 (−25.9%) for +3.6% compliance |
| Frequency topology, clamped beam | uniform beam of the same mass | ω1 145.6 → 337.1 (×2.32) |
| IPOPT, MBB beam | SIMP-OC on the same problem | compliance 209.4 vs 210.9 |
| IPOPT, L-bracket with max von Mises ≤ 60 | same problem without stress constraint | peak 82.5 → 62.7 for +2.0% compliance; minimum volume at the limit 0.428 |
| IPOPT, clamped beam, bound formulation | SIMP-OC on the same mesh | ω1 378.6 vs 337.1 (+12%) |
| MMA / GCMMA (OSOP's own), Svanberg's test problems | analytic optimum; SLSQP | x error < 1e-6 |
| MMA / GCMMA, four topology problems (compliance, stress, frequency) | IPOPT on the same problems | within 0.9% of IPOPT, or better (GCMMA min. volume 0.393 vs 0.395) |
| AMR, Kirsch problem | uniform refinement | 5.2× fewer DOF for the same exact error |
| 3D AMR, thick plate with hole (exact plane-strain solution) | uniform tet4 refinement | 6.6× fewer DOF for the same exact error; effectivity 0.91–0.96 |
| AMR with quadratic elements (SPR estimator) | uniform tri6 / tet10 refinement | 7.0× (2D) and 5.6× (3D) fewer DOF; effectivity 0.89–1.0 |
| Adaptive topology optimization, bracket | uniform fine mesh | same compliance (+0.06%) with 60% of the DOF, 2.8× faster |
| Euler buckling of a cantilever column | π²EI/(4L²) | quad8 −0.17%, hex20 −0.15%; λ2/λ1 = 8.9 (theory 9) |
| IPOPT, column with buckling constraint λ ≥ 2λ1 | minimum-compliance column | λ1 0.308 → 0.618 for +40% compliance (braced frame) |
| 3D stress-based L-bracket (13 356 tets) | minimum-compliance design | peak von Mises −24% for +2.2% compliance |
| 3D frequency, clamped beam with mid-span mass | uniform beam of the same mass | ω1 × 2.06 |
| Adaptive frequency / IPOPT stress topology | uniform fine mesh | equal or better objective with 39% / 73% of the DOF |
| Exact IPOPT Hessian (MBB beam) | finite differences; L-BFGS | error 1.4e-7; 25× slower than L-BFGS on 300 elements (dense Hessian) |
| Design export to STEP / STL, re-meshed and re-analysed | density design (SIMP cantilevers) | volume kept (1.000 / 0.999); compliance ratio 0.98 (2D, STEP face) and 0.95 (3D, STL with tet10); watertight STL, exact faceted STEP |

## Repository layout

| Path | Content |
|---|---|
| `osop/model.py` | common data model: Mesh, Material, boundary conditions, loads |
| `osop/geometry.py` | parametric OpenCASCADE geometry, CAD import/export, named boundary groups |
| `osop/mesh.py` | Gmsh meshing, local refinement, background size fields |
| `osop/fem/` | elements, sparse assembly, loads, solvers, post-processing, modal and buckling analysis, plane frames |
| `osop/opt/` | topology (SIMP-OC, Heaviside projection; BESO; load cases; IPOPT/SLSQP with several constraints), stress, frequency and buckling topology, sizing (truss, frame), shape (RBF morphing, adjoint) |
| `osop/amr/` | error estimation, marking, remeshing, field transfer, adaptive loops |
| `osop/benchmarks/` | analytical solutions, benchmark definitions, provenance, robustness test matrix |
| `osop/workflow.py`, `osop/cli.py` | project workflow, validation, automatic retries and command-line interface |
| `osop/preflight.py`, `osop/diagnose.py` | pre-flight checks; plain-language diagnosis and fallbacks |
| `osop/mcp_server.py` | MCP server for AI agents |
| `osop/io.py`, `osop/viz.py` | VTU/JSON/CalculiX export, plotting |
| `examples/` | ready-to-run project files |
| `tests/` | automated tests (CAD/mesh, FEM, optimization, AMR, workflow, MCP) |
| `docs/`, `mkdocs.yml` | user documentation, technical report, benchmark results and figures |
| `.github/workflows/ci.yml` | continuous integration |

## Planned work

- FreeCAD workbench (graphical user interface)
- Level-set topology optimization
- Buckling with several load cases; nonlinear (post-)buckling
- A fully distributed back end for very large models (10⁶–10⁷ DOF and beyond): fully parallel PETSc topology optimization in the style of TopOpt_in_PETSc, or FEniCSx/MFEM as FEM core (see [Linear solvers and large models](docs/user-guide/solvers.md#roadmap-very-large-models))

## How to cite

If you use OSOP in your research, please cite it. Citation metadata is provided in [`CITATION.cff`](CITATION.cff); GitHub's **"Cite this repository"** button exports it as APA or BibTeX.

> Nguyen Kien, D. (2026). *OSOP – Open Structural Optimization Platform* (Version 0.12.0) [Computer software].
> https://github.com/D-NguyenKien/OSOP

```bibtex
@software{NguyenKien_OSOP_2026,
  author  = {Nguyen Kien, D.},
  title   = {{OSOP - Open Structural Optimization Platform}},
  version = {0.12.0},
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
