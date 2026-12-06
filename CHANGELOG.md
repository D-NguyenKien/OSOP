# Changelog

All notable changes to OSOP are listed here. Author: D. Nguyen Kien.

## 0.4.0 – 2026-12-06

### Added
- **Quadratic elements** `tri6` and `tet10`:
  - isoparametric, with mid-nodes placed on the curved CAD geometry (`mesh.order = 2`);
  - Gmsh high-order optimization untangles folded elements;
  - consistent traction loads on curved quadratic facets;
  - VTK and CalculiX (CPS6, C3D10) export.
- **BESO** (`osop.opt.beso`, soft-kill, Huang & Xie 2007): bi-directional evolutionary topology optimization on any mesh; `method: "beso"` in project files.
- **Heaviside projection** with β-continuation for crisp 0/1 topology designs (`projection`, `beta`, `beta_max`, `beta_interval`, `eta`, `ctol`).
- **3D adaptive mesh refinement**:
  - ZZ estimator for tet4;
  - 3D size update and robust 3D remeshing through a Gmsh size callback;
  - dimension-independent P1 field transfer;
  - adaptive topology optimization in 3D.
- Error-driven **adaptive analysis** in project files (`mesh.adaptive`).
- New geometry `plate_with_hole_3d`.
- New benchmarks:
  - `opt_mbb_beso_heaviside` and `amr_kirsch_3d`;
  - extended `fem_patch_test` (quadratic pure-bending patch test for tri6/tet10), `fem_cantilever_timoshenko` (tri6, rate 2), `fem_crosscheck_calculix` (tet10) and `fem_3d_cantilever` (tet10).
- New examples: `bracket_topology_heaviside.json`, `bracket_topology_beso.json`, `bracket3d_quadratic.json`, `plate_hole_3d_adaptive.json`.
- Validation of the new project options; MCP capabilities updated.

### Changed
- Simplex elements are oriented positively at import (required by CalculiX).
- `Mesh.element_size()` for tetrahedra now matches the Gmsh target size (edge of the regular tetrahedron of equal volume).

## 0.3.0 – 2026-12-06

- Continuous integration (GitHub Actions), MCP server for AI agents, `osop validate`, and the MkDocs user documentation.
- CAD → mesh → FEM → optimization → adaptive refinement workflow, Benchmark Hub, command-line interface and Python API.
