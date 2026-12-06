# Changelog

All notable changes to OSOP are listed here. Author: D. Nguyen Kien.

## 0.6.0 – 2026-12-06

### Added
- **Gradient-based topology optimization with several constraints** (`osop.opt.gradient`, `method: "ipopt"` or `"slsqp"`):
  - objective `compliance`, `volume`, `stress` or `frequency`, and any list of `volume`, `compliance`, `stress` and `frequency` constraints;
  - solved by the open-source interior-point optimizer **IPOPT** (optional dependency through `cyipopt`, extra `ipopt`) or SciPy's SLSQP for small meshes;
  - hard von Mises stress constraints: p-norm with the adaptive normalisation of Le et al. (2010);
  - frequency maximisation by the bound formulation, with the volume constraint as an equality;
  - outer loops with projection continuation, warm starts, move limits and automatic scaling;
  - `nlp_gradient_check` verifies all sensitivities against finite differences.
- New benchmarks `opt_ipopt_mbb`, `opt_ipopt_stress_lbracket` and `opt_ipopt_frequency_beam`; they are skipped when IPOPT is not installed.
- New example `lbracket_stress_ipopt.json`.
- CI installs the Ipopt library and cyipopt.

### Changed
- `StressModel` takes `Emin` and returns the gradient of each load case separately (`grads`).

## 0.5.0 – 2026-12-06

### Added
- **Multiple load cases** for topology optimization (`load_cases` in project files, `TopologyProblem(loadcase=[...], weights=[...])`): weighted sum of compliances, for SIMP (with projection and adaptive refinement) and BESO; each case may have its own supports.
- **Stress-based topology optimization** (`osop.opt.stress`, `objective: "stress"`): BESO with a weighted compliance / p-norm von Mises objective, qp-relaxed element stresses and adjoint sensitivities.
- **Modal analysis** (`osop.fem.modal`, `analysis: {"type": "modal"}`): consistent mass matrices, shift-invert Lanczos eigensolver, mass-normalized modes, VTU mode shapes.
- **Frequency topology optimization** (`osop.opt.frequency`, `objective: "frequency"`):
  - maximizes the fundamental eigenfrequency with SIMP;
  - uses the Du–Olhoff mass interpolation and handles repeated eigenvalues;
  - damped OC update, with a safeguard that rejects steps that cut a load path;
  - optional Heaviside projection and non-structural point masses.
- **Plane frames** (`osop.fem.frame`, geometry `frame`): Euler–Bernoulli beam-columns with rectangular or circular sections, end forces and extreme-fibre stresses.
- **Frame sizing** (`osop.opt.frame_sizing`, `type: "frame_sizing"`): minimum weight under stress and drift limits, SLSQP with analytic direct-differentiation sensitivities.
- **Adjoint shape sensitivities** for RBF shape optimization (`gradient: "adjoint"`, the new default): one solve per iteration, checked against finite differences (`gradient_check`).
- New geometry `l_bracket` (optional load pad).
- New benchmarks: `fem_modal_cantilever`, `fem_frame_beams`, `opt_frame_sizing`, `opt_stress_lbracket`, `opt_frequency_beam`, `opt_multiload_symmetry`; `opt_rbf_hole_shape` also checks the adjoint gradient.
- New examples: `bracket_multiload.json`, `lbracket_stress.json`, `beam_frequency.json`, `beam_modal.json`, `portal_frame_sizing.json`.
- Validation of the new project options; MCP capabilities updated; new documentation sections.

### Changed
- `beso_evolve` is the generic BESO loop, shared by the compliance and stress objectives.
- Eigen-solutions use a fixed start vector, so runs are reproducible.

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
