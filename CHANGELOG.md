# Changelog

All notable changes to OSOP are listed here. Author: D. Nguyen Kien.

## 0.13.0 – 2026-12-08

### Changed
- **Faster constrained 3D topology optimization.** On the robustness matrix with the default mesh, 32 of 48 cases now end ok (0.11.0: 15) and 7 exceed 10 minutes (0.11.0: 30); the whole matrix takes 181 min instead of 334 min. The minimum-volume problem with a stress constraint on the 3D box runs in 161 s instead of 1 085 s, with the same result.
- **PARDISO keeps its symbolic analysis** across the iterations of a run: each new matrix is only factorized numerically. 12 SIMP-like iterations at 63 285 DOF take 10.2 s (0.12.0: 74 s; PETSc GAMG: 42.8 s). In the optimization loops PARDISO is used from 4 000 free DOF (a single analysis: 20 000).
- **Assembly into a fixed sparsity pattern:** the CSR structure and the position of every element-matrix entry are computed once; each assembly is one weighted sum. All matrices of a run share their index arrays, and the free-DOF submatrix is extracted with a precomputed gather.
- **Eigenvalue solves (frequency, buckling) reuse the factorization** of K held by the run's solver and start from the modes of the previous design; buckling uses a Lanczos tolerance of 1e-10. A buckling evaluation of the 3D L-bracket (26 592 DOF) takes 1.6 s instead of 7.6 s, a frequency evaluation of the box 0.47 s instead of 2.1 s.
- Element quadratic forms (u_e^T K_e v_e) and the stress adjoint loads use two-step contractions and `bincount` instead of three-operand `einsum` and `np.add.at` (4-6 times faster).
- When PARDISO is used, NumPy's OpenBLAS runs on one thread (threadpoolctl): its idle threads slowed MKL's solves by up to ten times. The robustness matrix gives each parallel job its share of the cores.
- **Pre-flight run-time estimate recalibrated:** for the gradient-based methods it times one evaluation of the run's own responses; on the robustness matrix the estimate is within 0.45-1.4 times the measured time for SIMP and the gradient-based methods (0.12.0: 2-3 times too high), and the range shown is ×/÷ 2.

### Added
- A pre-flight note for buckling problems with linear elements: the load factors fall as the mesh is refined (L-bracket, solid part: 1082 at h = 4, 708 at h = 1.5), so a design that meets the limit on a coarse mesh may not on a finer one.
- `ROADMAP.md` with the planned work; release notes `docs/release-notes/v0.13.0.md`.
- Tests: pattern assembly against COO assembly, PARDISO with new matrices of one pattern, eigenvalue solves with a borrowed factor and a warm start.

### Known limits
- The frequency objective (bound formulation) and the buckling constraint on adaptive 3D meshes still take more than 10 minutes on the robustness parts.

## 0.12.0 – 2026-12-07

### Added
- **Pre-flight checks** (`osop/preflight.py`) before every topology optimization: rigid-body motions left free by the supports (per piece of the part; the run stops with the free motions named), stress limit below the stress of the solid part or far below the stress of a quick minimum-compliance design, stress peaks at re-entrant corners/edges or at point loads and supports, and an estimate of the run time and direct-solver memory. Stored in `results.json` (`preflight`); `osop validate --preflight` shows them without running; `"preflight": false` skips them.
- **Automatic retries** with fallbacks after a failed or infeasible attempt: a coarser mesh (after memory or time problems), MMA instead of IPOPT/SLSQP, a uniform mesh instead of the adaptive one, GCMMA for infeasible results (`"retry"`, default 2). The best attempt is returned; every attempt is listed in `results.json` (`attempts`, `returned_attempt`).
- **Plain-language diagnosis** (`osop/diagnose.py`): solver errors and infeasible results are explained with advice; `osop run` prints it and exits with code 2 when every attempt fails. The MCP server returns `warnings`, `attempts` and `diagnosis`.
- **Mesh quality of adaptive remeshing:** a size-gradation limit (`adaptive.gradation`, default 1.4), Gmsh and Netgen tetrahedron optimisation with a repair pass for slivers, and the element quality (`q_min`, `q_mean`, `n_poor`) of every adaptive cycle.
- **Robustness test matrix** `python -m osop.benchmarks.robustness`: four 3D parts (one from a STEP file, `examples/cad/angle_bracket.step`) × twelve method/constraint combinations, run as separate processes with a time limit; success rate and run time.
- **Linear solvers for the optimization loops** (`osop/fem/linsolve.py`): one solver object per run keeps the factorization for the adjoint solves of an iteration (stress, buckling, exact Hessian) and the multigrid hierarchy across iterations (PETSc GAMG reuses its prolongators; pyamg reuses the whole hierarchy; rebuilt when the CG iteration count grows by 60 %), and starts CG from the previous solution. If CG fails, the hierarchy is rebuilt, then a direct factorization is used. `solver.method` now also applies to topology optimization, default `"auto"`: SuperLU below 20 000 free DOF, **Intel MKL PARDISO** (multithreaded, optional `pypardiso`) up to 300 000 free DOF in 3D, PETSc GAMG (or pyamg) above. New methods `superlu` and `pardiso`, options `rtol` and `pc` (`gamg` or `hypre`). `results.json` reports the solver use (`linear_solver`). Measured on a 3D SIMP sequence: 63 285 DOF, 481 s with SuperLU, 74 s with PARDISO, 49 s with PETSc GAMG.
- **Parallel assembly and solve with MPI and PETSc** (`osop/fem/mpi_solver.py`): `mpiexec -n N osop run project.json` with `"solver": {"method": "petsc"}`. Elements are partitioned along a Morton curve, each rank assembles its elements into a distributed matrix (COO preallocation; only one scale factor per element is sent each iteration), and PETSc CG with GAMG (rigid body modes, symmetric SOR smoothing) or hypre BoomerAMG solves in parallel. Two ranks halve the time of a 174 060-DOF sequence. The optimizer, filter and sensitivities stay on rank 0 (documented limits).
- Pre-flight checks solve with the solver the run will use and report its memory (PARDISO's own count, or the multigrid estimate), instead of always factorizing with SuperLU, which was out of reach for large models; the estimate names the solver (`linear_solver`).
- A pre-flight warning when the estimated run time exceeds 15 minutes, with advice (coarser mesh, uniform mesh, fewer outer loops).
- Extras `pardiso` (pypardiso) and `mpi` (mpi4py). Documentation page *Linear solvers and large models*, with measured performance and the roadmap for very large models (fully distributed PETSc topology optimization, or FEniCSx/MFEM as FEM core).
- `python -m osop.benchmarks.robustness ... --coarse F` multiplies the mesh size of every case (quick matrix).
- Technical report section 6.1 (robustness matrix: 0.11.0 against 0.12.0) and 6.2 (linear solvers); release notes `docs/release-notes/v0.12.0.md`.
- 18 tests in `tests/test_reliability.py`, 12 in `tests/test_linsolve.py` (including a two-rank `mpiexec` run that must match the serial result); documentation page *Reliability (checks and retries)*.

### Fixed
- `LICENSE` is the standard MIT text (the affiliation lines after the copyright line kept GitHub from recognizing the license; they remain in README, CITATION.cff and the documentation).
- The NLopt cross-check test (`tests/test_mma.py`) never ended when NLopt was installed: with `xtol_rel = 1e-10` alone, rounding near the optimum kept x moving by more than the tolerance. It now stops on `xtol_rel = 1e-8`, `ftol_rel = 1e-12` or 500 evaluations (184 evaluations, f = 1.33996), and CI installs NLopt so the cross-check runs.
- Stress-based BESO keeps the elements under the applied loads solid. Before, it could remove them (their stress is low), cutting the load off the part: on a 3D cantilever it stopped at volume 0.50 instead of 0.30 after 300 iterations; it now reaches 0.30 in 128 iterations.

## 0.11.0 – 2026-12-07

### Added
- **Method of Moving Asymptotes of OSOP's own** (`osop/opt/mma.py`, MIT): MMA (Svanberg 1987) and the globally convergent GCMMA (Svanberg 2002), written from the published descriptions. Dual subproblem solver (closed-form minimizer per variable), elastic variables, linearized equality constraints with free-sign multipliers, `mma_minimize` for general problems.
- Topology methods `"mma"` and `"gcmma"` for every objective and constraint of the gradient-based path (compliance, volume, stress, frequency, buckling), in 2D and 3D, on the default adaptive mesh. No extra dependency.
- **IPOPT falls back to MMA**: an outer loop in which IPOPT fails (restoration failure, error, exception) is repeated with MMA, which continues the run; option `fallback` (`"mma"`, `"gcmma"` or `null`).
- Benchmarks `opt_mma_svanberg` (Svanberg's cantilever and toy problem) and `opt_mma_comparison` (MMA, GCMMA, IPOPT and OC on four topology problems: objective, feasibility, iterations, run time). 15 tests in `tests/test_mma.py`, including an NLopt cross-check that runs when NLopt is installed.
- Robustness study: on the 3D stress-constrained L-bracket with deep adaptive refinement (20 000 DOF), IPOPT alone ends infeasible (restoration failure); with the fallback, or with `method: "mma"`, the run ends feasible (documented in the technical report, section 3.14).
- Example `lbracket_stress_mma` (hard stress constraint, adaptive mesh, no extra dependency).

### Changed
- **Default method for constrained problems:** a topology project with a list of `constraints`, or with the volume or buckling objective, uses `"mma"` unless `method` is given (before, such projects needed `"ipopt"` or `"slsqp"`). A single `volfrac` still uses SIMP-OC, and the stress objective BESO.

## 0.10.0 – 2026-12-07

### Changed
- **Adaptive mesh on by default.** Topology optimization (SIMP, frequency objective, IPOPT / SLSQP) runs on an adaptive mesh unless `optimization.adaptive` is `false`. `mesh.h` is then the design resolution: the mesh starts at 2h, is refined to h/2 along the design boundary and coarsened to 4h in the void (3 cycles). Where the adaptive mesh is not available (BESO and the stress objective, `mesh.quad`, `mesh.order: 2`) the run uses a uniform mesh and says why. `true` or a dict of options requires it (`h0` sets the first mesh size).
- The choice is shown in the run log (`adaptive mesh: ON/OFF - reason`), in `results.json` and in `osop validate` (`adaptive_mesh`).
- `osop run --no-adaptive` / `--adaptive` switch it without editing the project file.
- IPOPT starts a given initial design (for example a design transferred to a new mesh) strictly inside the bounds (0.01 … 0.99): the relaxed stress has an unbounded derivative at zero density.

### Added
- Examples `lbracket3d_adaptive` (3D, default adaptive mesh, export) and `lbracket3d_uniform` (same on a uniform mesh): compliance 2.887 with 20 922 DOF against 2.895 with 26 592 DOF.
- Example `lbracket3d_stress_ipopt` (3D stress-constrained IPOPT on an adaptive mesh). It meets the constraints, but is not better than a uniform mesh; deeper refinement makes IPOPT fail (documented as an open problem).
- Documentation: what the exported STEP files contain (figure), the 3D adaptive comparisons, `adaptive` defaults; scripts `examples/make_step_figure.py`, `examples/make_lbracket3d_figure.py`.
- `bracket_topology_uniform` sets `"adaptive": false`.

## 0.9.0 – 2026-12-07

### Added
- **Design export to STEP and STL** (`osop.export`): the density design of any topology optimization is turned into geometry.
  - 2D: iso-contour by marching triangles; B-spline iso-lines and straight domain-boundary edges; planar OpenCASCADE faces with holes (`design_2d.step`), extruded to the thickness (`design.step`, `design.stl`).
  - 3D: watertight iso-surface by marching tetrahedra (hexahedra split about face and body centres), closed by the clipped domain boundary; binary STL and a faceted STEP solid written directly (`FACETED_BREP`).
  - Volume-preserving threshold (exact region volume of the piecewise-linear density), Taubin smoothing with every point kept on its mesh edge (no self-intersections) and a volume-restoring shift of the points along their edges, removal of small pieces, consistently oriented STL.
- Project option `optimization.export` (`true` or `{formats, iso, smooth, min_part, thickness, mesh_size, splines}`) and the command `osop export RESULT_DIR`, which exports a finished run.
- Geometry type `stl_file`: meshes a closed STL surface, for example an exported design, keeping internal cavities.
- `osop.io.read_vtu` reads the VTU files written by OSOP.
- The examples `bracket_topology_heaviside`, `bracket_topology_adaptive` and `lbracket3d_stress` export their designs; `examples/make_export_figure.py` draws the export from an adaptive mesh.
- Benchmark `cad_export_reanalysis`: exported cantilevers (2D and 3D) are meshed again from the STEP/STL files and re-analysed (exported volume 1.000 / 0.999 of the design, compliance ratio 0.98 in 2D and 0.95 in 3D). Twelve tests in `tests/test_export.py`.

### Changed
- The MCP server also confines `stl_file` paths to the workspace.

## 0.8.0 – 2026-12-06

### Added
- **Linear buckling analysis** (`osop.fem.buckling`, analysis type `buckling`): geometric stiffness of the prebuckling stresses for all continuum elements, load factors and modes, output `load_factors`, `critical_load_factor`, VTU modes and `buckling_mode_1.png`. New benchmark `fem_buckling_euler` (cantilever column: quad8 −0.17%, hex20 −0.15%).
- **Buckling in topology optimization** (`osop.opt.buckling`): `buckling` objective (bound formulation) and constraint (λ_i ≥ limit for the `n_modes` lowest load factors) for `method: "ipopt"` / `"slsqp"`, with the Ferrari–Sigmund–Guest interpolation and adjoint sensitivities. New benchmark `opt_ipopt_buckling_column`.
- **3D stress and frequency topology optimization:** the BESO stress, OC frequency and all IPOPT responses are verified on tetrahedral and hexahedral meshes. New geometry `l_bracket_3d`; new benchmarks `opt_stress_lbracket_3d` and `opt_frequency_3d`.
- **Adaptive topology optimization with other methods:** `adaptive` now works with the frequency objective (error indicator from the first mode shape) and with `method: "ipopt"` / `"slsqp"` (for example with stress constraints). `AdaptiveTopologyOptions.method` (`simp`, `frequency`, `nlp`). New benchmarks `amr_topology_frequency` and `amr_topology_stress`.
- **Exact Hessian for IPOPT:** `hessian: "exact"` (compliance and volume responses) passes the exact Hessian of the nested Lagrangian, through the filter and projection. New benchmark `opt_ipopt_exact_hessian`. It is verified against finite differences but is **slower** than the default L-BFGS approximation beyond a few hundred elements (dense Hessian); see the technical report.
- `run_nlp_topology` and `run_frequency` accept an initial design `x0`.
- Four new examples: `column_buckling`, `column_buckling_ipopt`, `lbracket3d_stress`, `beam_frequency_adaptive`.

### Changed
- Project validation: `adaptive` is allowed with the frequency objective and with `ipopt` / `slsqp` (an error with BESO); NLP keys `hessian` and `move` are recognized.

## 0.7.0 – 2026-12-06

### Added
- **Quadrilateral and hexahedral elements:** quad8 (serendipity) and quad9 (Lagrange) quadrilaterals, hex8 and hex20 (serendipity) bricks, with full Gauss integration, consistent mass, traction loads on quad4/quad8/quad9 faces, VTU export and CalculiX export (CPS8, C3D8, C3D20).
- Gmsh meshing: `quad=True` in 3D gives all-hexahedral meshes; `order=2` with `quad` gives quad8/hex20, and `serendipity=False` gives quad9. Project files accept `mesh.serendipity`.
- `osop.mesh.structured_hex` (structured brick grid) and `osop.mesh.quadratic` (linear → quadratic mesh conversion).
- Benchmarks extended: patch tests (12 cases), Timoshenko cantilever convergence for quad8/quad9, 3D cantilever with hex8/hex20, CalculiX cross-check with C3D8, C3D20 and CPS8.
- **AMR with quadratic elements:** superconvergent patch recovery (SPR) for the ZZ estimator on tri6, quad8, quad9, tet10 and hex20; `AMROptions.order` and adaptive FEM projects with `mesh.order = 2` (size exponent 1/(p + d/2)). New benchmark `amr_kirsch_quadratic` (tri6 2D, tet10 3D).
- **Solvers for large models:** `solver.method` = `auto`, `direct`, `cg`, `amg` (CG with smoothed-aggregation AMG from pyamg, rigid body modes as near-null space) or `petsc` (petsc4py, CG + GAMG). Optional extras `amg` and `petsc`. New benchmark `fem_large_model_solvers` (107 163 DOF).
- **Heat transfer** (`osop.fem.thermal`): steady and transient conduction (θ-method) with fixed temperatures, heat flux, convection and volumetric sources; analysis types `heat` and `transient_heat`.
- **Thermal stress** (`thermal_stress`): one-way coupling with plane-strain out-of-plane expansion.
- **Structural dynamics** (`osop.fem.dynamics`): Newmark average acceleration (`dynamic`) and harmonic response (`harmonic`), Rayleigh damping and structural loss factor, load amplitudes step/ramp/sine/pulse.
- **Nonlinear statics** (`osop.fem.nonlinear`, `nonlinear`): total Lagrangian neo-Hookean hyperelasticity and small-strain J2 plasticity with isotropic hardening, consistent tangents, Newton–Raphson with load stepping and step halving.
- Pressure loads (`{"type": "pressure"}`) on any boundary; `ring` geometry (quarter annulus).
- `Material` fields `k`, `cp`, `alpha`, `sigma_y`, `H`.
- Six physics benchmarks (`fem_heat_conduction`, `fem_transient_heat`, `fem_thermal_stress`, `fem_dynamics`, `fem_hyperelastic`, `fem_plasticity`), a physics user guide and seven new examples.

### Changed
- The sparse stiffness pattern uses 32-bit indices.
- Modal mass matrices always use the accurate quadrature rule.
- `run_nlp_topology` returns the best feasible design of the final projection stage when the outer loops do not converge, instead of the last iterate. The IPOPT frequency benchmark failed on some CPUs (BLAS kernels) because the last iterate had switched to a poorer mode shape; it now gives ω1/ω1,OC = 1.07 on all tested kernels.

### Fixed
- CalculiX export splits element records longer than 16 entries (needed for C3D20).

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
