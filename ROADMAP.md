# OSOP roadmap

Work planned after 0.12.0 (7 December 2026). Tick an item when it is done and note the version.

## High priority: speed and reliability of constrained 3D runs

- [x] **1. Faster constrained 3D topology optimization (MMA/IPOPT).** *Done in 0.13.0: 30 → 7 timeouts in the robustness matrix (PARDISO analysis reuse, fixed-pattern assembly, faster contractions); fewer adaptive cycles was not needed.* In the robustness matrix (0.11.0 baseline), 30 of 48 cases at default mesh settings took longer than 10 minutes. Profile where the time goes (assembly, stress evaluation, adjoint solves), speed up assembly and stress evaluation (Numba or multithreading), and reduce the number of adaptive cycles.
- [ ] **2. Buckling constraint on adaptive 3D meshes.** *Partly done in 0.13.0: each buckling evaluation is about 5 times faster (factor reuse, warm start), but the four buckling cases still exceed 10 minutes; linear tetrahedra also overestimate the load factors on coarse meshes (technical report, section 6.1).* The slowest configuration: 3 of 4 cases still time out. Speed up the eigenvalue solve (reuse the subspace between iterations, or LOBPCG with an AMG preconditioner).
- [x] **3. Calibrate the pre-flight run-time estimate.** *Done in 0.13.0: within 0.45–1.4 times the measured time for SIMP and the gradient-based methods.* It still differs from the measured time by a factor of 2–3.

## Medium term: features

- [ ] **4. Smarter stress constraints.** Keep the regions next to loads and supports solid automatically (passive regions), since stress singularities there make the problem infeasible.
- [ ] **5. Smooth 3D STEP export** (NURBS surfaces instead of triangle facets), for further work in CAD.
- [ ] **6. FreeCAD workbench** (graphical user interface).
- [ ] **7. Optimization coupled with nonlinear or thermal analysis.** These analyses are not yet linked to the optimization loop.

## Long term: very large models (10⁶–10⁷ DOF)

- [ ] **8. Fully distributed optimization:** mesh, filter, sensitivities and MMA on every rank, following TopOpt_in_PETSc. Rank 0 is the bottleneck today.
- [ ] **9. FEniCSx/MFEM as FEM core**, with OSOP keeping the optimization and the workflow. Items 8 and 9 are two routes to the same goal; see [Linear solvers and large models](docs/user-guide/solvers.md#roadmap-very-large-models).

## Publication and users

- [ ] **10. Packages on PyPI and conda-forge** (`pip install osop`).
- [ ] **11. Rerun the Benchmark Hub and the robustness matrix on a dedicated machine**, without other load, so that the timings are not noisy.
- [ ] **12. Paper on OSOP** (for example JOSS or SoftwareX), using the verification results and the robustness matrix.

Other ideas: level-set topology optimization; buckling with several load cases; nonlinear (post-)buckling.
