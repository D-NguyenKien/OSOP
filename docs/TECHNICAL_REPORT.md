# OSOP – Technical Report: Verification and Benchmark Results

**Software:** OSOP 0.3.0 – Open Structural Optimization Platform (development version)
**Author:** Dr. D. Nguyen Kien, School of Mechanical and Automotive Engineering, Hanoi University of Industry (HaUI), Hanoi, Vietnam. Email: d.nguyenkien@haui.edu.vn or nkdung@hotmail.com
**Date:** 6 December 2026
**License:** MIT. © 2026 Dr. D. Nguyen Kien.

This report describes what OSOP 0.3.0 implements and how it was verified. All figures and numbers come from `osop bench run -o docs/benchmarks`. The full JSON results are stored in `docs/benchmarks/`, together with library versions, parameters and run times. Running the same command reproduces them.

---

## Summary

| Area | Implemented | Verification |
|---|---|---|
| CAD and meshing | Parametric OpenCASCADE geometry, STEP/IGES/BREP import, STEP export, 2D/3D Gmsh meshing | 7 tests; figures `docs/figures/cad_mesh_*.png` |
| Finite element analysis | Linear static elasticity: bar2, tri3, quad4, tet4 | 5 benchmarks against analytical solutions and CalculiX |
| Optimization | SIMP–OC topology, truss sizing, RBF shape | 3 benchmarks with literature or theoretical references |
| Adaptive mesh refinement | ZZ error estimator, adaptive FEM, adaptive topology optimization | 2 benchmarks against uniform refinement |
| Workflow | JSON project files, command-line interface, Python API, provenance records | 5 example projects; workflow tests |

**Test suite:** 35/35 tests pass (`pytest -q`, about 30 s). **Benchmark Hub:** 10/10 benchmarks pass (about 3 min).

---

## 1. CAD and meshing

**Implemented**
- **Parametric geometry on the OpenCASCADE kernel** (the CAD kernel of FreeCAD), accessed through the Gmsh API:
  - rectangle;
  - plate with a hole, full or quarter-symmetric;
  - automotive bracket with two bolt holes and one load hole;
  - box and 3D bracket.
- **CAD import** of STEP, IGES and BREP files. Boundary groups are named with bounding-box selectors, so files from FreeCAD, SolidWorks or CATIA can be used directly.
- **STEP export** with `osop cad`.
- **Meshing** with tri3, quad4 (all-quad) and tet4 elements. Supports local refinement near named boundaries and nodal **background size fields**, which adaptive refinement uses.
- Boundary and region names (`bolt1`, `load`, `rings`, …) carry over from CAD to the mesh. They are the basis of the common data model.

![CAD and 2D meshes](figures/cad_mesh_2d.png)
![3D mesh](figures/cad_mesh_3d.png)

**Verification** (`tests/test_cad_mesh.py`):
- Mesh area matches the geometric area within 0.1%.
- A STEP export followed by re-import preserves the volume within 2%.
- Background size fields produce the requested element density.
- Every element has positive area or volume.

## 2. Finite element analysis

**Implemented:**
- elements: bar2, tri3 (CST), quad4 (2×2 Gauss) and tet4;
- vectorised sparse assembly;
- loads: nodal forces, surface tractions (Gauss quadrature, position-dependent tractions allowed) and prescribed displacements;
- solvers: direct (SuperLU) and preconditioned CG.

| Benchmark | Reference | Result | Criterion |
|---|---|---|---|
| `fem_patch_test` | Linear displacement field on unstructured meshes | Error **~1e-15** (tri3, quad4, tet4) | < 1e-8 ✅ |
| `fem_cantilever_timoshenko` | Exact Timoshenko–Goodier elasticity solution | quad4 tip deflection error **0.18%**. Energy-norm rate **1.00** (quad4), **0.97** (tri3); theory: 1 | ✅ |
| `fem_kirsch_plate` | Plate with a hole, exact Kirsch tractions | Kt: 2.25 → 2.68 → 2.78 → **2.89** (exact 3.0, error 3.7%). Rate **1.00** | ✅ |
| `fem_crosscheck_calculix` | CalculiX 2.21, same mesh, loads and constraints | 3D tet4: difference **3.7e-7**. 2D: 0.29% (CalculiX expands 2D elements into solid elements) | ✅ |
| `fem_3d_cantilever` | Timoshenko beam theory | Error 46% → 16% → **5.6%** under refinement (linear tets are stiff in bending) | ✅ |

Reactions balance the applied loads to machine precision (`test_equilibrium_reactions`).

![Bracket stress](figures/fem_bracket_vonmises.png)

## 3. Optimization

### 3.1 SIMP–OC topology optimization (`opt_mbb_simp`)
SIMP with p = 3 and a linear density filter. The design is updated by Optimality Criteria, with bisection on the Lagrange multiplier. The method works on **any mesh**, including unstructured and 3D meshes, which is what allows remeshing between cycles.

- MBB beam 60×20: compliance 1007 → **229**, volume 0.5000, converged in 116 iterations.
- **Analytic sensitivities match finite differences**, with relative error 7.7e-9.

![MBB](benchmarks/mbb_simp.png)

### 3.2 Sizing – 10-bar truss (`opt_sizing_10bar`)
SLSQP with analytic sensitivities (direct differentiation).

- Stress and displacement limits: **5060.85 lb**. Haftka & Gürdal report 5060.8 lb, and the member areas match the published solution.
- Stress limits only: **1593.18 lb** (literature: 1593.2 lb).

![truss](benchmarks/truss10.png)

### 3.3 RBF shape optimization (`opt_rbf_hole_shape`)
Six control points define the hole boundary (a spline in the polar angle). The boundary motion spreads into the mesh through a **thin-plate-spline RBF with mirror symmetry**, so the mesh topology never changes and the objective stays smooth. The hole area is held constant.

- Loads σx : σy = 1 : 2. Theory predicts an **ellipse with axis ratio 2** and a uniform hoop stress of 3.
- OSOP: axis ratio **2.18**, peak von Mises **5.03 → 3.28**, area change 1e-12. The remaining difference comes from the finite domain and the mesh resolution.

![rbf](benchmarks/rbf_hole.png)

## 4. Adaptive mesh refinement

### 4.1 Adaptive FEM (`amr_kirsch`)
- Error estimate: Zienkiewicz–Zhu type estimator.
- New element sizes: from error equidistribution.
- Remeshing: Gmsh with a background size field.
- Accuracy check: the **exact error** from the Kirsch solution.

| | DOF | Relative energy error |
|---|---|---|
| Uniform h = 0.05 | 23 052 | 1.04% |
| Uniform h = 0.025 | 90 672 | 0.53% |
| **AMR, cycle 4** | **22 238** | **0.47%** |

- Uniform refinement needs **about 114 000 DOF (5.1×)** to reach the same error.
- The estimator effectivity index is 0.96–0.99, so the estimate is close to the true error.

![amr kirsch](benchmarks/amr_kirsch.png)

### 4.2 Adaptive Structural Optimization – automotive bracket (`amr_topology_bracket`)
Each cycle of the loop:
1. Solve the FEM problem.
2. Estimate the error with a strain-form estimator. It is stiffness-weighted, so void regions do not pollute it.
3. Compute the |∇ρ| design indicator.
4. Mark elements (Dörfler marking for the error).
5. Refine where the error is high and at structural boundaries; coarsen voids.
6. Remesh.
7. **Transfer the density field** to the new mesh (P1 interpolation).
8. **Restore the volume constraint.**
9. Continue SIMP–OC.

| | Compliance | DOF | Time |
|---|---|---|---|
| Uniform mesh h = 0.75 | 96.67 | 29 792 | 118 s |
| **Adaptive (3 cycles)** | **96.72** (+0.05%) | **18 164** (61%) | **46 s** (2.6× faster) |

The volume fraction stays at exactly 0.400 after each remeshing.

![amr bracket](benchmarks/amr_bracket.png)

### 4.3 Open research questions
1. **Is the error lower at the same number of DOF?** Yes. For pure FEM at about 22k DOF, the error is 2.2× lower, and reaching the same error takes 5.1× fewer DOF. For topology optimization, the same compliance was reached with 61% of the DOF.
2. **How should the error indicator and the sensitivity be combined?** One scheme is implemented: each indicator marks elements independently (Dörfler marking for the error, a threshold for |∇ρ|), and void regions are coarsened. Weighted combinations, direct sensitivity use and goal-oriented indicators still need to be studied.
3. **What is the effect on convergence and run time?** Run time was 2.6× shorter on the bracket. A wider study across problems and parameters is needed, including the stability of the convergence history after remeshing.

These findings come from a small set of standard problems on one machine. The benchmark set should be extended before publication.

## 5. Workflow

One JSON project file describes the whole chain: geometry → mesh → material → constraints and loads → optimization. `osop run` produces a result folder with provenance. Five example projects are in `examples/`.

## 6. Limitations

| Item | Status |
|---|---|
| FreeCAD workbench | Not available yet. OSOP shares the OpenCASCADE kernel and imports STEP files exported from FreeCAD. |
| FEM core language | Python + NumPy/SciPy (vectorised). Fast enough for about 10⁵ DOF in 2D. Assembly and solve can move to C++ or PETSc for large models. |
| Element order | Linear elements only (tri3, quad4, tet4). Tet4 is stiff in bending. |
| AMR | 2D triangular meshes only. |
| Topology | Some intermediate densities remain (grayness ≈ 0.19, from the density filter). Heaviside projection and MMA are recommended. |
| RBF shape | Finite-difference gradients, suitable for few variables. Adjoint sensitivities are needed for many variables. |
| Sizing | Trusses only. |
| AI-agent interface | A Python API and CLI exist. An MCP server is not implemented yet. |

## 7. Reproduction

```bash
pip install -e . && pytest -q                 # 35 tests
osop bench run -o docs/benchmarks             # 10 benchmarks + figures
python examples/make_figures.py               # CAD/mesh and FEM figures
```

---
© 2026 Dr. D. Nguyen Kien. Released under the MIT License. The copyright belongs to the author, who is currently working at Hanoi University of Industry (HaUI), Hanoi, Vietnam.
