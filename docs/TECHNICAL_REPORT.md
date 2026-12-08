# OSOP – Technical Report: Verification and Benchmark Results

**Software:** OSOP 0.13.0 – Open Structural Optimization Platform
**Author:** D. Nguyen Kien, School of Mechanical and Automotive Engineering, Hanoi University of Industry (HaUI), Hanoi, Vietnam. Email: d.nguyenkien@haui.edu.vn or nkdung@hotmail.com
**Date:** 8 December 2026
**License:** MIT. © 2026 D. Nguyen Kien.

This report describes what OSOP 0.13.0 implements and how it was verified. All figures and numbers come from `osop bench run -o docs/benchmarks`. The full JSON results are stored in `docs/benchmarks/`, together with library versions, parameters and run times. Running the same command reproduces them.

---

## Summary

| Area | Implemented | Verification |
|---|---|---|
| CAD and meshing | Parametric OpenCASCADE geometry, STEP/IGES/BREP import, STEP export, 2D/3D Gmsh meshing | 7 tests; figures `docs/figures/cad_mesh_*.png` |
| Finite element analysis | Linear static elasticity: bar2, tri3, tri6, quad4, quad8, quad9, tet4, tet10, hex8, hex20, plane frames (beam2); modal and linear buckling analysis; heat conduction, thermal stress, dynamics, hyperelasticity, J2 plasticity; SuperLU, PARDISO, pyamg and PETSc solvers, parallel PETSc/MPI assembly and solve | 15 benchmarks against analytical solutions and CalculiX |
| Optimization | SIMP topology (OC, Heaviside projection), BESO, several load cases, stress-based and frequency topology (2D and 3D), gradient-based topology with several constraints including buckling (MMA and GCMMA of OSOP's own; IPOPT with L-BFGS or exact Hessian, falling back to MMA), truss and frame sizing, RBF shape with adjoint gradients | 15 benchmarks with literature, closed-form or comparative references |
| Adaptive mesh refinement | ZZ error estimator (SPR for quadratic elements), adaptive FEM with linear or quadratic elements, adaptive topology optimization in 2D and 3D (compliance, frequency, MMA or IPOPT with stress constraints) | 6 benchmarks against uniform refinement |
| Design export | STEP (2D extruded solid with B-spline edges, 3D faceted solid) and STL export of topology designs with a volume-preserving threshold; STL re-meshing | 1 benchmark (re-analysis of the exported files); 12 tests |
| Workflow | JSON project files with validation, pre-flight checks, automatic retries and plain-language diagnosis, adaptive mesh as the default of topology optimization (`--no-adaptive` to switch it off), command-line interface, Python API, MCP server, provenance records | 32 example projects; workflow and MCP tests |

**Test suite:** 244 tests pass (`pytest -q`, with the optional NLopt, IPOPT, pyamg, PETSc, MPI and PARDISO packages installed; tests that need a missing optional package are skipped). **Benchmark Hub:** 39/39 benchmarks pass (about 51 min; the six IPOPT benchmarks are skipped without IPOPT, and `opt_mma_comparison` then compares with SIMP-OC only).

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
- elements: bar2, tri3 (CST), quad4 (2×2 Gauss), tet4, hex8 (2×2×2 Gauss), and the isoparametric quadratic tri6 (3-point rule), tet10 (4-point rule), quad8 and quad9 (3×3 Gauss) and hex20 (3×3×3 Gauss), with mid-nodes on the curved CAD geometry. Hexahedral meshes of general geometry come from Gmsh's tetrahedron subdivision; `quadratic()` converts linear meshes;
- vectorised sparse assembly;
- loads: nodal forces, surface tractions on straight or curved facets (Gauss quadrature, position-dependent tractions allowed) and prescribed displacements;
- loads also include normal pressures;
- solvers: direct (SuperLU), CG with Jacobi or smoothed-aggregation AMG preconditioning (pyamg, rigid body modes as near-null space), PETSc CG + GAMG (optional), and an automatic choice by problem size.

| Benchmark | Reference | Result | Criterion |
|---|---|---|---|
| `fem_patch_test` | Linear field (all solid elements, curved quad8/quad9 and unstructured hex meshes); quadratic pure-bending field (tri6, tet10; quad8, quad9, hex20 on graded affine grids) | Error **1e-15 to 3e-13** for all twelve cases | < 1e-8 ✅ |
| `fem_cantilever_timoshenko` | Exact Timoshenko–Goodier elasticity solution | quad4 tip deflection error **0.18%**. Energy-norm rate **1.00** (quad4), **0.97** (tri3); theory: 1. tri6: tip error **1.2e-6**, rate **1.91** (theory 2). quad8 / quad9: tip error **6.5e-7 / 1.1e-6**, rate **2.00** | ✅ |
| `fem_kirsch_plate` | Plate with a hole, exact Kirsch tractions | Kt: 2.25 → 2.68 → 2.78 → **2.89** (exact 3.0, error 3.7%). Rate **1.00** | ✅ |
| `fem_crosscheck_calculix` | CalculiX 2.21, same mesh, loads and constraints | 3D tet4: difference **3.7e-7**; tet10 (C3D10): **2.2e-7**; hex8 (C3D8): **2.8e-7**; hex20 (C3D20, 56 799 DOF): **2.2e-7**. 2D: tri3 0.29%, quad8 0.15% (CalculiX expands 2D elements into solid elements) | ✅ |
| `fem_3d_cantilever` | Timoshenko beam theory | tet4: 46% → 16% → **5.6%** (17 517 DOF; linear tets are stiff in bending). tet10: **0.92%** with 2 997 DOF. Structured hex8: 36% → 13% → 4.2%; hex20: **2.0%** with one element through the thickness (384 DOF), **1.0%** with two | ✅ |

Reactions balance the applied loads to machine precision (`test_equilibrium_reactions`).

**Modal analysis** (`fem_modal_cantilever`). Consistent mass matrices and the shift-invert Lanczos solver; cantilever 200 × 10 (steel, plane stress) against Euler–Bernoulli theory:

| Element | DOF | f1 error | f2 error |
|---|---|---|---|
| quad4 | 16 842 | −0.08% | −1.2% |
| tri3 | 5 162 | +0.51% | −0.63% |
| tri6 | 3 666 | −0.13% | −1.3% |

The second frequency is slightly below beam theory because the 2D model includes shear deformation and rotary inertia (Timoshenko effects, slenderness 20).

**Plane frames** (`fem_frame_beams`). Euler–Bernoulli beam-column, 3 DOF per node. Cantilever tip deflection and root stress, the centre deflection of a fixed–fixed beam with a central load, and an inclined cantilever (axial and transverse response): all errors below 2e-12 (the element is exact for nodal loads).

**Large models** (`fem_large_model_solvers`). Structured hex8 cantilever, 107 163 DOF, one core:

| Solver | Solve time | Iterations | Difference to direct |
|---|---|---|---|
| SuperLU (direct) | 357 s | – | – |
| CG + smoothed-aggregation AMG (pyamg) | **5.0 s** (setup 2.8 s) | 19 | 7e-12 |
| PETSc CG + GAMG (petsc4py) | 5.4 s | 20 | 1e-10 |

AMG iterations stay nearly constant under refinement, so the gap grows with model size. PETSc (GAMG) runs through the same interface when petsc4py is installed.

![Bracket stress](figures/fem_bracket_vonmises.png)

### 2.1 Heat transfer, dynamics and nonlinear analysis

| Benchmark | Reference | Result |
|---|---|---|
| `fem_heat_conduction` | radial conduction in a cylinder (curved tri6 / quad8 meshes); flux + convection bar; heat source slab | max nodal error **1.2e-5** (tri6) and **5.8e-6** (quad8) of the inner temperature, heat rate error 3e-7 / 8e-9; the other two exact (3e-12) |
| `fem_transient_heat` | decay of the fundamental mode; sudden surface temperature (Fourier series) | time convergence rate **2.00** (Crank–Nicolson) and **0.97** (backward Euler); step response error 0.2% |
| `fem_thermal_stress` | free body with a linear temperature, fully constrained body, thermal bending of a beam | zero stress (1e-14), \(-E\alpha\Delta T/(1-\nu)\) or \(/(1-2\nu)\), tip deflection \(\kappa L^2/2\): all exact to round-off |
| `fem_dynamics` | exact modal superposition of the same discrete cantilever | Newmark error rate **1.97** (theory 2); step-load amplification **1.96**; harmonic response with Rayleigh damping error **2e-10**; resonance at f1 |
| `fem_hyperelastic` | homogeneous uniaxial stretch (neo-Hookean); elastica, Mattiasson (1981) | stress exact (2e-11), 3 Newton iterations per step; tip displacements within **8e-5 L** for \(PL^2/EI\) = 1, 2, 5, 10 |
| `fem_plasticity` | uniaxial loading, unloading and reverse yielding; thick cylinder under pressure (Hill) | stress path exact (2e-11 σy); plastic radius within **0.1%**; outer displacement within 2% (ν = 0.49 vs incompressible theory); equilibrium up to 99.94% of the limit pressure, none above it |

Both nonlinear tangents are consistent (checked against finite differences in the tests), so Newton converges quadratically. The models: total Lagrangian neo-Hookean hyperelasticity (2D plane strain), small-strain J2 plasticity with linear isotropic hardening (3D and plane strain), Newton–Raphson with load stepping and automatic step halving.

![Elastica](benchmarks/hyperelastic_elastica.png)

![Plasticity](benchmarks/plasticity.png)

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

### 3.4 BESO and Heaviside projection (`opt_mbb_beso_heaviside`)
**Projection.** The smooth Heaviside projection (Wang, Lazarov & Sigmund 2011) is applied after the density filter, with β-continuation 1 → 32 (doubling every 40 iterations, or earlier on convergence). The design is updated by OC; at β = 32 the move limit is halved and the run stops when the compliance is stationary (spread < 5e-4 over 10 iterations).

**BESO.** Soft-kill BESO (Huang & Xie 2007): filtered, history-averaged strain-energy density as sensitivity number, evolutionary ratio ER = 0.02, AR_max = 0.05, convergence on the compliance history (τ = 1e-3). Ranking by energy density and accumulating element volumes keep it valid on unstructured meshes.

| MBB 60×20, V = 0.5 | Compliance | Iterations | Grayness |
|---|---|---|---|
| SIMP + OC | 228.98 | 116 | 0.306 |
| **SIMP + OC + Heaviside** | **189.71** | 162 | **0.0004** |
| **BESO (soft-kill)** | **190.04 (+0.17%)** | **61** | 0 |

- Projected sensitivities agree with central finite differences to < 1e-4 (relative) at β = 1, 8 and 32.
- Both crisp designs have a lower compliance than plain SIMP because intermediate densities, penalised by SIMP, are removed.
- On the bracket (`examples/`), BESO reaches 78.86 in 64 iterations and SIMP + Heaviside 78.87 in 200 iterations.

![BESO and projection](benchmarks/mbb_beso_heaviside.png)

### 3.5 Several load cases (`opt_multiload_symmetry`)
The objective is the weighted sum of compliances \(\sum_k w_k F_k^\mathsf{T}u_k\); its sensitivity is the weighted sum of the case sensitivities, with one solve per case. A cantilever 2 × 1 (80 × 40 quad4, V = 0.4) with two mirrored tip loads (up and down, equal weights) must give a design symmetric about the mid-plane, which a single combined load (zero resultant) cannot produce.

- Asymmetry (max density difference to the mirrored design): **6.4e-10**; weighted compliance 191.9 after 163 iterations.
- Sensitivities against finite differences: **6.1e-9**.

![Two load cases](benchmarks/multiload.png)

### 3.6 Stress-based topology optimization (`opt_stress_lbracket`)
**Formulation.** Soft-kill BESO with the objective \(J = (1-w)\,c/c_0 + w\,P/P_0\):
- \(P\) is the p-norm (p = 8) of qp-relaxed centroid von Mises stresses \(\sigma_e = x_e^{0.5}\sqrt{s_e^\mathsf{T}Vs_e}\) over the solid elements;
- \(c_0\) and \(P_0\) are the values of the first iteration;
- the adjoint load is \(\partial P/\partial u\), giving one extra solve per iteration;
- the element sensitivity number is \(x_e^{p-1}[(1-w)\,u_e^\mathsf{T}K_e^0u_e/c_0 + w\,\lambda_e^\mathsf{T}K_e^0u_e/P_0]/v_e\), filtered and history-averaged as in compliance BESO.

With w = 0 the run is identical to compliance BESO (tested).

**Safeguards.** Two safeguards were added after a parameter study showed disconnected designs (compliance ~1e9) for some settings:
- negative stress terms \(\lambda_e^\mathsf{T}K_e^0u_e\) are set to zero;
- a step that raises the compliance by more than 1.5× is rejected: the design goes back to the previous one, ER is halved and w is halved.

**Problem.** L-bracket 100 × 100 with arms of width 40, clamped at the top. The load (100, downward) is applied on a passive solid pad 8 × 8 at the free arm tip; V = 0.4; 6400 quad4 elements; filter radius 4 (2 elements).

| Design | Compliance | Peak von Mises | Iterations |
|---|---|---|---|
| Minimum compliance (BESO) | 28.99 | 94.6 | 56 |
| **Stress-based, w = 0.5** | **30.02 (+3.6%)** | **70.2 (−25.9%)** | 53 |

The stress design moves material away from the re-entrant corner and rounds it. The adjoint p-norm sensitivities agree with central finite differences to **6.8e-9** (relative).

**Parameter study** (with the safeguards; h = 2–3, w = 0.3–0.7):

| Filter radius | Peak reduction | Failures |
|---|---|---|
| 2 elements | 12–27% | none |
| 2.5 elements | 13–22% | none |
| 3 elements | 1–18% | none |
| 4 elements | −21% to +1% | one disconnected design (h = 3, w = 0.5) |

**Notes.**
- The method needs a filter of about 2 elements. Large filters blur the stress concentration, and the compliance term then dominates.
- Without a load pad, the singular stress under a point load dominates the p-norm.
- These designs are heuristic. A pure stress objective (w = 1) is not recommended, and hard stress constraints are not implemented.

![Stress-based L-bracket](benchmarks/stress_lbracket.png)

### 3.7 Frequency topology optimization (`opt_frequency_beam`)
**Formulation.** Maximize \(\omega_1\) of \(K\phi = \omega^2M\phi\) at a given volume.
- Stiffness interpolation: SIMP, p = 3.
- Mass interpolation (Du & Olhoff 2007): \(\rho = x\) for \(x > 0.1\), \(6\cdot10^5x^6 - 5\cdot10^6x^7\) below, which suppresses localized modes in void regions.
- Sensitivity: \(\phi^\mathsf{T}(\partial K - \lambda\,\partial M)\phi\), averaged over modes within 2% of \(\lambda_1\).
- Update: damped OC (\(\eta\) = 0.3, move limit 0.05) with history averaging and Heaviside projection (β = 1 → 16).
- Safeguard: a step that lowers \(\omega_1\) by more than 20% below the best design of the current projection phase is rejected (return to that design, half the move limit).

**Problem.** Clamped–clamped beam 8 × 1, E = 10⁷, ρ = 1, V = 0.5, 80 × 10 quad4 (the setting of Du & Olhoff).

- ω1: **145.6 (uniform) → 337.1 (×2.32)**; ω2/ω1 = 1.20; volume exact. The OC run ends at the 300-iteration limit while it still oscillates slightly, so ω1 changes by a few percent between machines (337–371 with different BLAS kernels).
- Eigenvalue sensitivities against finite differences: **2.9e-7**.

**Limitations observed.**
- Without the safeguard, OC with strong projection oscillated and on finer meshes collapsed to near-zero frequencies (a thin load path is cut). The safeguard prevents collapse, but ω1 still oscillates by a few percent at β = 16 and the run stops at the iteration limit, not on a convergence criterion.
- The final grayness is 0.19. On a 40 × 5 mesh, thin quad4 members are too stiff in bending and the gain is overestimated (×4.5).
- The bound formulation of Du & Olhoff is available with the gradient-based methods, including OSOP's own MMA (sections 3.10, 3.14): on the 40 × 5 beam it reached ω1 = 714 against 665 with OC.

![Frequency beam](benchmarks/frequency_beam.png)

### 3.8 Adjoint shape sensitivities (`opt_rbf_hole_shape`)
The RBF shape gradient uses one adjoint solve per iteration. The total derivative is \(dP/dd = (\partial P/\partial X - \lambda^\mathsf{T}\partial(Ku)/\partial X)\,dX/dd\), where:
- \(dX/dd\) is exact (the RBF morphing is linear in the control values);
- the element-level partial derivatives are central differences at fixed \(u\), which is cheap and local.

Agreement with full finite differences: **4.7e-6**. The optimum is unchanged (axis ratio 2.18, peak 5.03 → 3.28).

### 3.9 Frame sizing (`opt_frame_sizing`)
SLSQP with direct-differentiation sensitivities of the member-end stresses \(N/A \pm Mc/I\) and of the displacements.
- **Stepped cantilever** (5 members, rectangular sections of width 50, tip load 50 kN, σ_allow = 160): the fully stressed closed form \(h_i = \sqrt{6M_i/(b\sigma)}\) is reproduced; weight error **2e-14**, size error **4e-14**.
- **Portal frame** (circular members, stress limit 160, drift limit 15): weight 0.682, stress ratio 1.000, drift ratio 0.948; the sizes of the two beam members are equal, as symmetry requires.
- Sensitivities against finite differences: **2.8e-8**.

![Frame sizing](benchmarks/frame_sizing.png)

### 3.10 Gradient-based topology optimization with IPOPT (`opt_ipopt_*`)
**Method.** The SIMP problem with a density filter and optional Heaviside projection is passed to IPOPT 3.11 (interior point; limited-memory BFGS Hessian; MUMPS linear solver) through cyipopt. IPOPT is an optional dependency under the Eclipse Public License; OSOP only calls it.

- **Responses:** volume, weighted compliance, the p-norm stress of each load case and the lowest eigenvalues. All have analytic adjoint sensitivities; the benchmarks require agreement with central finite differences below 1e-4 (measured 4e-6 to 4e-5).
- **Scaling:** each function is scaled by the inverse of its largest density derivative at the initial design.
- **Outer loops:** the run is split into outer loops with warm starts (multipliers kept, barrier parameter 1e-5). Between loops the projection β doubles and the stress normalisation is updated.

**Stress constraint.** The constraint is \(c_n PN \le \sigma_{\lim}\), where \(c_n = \max\sigma/PN\) is updated between outer loops (damped average), following Le et al. 2010.

**Frequency.** Bound formulation: maximize \(\beta\) subject to \(\beta \le \lambda_i/\lambda_0\), i = 1..4, with the volume constraint as an equality, and a move limit of 0.1 per outer loop.

| Benchmark | Result | Reference |
|---|---|---|
| `opt_ipopt_mbb` (60 × 20) | c = **209.38**, 163 iterations, converged | SIMP-OC 210.94 (−0.7%) |
| `opt_ipopt_stress_lbracket` (a) min c, V ≤ 0.5 | c = 25.12, max vM = **82.5** | violates the limit 60 by 38% |
| (b) min c, V ≤ 0.5, max vM ≤ 60 | c = 25.63 (**+2.0%**), max vM = **62.7** (within the 5% p-norm tolerance), grayness 0.08 | |
| (c) min V, max vM ≤ 60 | V = **0.428**, max vM = 60.1, grayness 0.14 | |
| `opt_ipopt_frequency_beam` (80 × 10) | ω1 = **378.6**, ω1 ≈ ω2 (bimodal), grayness 0.36 | SIMP-OC 337.1, grayness 0.19 |

![IPOPT stress constraints](benchmarks/ipopt_stress_lbracket.png)

**Development notes.** These issues were found while testing:
1. **Projection with the volume objective:** without a move limit, the run collapsed to V = 0.01 with an infeasible stress. A move limit of 0.2 per outer loop fixed it.
2. **Frequency, inequality volume constraint:** the optimizer used only 19% of the material and reported a meaningless frequency. The Du–Olhoff interpolation makes low densities stiffer per unit mass than solid material.
3. **Frequency without a move limit:** IPOPT stayed infeasible on the coarse mesh.
4. **Unscaled problems:** IPOPT stalled (frequency designs with grayness 0.94).
5. **Restarting each outer loop cold:** the near-0/1 design was pushed back into the interior and changed completely. Warm starts fixed this.

**Limitations.**
- The runs typically end at the iteration limit, not on IPOPT's optimality test. The designs are feasible but not certified optimal. When the outer loops do not converge, the best feasible design of the final projection stage is returned; returning the last iterate made the frequency result depend on the CPU (ω1/ω1,OC from 0.85 to 1.07 across BLAS kernels).
- Run time is several minutes for a few thousand elements.
- The frequency design is greyer than the OC design.
- An MMA-type optimizer of OSOP's own was added in 0.11.0 (section 3.14).

### 3.11 Buckling (`fem_buckling_euler`, `opt_ipopt_buckling_column`)
**Linear buckling.** The prebuckling state \(Ku = F\) defines the geometric stiffness \(K_\sigma(u)\), and the load factors solve \((K + \lambda K_\sigma)\phi = 0\), computed as the largest \(\mu = 1/\lambda\) of \(-K_\sigma\phi = \mu K\phi\) (Lanczos with a sparse LU of \(K\)).

| `fem_buckling_euler` (cantilever column 0.5 × 10, Euler \(P_{cr} = \pi^2EI/4L^2\)) | Error of λ1 |
|---|---|
| quad4, 2D | +0.6% |
| quad8, 2D | **−0.17%**; λ2/λ1 = 8.9 (theory 9) |
| hex20, 3D | **−0.15%** |
| hex8, 3D | +12% (bending locking of linear hexahedra) |

**Optimization.** Interpolation after Ferrari, Sigmund & Guest (2021): \(E_K = E_{\min} + (1-E_{\min})x^p\) for the stiffness and \(E_G = x^p\) for the prestress, so void elements cannot buckle. The adjoint sensitivity of \(\mu\),

$$
\frac{\partial\mu}{\partial x_e} = -E_G'\,\phi_e^\mathsf{T}K^0_{\sigma,e}\phi_e + E_K'\,w_e^\mathsf{T}K^0_e u_e - \mu E_K'\,\phi_e^\mathsf{T}K^0_e\phi_e, \qquad K w = \partial(\phi^\mathsf{T}K_\sigma\phi)/\partial u,
$$

agrees with finite differences to 1e-7–2e-6 on quad4, tri6 and hex8 meshes (NLP gradients with buckling constraints: 2e-5 in the benchmark, criterion 1e-4). The constraint is \(\lambda_i \ge L\) for the four lowest load factors; the objective uses the bound formulation.

| `opt_ipopt_buckling_column` (column 1 × 3, central top load, V ≤ 0.25) | λ1 | Compliance |
|---|---|---|
| (a) minimum compliance, h = 1/15 (2824 elements) | 0.308 | reference |
| (b) + \(\lambda_i \ge 2\lambda_1^{(a)}\) = 0.617 | **0.618** (feasible) | **+40%** |
| (b) on a finer mesh, h = 0.05 (study, not in the hub) | 0.591 = limit | +28%, 1065 s |

Design (a) is a single slender column; design (b) is an A-frame with a brace, the expected answer to a buckling limit.

![Buckling-constrained column](benchmarks/buckling_column.png)

### 3.12 3D stress and frequency topology optimization (`opt_stress_lbracket_3d`, `opt_frequency_3d`)
The stress (BESO) and frequency (OC) methods and all IPOPT responses run on 3D meshes. The 3D adjoint stress, compliance, eigenvalue and NLP gradients agree with finite differences to 1e-8–2e-6 (hex8 and tet4).

| Benchmark | Result | Reference |
|---|---|---|
| `opt_stress_lbracket_3d` (L-bracket extruded to T = 10, 13 356 tet4, V = 0.4) | peak von Mises **−24%**, compliance **+2.2%** | minimum-compliance BESO design |
| `opt_frequency_3d` (clamped beam 8 × 1 × 1, 48 × 6 × 6 hex8, mid-span mass, V = 0.5) | ω1 1.163 → **2.394** (×2.06); IPOPT: 2.167 in 369 s (study) | uniform beam of the same mass |

![3D stress-based L-bracket](benchmarks/stress_lbracket_3d.png)

![3D frequency beam](benchmarks/frequency_3d.png)

**Observation.** Without a non-structural mass, the 3D frequency design (and the adaptive 2D one) became disconnected: removing a whole section lowers the mass as much as the stiffness. The benchmarks therefore carry a mid-span mass of a quarter of the structural mass.

### 3.13 Exact Hessian for IPOPT (`opt_ipopt_exact_hessian`)
For compliance and volume responses, `hessian: "exact"` passes the Hessian of the Lagrangian of the nested problem,
\(\nabla^2 c = 2G^\mathsf{T}K^{-1}G - \operatorname{diag}(E''_e c_e)\) with \(G_{:,e} = E'_e K_e u\), chained through the projection and the filter: \(W^\mathsf{T}[D H D + \operatorname{diag}(P''g)]W\). It agrees with finite differences of the gradient (1.4e-7).

| MBB beam, minimum compliance | Exact Hessian | L-BFGS |
|---|---|---|
| 15 × 5 (study) | 0.30 s | 0.15 s |
| 30 × 10 (benchmark) | 7.8 s, 211 iterations, c = 195.7 | 0.31 s, 54 iterations, c = 201.7 |
| 60 × 20 (study) | 437 s | 4.1 s |

**Result: the exact Hessian is slower, not faster.** It reached a 3% lower compliance on the 30 × 10 beam, but took 25× longer, and the gap grows with the mesh. The matrix is dense (one solve per element, \(O(n_e^3)\) factorization in IPOPT's KKT system), and the problem is nonconvex, so IPOPT spends many iterations on inertia correction. It is kept as a verified option for small problems, with L-BFGS as the default. A simultaneous analysis and design (SAND) formulation with a sparse Hessian was prototyped: IPOPT's derivative checker found no errors, but it did not converge on the MBB beam (c = 365 after 500 iterations against 210 nested), so it was not included.

### 3.14 Method of Moving Asymptotes (`opt_mma_svanberg`, `opt_mma_comparison`)
**Method.** MMA (Svanberg 1987) and its globally convergent version GCMMA (Svanberg 2002) are implemented in `osop/opt/mma.py` from the published descriptions (including Svanberg's 2007 note), without code from other implementations, under the MIT License.
- Each function is replaced by \(r_i + \sum_j p_{ij}/(U_j-x_j) + q_{ij}/(x_j-L_j)\) with \(p_{ij} = (U_j-x_j)^2(1.001\,(\partial_j f_i)^+ + 0.001\,(\partial_j f_i)^- + \rho_i/\Delta_j)\), \(q_{ij}\) likewise; asymptote update with factors 0.7 / 1.2, every constraint with an elastic variable (cost \(c = 1000\), \(d = 1\)).
- The convex subproblem is solved through its dual (L-BFGS-B over the multipliers; closed-form minimizer per variable). Equality constraints are linearized and get free-sign multipliers (per-variable safeguarded Newton step). Splitting an equality into two inequalities did not work: the two convex approximations together admit only the current point, and the frequency run stalled at ω1 = 146 (IPOPT 709).
- GCMMA: inner iterations raise \(\rho_i\) until each approximation is conservative at the trial point.
- Topology settings: objective rescaled to 10 at the start of every outer loop (with the raw scaled objective of about 1400, the elastic cost was too low and the minimum-volume run kept a 43% stress violation through the first loop); step limit 25% of the loop's density range. With Svanberg's general 50%, MMA oscillated on the minimum-volume L-bracket once the projection was sharp (V = 0.44–0.51); smaller initial asymptote distances (0.2–0.3) helped there but cost 4% compliance on the stress-constrained compliance problem.
- `"method": "mma"` is the default as soon as a project lists `constraints` (or the objective is volume or buckling). IPOPT falls back to MMA for an outer loop in which it fails.

**Test problems** (`opt_mma_svanberg`): five-segment cantilever, min \(0.0624\sum x_j\) s.t. \(\sum C_j/x_j^3 \le 1\): MMA reaches the analytic optimum (\(x_j \propto C_j^{1/4}\), f = 1.33996) in 11 iterations (x error 3e-8), GCMMA in 15 iterations / 50 evaluations. Toy problem with two nonconvex ball constraints: both agree with SLSQP to 1e-8. A cross-check against NLopt's MMA is in the tests and runs when NLopt is installed (it was not in the reference environment).

**Topology problems** (`opt_mma_comparison`, same NLP and outer loops for every optimizer):

| Problem | SIMP-OC | MMA | GCMMA | IPOPT |
|---|---|---|---|---|
| MBB 60 × 20, min c, V ≤ 0.5 | 210.94 | 211.20 (98 it.) | 210.79 (99 it.) | **209.38** (163 it.) |
| L-bracket h = 4, min c, V ≤ 0.5, vM ≤ 60 | – | 26.296 | 26.296 | 26.296 |
| L-bracket h = 4, min V, vM ≤ 60 | – | 0.3957 | **0.3927** | 0.3954 |
| Clamped beam 40 × 5, max ω1, V = 0.5 | 665.2 | **714.0** | 703.8 | 709.4 |

All designs are feasible; MMA and GCMMA are within 0.9% of IPOPT or better. Run times (one run, 4-core machine): on the three static problems MMA was the fastest (1.1 s, 28 s and 25 s against 3.2 s, 42 s and 26 s for IPOPT); on the frequency problem it took 65 s against 22 s. GCMMA needs 1.5–2× the time of MMA for its inner FE solves; it found the lowest volume.

![MMA, GCMMA, IPOPT and OC](benchmarks/mma_comparison.png)

![Run times](benchmarks/mma_runtime.png)

**Robustness: deep adaptive refinement in 3D.** The 3D stress-constrained L-bracket (`lbracket3d_stress_ipopt`) with three remeshing cycles (start 8, h_min = 2, final mesh about 20 500 DOF):

| Optimizer | Final design | Max vM (limit 8) | Feasible | Time |
|---|---|---|---|---|
| IPOPT, no fallback | c = 2.542, V = 0.520 | 9.47 | **no**: restoration phase failed in every loop of the last two stages | 225 s |
| IPOPT with MMA fallback (default) | c = 2.485, V = 0.500 | 8.29 | yes (5% p-norm tolerance) | 2524 s |
| MMA | c = 2.467, V = 0.500 | 8.30 | yes | 2355 s |

MMA removes the failure, but not the underlying cost: on this problem deep refinement gives no better design than a uniform mesh of size 4 (c = 2.354 in 116 s with IPOPT, section 6), and each MMA stage on 20 000 DOF takes 12–25 minutes. The robustness gain is that the run ends with a feasible design instead of an infeasible one.

**Limitations.**
- MMA runs usually end at the iteration limit of each outer loop (`converged` false), like IPOPT; the designs are feasible but not certified optimal.
- With the frequency objective MMA needed 600 iterations and was slower than IPOPT (the eigenvalue bounds change between loops and the per-loop stop test is rarely met).
- The step limit and asymptote settings were tuned on the problems above; other problems may need `move` (outer) adjustments.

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
| **AMR, cycle 4** | **22 210** | **0.47%** |

- Uniform refinement needs **about 115 000 DOF (5.2×)** to reach the same error.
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
| Uniform mesh h = 0.75 | 96.56 | 29 792 | 120 s |
| **Adaptive (3 cycles)** | **96.62** (+0.06%) | **17 966** (60%) | **43 s** (2.8× faster) |

The volume fraction stays at exactly 0.400 after each remeshing.

![amr bracket](benchmarks/amr_bracket.png)

### 4.3 Open research questions
1. **Is the error lower at the same number of DOF?** Yes. For pure FEM at about 22k DOF, the error is 2.2× lower, and reaching the same error takes 5.2× fewer DOF. For topology optimization, the same compliance was reached with 60% of the DOF. In 3D (tet4), reaching the same exact error takes 6.6× fewer DOF.
2. **How should the error indicator and the sensitivity be combined?** One scheme is implemented: each indicator marks elements independently (Dörfler marking for the error, a threshold for |∇ρ|), and void regions are coarsened. Weighted combinations, direct sensitivity use and goal-oriented indicators still need to be studied.
3. **What is the effect on convergence and run time?** Run time was 2.8× shorter on the bracket. A wider study across problems and parameters is needed, including the stability of the convergence history after remeshing.

These findings come from a small set of standard problems on one machine. The benchmark set should be extended before publication.

### 4.4 3D adaptive FEM (`amr_kirsch_3d`)
**Test problem.** A thick quarter plate with a cylindrical hole (`plate_with_hole_3d`, T = 0.5):
- w = 0 on both faces, so the state is plane strain;
- loaded with the exact Kirsch tractions.

The in-plane Kirsch stresses do not depend on the material, so the exact 3D solution is known, with σzz = ν(σxx + σyy). The error is therefore measured exactly.

**Method.**
- Estimator: the ZZ estimator for tet4.
- Size update: \(h_{new} = h(\eta_t/\eta_e)^{2/5}\).
- Remeshing: of the CAD solid, through a Gmsh size callback.
- Field transfer: P1, by barycentric point location.

| | DOF | Relative energy error |
|---|---|---|
| Uniform h = 0.25 | 4 125 | 5.17% |
| Uniform h = 0.13 | 20 244 | 3.34% |
| **AMR, cycle 3** | **4 227** | **3.04%** |

Results:
- Uniform refinement needs about 27 800 DOF (**6.6×**) for the same error. The gain is larger than in 2D because the number of DOF grows as h⁻³.
- Effectivity index 0.91–0.96.

![3D AMR](benchmarks/amr_kirsch_3d.png)

Adaptive topology optimization uses the same machinery in 3D (`test_adaptive_topology_3d`).

### 4.5 AMR with quadratic elements (`amr_kirsch_quadratic`)
**Estimator.** For quadratic elements the recovered strain comes from superconvergent patch recovery (SPR): around each vertex, a complete quadratic polynomial is fitted by least squares to the strains at the sampling points of the patch (stiffness rule of tri6/tet10, reduced Gauss points of quad8/quad9/hex20) and evaluated at the patch nodes. A linear strain field is recovered exactly (tested for all five quadratic elements). The size update uses \(h_{new} = h(\eta_t/\eta_e)^{1/(2+d/2)}\).

| Problem | Final adaptive mesh | Uniform DOF for the same error | Effectivity |
|---|---|---|---|
| 2D Kirsch plate, tri6 | 22 398 DOF, error 1.8e-4 | **7.0×** more | 0.96–1.00 |
| 3D thick plate, tet10 | 14 661 DOF, error 2.8e-3 | **5.6×** more | 0.89–0.92 |

![Quadratic AMR](benchmarks/amr_kirsch_quadratic.png)

### 4.6 Adaptive topology optimization with frequency and IPOPT (`amr_topology_frequency`, `amr_topology_stress`)
The adaptive loop now drives the frequency OC optimizer and the gradient-based optimizer. For the frequency objective, the ZZ indicator is computed from the first mode shape.

| Benchmark | Adaptive | Uniform mesh at h_min |
|---|---|---|
| `amr_topology_frequency` (beam 8 × 1 with mid-span mass, h_min = 0.05) | ω1 = **2.486**, 3068 DOF, 16 s | ω1 = 2.456, 7776 DOF, 53 s |
| `amr_topology_stress` (L-bracket, IPOPT, V ≤ 0.5, vM ≤ 60, h_min = 1.5) | c = **26.69**, max vM 61.2, 5182 DOF, 90 s | c = 27.15, max vM 58.9, 7102 DOF, 153 s |

In both cases the adaptive run reaches an equal or better objective with fewer DOF and in less time. The adaptive stress design exceeds the stress limit by 2% (within the 5% p-norm tolerance), the uniform one does not.

![Adaptive frequency](benchmarks/amr_frequency.png)

![Adaptive stress-constrained](benchmarks/amr_stress.png)

## 5. Design export (`cad_export_reanalysis`)

**Implemented** (`osop.export`, `osop export`, the `export` key of a topology optimization):
- element densities are averaged to the nodes; the region \(\rho \ge s\) of the piecewise-linear field is extracted by marching triangles (2D; quadrilaterals split into four triangles) or marching tetrahedra (3D; hexahedra split into 24 tetrahedra about face and body centres, so that the surface is watertight);
- the threshold \(s\) keeps the volume of the density design; the region measure is computed exactly per simplex;
- constrained Taubin smoothing (points stay on their mesh edges, so the surface cannot intersect itself), followed by a common shift of the points along their edges that restores the volume; small disconnected pieces are removed;
- 2D: B-spline iso-lines and straight boundary segments become OpenCASCADE faces with holes, written as a planar STEP face and as a STEP solid extruded to the thickness, and meshed to a binary STL;
- 3D: closed, outward-oriented binary STL and an AP214 faceted B-rep STEP file;
- `stl_file` geometry: a closed STL (with cavities) is filled with tetrahedra, so that exported designs can be analysed again.

The benchmark optimizes SIMP cantilevers (load window at the tip, rmin = 3 elements, V = 0.3), exports them, meshes the files again and re-analyses them with the same supports and load:

| Case | Exported volume / design | Files read back | Re-analysis / design compliance |
|---|---|---|---|
| 2D, 80 × 40 quad4 → STEP face, tri6 (9 679 elements) | **1.000** | re-meshed face area +0.1%, STL volume 0.3% | **0.982** |
| 3D, 32 × 8 × 8 hex8 → STL (13 184 triangles), tet10 (33 384 elements) | **0.999** | faceted STEP volume exact (< 1e-9) | **0.945** (0.964 against the thresholded design on hex20) |

The exported shapes are slightly stiffer than the density designs, which still contain penalized intermediate densities. Two limits were found in the studies: members must be about three elements thick (on 24 × 6 × 6 hex8 with thinner members the exported design was 54% more compliant), and with rmin ≤ 2 elements SIMP can join diagonal members at a single node, which the exported shape cuts apart (40 × 20 cantilever: 13 times more compliant). OpenCASCADE's own mass properties of B-spline bounded faces are approximate by several percent, so the 2D files are checked by meshing.

![Design export and re-analysis](benchmarks/export_reanalysis.png)

## 6. Workflow

One JSON project file describes the whole chain: geometry → mesh → material → constraints and loads → optimization. `osop validate` checks it without solving, and `osop run` produces a result folder with provenance. Thirty-two example projects are in `examples/`.

**Adaptive mesh by default.** Since 0.10.0 topology optimization (SIMP, frequency, MMA / GCMMA / IPOPT / SLSQP) runs on an adaptive mesh unless the project sets `"adaptive": false` or `osop run --no-adaptive` is used; `mesh.h` is then the design resolution (start 2h, refined to h/2 along the design boundary, coarsened to 4h in the void). BESO, quadrilateral/hexahedral and quadratic meshes run on a uniform mesh, and the log, `results.json` and `osop validate` report the choice and the reason.

| 3D L-bracket (tet4) | Adaptive mesh | Uniform mesh |
|---|---|---|
| SIMP + projection, V = 0.4 (`lbracket3d_adaptive` / `_uniform`) | c = **2.887**, 20 922 DOF, 227 s | c = 2.895, 26 592 DOF (h = 2), 271 s |
| IPOPT, V ≤ 0.5, vM ≤ 8 (`lbracket3d_stress_ipopt`, one cycle) | c = 2.375, vM 6.94, 6 189 DOF, 237 s | c = **2.354**, vM 6.14, 4 743 DOF (h = 4), 116 s |

In 3D the adaptive mesh matches the uniform design with about 20% fewer DOF for compliance, and brings no gain for the stress-constrained IPOPT problem; with deeper refinement (20 000 DOF) IPOPT failed in its restoration phase; since 0.11.0 it falls back to MMA, which ends feasible (section 3.14).

![3D L-bracket on adaptive and uniform meshes](figures/lbracket3d_adaptive.png)

### 6.1 Robustness test matrix {#robustness-test-matrix}

`python -m osop.benchmarks.robustness OUTDIR` runs every configuration on four 3D parts: a cantilever box, an L-bracket, a bracket plate with holes and an angle bracket imported from STEP (`cad_angle`). Each case is a separate `osop run` with default settings (adaptive mesh included) and a time limit of 600 s. The limits are derived from the solid part: stress limit 2.5 × the 99th-percentile von Mises stress, frequency limit 0.8 × its first frequency, buckling limit 0.3 × its first load factor, volume fraction 0.3. A case is *ok* when it ends with all constraints met, *infeasible* when it ends with a violated constraint, and *timeout* when it does not finish in time. The runs used a shared 4-core machine.

**Baseline (0.11.0, default mesh, 12 configurations × 4 parts).** 15 of 48 cases ended ok, 3 infeasible (BESO with a stress objective), and 30 timed out. All four OC/BESO configurations finish in 9–365 s. Every MMA, GCMMA and IPOPT configuration with stress, frequency or buckling responses exceeded 600 s except two on the smallest part. On this machine the gradient-based 3D runs with default settings need longer than the time limit, which is what the pre-flight run-time estimate ([Reliability](user-guide/reliability.md)) now warns about.

**Gradient-based configurations on a coarser mesh (`--coarse 2`, mesh size and filter radius doubled), 0.11.0 against 0.12.0:**

| Configuration (4 parts each) | 0.11.0 | 0.12.0 |
|---|---|---|
| compliance + stress (MMA, IPOPT, GCMMA) | 0/12 ok, 12 infeasible | 0/12 ok, 12 infeasible, warned by pre-flight |
| volume + stress (MMA, IPOPT) | 8/8 ok | 8/8 ok |
| frequency, compliance + frequency (MMA) | 8/8 ok | 8/8 ok |
| compliance + buckling (MMA) | 0/4 ok, 2 infeasible, 2 timeouts | 1/4 ok, 3 timeouts |
| **Total** | **16/32 ok**, 94 min | **17/32 ok**, 109 min |

- **Compliance + stress is infeasible by construction.** At V = 0.3 the minimum-compliance design already reaches 2.1–5.4 times the stress limit (the limit asks for a stress reduction of 52–81%). In 0.12.0 the pre-flight check reports this before the run starts, and also reports the stress singularities at the point load and the re-entrant corner of the L-bracket. The automatic retries (uniform mesh, then the other optimizer) do not make these problems feasible, but the best attempt is kept: with MMA the remaining maximum stress is 13–27% lower than in 0.11.0 (box: 90.9 against 124.7; L-bracket 18.5 against 21.9; bracket plate 58.8 against 67.4; angle 57.4 against 68.6), and none of the 0.12.0 results violates the volume limit, against four of the twelve in 0.11.0.
- **Buckling.** The L-bracket, infeasible in 0.11.0 (volume 0.335 > 0.3), ends feasible in 0.12.0 after the retry on a uniform mesh. The angle bracket, infeasible after 583 s in 0.11.0, now runs past the time limit because the retries add to the run time. The buckling constraint on 3D adaptive meshes remains the slowest configuration.
- **Cost.** The retries make failing cases slower: the same matrix took 109 min instead of 94 min. Cases that succeed at the first attempt take the same time within the machine-load noise (±30%).

These results say that 0.12.0 reports unreachable limits earlier and returns better best-effort designs, not that it solves problems that have no solution. A stress limit that the minimum-compliance design misses by a factor of three needs more material or a different load introduction, which is what the pre-flight message says.

**Default mesh, 0.13.0.** After the speed-ups of 0.13.0 (section 6.2) the full matrix was run again with the default mesh, two jobs at a time with two threads each, 600 s per case:

| Configuration (4 parts each) | 0.11.0 | 0.13.0 |
|---|---|---|
| SIMP compliance | 4/4 ok, 133–365 s | 4/4 ok, 78–122 s |
| BESO compliance, BESO stress objective | 5/8 ok, 3 infeasible | 8/8 ok, 5–17 s |
| OC frequency | 4/4 ok | 4/4 ok |
| compliance + stress (MMA, IPOPT, GCMMA) | 0/12 ok, 12 timeouts | 3/12 ok (angle bracket), 9 infeasible, 129–472 s |
| volume + stress (MMA, IPOPT) | 0/8 ok, 8 timeouts | 8/8 ok, 112–208 s |
| frequency objective (MMA) | 1/4 ok, 3 timeouts | 1/4 ok, 3 timeouts |
| compliance + frequency (MMA) | 1/4 ok, 3 timeouts | 4/4 ok, 166–327 s |
| compliance + buckling (MMA) | 0/4 ok, 4 timeouts | 0/4 ok, 4 timeouts |
| **Total** | **15/48 ok**, 30 timeouts, 334 min | **32/48 ok**, 7 timeouts, 181 min |

The BESO stress-objective cases were fixed in 0.12.0 (loaded elements kept solid). The other gains come from the speed of 0.13.0: SIMP is 2–3 times faster, and 23 of the 30 timeouts now finish. With the default mesh the compliance + stress problems are still infeasible on three parts, with the maximum stress 1.8–2.0 times the limit (2.3–3.0 times on the coarse mesh above), and feasible on the angle bracket. The remaining timeouts are the frequency objective (bound formulation, 20 outer loops) and the buckling constraint.

**Buckling and mesh refinement.** The buckling limit of the matrix is 0.3 times the first load factor of the solid part on the uniform mesh. With linear tetrahedra this load factor falls as the mesh is refined: 1082 at h = 4, 762 at h = 2 and 708 at h = 1.5 for the L-bracket. A design that meets the limit on the uniform mesh (it does after the retry, in 38 s) therefore does not meet it on the refined adaptive mesh, where the same load factor is computed more accurately: the adaptive attempt ends with volume 0.38 instead of 0.30. The coarse-mesh result is not the better design, only the less accurate one. Pre-flight now says this for buckling problems with linear elements and suggests checking the design on a finer mesh or with quadratic elements.

### 6.2 Linear solvers and parallel runs

The optimization loops keep one solver object per run (`osop.fem.linsolve`), which reuses the factorization for adjoint and eigenvalue solves, keeps PARDISO's symbolic analysis and the multigrid hierarchy across iterations and warm-starts CG. `"solver": {"method": "auto"}` chooses SuperLU, Intel MKL PARDISO (pypardiso), PETSc GAMG or pyamg by problem size; under `mpiexec` the PETSc method assembles and solves in parallel. The global matrix is assembled into a fixed sparsity pattern (one weighted sum per entry) instead of being sorted again in every iteration. The user guide page [Linear solvers and large models](user-guide/solvers.md) gives the details; for 12 SIMP-like iterations on a 3D box (0.13.0, idle 4-core machine):

| Free DOF | SuperLU | PARDISO | PETSc GAMG | PETSc GAMG, 2 MPI ranks (0.12.0) |
|---|---|---|---|---|
| 9 633 | 5.7 s | **1.0 s** | 3.8 s | – |
| 63 285 | 481 s (0.12.0) | **10.2 s** | 42.8 s | – |
| 174 060 | not run | **58.6 s** | 165 s | 87 s |

**Profile of a constrained run.** The minimum-volume problem with a stress constraint on the 3D box (MMA, default adaptive mesh, 18 075 DOF on the final mesh, about 1 030 response evaluations) took 1 085 s in 0.12.0, 72 % of it in SuperLU factorizations. In 0.13.0 it takes 161 s with the same result (volume fraction 0.49, maximum stress 32.1 for the limit 32.15): PARDISO with the analysis kept, assembly into the fixed pattern, two-step element contractions instead of three-operand `einsum` calls, and the adjoint right-hand sides scattered with `bincount`. Two effects that were not visible in 0.12.0 were found on the way: SuperLU's column ordering fills 3D stiffness matrices much more than PARDISO's nested dissection, and idle OpenBLAS threads slowed PARDISO by up to ten times (section [Threads](user-guide/solvers.md#measured-performance) of the solver guide).

All solvers agree on the compliance to 8–10 digits, and a full SIMP run on two MPI ranks matches the serial run to 2·10⁻⁹ (test `test_mpiexec_run_matches_serial`). The MPI version distributes only the linear algebra: rank 0 still holds the mesh, the filter and the optimizer, so the model size is bounded by the memory of one node.

## 7. Limitations

| Item | Status |
|---|---|
| FreeCAD workbench | Not available yet. OSOP shares the OpenCASCADE kernel and imports STEP files exported from FreeCAD. |
| FEM core language | Python + NumPy/SciPy (vectorised). Large models use PARDISO, PETSc GAMG (also in parallel under MPI) or pyamg (section 6.2); assembly on rank 0 is vectorised but single-threaded, and the element arrays need memory proportional to elements × (element DOF)². |
| Elements | Linear and quadratic triangles, quadrilaterals, tetrahedra and hexahedra (no 27-node hexahedra, no reduced integration or incompatible modes, so hex8/quad4 are stiff in bending). Hexahedral meshes of general geometry come from tetrahedron subdivision and are irregular. |
| AMR | Remeshing with triangles (2D) and tetrahedra (3D) of order 1 or 2; quadrilateral and hexahedral meshes are not adapted. In 3D the size field is interpolated by inverse-distance weighting. Adaptive topology optimization is the default, but BESO cannot use it. Stress-constrained IPOPT on strongly graded 3D meshes can fail (restoration phase); it then falls back to MMA, which ends feasible but slowly, with no gain over a uniform mesh in the L-bracket study. |
| Nonlinear and multiphysics | Hyperelasticity: dead loads, 2D plane strain only, no follower pressure, no arc-length control (snap-through and buckling paths are not followed). Plasticity: small strain, isotropic hardening, plane strain and 3D (no plane stress). Thermal coupling is one-way (temperature → stress). Dynamics: linear, homogeneous supports. None of these analyses is coupled with optimization yet. |
| Topology | OC and BESO: compliance (one or several load cases), stress (BESO, weighted with compliance) and fundamental frequency objectives with one volume constraint. MMA / GCMMA (built in) and IPOPT / SLSQP (optional): any objective with several volume, compliance, stress, frequency and buckling constraints (sections 3.10–3.11, 3.14), at a higher computational cost than OC. Buckling responses use the first load case only. The exact Hessian is limited to compliance and volume and is much slower than L-BFGS beyond a few hundred elements (section 3.13). BESO is not combined with adaptive refinement. |
| Buckling | Linear (bifurcation) buckling only; no imperfections or post-buckling path. Frame sizing does not check member buckling. |
| Frequency | OC heuristic with a step safeguard: ω1 oscillates at high projection sharpness (section 3.7). |
| RBF shape | Adjoint gradients with semi-analytic element derivatives; the hole parametrization is polar (star-shaped holes). |
| Sizing | Trusses and plane frames (rectangular or circular solid sections; Euler–Bernoulli, no buckling or second-order effects). |
| Design export | The 3D STEP is faceted (no smooth surfaces or features); quality depends on the mesh resolution of the density design (members of about three elements or more); 2D export is a straight extrusion. |
| AI-agent interface | MCP server with workspace, CAD-path and problem-size controls. |

## 8. Reproduction

```bash
pip install -e ".[dev,mcp,ipopt,amg]" && pytest -q   # all tests
osop bench run -o docs/benchmarks             # 39 benchmarks + figures
python examples/make_figures.py               # CAD/mesh and FEM figures
```

---
© 2026 D. Nguyen Kien. Released under the MIT License. The copyright belongs to the author, who is currently working at Hanoi University of Industry (HaUI), Hanoi, Vietnam.
