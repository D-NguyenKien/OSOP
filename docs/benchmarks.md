# Benchmark Hub

The Benchmark Hub is a set of reproducible verification problems with **exact or published reference solutions** and explicit pass criteria. Run them with:

```bash
osop bench list
osop bench run              # full versions (about 40 minutes)
osop bench run --quick      # coarse versions (about a minute; run by CI)
osop bench run fem_kirsch_plate -o bench_results
```

Each benchmark writes `<name>.json` with metrics, the criterion, pass/fail and a provenance record. `summary.json` collects them all. The reference results of the current version are in `docs/benchmarks/`.

## Results (full run, OSOP 0.11.0)

| Group | Benchmark | Reference | Pass criterion | Status |
|---|---|---|---|---|
| FEM | `fem_patch_test` | linear field (all elements) and quadratic bending field (tri6, tet10; quad8, quad9, hex20 on affine grids) reproduced exactly | max relative error < 1e-8 | PASS |
| FEM | `fem_cantilever_timoshenko` | Timoshenko–Goodier cantilever | tip error < 1%; energy rate > 0.85 (tri3/quad4, theory 1) and > 1.7 (tri6/quad8/quad9, theory 2) | PASS |
| FEM | `fem_kirsch_plate` | Kirsch plate with hole, Kt = 3 | error decreases monotonically, finest < 5%; rate > 0.8 | PASS |
| FEM | `fem_crosscheck_calculix` | CalculiX on the same mesh (C3D4, C3D10, C3D8, C3D20, CPS3, CPS8) | 3D < 1e-5 relative; 2D < 2% | PASS |
| FEM | `fem_3d_cantilever` | Timoshenko beam, tet4, tet10, hex8 and hex20 | tet4/hex8 errors decrease, tet4 finest < 10%; tet10 coarsest < 2%; hex20 < 1.5% | PASS |
| FEM | `fem_modal_cantilever` | Euler–Bernoulli cantilever frequencies (quad4, tri3, tri6) | f1 within 1%, f2 within 4% | PASS |
| FEM | `fem_frame_beams` | closed-form beam and frame results | relative error < 1e-9 | PASS |
| FEM | `fem_buckling_euler` | Euler load of a cantilever column (quad4, quad8, hex8, hex20) | λ1 within 1% (quad8, hex20) and 3% (quad4); λ2/λ1 within 3% of 9; FD error < 1e-4; hex8 reported only | PASS |
| FEM | `fem_large_model_solvers` | direct solve of a 107 163-DOF hex8 cantilever | iterative solutions within 1e-6 of direct; > 1e5 DOF and AMG-CG faster than direct | PASS |
| PHYS | `fem_heat_conduction` | radial conduction in a cylinder (tri6, quad8); flux/convection bar; heat source slab | ring: errors decrease, finest < 2e-4 of T1, heat rate within 1e-5; others exact (< 1e-9) | PASS |
| PHYS | `fem_transient_heat` | mode decay; sudden surface temperature (Fourier series) | CN rate > 1.8, BE rate ≈ 1; step error < 1% | PASS |
| PHYS | `fem_thermal_stress` | free expansion, full constraint, thermal bending | relative error < 1e-8 | PASS |
| PHYS | `fem_dynamics` | exact modal response of the discrete cantilever | Newmark rate > 1.8; amplification in [1.85, 2.05]; harmonic error < 1e-8; peak within 3% of f1 | PASS |
| PHYS | `fem_hyperelastic` | neo-Hookean uniaxial stretch; elastica (Mattiasson 1981) | stress exact (< 1e-8), ≤ 6 Newton iterations; tip displacements within 0.002 L | PASS |
| PHYS | `fem_plasticity` | uniaxial path; thick cylinder (Hill) | path exact (< 1e-8 σy); plastic radius < 1%; displacement < 5%; equilibrium > 99% of the limit pressure, none beyond | PASS |
| OPT | `opt_mbb_simp` | MBB beam, 60 × 20, V = 0.5 | volume exact, converged, FD sensitivity error < 1e-4 | PASS |
| OPT | `opt_mbb_beso_heaviside` | MBB beam: SIMP-OC, SIMP-OC + Heaviside projection, BESO | all converged, volume exact; projected grayness < 0.01; BESO within 3% of Heaviside; FD error < 1e-4 | PASS |
| OPT | `opt_sizing_10bar` | 10-bar truss, 5060.8 lb | weight within 0.1%; constraints satisfied | PASS |
| OPT | `opt_rbf_hole_shape` | optimal hole: ellipse 2:1 | axis ratio within 15%; peak stress −25%; area kept; adjoint gradient error < 1e-4 | PASS |
| OPT | `opt_frame_sizing` | fully stressed stepped cantilever (closed form); portal frame | weight within 1e-6; FD error < 1e-5; constraints met | PASS |
| OPT | `opt_multiload_symmetry` | two mirrored load cases → symmetric design | asymmetry < 1e-6; FD error < 1e-5 | PASS |
| OPT | `opt_stress_lbracket` | minimum-compliance BESO design of the same L-bracket | peak von Mises −15% or more with < 10% more compliance; adjoint FD error < 1e-4 | PASS |
| OPT | `opt_frequency_beam` | uniform clamped–clamped beam of the same mass | ω1 more than doubled; volume exact; FD error < 1e-4 | PASS |
| OPT | `opt_ipopt_mbb` | SIMP-OC on the same MBB beam | IPOPT compliance within 2%; FD error < 1e-4 | PASS |
| OPT | `opt_ipopt_stress_lbracket` | L-bracket without stress constraint | max von Mises ≤ limit (5% p-norm tolerance) for min. compliance and min. volume; < 15% compliance cost | PASS |
| OPT | `opt_ipopt_frequency_beam` | SIMP-OC on the same clamped beam | ω1 ≥ 95% of OC; volume 0.5; FD error < 1e-4 | PASS |
| OPT | `opt_ipopt_buckling_column` | minimum-compliance column (IPOPT) | lowest buckling load factor ≥ 2λ1 of the unconstrained design, V ≤ 0.25; FD error < 1e-4 | PASS |
| OPT | `opt_stress_lbracket_3d` | minimum-compliance BESO design of the 3D L-bracket | peak von Mises −15% or more with < 10% more compliance; 3D FD error < 1e-4 | PASS |
| OPT | `opt_frequency_3d` | uniform 3D clamped beam of the same mass | ω1 gain > 1.5; every cross-section keeps solid material; volume 0.5; FD error < 1e-4 | PASS |
| OPT | `opt_mma_svanberg` | Svanberg's five-segment cantilever (analytic optimum) and toy problem (SciPy SLSQP) | MMA and GCMMA x within 1e-5; converged | PASS |
| OPT | `opt_mma_comparison` | IPOPT (and SIMP-OC) on MBB, stress L-bracket (min c and min V) and frequency beam | MMA and GCMMA feasible on all four and at most 3% worse than IPOPT | PASS |
| OPT | `opt_ipopt_exact_hessian` | finite differences of the gradient; L-BFGS run | Hessian error < 1e-5; exact-Hessian compliance within 5% of L-BFGS (no speed criterion) | PASS |
| AMR | `amr_kirsch` | exact Kirsch field | uniform needs > 2× DOF; effectivity in [0.8, 1.25] | PASS |
| AMR | `amr_kirsch_3d` | exact plane-strain Kirsch field in a thick plate (tet4) | uniform needs > 2× DOF; effectivity in [0.7, 1.3] | PASS |
| AMR | `amr_kirsch_quadratic` | exact Kirsch field, tri6 (2D) and tet10 (3D), SPR estimator | uniform needs > 2× DOF; effectivity in [0.8, 1.25] (2D), [0.7, 1.3] (3D) | PASS |
| AMR | `amr_topology_bracket` | uniform fine-mesh SIMP | compliance within 3%, < 80% of the DOF, volume kept | PASS |
| AMR | `amr_topology_frequency` | uniform fine-mesh frequency OC | ω1 ≥ 98% of the uniform design with < 80% of its DOF | PASS |
| AMR | `amr_topology_stress` | uniform fine-mesh IPOPT with stress constraint | both feasible (vM ≤ 60 with 5% tolerance); compliance within 5% with < 85% of the DOF | PASS |
| CAD | `cad_export_reanalysis` | SIMP cantilever designs (2D quad4, 3D hex8) exported to STEP/STL, re-meshed from the files and re-analysed | STL closed and oriented; exported volume within 1%; 2D STEP face and STL within 1% of the exported area/volume; 3D faceted STEP volume exact; re-analysed compliance within 5% (2D) and 10% (3D) | PASS |

![MBB](benchmarks/mbb_simp.png)
![BESO and Heaviside projection](benchmarks/mbb_beso_heaviside.png)
![Kirsch AMR](benchmarks/amr_kirsch.png)
![3D AMR](benchmarks/amr_kirsch_3d.png)
![Quadratic AMR](benchmarks/amr_kirsch_quadratic.png)
![Dynamics](benchmarks/dynamics_cantilever.png)
![Elastica](benchmarks/hyperelastic_elastica.png)
![Plasticity](benchmarks/plasticity.png)
![10-bar truss](benchmarks/truss10.png)
![RBF hole](benchmarks/rbf_hole.png)
![Stress-based L-bracket](benchmarks/stress_lbracket.png)
![Frequency beam](benchmarks/frequency_beam.png)
![Two load cases](benchmarks/multiload.png)
![Frame sizing](benchmarks/frame_sizing.png)
![IPOPT, MBB](benchmarks/ipopt_mbb.png)
![IPOPT, stress constraints](benchmarks/ipopt_stress_lbracket.png)
![IPOPT, frequency](benchmarks/ipopt_frequency_beam.png)
![MMA, GCMMA, IPOPT and OC](benchmarks/mma_comparison.png)
![Run times](benchmarks/mma_runtime.png)
![Buckling-constrained column](benchmarks/buckling_column.png)
![3D stress-based L-bracket](benchmarks/stress_lbracket_3d.png)
![3D frequency beam](benchmarks/frequency_3d.png)
![Adaptive frequency](benchmarks/amr_frequency.png)
![Adaptive stress-constrained](benchmarks/amr_stress.png)
![Design export and re-analysis](benchmarks/export_reanalysis.png)

The methods, results and discussion are in the [technical report](TECHNICAL_REPORT.md).

## Adding a benchmark

Benchmarks are functions registered with a decorator in a module of `osop/benchmarks/`, for example `fem_benchmarks.py` (modules are imported by `osop.benchmarks.load_all`):

```python
from .registry import benchmark

@benchmark("fem_my_case", group="FEM", description="What is tested and against which reference.")
def my_case(level: str = "full", outdir: str | None = None):
    ...  # level == "quick": coarse version for CI
    return {"metrics": {...}, "criterion": "tip error < 1%", "passed": bool(err < 0.01)}
```

The registry adds the name, group, runtime and provenance record. `level="quick"` must finish in seconds, because CI runs it on every push.
