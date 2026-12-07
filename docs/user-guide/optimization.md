# Optimization

OSOP has four structural optimization methods. They share the same FEM core and project-file format.

| Method | Design variables | Objective / constraints | Algorithm |
|---|---|---|---|
| **Topology** (`topology`) | element densities | minimum (weighted) compliance / volume fraction | SIMP + density filter (+ Heaviside projection) with Optimality Criteria, or BESO (soft-kill) |
| **Topology, stress** (`objective: stress`) | element densities | weighted compliance + p-norm von Mises / volume fraction | BESO with adjoint stress sensitivities |
| **Topology, frequency** (`objective: frequency`) | element densities | maximum fundamental eigenfrequency / volume fraction | SIMP + damped OC, repeated-eigenvalue aware |
| **Topology, gradient-based** (`method: mma`, `gcmma`, `ipopt` or `slsqp`) | element densities | compliance, volume, stress, frequency or buckling / any combination of volume, compliance, stress, frequency and buckling constraints | SIMP + MMA / GCMMA (built in), IPOPT (interior point) or SLSQP, adjoint sensitivities |
| **Shape** (`shape_rbf`) | radial offsets of control points on a boundary | minimum p-norm of von Mises stress / constant area | RBF mesh morphing + SLSQP with adjoint gradients |
| **Truss sizing** (`sizing`) | bar cross-section areas | minimum weight / stress and displacement limits | SLSQP with analytic sensitivities |
| **Frame sizing** (`frame_sizing`) | member section sizes | minimum weight / stress and displacement limits | SLSQP with analytic sensitivities |

!!! tip "Adaptive mesh: on by default"
    Topology optimization runs on an **adaptive mesh by default** (SIMP, frequency objective, MMA/GCMMA/IPOPT/SLSQP, on triangles and tetrahedra): fine along the design boundary, coarse in the void. Set `"adaptive": false` in `optimization`, or run `osop run project.json --no-adaptive`, for a uniform mesh. BESO and quadrilateral / hexahedral or quadratic meshes always use a uniform mesh. See [Adaptive topology optimization](adaptive.md#adaptive-topology-optimization).

## Topology optimization (SIMP)

- **Interpolation:** \(E_e = E_{\min} + \tilde x_e^{p}(E_0 - E_{\min})\), with \(E_{\min} = 10^{-9}E_0\).
- **Filter:** a linear "hat" density filter with radius `rmin`. It works on unstructured and graded meshes because it is weighted by element volume. A sensitivity filter is also available (`"filter": "sensitivity"`).
- **Update:** Optimality Criteria with move limit `move`, and bisection on the Lagrange multiplier so the volume constraint is met exactly.
- **Heaviside projection** (`"projection": true`) for crisp 0/1 designs, see below.
- **Passive regions:** `passive_solid` and `passive_void` take element set names (for example `rings` on the bracket).
- **Results:** compliance, volume fraction, grayness (the share of intermediate densities), and the history per iteration. The design is in `results.vtu` (`density`) and `design.png`.

The sensitivities are verified against finite differences (error < 1e-4) in the `opt_mbb_simp` benchmark.

### Heaviside projection

The density filter leaves a band of intermediate ("grey") densities about one filter radius wide. The smooth Heaviside projection of Wang, Lazarov and Sigmund (2011) maps the filtered density \(\tilde x\) to

$$
\bar x = \frac{\tanh(\beta\eta) + \tanh(\beta(\tilde x - \eta))}{\tanh(\beta\eta) + \tanh(\beta(1 - \eta))}
$$

This pushes densities towards 0 or 1 as \(\beta\) grows. OSOP applies **continuation**: \(\beta\) starts at `beta` and doubles every `beta_interval` iterations, or earlier when the design has converged for the current \(\beta\), up to `beta_max`. The chain rule through the projection is exact: sensitivities agree with finite differences to < 1e-4 for β = 1, 8 and 32.

With projection, convergence is measured on the projected (physical) densities. At `beta_max` the OC move limit is halved, and the run also counts as converged when the compliance over the last 10 iterations varies by less than `ctol` (default 5e-4), so a few boundary elements switching back and forth do not keep it running.

```json
"optimization": {"type": "topology", "volfrac": 0.5, "rmin": 2.4,
                 "projection": true, "beta_max": 32, "beta_interval": 40, "max_iter": 400}
```

On the MBB beam the projected design has a grayness of 0.000 (OC without projection: 0.31), with a clear, manufacturable layout.

## Topology optimization (BESO)

Bi-directional Evolutionary Structural Optimization (`"method": "beso"`, soft-kill version of Huang and Xie, 2007) works with solid (x = 1) and soft void (x = `xmin`) elements only, so the design is always black and white.

1. **Sensitivity number:** the element strain-energy density \(\alpha_e = x_e^{p-1}\,u_e^T K^0_e u_e / (2 v_e)\).
2. **Filter:** the same volume-weighted hat filter as SIMP (radius `rmin`), which makes the result mesh-independent.
3. **History averaging:** \(\alpha_k \leftarrow (\alpha_k + \alpha_{k-1})/2\) stabilises the evolution.
4. **Volume evolution:** the target volume changes by the evolutionary ratio `er` per iteration until `volfrac` is reached. The best-ranked elements become solid, so elements can be removed *and* added back; the volume added per iteration is limited by `ar_max`.
5. **Convergence:** the volume is reached and the compliance summed over the last 5 iterations differs from the 5 before by less than `tau`.

Ranking by energy *density* and accumulating element *volumes* make BESO valid on unstructured and graded meshes, in 2D and 3D. Passive regions are respected.

```json
"optimization": {"type": "topology", "method": "beso", "volfrac": 0.4,
                 "er": 0.02, "ar_max": 0.05, "rmin": 3.0}
```

On the MBB beam BESO reaches a compliance within 0.2% of SIMP with Heaviside projection, in 61 instead of 162 iterations. BESO runs on a uniform mesh: the adaptive mesh, which SIMP and IPOPT use by default, is not available with it.

![SIMP-OC, SIMP-OC with Heaviside projection and BESO](../benchmarks/mbb_beso_heaviside.png)

!!! tip "Practical settings"
    - `rmin` ≈ 2–3 × element size; with projection use at least 2 elements.
    - `penal` = 3 is standard.
    - If the SIMP design stays grey, turn on `"projection": true`, or use `"method": "beso"`.
    - With projection, allow enough iterations: about `beta_interval` × log2(`beta_max`/`beta`) plus a final phase.
    - With BESO, a smaller `er` (0.01) gives smoother evolution at the cost of more iterations.

## Multiple load cases

A part that must carry several loads, not at the same time, is optimized for the weighted sum of the compliances, \(c = \sum_k w_k\, F_k^\mathsf{T} u_k\). Replace `loads` by `load_cases`; each case may also have its own `boundary_conditions` (the default is the top-level ones):

```json
"load_cases": [
  {"name": "vertical",   "weight": 1.0, "loads": [{"type": "force", "set": "load", "vector": [0, -1000]}]},
  {"name": "horizontal", "weight": 1.0, "loads": [{"type": "force", "set": "load", "vector": [1000, 0]}]}
]
```

Load cases work with SIMP (with or without projection and adaptive refinement) and BESO. One factorization per case is needed per iteration. The `opt_multiload_symmetry` benchmark checks that two mirrored tip loads give an exactly symmetric design, and the summed sensitivities against finite differences. A single combined load would instead give a design for the resultant only, which is usually weak for each case on its own.

![Two mirrored load cases: symmetric design](../benchmarks/multiload.png)

## Stress-based topology optimization

`"objective": "stress"` (BESO only) reduces the peak von Mises stress, for example at the re-entrant corner of an L-bracket, which a minimum-compliance design leaves sharp.

- **Stress measure:** centroid von Mises stress of each element with the qp-relaxation \(\sigma_e = x_e^{q}\sqrt{s_e^\mathsf{T} V s_e}\) (`q` = 0.5), where \(s_e\) is the solid-material stress. Void elements then carry no fictitious stress.
- **Aggregation:** the p-norm \(P = (\sum_e \sigma_e^{p})^{1/p}\) over the solid elements (`pnorm` = 8), a smooth stand-in for the maximum.
- **Objective:** \(J = (1-w)\,c/c_0 + w\,P/P_0\), with `stress_weight` \(w\) (default 0.5) and \(c_0, P_0\) of the first iteration.
- **Sensitivities:** the adjoint method, one extra solve per iteration, \(K\lambda = \partial P/\partial u\); verified against finite differences (< 1e-4).
- **Update:** the same BESO evolution as for compliance (filter, history averaging, `er`, `ar_max`, `tau`).
- **Safeguards:**
  - negative stress terms (elements whose removal would lower the p-norm) are set to zero, so the stress term only ranks elements up;
  - a step that increases the compliance by more than `jump_tol` (1.5×) has weakened a load path. It is rejected: the design returns to the previous one, the evolutionary ratio is halved and so is the stress weight (`rejected`, `stress_weight` in the history).

Why weighted? Stress is a local quantity: the p-norm alone gives almost no information about elements far from the hot spot, and a pure stress objective can remove load paths that are not highly stressed yet (`stress_weight` = 1 is allowed but not recommended). The compliance term keeps the structure connected and stiff, the stress term rounds the critical corner.

```json
"optimization": {"type": "topology", "objective": "stress", "volfrac": 0.4, "rmin": 4.0,
                 "stress_weight": 0.5, "pnorm": 8, "passive_solid": ["pad"]}
```

!!! note
    Apply the load on a small solid pad (`l_bracket` with `pad`, plus `passive_solid: ["pad"]`), not on a few nodes: a point load gives a singular stress that would dominate the p-norm.

On the L-bracket (6400 elements) the stress design has a 25.9% lower peak von Mises stress than the minimum-compliance BESO design, for only 3.6% more compliance (`opt_stress_lbracket`).

!!! tip "Settings"
    Use a filter radius of about **2 elements** and `stress_weight` 0.3–0.7. A larger filter blurs the corner region: with 3–4 elements the peak reduction dropped to a few percent in a parameter study. The method is heuristic, so compare with the minimum-compliance design (`stress_weight: 0`).

![L-bracket: minimum compliance and stress-based designs](../benchmarks/stress_lbracket.png)

**3D.** The same method works on tetrahedral and hexahedral meshes (six stress components, the 3D von Mises stress). The `l_bracket_3d` geometry is the L-bracket extruded to a thickness `T`. With 13 356 tetrahedra (h = 3) the stress design lowers the peak von Mises stress by 24% for 2.2% more compliance (`opt_stress_lbracket_3d`).

![3D L-bracket: minimum compliance and stress-based designs](../benchmarks/stress_lbracket_3d.png)

## Frequency topology optimization

`"objective": "frequency"` (SIMP only; `material.rho` is required) maximizes the fundamental eigenfrequency \(\omega_1\) of \(K\phi = \omega^2 M\phi\) for a given volume. It uses the boundary conditions only; loads are not needed.

- **Interpolation:** stiffness \(E_{\min} + x^p(E_0-E_{\min})\) and the mass interpolation of Du and Olhoff (2007), \(\rho(x) = x\) for \(x > 0.1\) and \(6\cdot10^5x^6 - 5\cdot10^6x^7\) below. This avoids artificial low-frequency modes in void regions, where the mass would otherwise dominate the stiffness.
- **Sensitivity:** \(\partial\lambda/\partial x_e = \phi^\mathsf{T}(\partial K_e - \lambda\,\partial M_e)\phi\) for mass-normalized modes, averaged over modes whose eigenvalues are within `mode_tol` (2%) of the first one, so repeated eigenvalues do not make the update oscillate.
- **Update:** damped Optimality Criteria \(x \leftarrow x\,(B/\Lambda)^{\eta}\) (`eta_oc` = 0.3, `move` = 0.05), bisection on the volume, and history averaging of the sensitivities. Heaviside projection (`projection`) is available.
- **Safeguard:** OC is not a descent method, and with a sharp projection one step can cut a thin load path and make \(\omega_1\) collapse. A step that lowers \(\omega_1\) by more than `drop_tol` (20%) below the best design of the current projection phase is rejected: the optimizer returns to that design and halves the move limit (`rejected` and `move` in the history). The returned design is never a collapsed one.
- **Alternative objective:** `aggregate` > 0 maximizes the smooth p-mean \((\sum_k \lambda_k^{-n})^{-1/n}\) of the computed eigenvalues, which varies smoothly when modes switch.
- **Non-structural masses:** `point_masses: [{"set": "...", "mass": m}]` or `{"at": [x, y], "mass": m}` (nearest node), for example a motor carried by the structure.

```json
"material": {"E": 1.0e7, "nu": 0.3, "rho": 1.0},
"optimization": {"type": "topology", "objective": "frequency", "volfrac": 0.5, "rmin": 0.3,
                 "projection": true, "max_iter": 300}
```

For the clamped–clamped beam (80 × 10 elements) the fundamental frequency rises to 2.32× (ω1 = 145.6 → 337.1) that of the uniform beam of the same mass (`opt_frequency_beam`).

![Clamped-clamped beam, maximum fundamental frequency](../benchmarks/frequency_beam.png)

**3D.** The method runs unchanged on hexahedral and tetrahedral meshes. For a clamped–clamped beam 8 × 1 × 1 (48 × 6 × 6 hexahedra) carrying a mid-span mass of a quarter of the structural mass, ω1 rises to 2.06× that of the uniform beam (`opt_frequency_3d`).

![3D clamped beam, maximum fundamental frequency](../benchmarks/frequency_3d.png)

**Adaptive refinement.** `adaptive` (see [Adaptive refinement](adaptive.md#adaptive-topology-optimization)) also works with this objective: the error indicator uses the first mode shape instead of the displacement.

!!! warning "Limitations"
    - Frequency optimization with OC is a heuristic: \(\omega_1\) is not monotone over the iterations, and the result depends on the filter radius and the projection schedule. Use `rmin` of 3 elements or more and check `history` (`frequency`, `multiplicity`, `rejected`).
    - On coarse meshes, thin members of quad4 elements are too stiff in bending, which overestimates \(\omega_1\).
    - **Without a non-structural mass**, the optimizer can return a disconnected design. Removing a whole section lowers the mass as much as the stiffness, so with the Du–Olhoff interpolation ω1 can still rise. This happened in 3D and in the adaptive 2D runs. A point mass that the structure must carry (a motor, a payload) prevents it; check the design for connectivity.
    - The final design depends on rounding in the linear-algebra library (BLAS): the same input can give somewhat different designs on different CPUs.

## Gradient-based topology optimization (MMA, IPOPT)

Optimality Criteria and BESO handle one volume constraint. With `"method": "mma"` (the default as soon as the project lists `constraints`), `"gcmma"`, `"ipopt"` or `"slsqp"` the SIMP problem

$$
\min_x f(x) \quad \text{s.t.} \quad g_j(x) \le 0, \quad 0 \le x_e \le 1
$$

is solved by a general nonlinear programming method, so any objective can be combined with several constraints:

| `method` | Optimizer | Notes |
|---|---|---|
| `"mma"` | Method of Moving Asymptotes (Svanberg 1987), OSOP's own implementation | no extra dependency; one FE solve per iteration; the default for problems with `constraints` |
| `"gcmma"` | globally convergent MMA (Svanberg 2002) | each iteration may repeat the FE solve until the approximations are conservative: more robust, 1.5-3× more solves |
| `"ipopt"` | [IPOPT](https://github.com/coin-or/Ipopt), interior point with a limited-memory quasi-Newton Hessian | optional dependency, see [Installation](../installation.md#ipopt-optional); falls back to MMA when it fails |
| `"slsqp"` | SciPy SLSQP | dense matrices: small meshes only |

| Response | As objective | As constraint `{"type": ..., "limit": L}` |
|---|---|---|
| `volume` | volume fraction | \(V \le L\) |
| `compliance` | weighted compliance of the load cases | \(c \le L\) |
| `stress` | p-norm of the von Mises stress | \(\max \sigma_{vM} \le L\), for each load case |
| `frequency` | maximum \(\omega_1\) (bound formulation) | \(f_1 \ge L\) (Hz with consistent units) |
| `buckling` | maximum lowest buckling load factor (bound formulation) | \(\lambda_i \ge L\) for the `n_modes` lowest load factors |

```json
"optimization": {"type": "topology", "method": "ipopt", "objective": "compliance",
                 "constraints": [{"type": "volume", "limit": 0.5}, {"type": "stress", "limit": 60}],
                 "rmin": 5.0, "projection": true, "beta_max": 8, "passive_solid": ["pad"]}
```

`volfrac` is a shortcut for a volume constraint.

**How it works:**
- **Sensitivities:** all responses have analytic adjoint sensitivities, chained through the density filter and the projection. `nlp_gradient_check` compares them with finite differences; the benchmarks require < 1e-4.
- **Stress constraint:** it uses the qp-relaxed element stresses (\(q\) = 0.5) and their p-norm (\(P\) = 8) with the adaptive normalisation of Le et al. (2010): after each outer loop, the factor \(c = \max\sigma / PN\) is updated, so the constraint converges to the true maximum.
  - The reported `max_von_mises` is the relaxed centroid stress.
  - The constraint counts as satisfied within 5%, because the p-norm is a smooth estimate.
- **Frequency objective:** it uses the bound formulation of Du & Olhoff (2007). An extra variable \(\beta\) is maximized with \(\beta \le \lambda_i/\lambda_0\) for all computed eigenvalues (`n_modes`), so repeated eigenvalues and mode switching need no special treatment. The volume constraint is an **equality** here: with the Du–Olhoff mass interpolation, low densities have a better stiffness-to-mass ratio than solid material, and an inequality would let the optimizer remove mass instead of placing it.
- **Outer loops:** the run is split into `outer` loops of at most `inner_iter` optimizer iterations, each starting from the previous design (IPOPT keeps its multipliers). Between loops, the projection sharpness doubles up to `beta_max` and the stress normalisation is updated.
- **Move limits:** with the `volume` and `frequency` objectives, a move limit `move` on the densities per outer loop (0.2 and 0.1 by default) keeps the optimizer from cutting load paths or jumping across eigenvalue crossings.
- **Scaling:** every function is scaled automatically so that its largest density derivative at the initial design is 1. Without this, IPOPT stalled on the frequency problem, where the derivatives are of order 1/(number of elements).
- **Hessian:** `"hessian": "lbfgs"` (default) uses IPOPT's limited-memory quasi-Newton approximation; `"exact"` passes the exact Hessian of the Lagrangian (see below).
- **3D and adaptive refinement:** all responses work on 3D meshes, and `adaptive` refines the mesh between optimizer runs (see [Adaptive refinement](adaptive.md#adaptive-topology-optimization)).

### MMA and GCMMA

OSOP's MMA (`osop/opt/mma.py`) was written from Svanberg's publications (1987, 2002, and the 2007 note *MMA and GCMMA – two methods for nonlinear optimization*); it contains no code from other implementations and is MIT-licensed like the rest of OSOP.

- **Approximation:** at each iterate, every function is replaced by a convex separable approximation \(r_i + \sum_j p_{ij}/(U_j - x_j) + q_{ij}/(x_j - L_j)\) built from its value and gradient. The asymptotes \(L, U\) move closer when a variable oscillates and further apart when it moves monotonically.
- **Subproblem:** solved through its dual: for given multipliers, each density has a closed-form minimizer, so the work per iteration grows with the number of elements, not with its square. Equality constraints (the volume of the frequency objective) are linearized and get a multiplier of either sign.
- **Elastic variables:** every constraint has an elastic variable with cost 1000, so each subproblem is feasible even when the current design is not. The objective is rescaled to 10 at the start of every outer loop, the range for which this cost is designed.
- **Step limit:** at most 25% of the density range of the loop per iteration (Svanberg's general default is 50%; on the stress-constrained L-bracket, 50% oscillated once the projection was sharp).
- **GCMMA** adds inner iterations: if an approximation is below the true function at the new point, its curvature is increased and the subproblem solved again. This makes every accepted step a descent step of a merit function (global convergence), at the price of extra FE solves.

**IPOPT fallback.** With `"method": "ipopt"`, an outer loop in which IPOPT fails (restoration failure, error in the step computation, an exception) is repeated from its starting design with MMA, which also runs the remaining loops; `solver_messages` records the switch. Set `"fallback": null` to stop with the error instead, or `"gcmma"` to fall back to GCMMA.

### Buckling constraints

Slender members designed for minimum compliance can buckle long before they yield. The `buckling` response uses linear buckling of the first load case (see [Analysis](analysis.md#linear-buckling)): the load factors \(\lambda_i\) solve \((K + \lambda K_\sigma)\phi = 0\), where \(K_\sigma\) is the geometric stiffness of the prebuckling stresses.

- **Interpolation** (Ferrari, Sigmund & Guest 2021): the stiffness uses SIMP, \(E_{\min} + (1-E_{\min})x^p\); the prestress uses \(x^p\) without \(E_{\min}\), so void elements carry no stress and cannot produce spurious buckling modes.
- **Sensitivities:** adjoint, with one extra solve per load factor, because the prestress depends on the design through the displacements. Verified against finite differences (< 1e-5 in the tests).
- **Constraint:** \(\lambda_i \ge L\) for the `n_modes` (default 4) lowest load factors, so that a mode that becomes critical during the run is already constrained.
- **Objective:** the bound formulation as for the frequency: maximize \(\beta\) with \(\beta \le \lambda_i/\lambda_0\).
- The load factor scales the applied loads: \(L\) = 2 means the design must carry twice the given load without buckling.

```json
"optimization": {"type": "topology", "method": "ipopt", "objective": "compliance",
                 "constraints": [{"type": "volume", "limit": 0.25}, {"type": "buckling", "limit": 0.25}],
                 "rmin": 0.25, "projection": true, "beta_max": 8, "outer": 6}
```

For a column 1 × 3 compressed at the top, V ≤ 0.25 (`opt_ipopt_buckling_column`), the minimum-compliance design is a slender column with λ1 = 0.308. With \(\lambda_i \ge 2\lambda_1\) the optimizer builds a braced frame with λ1 = 0.618, for 40% more compliance.

![Column: minimum compliance and with a buckling constraint](../benchmarks/buckling_column.png)

### Exact Hessian

`"hessian": "exact"` gives IPOPT the exact Hessian of the Lagrangian of the nested problem (compliance and volume responses only). For compliance,

$$
\nabla^2 c = 2\,G^\mathsf{T}K^{-1}G - \operatorname{diag}(E''_e\, c_e), \qquad G_{:,e} = E'_e K_e u,
$$

chained through the projection and the density filter. The test compares it with finite differences of the gradient (error about 1e-7).

!!! warning "Exact Hessian: slower, not faster"
    The exact Hessian is a **dense** \(n_e \times n_e\) matrix: it needs one solve per element and makes IPOPT's linear system dense. On the MBB beam it took more iterations and much longer than L-BFGS: 30 × 10 elements, 7.8 s (211 iterations) against 0.3 s (54 iterations), though with a 3% lower compliance; 60 × 20 elements, 437 s against 4.1 s. The problem is nonconvex, and IPOPT spends many iterations regularizing the indefinite Hessian. Use it only for small problems or to study convergence; keep `lbfgs` otherwise. A simultaneous analysis and design (SAND) formulation, which has a sparse Hessian, was also tried; it did not converge on the MBB beam and is not included.

Results on the [Benchmark Hub](../benchmarks.md):

| Benchmark | IPOPT | Reference |
|---|---|---|
| MBB beam, minimum compliance | c = 209.4 (163 iterations) | SIMP-OC: 210.9 |
| L-bracket, min. compliance, V ≤ 0.5 and max vM ≤ 60 | max vM 82.5 → **62.7**; compliance +2.0% | same problem without stress constraint |
| L-bracket, min. volume, max vM ≤ 60 | V = **0.428** | — |
| Clamped beam, max ω1, V = 0.5 | ω1 = **378.6** | SIMP-OC: 337.1 |

![IPOPT stress constraints, L-bracket](../benchmarks/ipopt_stress_lbracket.png)

MMA and GCMMA against IPOPT and SIMP-OC on the same problems (`opt_mma_comparison`; same NLP, filter, projection and outer loops):

| Problem | SIMP-OC | MMA | GCMMA | IPOPT |
|---|---|---|---|---|
| MBB 60 × 20, min c, V ≤ 0.5 | 210.94 | 211.20 | 210.79 | **209.38** |
| L-bracket, min c, V ≤ 0.5, vM ≤ 60 | – | 26.296 | 26.296 | 26.296 |
| L-bracket, min V, vM ≤ 60 | – | 0.3957 | **0.3927** | 0.3954 |
| Clamped beam 40 × 5, max ω1, V = 0.5 | 665.2 | **714.0** | 703.8 | 709.4 |

All designs are feasible. On the three static problems MMA was the fastest (1.1 s, 28 s, 25 s against 3.2 s, 42 s, 26 s for IPOPT); on the frequency problem it took 65 s against 22 s. GCMMA costs more FE solves (1.5–2× the time of MMA); it found the lowest volume.

![MMA, GCMMA, IPOPT and OC](../benchmarks/mma_comparison.png)

!!! warning "Limitations"
    - MMA and IPOPT with a quasi-Newton Hessian need several hundred iterations; each iteration costs one FE solve, plus one adjoint per stress constraint, or one eigen-solution. The full stress benchmark (4328 elements, three runs) takes about 5 minutes.
    - The runs usually stop at the iteration limit, not on the optimizer's convergence test, and `converged` is then false. The designs are feasible but not certified optimal.
    - Designs can stay partly grey (grayness 0.08–0.36 in the benchmarks), most of all with the frequency objective.
    - Buckling responses use the first load case only, need homogeneous supports, and cost one eigen-solution plus one adjoint per load factor; the full column benchmark (2824 elements, two runs) takes about 6 minutes.
    - With `adaptive`, the intermediate cycles use few outer loops, and the design on the final mesh restarts from the interpolated densities.

## Shape optimization (RBF morphing)

The moving boundary (the node set `hole`) is described in polar form, \(r(\theta) = r_0(\theta) + \delta(\theta)\). \(\delta\) interpolates `n_ctrl` control values with a smooth spline.

The boundary displacement is extended to all nodes with a thin-plate-spline RBF:
- `fixed_sets` stay in place;
- `slide_x0` and `slide_y0` nodes slide along the symmetry axes, using mirrored RBF centres.

The objective is the p-norm (`p_norm`) of the von Mises stress around the boundary, a smooth stand-in for the maximum. An equality constraint keeps the enclosed area constant, and SLSQP solves the problem.

**Adjoint gradients** (`"gradient": "adjoint"`, default). The p-norm depends on the control values \(d\) through the node positions \(X(d)\) and the displacements \(u\). With the adjoint \(K\lambda = \partial P/\partial u\),

$$
\frac{dP}{dd} = \frac{\partial P}{\partial X}\frac{dX}{dd} - \lambda^\mathsf{T}\frac{\partial (K u)}{\partial X}\frac{dX}{dd}
$$

The mesh-motion derivatives \(dX/dd\) are exact (the RBF map is linear in \(d\)); the element-level terms are computed semi-analytically, by central differences of the element residual and stress at fixed \(u\). One factorization serves all control points, instead of one FE solve per control point with `"gradient": "fd"`. The result stores `gradient_check`, the relative difference against finite differences at the start point (< 1e-4 in the `opt_rbf_hole_shape` benchmark).

`osop.opt.shape_rbf.RBFMorpher(centers, displacements)` can be used on its own to morph any mesh.

## Truss sizing

The bar areas \(A_i\) minimize the weight \(W = \rho \sum A_i L_i\), subject to:
- \(|\sigma_i| \le \sigma_{\text{allow}}\);
- \(|u_j| \le u_{\text{allow}}\);
- \(A_{\min} \le A_i \le A_{\max}\).

Stress and displacement sensitivities are computed analytically (direct differentiation). For the 10-bar truss the optimum is within 0.1% of the published 5060.8 lb.

## Frame sizing

`frame_sizing` sizes the members of a plane frame (`geometry.type: frame`, Euler–Bernoulli beam-columns, see [analysis](analysis.md#plane-frames)). The design variable of each member is its section size \(s_i\): the height of a rectangle of fixed width `b`, or the diameter of a circle. The problem is

- minimize the weight \(W = \rho\sum A(s_i) L_i\);
- subject to \(|N/A \pm M c/I| \le \sigma_{\text{allow}}\) at both member ends;
- and \(|u_j| \le u_{\text{allow}}\) for translational DOFs (optional `disp_limit`);
- with `s_min` ≤ \(s_i\) ≤ `s_max`.

Stress and displacement sensitivities are computed by direct differentiation, \(K\,\partial u/\partial s_i = -\partial K/\partial s_i\, u\), and SLSQP solves the problem.

```json
"geometry": {"type": "frame", "nodes": [[0, 0], [0, 3000], [2000, 3000], [4000, 3000], [4000, 0]],
             "members": [[0, 1], [1, 2], [2, 3], [3, 4]],
             "node_sets": {"base_left": [0], "base_right": [4], "mid_span": [2], "eave": [1]},
             "section": {"kind": "circle"}, "sizes": 150},
"optimization": {"type": "frame_sizing", "stress_limit": 160, "disp_limit": 15, "s_min": 20, "s_max": 400}
```

For a stepped cantilever the optimizer reproduces the closed-form fully stressed design \(h_i = \sqrt{6M_i/(b\,\sigma_{\text{allow}})}\) to 1e-6 (`opt_frame_sizing`).

![Portal frame sizing](../benchmarks/frame_sizing.png)

## Exporting the design

Add `"export": true` to any topology optimization to write the design as `design.step` and `design.stl` (and `design_2d.step` in 2D), or run `osop export RESULT_DIR` on a finished run. See [Exporting designs](export.md).

## Python entry points

```python
from osop.opt.topology import TopologyProblem, SIMPOptions, run_simp, heaviside
from osop.opt.beso import BESOOptions, run_beso
from osop.opt.shape_rbf import HoleShapeProblem, solve_hole_shape, RBFMorpher
from osop.opt.sizing import TrussSizingProblem, solve_sizing
from osop.opt.stress import StressOptions, run_stress_beso
from osop.opt.frequency import FrequencyOptions, run_frequency
from osop.opt.frame_sizing import FrameSizingProblem, solve_frame_sizing
from osop.opt.gradient import NLPOptions, run_nlp_topology, nlp_gradient_check, ipopt_available
from osop.opt.mma import MMA, MMAOptions, mma_minimize   # general MMA / GCMMA
from osop.opt.buckling import BucklingModel, buckling_and_gradient
from osop.fem.buckling import linear_buckling
from osop.export import ExportOptions, export_design
```

Several load cases: pass a list of `LoadCase` (and optional `weights`) to `TopologyProblem`.

See the [tutorials](../tutorials/02-topology-optimization.md) for complete examples, and the [API reference](../reference/optimization.md) for every parameter.
