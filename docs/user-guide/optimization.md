# Optimization

OSOP has three structural optimization methods. They share the same FEM core and project-file format.

| Method | Design variables | Objective / constraints | Algorithm |
|---|---|---|---|
| **Topology** (`topology`) | element densities | minimum compliance / volume fraction | SIMP + density filter (+ Heaviside projection) with Optimality Criteria, or BESO (soft-kill) |
| **Shape** (`shape_rbf`) | radial offsets of control points on a boundary | minimum p-norm of von Mises stress / constant area | RBF mesh morphing + SLSQP |
| **Sizing** (`sizing`) | bar cross-section areas | minimum weight / stress and displacement limits | SLSQP with analytic sensitivities |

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

On the MBB beam BESO reaches a compliance within 0.2% of SIMP with Heaviside projection, in 61 instead of 162 iterations. Adaptive remeshing (`mesh.adaptive`) is available with SIMP only.

![SIMP-OC, SIMP-OC with Heaviside projection and BESO](../benchmarks/mbb_beso_heaviside.png)

!!! tip "Practical settings"
    - `rmin` ≈ 2–3 × element size; with projection use at least 2 elements.
    - `penal` = 3 is standard.
    - If the SIMP design stays grey, turn on `"projection": true`, or use `"method": "beso"`.
    - With projection, allow enough iterations: about `beta_interval` × log2(`beta_max`/`beta`) plus a final phase.
    - With BESO, a smaller `er` (0.01) gives smoother evolution at the cost of more iterations.

## Shape optimization (RBF morphing)

The moving boundary (the node set `hole`) is described in polar form, \(r(\theta) = r_0(\theta) + \delta(\theta)\). \(\delta\) interpolates `n_ctrl` control values with a smooth spline.

The boundary displacement is extended to all nodes with a thin-plate-spline RBF:
- `fixed_sets` stay in place;
- `slide_x0` and `slide_y0` nodes slide along the symmetry axes, using mirrored RBF centres.

The objective is the p-norm (`p_norm`) of the von Mises stress around the boundary, a smooth stand-in for the maximum. An equality constraint keeps the enclosed area constant, and SLSQP solves the problem with finite-difference gradients.

`osop.opt.shape_rbf.RBFMorpher(centers, displacements)` can be used on its own to morph any mesh.

## Truss sizing

The bar areas \(A_i\) minimize the weight \(W = \rho \sum A_i L_i\), subject to:
- \(|\sigma_i| \le \sigma_{\text{allow}}\);
- \(|u_j| \le u_{\text{allow}}\);
- \(A_{\min} \le A_i \le A_{\max}\).

Stress and displacement sensitivities are computed analytically (direct differentiation). For the 10-bar truss the optimum is within 0.1% of the published 5060.8 lb.

## Python entry points

```python
from osop.opt.topology import TopologyProblem, SIMPOptions, run_simp, heaviside
from osop.opt.beso import BESOOptions, run_beso
from osop.opt.shape_rbf import HoleShapeProblem, solve_hole_shape, RBFMorpher
from osop.opt.sizing import TrussSizingProblem, solve_sizing
```

See the [tutorials](../tutorials/02-topology-optimization.md) for complete examples, and the [API reference](../reference/optimization.md) for every parameter.
