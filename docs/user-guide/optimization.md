# Optimization

OSOP has three structural optimization methods. They share the same FEM core and project-file format.

| Method | Design variables | Objective / constraints | Algorithm |
|---|---|---|---|
| **Topology** (`topology`) | element densities | minimum compliance / volume fraction | SIMP + density filter + Optimality Criteria |
| **Shape** (`shape_rbf`) | radial offsets of control points on a boundary | minimum p-norm of von Mises stress / constant area | RBF mesh morphing + SLSQP |
| **Sizing** (`sizing`) | bar cross-section areas | minimum weight / stress and displacement limits | SLSQP with analytic sensitivities |

## Topology optimization (SIMP)

- **Interpolation:** \(E_e = E_{\min} + \tilde x_e^{p}(E_0 - E_{\min})\), with \(E_{\min} = 10^{-9}E_0\).
- **Filter:** a linear "hat" density filter with radius `rmin`. It works on unstructured and graded meshes because it is weighted by element volume. A sensitivity filter is also available (`"filter": "sensitivity"`).
- **Update:** Optimality Criteria with move limit `move`, and bisection on the Lagrange multiplier so the volume constraint is met exactly.
- **Passive regions:** `passive_solid` and `passive_void` take element set names (for example `rings` on the bracket).
- **Results:** compliance, volume fraction, grayness (the share of intermediate densities), and the history per iteration. The design is in `results.vtu` (`density`) and `design.png`.

The sensitivities are verified against finite differences (error < 1e-4) in the `opt_mbb_simp` benchmark.

!!! tip "Practical settings"
    - `rmin` ≈ 2–3 × element size.
    - `penal` = 3 is standard.
    - If the design stays grey, run more iterations or lower `tol`.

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
from osop.opt.topology import TopologyProblem, SIMPOptions, run_simp
from osop.opt.shape_rbf import HoleShapeProblem, solve_hole_shape, RBFMorpher
from osop.opt.sizing import TrussSizingProblem, solve_sizing
```

See the [tutorials](../tutorials/02-topology-optimization.md) for complete examples, and the [API reference](../reference/optimization.md) for every parameter.
