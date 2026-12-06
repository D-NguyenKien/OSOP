# Adaptive mesh refinement

OSOP uses adaptive mesh refinement (AMR) in two places:
- **FEM AMR:** reach a target accuracy with as few DOF as possible;
- **adaptive topology optimization:** refine where the design needs resolution, along structural boundaries and in high-error zones, and coarsen the voids.

Both remesh the **original CAD geometry** with Gmsh, using a background size field. Refinement therefore always follows the true curved boundaries, rather than splitting the old elements.

## Error estimator

OSOP uses the Zienkiewicz–Zhu (ZZ) recovery estimator in strain form:

$$
\eta_e^2 = \int_{\Omega_e} (\varepsilon^* - \varepsilon_h)^\mathsf{T} D_e (\varepsilon^* - \varepsilon_h)\, d\Omega
$$

Here \(\varepsilon^*\) is the strain recovered by a stiffness-weighted nodal average. The strain form stays reliable in SIMP designs, where the stiffness varies by orders of magnitude between elements. On the Kirsch benchmark the effectivity index (estimated / exact error) lies in [0.8, 1.25].

## FEM AMR

```python
from osop.amr.adapt import AMROptions, adaptive_fem
hist = adaptive_fem(spec, h0, material, loadcase_fn, AMROptions(target_rel_error=0.02, h_min=0.01, h_max=2.0))
```

Each cycle:
1. solves the problem;
2. estimates \(\eta_e\);
3. stops if the relative error is ≤ the target;
4. otherwise computes new sizes that **equidistribute** the error, \(h_{\text{new}} = h\,(\eta_t/\eta_e)^{1/2}\), clipped by `max_refine` and `max_coarsen`, and remeshes.

On the Kirsch plate, uniform refinement needs more than twice the DOF to reach the same exact error.

## Adaptive topology optimization

Enable it in a project file with `optimization.adaptive`:

| Key | Default | Description |
|---|---|---|
| `cycles` | 3 | remeshing cycles |
| `iters_per_cycle` | 25 | SIMP iterations between remeshes |
| `final_iters` | 150 | iterations on the final mesh |
| `h_min`, `h_max` | 0.5, 4.0 | size limits |
| `theta_error` | 0.5 | Dörfler fraction: the elements carrying this share of the total error are refined |
| `grad_threshold` | 0.15 | refine elements where the density jumps by more than this to a neighbour |
| `void_threshold` | 0.05 | coarsen elements with density below this |

After each remesh:
- densities are transferred to the new mesh by linear interpolation of the nodal values;
- the volume is restored exactly by a bisection shift;
- passive sets are re-applied on the new mesh.

![adaptive topology](../benchmarks/amr_bracket.png)

Benchmark `amr_topology_bracket`: compliance within 0.05% of a uniform design at the finest size, with 61% of its DOF and 2.6× faster.
