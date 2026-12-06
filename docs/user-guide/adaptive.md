# Adaptive mesh refinement

OSOP uses adaptive mesh refinement (AMR), in 2D (triangles) and 3D (tetrahedra), in two places:
- **FEM AMR:** reach a target accuracy with as few DOF as possible;
- **adaptive topology optimization:** refine where the design needs resolution, along structural boundaries and in high-error zones, and coarsen the voids.

Both remesh the **original CAD geometry** with Gmsh, using a background size field. Refinement therefore always follows the true curved boundaries, rather than splitting the old elements.

## Error estimator

OSOP uses the Zienkiewicz–Zhu (ZZ) recovery estimator in strain form:

$$
\eta_e^2 = \int_{\Omega_e} (\varepsilon^* - \varepsilon_h)^\mathsf{T} D_e (\varepsilon^* - \varepsilon_h)\, d\Omega
$$

For linear elements (tri3, quad4, tet4, hex8), \(\varepsilon^*\) is the strain recovered by a stiffness-weighted nodal average. For quadratic elements (tri6, quad8, quad9, tet10, hex20), it comes from **superconvergent patch recovery** (SPR, Zienkiewicz–Zhu 1992): around each vertex, a complete quadratic polynomial is fitted by least squares to the strains at the sampling points of the surrounding elements (the reduced Gauss points of quadrilaterals and hexahedra), evaluated at the patch nodes and averaged; boundary vertices with too few samples fall back to linear fits. SPR reproduces a linear strain field exactly, and its effectivity on the Kirsch problems is 0.89–1.0 in 2D and 3D. The strain form stays reliable in SIMP designs, where the stiffness varies by orders of magnitude between elements. On the 2D Kirsch benchmark the effectivity index (estimated / exact error) lies in [0.8, 1.25], and on the 3D benchmark in [0.91, 0.96].

## FEM AMR

```python
from osop.amr.adapt import AMROptions, adaptive_fem
hist = adaptive_fem(spec, h0, material, loadcase_fn, AMROptions(target_rel_error=0.02, h_min=0.01, h_max=2.0))
```

Each cycle:
1. solves the problem;
2. estimates \(\eta_e\);
3. stops if the relative error is ≤ the target;
4. otherwise computes new sizes that **equidistribute** the error, \(h_{\text{new}} = h\,(\eta_t/\eta_e)^{1/(p+d/2)}\) for elements of order p, and remeshes. The exponent is 1/2 in 2D and 2/5 in 3D for linear elements, 1/3 and 2/7 for quadratic ones, and the sizes are clipped by `max_refine` and `max_coarsen`.

With `AMROptions(order=2)` (in a project: `"mesh": {"order": 2, "adaptive": {...}}`) the loop remeshes with tri6 or tet10 elements.

In a project file, add `adaptive` to the `mesh` section of an analysis (no `optimization`):

```json
"mesh": {"h": 0.8, "adaptive": {"target_rel_error": 0.03, "max_cycles": 6, "h_min": 0.03, "h_max": 1.0}}
```

| Problem | Saving of adaptive over uniform refinement (same exact error) |
|---|---|
| 2D Kirsch plate (tri3) | more than 2× fewer DOF |
| 3D thick plate with hole, plane strain (tet4) | 6.6× fewer DOF |
| 2D Kirsch plate (tri6, `amr_kirsch_quadratic`) | 7.0× fewer DOF (relative error 1.8e-4 with 22 398 DOF) |
| 3D thick plate with hole (tet10) | 5.6× fewer DOF |

![3D AMR](../benchmarks/amr_kirsch_3d.png)

### Remeshing in 3D

In 2D the target sizes are passed to Gmsh as a background post-processing view. In 3D they are passed through a mesh-size callback, which interpolates the nodal sizes of the previous mesh by inverse-distance weighting. This avoids a robustness problem of Gmsh's view octree in 3D. Element fields such as the densities are transferred between meshes by P1 interpolation: each new centroid is located in the old triangle or tetrahedron by barycentric coordinates. This is exact for linear fields.

## Adaptive topology optimization

Enable it in a project file with `optimization.adaptive`:

| Key | Default | Description |
|---|---|---|
| `cycles` | 3 | remeshing cycles |
| `method` | from the project | `simp` (OC), `frequency` (OC, frequency objective) or `nlp` (IPOPT/SLSQP); set automatically from `optimization` |
| `iters_per_cycle` | 25 | iterations between remeshes (for `nlp`: outer loops if ≤ 10, otherwise 3) |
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

Adaptive topology optimization also runs on 3D geometries (tet4); the same options apply.

Benchmark `amr_topology_bracket`: compliance within 0.06% of a uniform design at the finest size, with 60% of its DOF and 2.8× faster.

**Other objectives.** Adaptive refinement also works with the frequency objective and with the gradient-based optimizer (`"method": "ipopt"`), for example with stress constraints. The error indicator is computed from the displacements, or from the first mode shape for the frequency objective, plus the density gradient. In the benchmarks:

| Benchmark | Adaptive | Uniform mesh at `h_min` |
|---|---|---|
| `amr_topology_frequency` (beam with mid-span mass, max ω1) | ω1 = 2.486, 3068 DOF, 16 s | ω1 = 2.456, 7776 DOF, 53 s |
| `amr_topology_stress` (L-bracket, IPOPT, V ≤ 0.5, vM ≤ 60) | c = 26.35, max vM 62.4, 5160 DOF, 96 s | c = 27.15, max vM 58.9, 7102 DOF, 157 s |

```json
"optimization": {"type": "topology", "objective": "frequency", "volfrac": 0.5, "rmin": 0.3, "projection": true,
                 "point_masses": [{"at": [4.0, 0.5], "mass": 1.0}],
                 "adaptive": {"cycles": 3, "iters_per_cycle": 30, "final_iters": 150, "h_min": 0.05, "h_max": 0.2}}
```

BESO does not support adaptive refinement.
