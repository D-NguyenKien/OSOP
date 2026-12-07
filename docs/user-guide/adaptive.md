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

In 2D the target sizes are passed to Gmsh as a background post-processing view. In 3D they are passed through a mesh-size callback, which interpolates the nodal sizes of the previous mesh by inverse-distance weighting. This avoids a robustness problem of Gmsh's view octree in 3D. The nodal sizes are smoothed first so that they grow by at most a factor `gradation` per element (see [Reliability](reliability.md#mesh-quality-of-adaptive-3d-remeshing)), and the tetrahedra are improved by Gmsh's and Netgen's optimisers. Element fields such as the densities are transferred between meshes by P1 interpolation: each new centroid is located in the old triangle or tetrahedron by barycentric coordinates. This is exact for linear fields.

## Adaptive topology optimization

**Topology optimization uses an adaptive mesh by default.** Nothing has to be added to the project file: the mesh is refined along the design boundary and where the FEM error is high, and coarsened in the void. To use a uniform mesh instead, switch it off:

```json
"optimization": {"type": "topology", "volfrac": 0.4, "rmin": 3.0, "adaptive": false}
```

or on the command line, without editing the file:

```bash
osop run project.json                 # adaptive mesh (default)
osop run project.json --no-adaptive   # uniform mesh
```

| `optimization.adaptive` | Mesh |
|---|---|
| not given (default) | adaptive wherever it is available; otherwise uniform, and the run log and `results.json` (`adaptive_mesh`) say why |
| `false` | uniform mesh of size `mesh.h` |
| `true` or `{...}` | adaptive; an error if it is not available |

With the default, `mesh.h` is the resolution of the design: the adaptive mesh starts at 2h, is refined down to h/2 along the design boundary and coarsened up to 4h in the void, in 3 cycles. `osop validate` reports the choice (`adaptive_mesh`). The adaptive mesh is **not available** with BESO (also used for the stress objective; use `"method": "ipopt"` with a stress constraint instead), with quadrilateral or hexahedral meshes (`mesh.quad`) and with quadratic elements (`mesh.order: 2`); these run on a uniform mesh.

Options, given as a dict (`mesh.h` is then the starting size):

| Key | Default | Description |
|---|---|---|
| `h0` | h | size of the first mesh (default mode: 2h) |
| `cycles` | 3 | remeshing cycles |
| `method` | from the project | `simp` (OC), `frequency` (OC, frequency objective) or `nlp` (MMA/GCMMA/IPOPT/SLSQP); set automatically from `optimization` |
| `iters_per_cycle` | 25 | iterations between remeshes (for `nlp`: outer loops if ≤ 10, otherwise 3) |
| `final_iters` | 150 | iterations on the final mesh |
| `h_min`, `h_max` | h/4, h | size limits (default mode without a dict: h/2, 4h) |
| `theta_error` | 0.5 | Dörfler fraction: the elements carrying this share of the total error are refined |
| `grad_threshold` | 0.15 | refine elements where the density jumps by more than this to a neighbour |
| `void_threshold` | 0.05 | coarsen elements with density below this |
| `gradation` | 1.4 | size gradation limit: the target size grows by at most 0.4 × the edge length between neighbouring nodes (`null`: no limit); see [Reliability](reliability.md#mesh-quality-of-adaptive-3d-remeshing) |

After each remesh:
- densities are transferred to the new mesh by linear interpolation of the nodal values;
- the volume is restored exactly by a bisection shift;
- passive sets are re-applied on the new mesh.

![adaptive topology](../benchmarks/amr_bracket.png)

Adaptive topology optimization also runs on 3D geometries (tet4); the same options apply. The example `examples/lbracket3d_adaptive.json` uses the default adaptive mesh (h = 4: start 8, refined to 2), and `examples/lbracket3d_uniform.json` the same problem on a uniform mesh of size 2:

| 3D L-bracket (SIMP + projection, V = 0.4) | Final mesh | Compliance | Time |
|---|---|---|---|
| adaptive mesh (default) | 29 792 tet4, 20 922 DOF | **2.887** | 227 s |
| uniform mesh, h = 2 | 39 147 tet4, 26 592 DOF | 2.895 | 271 s |

The adaptive design is as stiff with 21% fewer DOF. The gain is smaller than in 2D because the bracket is thin (10 mm), so most of it lies close to a surface of the design. Both designs are exported to STEP and STL; their cut faces show the facets of the tetrahedral mesh.

![3D L-bracket on adaptive and uniform meshes](../figures/lbracket3d_adaptive.png)


Benchmark `amr_topology_bracket`: compliance within 0.06% of a uniform design at the finest size, with 60% of its DOF and 2.8× faster.

**Other objectives.** Adaptive refinement also works with the frequency objective and with the gradient-based optimizer (`"method": "ipopt"`), for example with stress constraints. The error indicator is computed from the displacements, or from the first mode shape for the frequency objective, plus the density gradient. In the benchmarks:

| Benchmark | Adaptive | Uniform mesh at `h_min` |
|---|---|---|
| `amr_topology_frequency` (beam with mid-span mass, max ω1) | ω1 = 2.486, 3068 DOF, 16 s | ω1 = 2.456, 7776 DOF, 53 s |
| `amr_topology_stress` (L-bracket, IPOPT, V ≤ 0.5, vM ≤ 60) | c = 26.69, max vM 61.2, 5182 DOF, 90 s | c = 27.15, max vM 58.9, 7102 DOF, 153 s |

```json
"optimization": {"type": "topology", "objective": "frequency", "volfrac": 0.5, "rmin": 0.3, "projection": true,
                 "point_masses": [{"at": [4.0, 0.5], "mass": 1.0}],
                 "adaptive": {"cycles": 3, "iters_per_cycle": 30, "final_iters": 150, "h_min": 0.05, "h_max": 0.2}}
```

**3D with a stress constraint (IPOPT).** `examples/lbracket3d_stress_ipopt.json` minimizes the compliance of the 3D L-bracket with V ≤ 0.5 and max von Mises ≤ 8, on an adaptive mesh with one remeshing cycle (start 8, refined to 2.5); `--no-adaptive` runs the same problem on a uniform mesh of size 4:

| 3D L-bracket, IPOPT, V ≤ 0.5, vM ≤ 8 | Final mesh | Compliance | Max von Mises | Time |
|---|---|---|---|---|
| adaptive mesh (1 cycle) | 7 180 tet4, 6 189 DOF | 2.375 | 6.94 | 237 s |
| uniform mesh, h = 4 | 5 279 tet4, 4 743 DOF | **2.354** | 6.14 | **116 s** |

![3D stress-constrained L-bracket](../figures/lbracket3d_stress_ipopt.png)

Both designs meet the constraints, but here the adaptive mesh brings no gain: the design is no stiffer and the run takes twice as long, because every IPOPT stage restarts its continuation. With deeper refinement (three cycles, h_min = 2, 20 000 DOF) IPOPT stops with a failed restoration phase on the fine meshes. Since 0.11.0 it then falls back to MMA (`"fallback": "mma"`, the default), and the run ends with a feasible design (c = 2.485, max vM 8.29 within the 5% tolerance); without the fallback the result was infeasible (V = 0.52, vM 9.47). `"method": "mma"` from the start gives c = 2.467. Both take about 40 minutes and are no better than the uniform mesh of size 4 (c = 2.354 in 2 minutes): for 3D stress constraints use one cycle or a uniform mesh.

BESO does not support adaptive refinement; BESO runs use a uniform mesh.
