# Finite element analysis

OSOP solves linear elastostatics, \(K u = F\), with displacement-based elements and vectorized assembly. Heat conduction, thermal stress, dynamics and nonlinear statics are described in [Heat, dynamics and nonlinear analysis](physics.md).

## Elements and integration

| Element | Integration | Notes |
|---|---|---|
| `tri3` | 1 point | constant strain |
| `quad4` | 2 × 2 Gauss | bilinear |
| `tet4` | 1 point | constant strain. Stiff in bending, so use a finer mesh through the thickness or tet10. |
| `tri6` | 3 points | quadratic, isoparametric (curved edges); energy error converges as h² |
| `tet10` | 4 points | quadratic, isoparametric; recommended for 3D bending and stress concentrations |
| `quad8` | 3 × 3 Gauss | serendipity quadratic quadrilateral, isoparametric |
| `quad9` | 3 × 3 Gauss | Lagrange (biquadratic) quadrilateral, isoparametric |
| `hex8` | 2 × 2 × 2 Gauss | trilinear brick; fully integrated, so stiff in bending (like quad4) |
| `hex20` | 3 × 3 × 3 Gauss | serendipity quadratic brick; one element through the thickness already gives a 2% beam deflection error |
| `bar2` | exact | axial truss bar; the area comes from `thickness` or the design variables |
| `beam2` | exact | plane Euler–Bernoulli frame member, 3 DOF per node (see [plane frames](#plane-frames)) |

2D elements use plane stress (default) or plane strain (`"plane": "strain"`) with thickness `t`.

## Boundary conditions and loads

- **Dirichlet** conditions are applied by elimination. Non-zero prescribed values are supported, and **reactions** are returned.
- A **force** load is a total force divided equally over the nodes of a set.
- A **traction** load is integrated over boundary facets (straight or curved, linear or quadratic) with Gauss quadrature, so it is consistent on graded meshes and quadratic elements.
- A **pressure** load acts along the outward normal of the facets (p > 0 pushes into the body).

## Solver

`osop.fem.solve(mesh, material, loadcase, method=...)` offers:

| Method | Solver | Use |
|---|---|---|
| `direct` (default) | sparse LU (SuperLU) | 2D up to about 1e6 DOF, 3D up to about 5e4 DOF |
| `amg` | conjugate gradients preconditioned by smoothed-aggregation algebraic multigrid (pyamg), with the rigid body modes as near-null space | large 3D models; optional dependency `pip install osop[amg]` |
| `petsc` | PETSc CG + GAMG through petsc4py | very large models; optional (petsc4py) |
| `cg` | CG with a Jacobi preconditioner | low memory, slow convergence |
| `superlu`, `pardiso` | SuperLU; Intel MKL PARDISO (multithreaded, optional `pypardiso`) | `direct` is PARDISO above 2e4 free DOF when installed |
| `auto` | `direct` below 4e5 free DOF in 2D and 3e4 in 3D, otherwise `amg` (or `petsc`) | for the solver used inside optimization loops, see [Linear solvers and large models](solvers.md) |

On the `fem_large_model_solvers` benchmark (hex8 cantilever, 107 163 DOF), AMG-preconditioned CG converges in 19 iterations and solves in **5.0 s** (setup 2.8 s), against 357 s for the direct solver, with the same solution; PETSc CG + GAMG takes 5.4 s (20 iterations). In a project file, set `"solver": {"method": "amg"}`; the iteration counts appear in the results under `solver`.

The result holds:

| Field | Description |
|---|---|
| `u` | displacement vector (n_nodes · dim) |
| `displacement` | the same, reshaped to (n_nodes, dim) |
| `reactions` | support reactions |
| `compliance` | \(F^\mathsf{T} u\) |
| `stats` | DOF, solver, timings |

## Post-processing

```python
from osop.fem import element_stress, von_mises, nodal_average
sig = element_stress(mesh, material, res.u)   # (n_elements, 3) in 2D or (n_elements, 6) in 3D, Voigt order
vm = von_mises(sig)
vm_nodes = nodal_average(mesh, vm)            # smoothed values for plotting
```

`osop.io.write_vtu(path, mesh, point_data=..., cell_data=...)` writes VTU files for ParaView.

## Modal analysis

`"analysis": {"type": "modal", "n_modes": 6}` computes natural frequencies and mode shapes of \(K\phi = \omega^2 M\phi\) with the supports of `boundary_conditions` (loads are ignored). The material needs a density `rho`.

- **Mass matrix:** consistent, \(M_e = \int \rho\, N^\mathsf{T} N\, t\, dA\), for all solid elements (4 Gauss points per direction for quadrilaterals and hexahedra, exact rules for triangles and tetrahedra).
- **Eigensolver:** Lanczos (`scipy.sparse.linalg.eigsh`) in shift-invert mode, modes normalized to \(\phi^\mathsf{T}M\phi = 1\).
- **Output:** `frequencies` (Hz if the units are consistent, e.g. N, mm, t/mm³ or N, m, kg/m³), `eigenvalues` \(\omega^2\), one VTU file per mode and `mode_1.png`.

```json
"material": {"E": 210000, "nu": 0.3, "rho": 7.85e-9},
"analysis": {"type": "modal", "n_modes": 6}
```

In Python: `osop.fem.modal.modal_analysis(mesh, material, loadcase, n_modes)`. For a cantilever the first frequency is within 1% of Euler–Bernoulli theory (`fem_modal_cantilever`).

## Linear buckling

`"analysis": {"type": "buckling", "n_modes": 4}` computes the buckling load factors \(\lambda_i\) and modes of the first load case: the load \(\lambda F\) buckles the structure. The prebuckling displacements \(u\) solve \(Ku = F\); their stresses \(\sigma\) give the geometric (stress) stiffness

$$
K_\sigma = \sum_e \int_e G^\mathsf{T} S(\sigma)\, G \, dV,
$$

and the load factors solve \((K + \lambda K_\sigma)\phi = 0\). They are computed as the largest eigenvalues \(\mu = 1/\lambda\) of \(-K_\sigma\phi = \mu K\phi\) (Lanczos), and only positive load factors are returned. A load that produces only tension has none, and the analysis reports an error.

- **Elements:** all continuum elements (tri3/6, quad4/8/9, tet4/10, hex8/20).
- **Output:** `load_factors`, `critical_load_factor`, the modes in the VTU file and, in 2D, `buckling_mode_1.png`.

```json
"loads": [{"type": "traction", "set": "top", "vector": [0.0, -2.0]}],
"analysis": {"type": "buckling", "n_modes": 4}
```

In Python: `osop.fem.buckling.linear_buckling(mesh, material, loadcase, n_modes)`. For a cantilever column the first load factor agrees with Euler's \(P_{cr} = \pi^2EI/(4L^2)\) within 0.2% with quad8 and hex20 elements, and the second-to-first ratio is 8.9 (theory 9) (`fem_buckling_euler`). Linear hex8 elements lock in bending and overestimate \(P_{cr}\) by 12% on the same mesh; use quadratic elements or a finer mesh.

## Plane frames

`geometry.type: frame` gives a plane frame of Euler–Bernoulli beam-columns with 3 DOF per node \((u_x, u_y, \theta_z)\). Members are rigidly connected. The section of each member is set by one size: the height of a rectangle of width `b`, or the diameter of a circle (`"section": {"kind": "rectangle", "b": 50}` or `{"kind": "circle"}`). Boundary conditions take components 0, 1, 2; loads are `[Fx, Fy]` or `[Fx, Fy, Mz]` at the nodes of a set.

The results are the nodal displacements, end forces and the extreme fibre stress \(N/A \pm Mc/I\) at both ends of each member. The element is exact for nodal loads: cantilever and propped-cantilever beams and a portal frame agree with closed-form results to round-off (`fem_frame_beams`). Distributed loads must be lumped to nodes (subdivide the member).

## Verification

Element and solver correctness is checked by the [Benchmark Hub](../benchmarks.md):
- patch tests are exact to round-off: a linear field for every element (also on curved quad8/quad9 and unstructured hex8/hex20 meshes), and a quadratic pure-bending field for tri6, tet10 and, on affine grids, quad8, quad9 and hex20;
- convergence against the Timoshenko–Goodier cantilever (rate 1 for tri3/quad4 and 2 for tri6, quad8 and quad9) and the Kirsch plate;
- a cross-check against **CalculiX**: the same 3D tet4, tet10 (C3D10), hex8 (C3D8) and hex20 (C3D20) meshes agree to < 1e-5 relative.

!!! warning "Stress singularities"
    Peak stresses at re-entrant corners and point supports do not converge as the mesh is refined. Read stresses away from singular points, or use fillets.
