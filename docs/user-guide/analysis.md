# Finite element analysis

OSOP solves linear elastostatics, \(K u = F\), with displacement-based elements and vectorized assembly.

## Elements and integration

| Element | Integration | Notes |
|---|---|---|
| `tri3` | 1 point | constant strain |
| `quad4` | 2 × 2 Gauss | bilinear |
| `tet4` | 1 point | constant strain. Stiff in bending, so use a finer mesh through the thickness or tet10. |
| `tri6` | 3 points | quadratic, isoparametric (curved edges); energy error converges as h² |
| `tet10` | 4 points | quadratic, isoparametric; recommended for 3D bending and stress concentrations |
| `bar2` | exact | axial truss bar; the area comes from `thickness` or the design variables |
| `beam2` | exact | plane Euler–Bernoulli frame member, 3 DOF per node (see [plane frames](#plane-frames)) |

2D elements use plane stress (default) or plane strain (`"plane": "strain"`) with thickness `t`.

## Boundary conditions and loads

- **Dirichlet** conditions are applied by elimination. Non-zero prescribed values are supported, and **reactions** are returned.
- A **force** load is a total force divided equally over the nodes of a set.
- A **traction** load is integrated over boundary facets (straight or curved, linear or quadratic) with Gauss quadrature, so it is consistent on graded meshes and quadratic elements.

## Solver

`osop.fem.solve(mesh, material, loadcase, method="direct")` uses a sparse direct solver (SuperLU). `method="cg"` uses conjugate gradients with a Jacobi preconditioner, which needs less memory for large 3D models. The result holds:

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

- **Mass matrix:** consistent, \(M_e = \int \rho\, N^\mathsf{T} N\, t\, dA\), for all solid elements (3×3 Gauss for quad4, exact rules for triangles and tetrahedra).
- **Eigensolver:** Lanczos (`scipy.sparse.linalg.eigsh`) in shift-invert mode, modes normalized to \(\phi^\mathsf{T}M\phi = 1\).
- **Output:** `frequencies` (Hz if the units are consistent, e.g. N, mm, t/mm³ or N, m, kg/m³), `eigenvalues` \(\omega^2\), one VTU file per mode and `mode_1.png`.

```json
"material": {"E": 210000, "nu": 0.3, "rho": 7.85e-9},
"analysis": {"type": "modal", "n_modes": 6}
```

In Python: `osop.fem.modal.modal_analysis(mesh, material, loadcase, n_modes)`. For a cantilever the first frequency is within 1% of Euler–Bernoulli theory (`fem_modal_cantilever`).

## Plane frames

`geometry.type: frame` gives a plane frame of Euler–Bernoulli beam-columns with 3 DOF per node \((u_x, u_y, \theta_z)\). Members are rigidly connected. The section of each member is set by one size: the height of a rectangle of width `b`, or the diameter of a circle (`"section": {"kind": "rectangle", "b": 50}` or `{"kind": "circle"}`). Boundary conditions take components 0, 1, 2; loads are `[Fx, Fy]` or `[Fx, Fy, Mz]` at the nodes of a set.

The results are the nodal displacements, end forces and the extreme fibre stress \(N/A \pm Mc/I\) at both ends of each member. The element is exact for nodal loads: cantilever and propped-cantilever beams and a portal frame agree with closed-form results to round-off (`fem_frame_beams`). Distributed loads must be lumped to nodes (subdivide the member).

## Verification

Element and solver correctness is checked by the [Benchmark Hub](../benchmarks.md):
- patch tests are exact to round-off: a linear field for tri3, quad4 and tet4, and a quadratic pure-bending field for tri6 and tet10;
- convergence against the Timoshenko–Goodier cantilever (rate 1 for tri3/quad4 and 2 for tri6) and the Kirsch plate;
- a cross-check against **CalculiX**: the same 3D tet4 and tet10 (C3D10) meshes agree to < 1e-5 relative.

!!! warning "Stress singularities"
    Peak stresses at re-entrant corners and point supports do not converge as the mesh is refined. Read stresses away from singular points, or use fillets.
