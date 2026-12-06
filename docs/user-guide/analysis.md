# Finite element analysis

OSOP solves linear elastostatics, \(K u = F\), with displacement-based elements and vectorized assembly.

## Elements and integration

| Element | Integration | Notes |
|---|---|---|
| `tri3` | 1 point | constant strain |
| `quad4` | 2 × 2 Gauss | bilinear |
| `tet4` | 1 point | constant strain. Stiff in bending, so use a finer mesh through the thickness. |
| `bar2` | exact | axial truss bar; the area comes from `thickness` or the design variables |

2D elements use plane stress (default) or plane strain (`"plane": "strain"`) with thickness `t`.

## Boundary conditions and loads

- **Dirichlet** conditions are applied by elimination. Non-zero prescribed values are supported, and **reactions** are returned.
- A **force** load is a total force divided equally over the nodes of a set.
- A **traction** load is integrated over boundary facets with Gauss quadrature, so it is consistent on graded meshes.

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

## Verification

Element and solver correctness is checked by the [Benchmark Hub](../benchmarks.md):
- the patch test is exact to 1e-8;
- convergence against the Timoshenko–Goodier cantilever and the Kirsch plate;
- a cross-check against **CalculiX**: the same 3D mesh agrees to < 1e-5 relative.

!!! warning "Stress singularities"
    Peak stresses at re-entrant corners and point supports do not converge as the mesh is refined. Read stresses away from singular points, or use fillets.
