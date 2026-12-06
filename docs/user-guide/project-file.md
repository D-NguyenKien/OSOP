# Project file reference

A project file is a JSON document that fully describes one run. You can run it with `osop run`, check it with `osop validate`, or send it to the MCP tool `run_project`. Ready-made examples are in `examples/`.

```json
{
  "name": "...",
  "geometry": {...},
  "mesh": {...},
  "material": {...},
  "boundary_conditions": [...],
  "loads": [...],
  "optimization": {...}
}
```

| Key | Required | Description |
|---|---|---|
| `name` | no | run name (default: the file name) |
| `geometry` | yes | the part; see [Geometry and meshing](geometry-and-meshing.md) |
| `mesh` | no | meshing controls (ignored for `truss`) |
| `material` | yes | linear elastic isotropic material |
| `boundary_conditions` | yes | prescribed displacements |
| `loads` | yes | forces or tractions |
| `optimization` | no | without it, OSOP runs a linear static analysis |

## `mesh`

| Key | Default | Description |
|---|---|---|
| `h` | 1.0 | global target element size |
| `quad` | false | 2D only: quadrilateral elements (quad4) instead of triangles (tri3) |
| `refine` | – | list of local refinements `{"near": SET, "size": s, "dist": d, "dist_min": d0}`. The size is `s` within `dist_min` of the boundary `SET` and grows to `h` at distance `dist`. |
| `h_min` | – | lower bound on the element size |
| `order` | 1 | 1: linear elements (tri3, quad4, tet4). 2: quadratic elements (tri6, tet10), with mid-nodes placed on the curved CAD boundary. Not combined with `quad`. |
| `adaptive` | – | analysis only: error-driven adaptive refinement `{"target_rel_error": 0.02, "max_cycles": 6, "h_min": ..., "h_max": ...}` (2D and 3D, linear elements); see [Adaptive mesh refinement](adaptive.md) |

## `material`

| Key | Default | Description |
|---|---|---|
| `E` | required | Young's modulus |
| `nu` | required | Poisson's ratio |
| `rho` | 0 | density (used for the truss weight) |
| `thickness` | 1 | 2D: plate thickness. Truss: default bar area. |
| `plane` | `"stress"` | 2D: `"stress"` or `"strain"` |
| `name` | `"material"` | label |

## `boundary_conditions`

A list of entries of the form `{"set": "left", "components": [0, 1], "value": 0.0}`.

- `set`: a node set name, or a list of names.
- `components`: displacement components to fix (0 = x, 1 = y, 2 = z). Default: all.
- `value`: prescribed displacement. Default 0.

## `loads`

| Type | Fields | Meaning |
|---|---|---|
| `force` | `set`, `vector` | a **total** force vector, divided equally over the nodes of a node set |
| `traction` | `set`, `vector` | a traction (force per unit area, or per unit length × thickness in 2D), integrated over a boundary facet set |

## `optimization`

`type` is one of `topology`, `shape_rbf` or `sizing`.

### `topology` (SIMP)

| Key | Default | Description |
|---|---|---|
| `volfrac` | 0.5 | allowed volume fraction |
| `penal` | 3.0 | SIMP penalty exponent |
| `rmin` | 1.5 | filter radius (length units) |
| `move` | 0.2 | OC move limit |
| `max_iter` | 100 | maximum iterations |
| `tol` | 0.01 | convergence tolerance (maximum density change) |
| `filter` | `"density"` | `"density"` or `"sensitivity"` |
| `method` | `"simp"` | `"simp"` (SIMP with Optimality Criteria) or `"beso"` (soft-kill BESO, keys below) |
| `projection` | false | Heaviside projection of the filtered densities, for crisp 0/1 designs (needs `filter: "density"`) |
| `beta`, `beta_max` | 1, 32 | initial and final projection sharpness |
| `beta_interval` | 40 | iterations between doublings of `beta` (continuation) |
| `eta` | 0.5 | projection threshold |
| `ctol` | 5e-4 | with projection at `beta_max`: converged when the compliance over the last 10 iterations varies by less than this |
| `passive_solid` / `passive_void` | [] | element set names that stay solid or void |
| `adaptive` | – | turns on adaptive remeshing (SIMP only); see [Adaptive mesh refinement](adaptive.md) |

With `"method": "beso"` the keys are:

| Key | Default | Description |
|---|---|---|
| `volfrac` | 0.5 | final volume fraction |
| `er` | 0.02 | evolutionary ratio: volume change per iteration |
| `ar_max` | 0.05 | maximum volume added per iteration (fraction of the total) |
| `rmin` | 1.5 | filter radius of the sensitivity numbers (length units) |
| `penal` | 3.0 | penalty of the soft-kill material model |
| `xmin` | 1e-3 | design value of void elements |
| `tau` | 1e-3 | convergence tolerance on the compliance history |
| `max_iter` | 300 | maximum iterations |
| `passive_solid` / `passive_void` | [] | element set names that stay solid or void |

### `shape_rbf`

| Key | Default | Description |
|---|---|---|
| `hole` | `"hole"` | node set of the moving boundary |
| `fixed_sets` | `["right", "top"]` | boundaries that must not move |
| `slide_x0`, `slide_y0` | `"left"`, `"bottom"` | symmetry edges (x = 0 and y = 0), or `null` |
| `center` | [0, 0] | centre of the polar parametrisation |
| `n_ctrl` | 6 | number of control points |
| `p_norm` | 16 | exponent of the p-norm stress objective |
| `max_iter` | 60 | SLSQP iterations |

### `sizing` (trusses only)

| Key | Default | Description |
|---|---|---|
| `stress_limit` | required | allowed absolute stress |
| `disp_limit` | – | allowed absolute nodal displacement |
| `A_min`, `A_max` | 0.1, 100 | area bounds |

## Outputs

`osop run project.json -o OUTDIR` writes:

| File | Content |
|---|---|
| `project.json` | a copy of the input |
| `results.json` | summary, results, iteration history, log, and the provenance record |
| `results.vtu` | mesh with displacement, stress or density (open in ParaView) |
| `von_mises.png`, `design.png`, `final_mesh.png`, `shape.png` | plots (2D only; which ones depends on the run type) |
