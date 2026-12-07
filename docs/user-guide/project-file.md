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
  "analysis": {...},
  "optimization": {...}
}
```

| Key | Required | Description |
|---|---|---|
| `name` | no | run name (default: the file name) |
| `geometry` | yes | the part; see [Geometry and meshing](geometry-and-meshing.md) |
| `mesh` | no | meshing controls (ignored for `truss` and `frame`) |
| `material` | yes | isotropic material (elastic, thermal and plastic properties) |
| `boundary_conditions` | yes* | prescribed displacements (*not needed for heat conduction) |
| `loads` | yes* | forces, tractions or pressures (*not needed for modal analysis, heat conduction and frequency optimization) |
| `load_cases` | no | several load cases instead of `loads` (topology optimization only) |
| `analysis` | no | `{"type": "static"}` (default), `"modal"`, `"buckling"`, or one of the analyses of [Heat, dynamics and nonlinear analysis](physics.md) |
| `thermal` | no* | temperatures and heat loads (*required by the heat and thermal-stress analyses) |
| `solver` | no | `{"method": "direct" \| "amg" \| "petsc" \| "cg" \| "auto"}` for static analyses |
| `optimization` | no | without it, OSOP runs the analysis only |

## `mesh`

| Key | Default | Description |
|---|---|---|
| `h` | 1.0 | global target element size |
| `quad` | false | quadrilaterals (quad4) instead of triangles in 2D; hexahedra (hex8) instead of tetrahedra in 3D |
| `refine` | – | list of local refinements `{"near": SET, "size": s, "dist": d, "dist_min": d0}`. The size is `s` within `dist_min` of the boundary `SET` and grows to `h` at distance `dist`. |
| `h_min` | – | lower bound on the element size |
| `order` | 1 | 1: linear elements (tri3, quad4, tet4, hex8). 2: quadratic elements (tri6, tet10; with `quad`: quad8, hex20), with mid-nodes placed on the curved CAD boundary. |
| `serendipity` | true | with `quad` and `order` 2: true gives quad8/hex20, false gives the 9-node quad9 (2D only) |
| `adaptive` | – | analysis only: error-driven adaptive refinement `{"target_rel_error": 0.02, "max_cycles": 6, "h_min": ..., "h_max": ...}` (2D and 3D, linear elements); see [Adaptive mesh refinement](adaptive.md) |

## `material`

| Key | Default | Description |
|---|---|---|
| `E` | required | Young's modulus |
| `nu` | required | Poisson's ratio |
| `rho` | 0 | density: truss and frame weight; mass for modal analysis and frequency optimization (required there) |
| `thickness` | 1 | 2D: plate thickness. Truss: default bar area. |
| `plane` | `"stress"` | 2D: `"stress"` or `"strain"` |
| `name` | `"material"` | label |
| `k`, `cp`, `alpha` | 0 | thermal conductivity, specific heat capacity, thermal expansion coefficient |
| `sigma_y`, `H` | 0 | yield stress and linear isotropic hardening modulus (J2 plasticity) |

## `boundary_conditions`

A list of entries of the form `{"set": "left", "components": [0, 1], "value": 0.0}`.

- `set`: a node set name, or a list of names.
- `components`: displacement components to fix (0 = x, 1 = y, 2 = z; for frames 2 is the rotation). Default: all.
- `value`: prescribed displacement. Default 0.

## `loads`

| Type | Fields | Meaning |
|---|---|---|
| `force` | `set`, `vector` | a **total** force vector, divided equally over the nodes of a node set |
| `traction` | `set`, `vector` | a traction (force per unit area, or per unit length × thickness in 2D), integrated over a boundary facet set |
| `pressure` | `set`, `value` | a pressure normal to a boundary facet set (positive into the body) |

For a `frame`, `force` loads are `[Fx, Fy]` or `[Fx, Fy, Mz]` per node of the set (not divided).

## `load_cases`

```json
"load_cases": [{"name": "up", "weight": 1.0, "loads": [...], "boundary_conditions": [...]}, ...]
```

| Key | Default | Description |
|---|---|---|
| `name` | `case_i` | label |
| `weight` | 1.0 | weight of the case compliance in the objective |
| `loads` | required | loads of this case (same format as `loads`) |
| `boundary_conditions` | top-level ones | supports of this case |

## `analysis`

| Key | Default | Description |
|---|---|---|
| `type` | `"static"` | `"static"`, `"modal"` (natural frequencies; needs `material.rho`), `"buckling"` (linear buckling load factors of the first load case), `"heat"`, `"transient_heat"`, `"thermal_stress"`, `"dynamic"`, `"harmonic"` or `"nonlinear"`. Analyses other than static are not combined with `optimization`. |
| `n_modes` | 6 (buckling: 4) | modal and buckling: number of modes |
| `dt`, `n_steps`, `save_every` | – | transient_heat, dynamic: time step, number of steps, output interval |
| `theta`, `T0` | 1, 0 | transient_heat: θ-method parameter, initial temperature |
| `T_ref` | 0 | thermal_stress: stress-free temperature |
| `amplitude` | step | dynamic: `{"type": "step" \| "ramp" \| "sine" \| "pulse", ...}` |
| `rayleigh` or `damping_ratio` + `damping_frequencies` | none | dynamic, harmonic: Rayleigh damping |
| `frequencies`, `loss_factor` | –, 0 | harmonic: list or `{"min", "max", "n"}` (Hz); structural loss factor |
| `model`, `n_steps`, `load_factors`, `max_iter`, `tol` | hyperelastic, 10 | nonlinear: `"hyperelastic"` or `"plastic"`; load stepping and Newton controls |

The `thermal` section and each analysis are described in [Heat, dynamics and nonlinear analysis](physics.md).

## `optimization`

`type` is one of `topology`, `shape_rbf`, `sizing` or `frame_sizing`.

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
| `objective` | `"compliance"` | `"compliance"`, `"stress"` (BESO, keys below) or `"frequency"` (SIMP, keys below) |
| `method` | `"simp"`; `"mma"` with `constraints` or a volume / buckling objective | `"simp"` (SIMP with Optimality Criteria), `"beso"` (soft-kill BESO, keys below; `"beso"` for the stress objective), or `"mma"` / `"gcmma"` / `"ipopt"` / `"slsqp"` (gradient-based with several constraints, keys below) |
| `projection` | false | Heaviside projection of the filtered densities, for crisp 0/1 designs (needs `filter: "density"`) |
| `beta`, `beta_max` | 1, 32 | initial and final projection sharpness |
| `beta_interval` | 40 | iterations between doublings of `beta` (continuation) |
| `eta` | 0.5 | projection threshold |
| `ctol` | 5e-4 | with projection at `beta_max`: converged when the compliance over the last 10 iterations varies by less than this |
| `passive_solid` / `passive_void` | [] | element set names that stay solid or void |
| `adaptive` | on | **adaptive mesh, on by default** (SIMP, frequency objective, `mma` / `gcmma` / `ipopt` / `slsqp`; triangles / tetrahedra). `false`: uniform mesh; `true` or `{cycles, iters_per_cycle, final_iters, h_min, h_max, ...}`: required / with options. BESO, `mesh.quad` and `mesh.order: 2` always use a uniform mesh. See [Adaptive mesh refinement](adaptive.md#adaptive-topology-optimization) |
| `preflight` | true | checks before the run: stress limit attainable, stress singularities, supports, run time and memory (see [Reliability](reliability.md)) |
| `retry` | 2 | automatic retries with fallbacks (coarser mesh, MMA, uniform mesh, GCMMA) after a failed or infeasible attempt; `0`: none |
| `export` | – | `true` or `{formats, iso, smooth, min_part, thickness, mesh_size, splines}`: write the design as STEP / STL (all topology methods); see [Exporting designs](export.md) |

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

With `"objective": "stress"` (BESO), the BESO keys plus:

| Key | Default | Description |
|---|---|---|
| `stress_weight` | 0.5 | weight \(w\) of the p-norm stress in \(J = (1-w)c/c_0 + wP/P_0\) (0: compliance BESO) |
| `pnorm` | 8 | p-norm exponent |
| `q` | 0.5 | stress relaxation exponent |

With `"objective": "frequency"` (SIMP, maximum fundamental eigenfrequency):

| Key | Default | Description |
|---|---|---|
| `volfrac`, `penal`, `rmin` | 0.5, 3, 1.5 | as for SIMP |
| `move` | 0.05 | OC move limit |
| `eta_oc` | 0.3 | damping exponent of the OC update |
| `max_iter` | 300 | maximum iterations |
| `tol`, `ftol` | 5e-3, 1e-4 | converged when the density change < `tol`, or the relative change of \(\omega_1\) over 10 iterations < `ftol` |
| `n_modes` | 4 | eigenpairs computed per iteration |
| `mode_tol` | 0.02 | relative gap below which eigenvalues are treated as repeated |
| `aggregate` | 0 | > 0: maximize a smooth p-mean of the computed eigenvalues with this exponent instead of \(\lambda_1\) |
| `drop_tol` | 0.2 | a step that lowers \(\omega_1\) by more than this fraction of the best design of the current projection phase is rejected |
| `projection`, `beta`, `beta_max`, `beta_interval`, `eta` | false, 1, 16, 50, 0.5 | Heaviside projection |
| `point_masses` | [] | non-structural masses `{"set": NAME, "mass": m}` (shared by the nodes of the set) or `{"at": [x, y], "mass": m}` (nearest node) |
| `passive_solid` / `passive_void` | [] | element set names |

With `"method": "mma"`, `"gcmma"`, `"ipopt"` or `"slsqp"`:

| Key | Default | Description |
|---|---|---|
| `objective` | `"compliance"` | `"compliance"`, `"volume"`, `"stress"`, `"frequency"` or `"buckling"` |
| `constraints` | – | list of `{"type": "volume" \| "compliance" \| "stress" \| "frequency" \| "buckling", "limit": L}`; add `"equality": true` for an equality (default for the volume constraint of the frequency objective) |
| `volfrac` | – | shortcut for `{"type": "volume", "limit": volfrac}` |
| `penal`, `rmin` | 3, 1.5 | SIMP penalty and density filter radius |
| `projection`, `beta`, `beta_max`, `eta` | false, 1, 8, 0.5 | Heaviside projection; `beta` doubles every outer loop up to `beta_max` |
| `pnorm`, `q` | 8, 0.5 | stress aggregation and relaxation exponents |
| `n_modes` | 4 | eigenvalues (load factors) used by frequency and buckling responses |
| `outer`, `inner_iter` | 5, 100 (volume objective: 8, 60; frequency: 20, 30) | outer loops and optimizer iterations per loop |
| `move` | none (volume objective: 0.2; frequency: 0.1) | move limit on the densities per outer loop |
| `tol`, `outer_tol` | 1e-5, 1e-3 | optimizer tolerance (IPOPT, SLSQP; an MMA loop ends when no density changes by more than 1e-3); mean density change between outer loops for convergence |
| `scale` | 1 | extra factor on the automatically scaled functions |
| `x0` | volume limit, else 0.5 | initial uniform density |
| `hessian` | `"lbfgs"` | `"lbfgs"` (limited-memory quasi-Newton) or `"exact"` (IPOPT only; compliance and volume responses only; dense, slow on large meshes) |
| `fallback` | `"mma"` | IPOPT only: `"mma"`, `"gcmma"` or `null`. If IPOPT fails in an outer loop (restoration failure, error), the loop is repeated with this method, which also runs the remaining loops; `null` stops with the error instead |
| `adaptive` | on | adaptive remeshing between optimizer runs, as for SIMP (`false` for a uniform mesh) |
| `passive_solid` / `passive_void`, `point_masses` | | as above |

Results: `objective_value`, `constraints` (value, limit, satisfied), `feasible`, `volume_fraction`, `compliance`, `max_von_mises`, `frequencies`, `load_factors`, `solver_messages`, `history`.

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
| `gradient` | `"adjoint"` | `"adjoint"` (one FE solve per iteration) or `"fd"` (finite differences) |

### `sizing` (trusses only)

| Key | Default | Description |
|---|---|---|
| `stress_limit` | required | allowed absolute stress |
| `disp_limit` | – | allowed absolute nodal displacement |
| `A_min`, `A_max` | 0.1, 100 | area bounds |

### `frame_sizing` (frames only)

| Key | Default | Description |
|---|---|---|
| `stress_limit` | required | allowed absolute extreme-fibre stress |
| `disp_limit` | – | allowed absolute nodal translation |
| `s_min`, `s_max` | 1, 100 | section-size bounds (rectangle height or circle diameter) |
| `max_iter` | 200 | SLSQP iterations |

## Outputs

`osop run project.json -o OUTDIR` writes:

| File | Content |
|---|---|
| `project.json` | a copy of the input |
| `results.json` | summary, results, iteration history, log, and the provenance record |
| `results.vtu` | mesh with displacement, stress or density (open in ParaView) |
| `mode_k.vtu` | modal analysis: mode shapes |
| `buckling_mode_1.png` | buckling analysis (2D): first buckling mode |
| `design.step`, `design_2d.step`, `design.stl` | topology optimization with `export`: the design as CAD and printable geometry |
| `von_mises.png`, `design.png`, `final_mesh.png`, `shape.png`, `mode_1.png`, `frame.png` | plots (2D only; which ones depends on the run type) |
