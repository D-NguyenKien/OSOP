# Python API

Everything the CLI does is also available from Python. The API has four layers.

| Layer | Modules | Use it to |
|---|---|---|
| Workflow | `osop.workflow` | run or validate a project dictionary in one call |
| Model and mesh | `osop.model`, `osop.mesh`, `osop.geometry` | build meshes, materials, BCs and loads |
| Solvers | `osop.fem`, `osop.opt.*`, `osop.amr.*` | analysis, optimization, adaptivity |
| I/O and plots | `osop.io`, `osop.viz` | VTU/JSON output, CalculiX, matplotlib plots |

## Workflow layer

```python
from osop.workflow import load_project, validate_project, run_project

project = load_project("examples/bracket_fem.json")
report = validate_project(project)         # {"valid", "errors", "warnings", "mesh"}
if report["valid"]:
    summary = run_project(project, "results/bracket", verbose=False)
```

## Building a model by hand

```python
import numpy as np
from osop import mesh
from osop.model import Material, LoadCase, DirichletBC, NodalLoad, TractionLoad
from osop.fem import solve, element_stress, von_mises

m = mesh.generate({"type": "rectangle", "L": 100, "H": 20}, h=2.0, quad=True)
mat = Material(E=210e3, nu=0.3, thickness=5.0)
lc = LoadCase(
    bcs=[DirichletBC(m.node_sets["left"], (0, 1))],
    loads=[TractionLoad(m.facet_sets["right"], np.array([0.0, -10.0]))],
)
res = solve(m, mat, lc)
print(res.compliance, von_mises(element_stress(m, mat, res.u)).max())
```

### The `Mesh` object

| Attribute | Description |
|---|---|
| `nodes` | (n_nodes, dim) coordinates |
| `elements` | (n_elements, nodes per element) connectivity |
| `etype` | `"tri3"`, `"quad4"`, `"tet4"` or `"bar2"` |
| `node_sets` | dict name → node indices |
| `facet_sets` | dict name → boundary facets (node index tuples) |
| `element_sets` | dict name → element indices |
| `dim`, `n_nodes`, `n_elements`, `n_dofs` | sizes |
| `centroids()`, `measures()`, `element_size()` | geometric helpers |
| `nodes_where(predicate)` | node indices whose coordinates satisfy a predicate |

Meshes can also be built directly, for example `Mesh(nodes, elements, "tri3")`, or with `mesh.structured_quad(nx, ny, L, H)` and `mesh.structured_tri(nx, ny, L, H)`.

### Boundary conditions with functions

`DirichletBC.value` and `TractionLoad.traction` can be functions of the coordinates. This is how the benchmarks impose exact analytical fields:

```python
DirichletBC(nodes, (0, 1), value=lambda X: np.column_stack([1e-3 * X[:, 0], 0 * X[:, 0]]))
```

## Plots and files

```python
from osop import viz, io
viz.save(viz.plot_mesh(m), "mesh.png")
viz.save(viz.plot_field(m, nodal_values, deformed=res.displacement, scale=100), "field.png")
io.write_vtu("out.vtu", m, point_data={"u": res.displacement}, cell_data={"vm": vm})
```

## CalculiX cross-check

If `ccx` is installed, `osop.io.run_ccx(mesh, material, F, fixed, values)` solves the same discrete problem with CalculiX and returns its displacement vector (`io.ccx_available()` checks for it).

The full list of classes and functions is in the [API reference](../reference/model.md).
