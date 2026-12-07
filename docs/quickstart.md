# Quick start

This page runs OSOP once from the command line and once from Python. It assumes OSOP is [installed](installation.md) and that you are in the repository folder.

## From the command line

Run the example analysis of an automotive bracket:

```bash
osop run examples/bracket_fem.json -o results/bracket
```

OSOP meshes the bracket, fixes the two bolt holes, applies 1 kN downward on the load hole, solves, and writes:

```
results/bracket/
├── project.json      # the exact input of this run
├── results.json      # results, log and provenance
├── results.vtu       # displacement and stress fields (open in ParaView)
└── von_mises.png     # stress plot
```

![von Mises stress](figures/fem_bracket_vonmises.png)

Now optimize the same bracket. This run uses topology optimization with adaptive mesh refinement and takes about 45 seconds:

```bash
osop run examples/bracket_topology_adaptive.json -o results/bracket_topo
```

The optimized layout is in `results/bracket_topo/design.png`, and the adapted mesh is in `final_mesh.png`.

Topology optimization uses an adaptive mesh **by default**; the run log shows `adaptive mesh: ON`. For a uniform mesh, add `"adaptive": false` to `optimization`, or run `osop run <project> --no-adaptive`.

Other ready-made projects are in `examples/`:

| File | What it does |
|---|---|
| `bracket_fem.json` | 2D static analysis |
| `bracket3d_fem.json` | 3D static analysis (tetrahedra) |
| `bracket_topology_uniform.json` | topology optimization on a fixed mesh (`"adaptive": false`) |
| `lbracket3d_adaptive.json` | 3D topology optimization on the default adaptive mesh, exported to STEP/STL (about 4 minutes) |
| `bracket_topology_adaptive.json` | topology optimization with adaptive mesh refinement, design exported to STEP/STL |
| `hole_shape_rbf.json` | RBF shape optimization of a hole |
| `truss10_sizing.json` | minimum-weight sizing of a 10-bar truss |

## From Python

```python
import numpy as np
from osop import mesh
from osop.model import Material, LoadCase, DirichletBC, NodalLoad
from osop.fem import solve, element_stress, von_mises

m = mesh.generate({"type": "bracket"}, h=3.0)       # geometry + mesh
mat = Material(E=70e3, nu=0.33, thickness=8.0)       # aluminium, MPa and mm
fixed = np.concatenate([m.node_sets["bolt1"], m.node_sets["bolt2"]])
lc = LoadCase(bcs=[DirichletBC(fixed, (0, 1))],
              loads=[NodalLoad(m.node_sets["load"], np.array([0.0, -1000.0]))])

res = solve(m, mat, lc)
vm = von_mises(element_stress(m, mat, res.u))
print(f"{m.n_dofs} DOF, compliance {res.compliance:.3f} N·mm, max von Mises {vm.max():.1f} MPa")
```

## Next steps

- [Tutorial 1](tutorials/01-bracket-analysis.md) explains each part of a project file.
- [Command-line interface](user-guide/cli.md) lists every command.
