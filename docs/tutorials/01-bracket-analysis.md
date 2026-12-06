# Tutorial 1 – FEM analysis of a bracket

**You will learn:** how a project file describes a model, how to check it, run it and read the results.

## The problem

An aluminium bracket, 120 × 60 mm and 8 mm thick, has two bolt holes on the left and a load hole on the right. The bolt holes are fixed, and a 1 kN load pulls the load hole downward.

![bracket mesh](../figures/cad_mesh_2d.png)

## 1. The project file

Create `bracket.json`. It has the same content as `examples/bracket_fem.json`:

```json
{
  "name": "bracket_fem",
  "geometry": {"type": "bracket", "L": 120, "H": 60, "r_hole": 5, "edge": 12, "ring": 4},
  "mesh": {"h": 2.0, "refine": [{"near": "bolt1", "size": 0.5, "dist": 8},
                                {"near": "bolt2", "size": 0.5, "dist": 8},
                                {"near": "load",  "size": 0.5, "dist": 8}]},
  "material": {"E": 70000, "nu": 0.33, "thickness": 8.0},
  "boundary_conditions": [{"set": ["bolt1", "bolt2"], "components": [0, 1]}],
  "loads": [{"type": "force", "set": "load", "vector": [0, -1000]}]
}
```

What each section does:

| Section | Meaning |
|---|---|
| `geometry` | a built-in parametric part. Its named boundaries are `bolt1`, `bolt2`, `load` and `outer` ([all geometry types](../user-guide/geometry-and-meshing.md)). |
| `mesh` | global element size `h = 2` mm, refined to 0.5 mm within 8 mm of each hole |
| `material` | E = 70 000 MPa, ν = 0.33, plate thickness 8 mm (2D plane stress) |
| `boundary_conditions` | both displacement components (0 = x, 1 = y) are fixed on the two bolt holes |
| `loads` | a total force of (0, −1000) N spread over the nodes of the load hole |

!!! note "Units"
    OSOP has no built-in units. Use one consistent system. Here it is N, mm and MPa, so displacements come out in mm and stresses in MPa.

## 2. Validate before running

```bash
osop validate bracket.json
```

`validate` builds the geometry and mesh without solving. It reports the mesh size and any name that does not exist, such as a misspelled boundary set.

## 3. Run

```bash
osop run bracket.json -o results/bracket
```

The command prints a short summary: compliance, maximum displacement, maximum von Mises stress, and solver statistics.

## 4. Read the results

Open `results/bracket/results.vtu` in ParaView to inspect displacement and stress, or read the JSON from Python:

```python
import json, subprocess
subprocess.run(["osop", "run", "examples/bracket_fem.json", "-o", "results/bracket", "-q"], check=True)

summary = json.load(open("results/bracket/results.json"))
r = summary["results"]
print("DOF:", summary["mesh"]["n_dofs"])
print("max displacement [mm]:", round(r["max_displacement"], 4))
print("max von Mises [MPa]:", round(r["max_von_mises"], 1))
print("OSOP version:", summary["provenance"]["osop_version"])
```

`results.json` also stores a `provenance` record: the OSOP, Python, NumPy, SciPy and Gmsh versions, the full input, and timings. A run can therefore be repeated exactly.

## 5. Try it yourself

- Change `"h": 2.0` to `1.0` and compare the maximum stress. Stresses near holes converge as the mesh is refined.
- Replace the force with a traction on the load hole: `{"type": "traction", "set": "load", "vector": [0, -5]}`. This applies 5 MPa on the hole surface.
- Run the 3D version: `osop run examples/bracket3d_fem.json`.
- Use quadratic elements: add `"order": 2` to `mesh`. Tri6 elements follow the curved holes, and stresses are accurate on a much coarser mesh. The 3D version is `examples/bracket3d_quadratic.json` (tet10).

Next: [Tutorial 2 – Topology optimization](02-topology-optimization.md).
