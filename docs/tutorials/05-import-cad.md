# Tutorial 5 – Importing your own CAD

**You will learn:** how to analyse a part drawn in another CAD program (FreeCAD, SolidWorks, CATIA, …) by importing a STEP file and naming its faces.

## 1. Get a STEP file

Export your part as STEP (`.step` / `.stp`), IGES or BREP. To follow along without a CAD program, let OSOP export its own 3D bracket:

```bash
osop cad '{"type": "bracket3d"}' -o bracket.step
```

This bracket is 120 × 60 × 8 mm, with holes of radius 5 mm at (12, 12), (12, 48) and (108, 30).

## 2. Name the faces you need

An imported file has no names. Boundary conditions and loads need named groups, and OSOP selects them with **bounding boxes**: every face that lies completely inside the box `[xmin, ymin, zmin, xmax, ymax, zmax]` joins the group.

```json
{
  "name": "my_part",
  "geometry": {
    "type": "cad_file",
    "path": "bracket.step",
    "groups": {
      "bolt1": {"bbox": [7, 7, 0, 17, 17, 8]},
      "bolt2": {"bbox": [7, 43, 0, 17, 53, 8]},
      "load":  {"bbox": [103, 25, 0, 113, 35, 8]}
    }
  },
  "mesh": {"h": 4.0},
  "material": {"E": 70000, "nu": 0.33},
  "boundary_conditions": [{"set": ["bolt1", "bolt2"], "components": [0, 1, 2]}],
  "loads": [{"type": "traction", "set": "load", "vector": [0, -2.0, 0]}]
}
```

!!! tip "Choosing boxes"
    Make each box just large enough to contain the face. A box around a hole selects the cylindrical hole surface but not the large top and bottom faces, because those extend outside the box. `"tol"` can widen a box slightly: `{"bbox": [...], "tol": 0.01}`.

## 3. Check and run

```python
import json, subprocess

subprocess.run(["osop", "cad", '{"type": "bracket3d"}', "-o", "bracket.step"], check=True)
project = {
    "name": "my_part",
    "geometry": {"type": "cad_file", "path": "bracket.step",
                 "groups": {"bolt1": {"bbox": [7, 7, 0, 17, 17, 8]},
                            "bolt2": {"bbox": [7, 43, 0, 17, 53, 8]},
                            "load": {"bbox": [103, 25, 0, 113, 35, 8]}}},
    "mesh": {"h": 4.0},
    "material": {"E": 70000, "nu": 0.33},
    "boundary_conditions": [{"set": ["bolt1", "bolt2"], "components": [0, 1, 2]}],
    "loads": [{"type": "traction", "set": "load", "vector": [0, -2.0, 0]}],
}
json.dump(project, open("my_part.json", "w"), indent=2)

from osop.workflow import validate_project, run_project
check = validate_project(project)
print(check["valid"], check["mesh"]["etype"], check["mesh"]["n_dofs"], "DOF")
print("named sets:", check["mesh"]["node_sets"])

summary = run_project(project, "results/my_part", verbose=False)
print("max von Mises [MPa]:", round(summary["results"]["max_von_mises"], 2))
```

`validate_project` lists the node count of every named set. If a set is missing or empty, adjust its bounding box.

## Notes

- 2D parts: export a planar face (a surface) and give 2D boxes with z = 0. OSOP then meshes with triangles (or quads with `"quad": true`) and uses `material.thickness`.
- Groups can also be added to the built-in geometries, to name extra edges or faces.
- Large parts: start with a coarse `h`, check the results, then refine.
