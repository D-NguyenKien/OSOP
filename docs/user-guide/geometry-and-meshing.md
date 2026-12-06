# Geometry and meshing

OSOP builds geometry with the Gmsh OpenCASCADE kernel and meshes it with Gmsh. Every geometry has **named boundaries** (node and facet sets) and **named regions** (element sets). Boundary conditions, loads, refinement and passive regions refer to these names.

## Built-in geometries

| `type` | Parameters | Boundaries | Regions |
|---|---|---|---|
| `rectangle` | `L`, `H` | `left`, `right`, `bottom`, `top` | `domain` |
| `plate_with_hole` | `W`, `H`, `R`, `quarter` (default true) | `hole`, `left`, `bottom`, `right`, `top` | `domain` |
| `bracket` | `L`=120, `H`=60, `r_hole`=5, `edge`=12, `ring`=4 | `bolt1`, `bolt2`, `load`, `outer` | `design`, `rings` |
| `box` | `L`, `W`, `H` | `xmin`, `xmax`, `ymin`, `ymax`, `zmin`, `zmax` | `domain` |
| `bracket3d` | as `bracket`, plus `T`=8 | `bolt1`, `bolt2`, `load` | `domain` |
| `cad_file` | `path`, `groups` | from `groups` | `domain` |
| `truss` | `nodes`, `bars`, `node_sets` | from `node_sets` | – |

The quarter `plate_with_hole` puts the hole centre at the origin, so `left` and `bottom` are symmetry edges.

## Named groups with bounding boxes

Any geometry, not only `cad_file`, can take extra groups:

```json
"groups": {"clamp": {"bbox": [0, 0, 0, 0, 60, 0], "tol": 1e-3}}
```

An entity of the boundary dimension (edges in 2D, faces in 3D) joins the group when its bounding box lies inside `[xmin, ymin, zmin, xmax, ymax, zmax]`, enlarged by `tol`.

## Element types

| Element | When |
|---|---|
| `tri3` | 2D (default) |
| `quad4` | 2D with `"quad": true` (recombined, all quadrilaterals) |
| `tet4` | 3D geometries |
| `bar2` | `truss` |

## Mesh size control

```json
"mesh": {"h": 4.0, "h_min": 0.5,
         "refine": [{"near": "hole", "size": 0.5, "dist": 10, "dist_min": 1}]}
```

From Python, `osop.mesh.generate(spec, h, quad=..., refine=..., size_field=(background_mesh, node_sizes))` accepts a size field given at the nodes of an existing mesh. The adaptive loops use this.

## Command line

```bash
osop mesh '{"type": "plate_with_hole", "W": 10, "H": 10, "R": 1}' -s 0.5 -o plate.png  # picture
osop mesh '{"type": "box", "L": 100, "W": 10, "H": 10}' -s 2 -o box.vtu          # VTU for ParaView
osop cad '{"type": "bracket3d", "T": 10}' -o bracket.step                          # STEP export
```

![2D mesh](../figures/cad_mesh_2d.png)
![3D mesh](../figures/cad_mesh_3d.png)
