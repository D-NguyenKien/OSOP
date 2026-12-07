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
| `plate_with_hole_3d` | `W`, `H`, `R`, `T`=1 (quarter plate, cylindrical hole) | `hole`, `left`, `bottom`, `right`, `top`, `front` (z = 0), `back` (z = T) | `domain` |
| `cad_file` | `path`, `groups` | from `groups` | `domain` |
| `stl_file` | `path` (closed STL surface, e.g. an exported design), `angle` (optional: split at sharp edges) | – (one surface; with `angle`, patches for `groups`) | `domain` (internal cavities kept) |
| `l_bracket` | `L` (outer size), `a` (arm width), `pad`=0 (square load pad at the tip of the horizontal arm) | `top`, `right`, `left`, `bottom`, `inner_h`, `inner_v`, `load` (pad > 0) | `domain`; `pad`, `design` (pad > 0) |
| `l_bracket_3d` | as `l_bracket`, plus `T`=10 (extruded in z) | as `l_bracket`, plus `front` (z = 0), `back` (z = T) | `domain`; `pad`, `design` (pad > 0) |
| `truss` | `nodes`, `bars`, `node_sets` | from `node_sets` | – |
| `frame` | `nodes`, `members`, `node_sets`, `section`, `sizes` | from `node_sets` | – |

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
| `tet4` | 3D geometries (default) |
| `tri6` | 2D with `"order": 2` (quadratic triangle) |
| `tet10` | 3D with `"order": 2` (quadratic tetrahedron) |
| `hex8` | 3D with `"quad": true` (all-hexahedral mesh: each tetrahedron is split into four hexahedra) |
| `quad8`, `hex20` | `"quad": true, "order": 2` (serendipity quadrilateral / brick) |
| `quad9` | 2D with `"quad": true, "order": 2, "serendipity": false` (Lagrange quadrilateral) |
| `bar2` | `truss` |
| `beam2` | `frame` |

### Quadratic elements

`"order": 2` asks Gmsh for second-order elements:
- the mid-edge nodes are placed **on the CAD geometry**, so holes and fillets are represented by curved edges;
- Gmsh's high-order optimizer then untangles any element that the curved edges would fold.

Quadratic elements are far more accurate per DOF in bending and around stress concentrations. On the 3D cantilever benchmark, tet10 on the coarsest mesh has a 0.9% error, while tet4 on a mesh with about 6× more DOF still has 5.6%.

Node ordering follows VTK and CalculiX (CPS6, CPS8, C3D8, C3D10, C3D20), so `results.vtu` opens directly in ParaView and the CalculiX cross-check works unchanged.

### Hexahedral meshes

For general 3D geometry, Gmsh builds an all-hexahedral mesh by splitting every tetrahedron into four hexahedra; OSOP enlarges the internal tetrahedron size so that the hexahedron edges are about `h`. These hexahedra are valid but less regular than a structured grid. For prismatic domains, `osop.mesh.structured_hex(nx, ny, nz, L, H, W)` gives a structured hex8 grid with node and facet sets `left/right` (x), `bottom/top` (y) and `back/front` (z).

`osop.mesh.quadratic(mesh, serendipity=True)` converts a linear mesh with straight edges into a quadratic one: tri3 → tri6, tet4 → tet10, quad4 → quad8 (or quad9 with `serendipity=False`) and hex8 → hex20. Facet and node sets receive their mid-nodes.

Adaptive refinement uses triangle or tetrahedron meshes.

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
