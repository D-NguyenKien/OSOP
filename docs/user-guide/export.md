# Exporting designs (STEP, STL)

A topology optimization result is a density per element. OSOP turns it into geometry that CAD systems and 3D printers read:

| File | Content | Use |
|---|---|---|
| `design.step` | 2D: the design extruded to the thickness, as a solid with B-spline edges. 3D: a faceted solid, one planar face per triangle | CAD (FreeCAD, other STEP readers), further design work |
| `design_2d.step` | 2D only: the planar face of the design | 2D CAD, re-analysis in OSOP (`cad_file` geometry) |
| `design.stl` | closed, consistently oriented triangle surface (binary) | 3D printing (slicers), re-meshing (`stl_file` geometry) |

## What the STEP file contains

`design.step` is a text file in the ISO 10303-21 format (AP214, millimetres) with **one solid**, not a finite element mesh. CAD systems (FreeCAD, SolidWorks, CATIA, Fusion 360, …) open it directly.

![Exported STEP files read back](../figures/step_files.png)

| | 2D design (left: `bracket_topology_adaptive`) | 3D design (right: `lbracket3d_adaptive`) |
|---|---|---|
| Shape | the design extruded to the thickness | the iso-surface of the density design |
| Edges and faces | B-spline curves along the optimized boundary, straight lines on the domain boundary; planar and ruled faces | planar triangles (`FACETED_BREP`), the same surface as `design.stl` |
| In CAD | an ordinary solid: holes, fillets, cuts and dimensions can be added | opens, measures and meshes; feature-based editing needs re-modelling on top of it |
| For 3D printing | use `design.stl` | use `design.stl` |

The figure is made by `python examples/make_step_figure.py` from the two example runs.

## In a project file

Add `export` to a topology optimization:

```json
"optimization": {"type": "topology", "volfrac": 0.4, "rmin": 3.0, "projection": true,
                 "export": true}
```

or with options:

```json
"export": {"formats": ["step", "stl"], "iso": "volume", "smooth": 10, "min_part": 0.01, "thickness": 8.0}
```

| Key | Default | Description |
|---|---|---|
| `formats` | `["step", "stl"]` | files to write |
| `iso` | `"volume"` | density threshold of the solid region: a number in (0, 1), or `"volume"` for the threshold that keeps the volume of the density design |
| `smooth` | 10 | smoothing passes of the boundary |
| `min_part` | 0.01 | pieces smaller than this fraction of the total area or volume are removed |
| `thickness` | `material.thickness` | 2D: extrusion thickness of the solid |
| `mesh_size` | element size | 2D: triangle size of the STL |
| `splines` | true | 2D: B-spline iso-lines (false: straight segments) |

The files are written to the result folder, and `results.json` gets an `export` entry: files, exported area or volume, volume fraction, threshold, number of parts and holes, and whether the STL surface is closed and consistently oriented. Export works with every topology method (SIMP, BESO, frequency, stress, IPOPT) and with adaptive meshes.

## From a finished run

```bash
osop export results/bracket_topology_heaviside               # design.step, design_2d.step, design.stl
osop export results/run1 -f stl --iso 0.5 --smooth 20 -o part  # part.stl
```

`osop export` reads `results.vtu` (the `density` field) and, for 2D, takes the thickness from the `project.json` in the same folder.

## In Python

```python
from osop.export import ExportOptions, export_design
r = export_design(mesh, result.xphys, "out/design", ExportOptions(formats=("step", "stl")), thickness=8.0)
print(r.files, r.volume_fraction, r.watertight)
```

## How it works

1. **Nodal densities.** The element densities are averaged to the mesh vertices (weighted by element size). Quadratic elements use their corner nodes.
2. **Threshold.** With `iso: "volume"` the threshold is chosen so that the exported region has the volume of the density design. The region volume is computed exactly for the piecewise-linear field: for a linear function on a simplex with vertex values \(f_i\), the fraction where \(f \ge s\) is \(\sum_i (f_i - s)_+^d / \prod_{j\ne i}(f_i - f_j)\).
3. **Extraction.**
    - 2D: marching triangles; quadrilaterals are split into four triangles about their centre. The boundary of the region is chained into closed rings: outer boundaries counter-clockwise, holes clockwise.
    - 3D: marching tetrahedra. Hexahedra are split into 24 tetrahedra about their face and body centres, so neighbouring elements cut their shared face in the same way. The iso-surface is closed by the clipped faces of the design-domain boundary, which gives a watertight surface.
4. **Smoothing.** Taubin smoothing, which does not shrink the shape. Every boundary point stays on the mesh edge it was found on, so each facet stays inside its own element and the smoothed curve or surface cannot cross itself. Smoothing changes the volume by up to a few percent; it is restored by moving all smoothed boundary points along their edges by a common distance, found by regula falsi (the volume is continuous and monotone in this distance).
5. **Clean-up.** Small disconnected pieces (`min_part`) are removed.
6. **Geometry.**
    - 2D: iso-line runs become cubic B-splines; runs on the domain boundary stay straight lines. OpenCASCADE (through Gmsh) builds planar faces with holes and extrudes them.
    - 3D: the STEP file is written directly as a faceted B-rep (`FACETED_BREP` of planar faces), and the STL as binary STL.

## Adaptive meshes

Export works on any mesh the optimization ends with, also the adaptive triangle meshes of `adaptive` runs. The example `examples/bracket_topology_adaptive.json` exports its design (about a minute in total):

```bash
osop run examples/bracket_topology_adaptive.json -o results/bracket_adaptive
```

![Export from an adaptive mesh](../figures/export_adaptive.png)

The adaptive mesh is fine along the material boundary, where the contour is extracted, so the exported edges are smooth although the mesh is coarse in the void. The figure is produced by `python examples/make_export_figure.py`.

## Accuracy

The `cad_export_reanalysis` benchmark exports SIMP cantilevers and analyses the exported files again with a new mesh, using the same supports and load:

| Case | Exported volume / design | Re-analysis compliance / design compliance |
|---|---|---|
| 2D, 80 × 40 quad4 → STEP face meshed with tri6 | 1.000 | **0.98** |
| 3D, 32 × 8 × 8 hex8 → STL filled with tet10 | 0.999 | **0.95** (0.96 against the thresholded design on hex20) |

The exported design is slightly stiffer than the density design, because the density design still contains some intermediate densities, which SIMP penalizes. The files read back with the exported geometry: the re-meshed 2D STEP face within 0.1% of the exported area, the STL of the extruded 2D solid within 0.3% of its volume, and the 3D faceted STEP solid exactly.

!!! warning "Resolution"
    The exported shape is only as good as the density field. Members must be **about three elements thick or more**. In a coarse 3D study, 24 × 6 × 6 elements with members one or two elements thick, the exported design was 54% more compliant than the density design, because the averaging to nodes thins these members; on 32 × 8 × 8 elements the difference was within 5%. Check the exported design: re-analyse it (below), and inspect thin members.

!!! warning "One-node hinges"
    With a small filter radius (about 2 elements or less), SIMP designs can contain diagonal members that are one element thick and joined only at element corners. The finite element model transfers load through such a shared node, but the shape has no material there, so the exported members are cut apart. In a 40 × 20 cantilever with `rmin` = 2 elements this made the exported design 13 times more compliant. Use `rmin` of 3 elements or more for designs you want to export.

## Re-analysing an exported design

```json
"geometry": {"type": "cad_file", "path": "results/run/design_2d.step", "groups": {...}}
```

A 2D STEP face is meshed like any CAD file, and boundary groups are selected by bounding boxes. A 3D design is re-meshed from its STL:

```python
from osop import mesh as M
m = M.generate({"type": "stl_file", "path": "results/run/design.stl"}, h=0.1, order=2)
clamp = m.nodes_where(lambda X: X[:, 0] < 1e-6)
```

The `stl_file` surface is one boundary entity, so select supports and loads by node coordinates. With `"angle": 40` it is split at sharp edges into patches that bounding-box groups can select; this can be slow for large surfaces.

!!! note "Units and limits"
    - STEP files declare millimetres; the coordinates are those of the model.
    - The 3D STEP is faceted (planar triangles). It opens in CAD, but feature-based editing needs re-modelling.
    - Importing a STEP with tens of thousands of faces takes a minute in OpenCASCADE.
    - OpenCASCADE's own mass properties of faces and solids bounded by B-splines are approximate (errors of several percent were seen). The geometry itself is accurate: the meshed face and the STL agree with the exported area and volume.
