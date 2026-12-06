# Tutorial 3 – Shape optimization with RBF morphing

**You will learn:** how to change the shape of a boundary (a hole) to reduce the peak stress, while keeping the mesh topology fixed.

## The problem

A plate with a circular hole is loaded by σx = 1 and σy = 2. The circle has a peak stress of 5. Elasticity theory says the best hole of the same area is an ellipse with axis ratio σy/σx = 2, where the boundary stress is uniform and equal to σx + σy = 3.

## How OSOP does it

1. A few **control points** on the hole boundary carry the design variables: radial offsets, interpolated by a smooth spline in the polar angle.
2. The boundary motion is spread into the mesh with a **thin-plate-spline radial basis function (RBF)**. The outer edges stay fixed, and mirror symmetry keeps the symmetry edges straight.
3. **SLSQP** minimizes a p-norm of the von Mises stress around the hole, with the hole area held constant.

The mesh topology never changes, so the objective is smooth in the design variables.

## Run it

```python
import numpy as np
from osop import mesh
from osop.model import Material, LoadCase, DirichletBC, TractionLoad
from osop.opt.shape_rbf import HoleShapeProblem, solve_hole_shape

m = mesh.generate({"type": "plate_with_hole", "W": 10, "H": 10, "R": 1}, h=1.0,
                  refine=[{"near": "hole", "size": 0.05, "dist": 3.0}])

def loadcase(mm):  # called again for every new shape
    return LoadCase(
        bcs=[DirichletBC(mm.node_sets["left"], (0,)), DirichletBC(mm.node_sets["bottom"], (1,))],
        loads=[TractionLoad(mm.facet_sets["right"], np.array([1.0, 0.0])),
               TractionLoad(mm.facet_sets["top"], np.array([0.0, 2.0]))])

r = solve_hole_shape(HoleShapeProblem(m, Material(1.0, 0.3), loadcase, n_ctrl=6))
hole = r["mesh"].nodes[m.node_sets["hole"]]
print(f"peak von Mises {r['max_vm0']:.2f} -> {r['max_vm']:.2f}")
print(f"axis ratio {hole[:, 1].max() / hole[:, 0].max():.2f} (theory 2.0)")
print(f"hole area change {r['area_change']:.1e}")
```

The same run as a project file is in `examples/hole_shape_rbf.json` (`"optimization": {"type": "shape_rbf", ...}`).

![rbf result](../benchmarks/rbf_hole.png)

## Notes

- `n_ctrl` sets the number of control points. More points allow more complex shapes but make each iteration slower, because gradients are computed by finite differences.
- The model here is a symmetric quarter. `slide_x0` and `slide_y0` name the symmetry edges, and `fixed_sets` names the edges that must not move.
- The `RBFMorpher` class can be used on its own to morph any mesh from prescribed boundary displacements.

Next: [Tutorial 4 – Truss sizing](04-truss-sizing.md).
