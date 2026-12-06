# Tutorial 4 – Truss sizing

**You will learn:** how to choose the cross-section of each bar of a truss to minimize weight under stress and displacement limits.

## The problem

This is the classic 10-bar truss, with a 360 in bay and 100 kip loads at the two lower free nodes. The limits are:
- |stress| ≤ 25 ksi;
- |displacement| ≤ 2 in;
- every area A ≥ 0.1 in².

The published optimum weight is 5060.8 lb.

## Run it

```python
from osop.opt.sizing import TrussSizingProblem, solve_sizing, ten_bar_truss

mesh, material, loadcase = ten_bar_truss()        # nodes, bars, E, rho, supports and loads
problem = TrussSizingProblem(mesh, material, loadcase,
                             stress_limit=25.0, disp_limit=2.0, A_min=0.1)
r = solve_sizing(problem)

print(f"weight {r['weight']:.2f} lb  (literature 5060.8 lb)")
print("areas [in^2]:", r["areas"].round(2))
print(f"max stress ratio {r['max_stress_ratio']:.3f}, max displacement ratio {r['max_disp_ratio']:.3f}")
```

The optimizer is SLSQP with **analytic sensitivities**. The derivatives of stresses and displacements with respect to each area come from the direct differentiation method, so the optimum is found in a fraction of a second.

![truss](../benchmarks/truss10.png)

## Your own truss

Describe the truss in a project file with `"geometry": {"type": "truss", ...}`. See `examples/truss10_sizing.json`:

```json
"geometry": {"type": "truss",
             "nodes": [[720, 360], [720, 0], [360, 360], [360, 0], [0, 360], [0, 0]],
             "bars": [[2, 4], [0, 2], [3, 5], [1, 3], [2, 3], [0, 1], [3, 4], [2, 5], [1, 2], [0, 3]],
             "node_sets": {"supports": [4, 5], "loaded": [1], "loaded2": [3]}},
"material": {"E": 10000, "nu": 0.3, "rho": 0.1},
"optimization": {"type": "sizing", "stress_limit": 25.0, "disp_limit": 2.0, "A_min": 0.1}
```

Node and bar indices start at 0. `node_sets` gives names to nodes so that boundary conditions and loads can refer to them.

Next: [Tutorial 5 – Importing your own CAD](05-import-cad.md).
