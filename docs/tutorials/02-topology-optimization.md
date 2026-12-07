# Tutorial 2 – Topology optimization

**You will learn:** how to find the stiffest layout of the bracket using 40% of the material, first on a fixed mesh and then with adaptive mesh refinement.

## The optimization problem

OSOP uses the SIMP method. Each element *e* has a density \(x_e \in [0, 1]\), and its stiffness is \(E_e = E_{\min} + \tilde x_e^{\,p}(E_0 - E_{\min})\). Here \(\tilde x\) is the filtered density and \(p = 3\). OSOP solves

$$
\min_x \; C(x) = F^\mathsf{T} u(x)
\quad\text{s.t.}\quad K(x)\,u = F,\qquad \sum_e v_e \tilde x_e \le f\,V_0,\qquad 0 \le x_e \le 1
$$

with the Optimality Criteria (OC) update. The compliance \(C\) is the work done by the loads, so a lower \(C\) means a stiffer structure.

## 1. Fixed mesh, in Python

```python
import numpy as np
from osop import mesh, viz
from osop.model import Material, LoadCase, DirichletBC, NodalLoad
from osop.opt.topology import TopologyProblem, SIMPOptions, run_simp

m = mesh.generate({"type": "bracket"}, h=2.0)
mat = Material(E=70e3, nu=0.33, thickness=8.0)
fixed = np.concatenate([m.node_sets["bolt1"], m.node_sets["bolt2"]])
lc = LoadCase(bcs=[DirichletBC(fixed, (0, 1))],
              loads=[NodalLoad(m.node_sets["load"], np.array([0.0, -1000.0]))])

problem = TopologyProblem(m, mat, lc, passive_solid=m.element_sets["rings"])
result = run_simp(problem, SIMPOptions(volfrac=0.4, rmin=4.0, max_iter=60))

print(f"compliance {result.history[0]['compliance']:.1f} -> {result.compliance:.1f}")
print(f"volume fraction {result.volume_fraction:.3f}, {len(result.history)} iterations")
viz.save(viz.plot_density(m, result.xphys, title="optimized bracket"), "bracket_topology.png")
```

Key settings:

| Option | Meaning |
|---|---|
| `volfrac` | allowed material fraction (0.4 = 40%) |
| `rmin` | filter radius in length units. It sets the minimum member size and avoids checkerboards. Use at least 2–3 element sizes. |
| `passive_solid` | elements kept solid. Here these are the rings around the holes, so the bolts always have material to bear on. |
| `penal`, `move`, `tol` | SIMP penalty (3), OC move limit (0.2), convergence tolerance on the density change (0.01) |

## 2. Adaptive mesh refinement

A fine mesh everywhere is expensive, but fine elements are only needed along the structure boundaries and where the FEM error is high. `examples/bracket_topology_adaptive.json` adds an `adaptive` block to the optimization:

```json
"optimization": {
  "type": "topology", "volfrac": 0.4, "penal": 3.0, "rmin": 3.0, "max_iter": 150,
  "passive_solid": ["rings"],
  "adaptive": {"cycles": 3, "iters_per_cycle": 25, "final_iters": 150, "h_min": 0.75, "h_max": 4.0},
  "export": {"formats": ["step", "stl"]}
}
```

Each cycle runs 25 SIMP iterations, then:
1. estimates the FEM error;
2. remeshes, refining where the error or the density gradient is high and coarsening voids;
3. transfers the densities to the new mesh;
4. restores the volume constraint.

```bash
osop run examples/bracket_topology_adaptive.json -o results/bracket_adaptive
```

![adaptive vs uniform](../benchmarks/amr_bracket.png)

The `export` key writes the final design as `design.step`, `design_2d.step` and `design.stl` for CAD and 3D printing; see [Exporting designs](../user-guide/export.md).

On this problem, the adaptive run reaches the same compliance as a uniform mesh of the finest size (within 0.06%). It uses 60% of the DOF and runs 2.8× faster. The [adaptive refinement guide](../user-guide/adaptive.md) explains the method.

## 3. Crisp designs: Heaviside projection or BESO

The density filter leaves grey (intermediate) elements along the member boundaries. There are two ways to get a clear 0/1 layout.

**SIMP with Heaviside projection.** See `examples/bracket_topology_heaviside.json`:

```json
"optimization": {"type": "topology", "volfrac": 0.4, "rmin": 3.0, "max_iter": 400, "passive_solid": ["rings"],
                 "projection": true, "beta": 1, "beta_max": 32, "beta_interval": 40}
```

```bash
osop run examples/bracket_topology_heaviside.json -o results/bracket_heaviside
```

The projection sharpness β doubles every 40 iterations, from 1 to 32. The result is a black-and-white design with a grayness of about 0.001 (compliance 78.87, 200 iterations):

![bracket with projection](../figures/bracket_heaviside.png)

**BESO.** Bi-directional Evolutionary Structural Optimization works with solid and void elements only. See `examples/bracket_topology_beso.json`:

```json
"optimization": {"type": "topology", "method": "beso", "volfrac": 0.4, "er": 0.02, "ar_max": 0.05,
                 "rmin": 3.0, "passive_solid": ["rings"]}
```

```bash
osop run examples/bracket_topology_beso.json -o results/bracket_beso
```

The volume decreases by 2% per iteration until it reaches 40%. BESO converges in 64 iterations to a compliance of 78.86, practically the same as the projected SIMP design:

![bracket with BESO](../figures/bracket_beso.png)

The same options work in Python:

```python
from osop.opt.topology import SIMPOptions, run_simp
from osop.opt.beso import BESOOptions, run_beso
res_h = run_simp(problem, SIMPOptions(volfrac=0.4, rmin=3.0, projection=True, max_iter=400))
res_b = run_beso(problem, BESOOptions(volfrac=0.4, rmin=3.0))
```

## 4. Things to try

- Lower `volfrac` to 0.3 and observe thinner members.
- Increase `rmin` to get fewer, thicker members.
- Add a horizontal load component, e.g. `"vector": [500, -1000]`, and compare the layouts.

Next: [Tutorial 3 – Shape optimization](03-shape-optimization.md).
