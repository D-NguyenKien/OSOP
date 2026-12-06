# Heat transfer, dynamics and nonlinear analysis

Besides linear statics and modal analysis, OSOP solves heat conduction, thermal stress, structural dynamics and two kinds of nonlinear statics. All of them run on every continuum element (tri3/6, quad4/8/9, tet4/10, hex8/20), in 2D and 3D, from Python or from a project file (`analysis.type`). Each is verified against analytical solutions in the [Benchmark Hub](../benchmarks.md).

## Material properties

| Key | Meaning | Needed by |
|---|---|---|
| `k` | thermal conductivity | heat, transient_heat, thermal_stress |
| `rho`, `cp` | density, specific heat capacity | transient_heat (`rho` also dynamic, harmonic) |
| `alpha` | coefficient of thermal expansion | thermal_stress |
| `sigma_y`, `H` | initial yield stress, linear isotropic hardening modulus | nonlinear, `model: "plastic"` |

Use consistent units, for example mm, N, MPa, s, t/mm³, mW/(mm·K).

## Heat conduction

Steady conduction solves \(-\nabla\cdot(k\nabla T) = Q\); transient conduction solves \(\rho c_p \dot T - \nabla\cdot(k\nabla T) = Q\) with the θ-method. The `thermal` section of a project lists the boundary conditions:

```json
"thermal": {
  "temperatures": [{"set": "inner", "value": 300.0}],
  "loads": [{"type": "convection", "set": "outer", "h": 0.0005, "T_inf": 20.0},
            {"type": "flux", "set": "top", "q": 0.1},
            {"type": "source", "Q": 0.01, "region": "core"}]
},
"analysis": {"type": "heat"}
```

| Thermal load | Keys | Meaning |
|---|---|---|
| `flux` | `set` (boundary), `q` | heat flux entering the body, per unit area |
| `convection` | `set` (boundary), `h`, `T_inf` | \(q = h\,(T_\infty - T)\) |
| `source` | `Q`, optional `region` | heat generated per unit volume |

Boundaries without a condition are insulated. In 2D the material thickness multiplies volumes and boundary lengths.

**Transient** analysis (`"type": "transient_heat"`) adds `dt`, `n_steps`, the initial temperature `T0` (default 0), `theta` and `save_every`. The default `theta = 1` (backward Euler) is L-stable and handles sudden changes, such as a step in a boundary temperature. `theta = 0.5` (Crank–Nicolson) is second-order accurate for smooth data, but oscillates after such steps. `results.vtu` holds one temperature field per saved step.

```python
from osop.fem.thermal import Convection, FixedTemperature, ThermalCase, solve_heat, solve_heat_transient
case = ThermalCase([FixedTemperature(mesh.node_sets["inner"], 300.0)],
                   [Convection(mesh.facet_sets["outer"], h=5e-4, T_inf=20.0)])
res = solve_heat(mesh, material, case)            # res.T, res.flux(material), res.heat_rate
```

## Thermal stress

`"type": "thermal_stress"` first solves steady conduction, then a static analysis with the thermal strain \(\alpha (T - T_\text{ref})\), with the project's boundary conditions and loads. `analysis.T_ref` (default 0) is the stress-free temperature. Plane strain includes the out-of-plane constraint, so the in-plane thermal strain is \((1+\nu)\alpha\Delta T\).

```python
from osop.fem.thermal import solve_thermal_stress, thermal_element_stress
r = solve_thermal_stress(mesh, material, loadcase, T, T_ref=20.0)
sigma = thermal_element_stress(mesh, material, r.u, T, 20.0)       # D (eps - eps_th)
```

## Structural dynamics

The load case vector \(F_0\) is scaled by an amplitude \(a(t)\). Damping is Rayleigh damping, \(C = a_0 M + a_1 K\), set either directly (`"rayleigh": [a0, a1]`) or by a damping ratio at two frequencies (`"damping_ratio": 0.02, "damping_frequencies": [f1, f2]`). Supports must be homogeneous.

**Transient response** (`"type": "dynamic"`) uses the Newmark average-acceleration method (β = 1/4, γ = 1/2): unconditionally stable, second-order accurate and without numerical damping. It needs `dt`, `n_steps` and optionally `amplitude` and `save_every`:

| Amplitude | Keys | \(a(t)\) |
|---|---|---|
| `step` (default) | – | 1 |
| `ramp` | `t_ramp` | \(\min(t/t_\text{ramp}, 1)\) |
| `sine` | `frequency` | \(\sin(2\pi f t)\) |
| `pulse` | `duration` | \(\sin^2(\pi t / t_d)\) for \(t < t_d\), then 0 |

**Harmonic response** (`"type": "harmonic"`) solves \((K(1 + i\eta) - \omega^2 M + i\omega C)\,U = F_0\) at each frequency of `frequencies` (a list, or `{"min", "max", "n"}`), with an optional structural `loss_factor` η. The results hold the maximum amplitude at each frequency and the peak frequency; `results.vtu` holds the response at the peak.

```python
from osop.fem.dynamics import harmonic_response, newmark, rayleigh_coefficients
a0, a1 = rayleigh_coefficients(0.02, f1, f2)
r = newmark(mesh, material, loadcase, dt=1e-5, n_steps=500, amplitude=lambda t: 1.0, damping=(a0, a1))
h = harmonic_response(mesh, material, loadcase, frequencies, damping=(a0, a1))
```

## Nonlinear statics

`"type": "nonlinear"` applies the loads and prescribed displacements in `n_steps` equal increments (or along `load_factors`, which may go up and down) with Newton–Raphson iterations. An increment that does not converge is halved, up to eight times. The results list the converged load factors, the maximum displacement and the Newton iterations of each increment.

- **`"model": "hyperelastic"`**: geometrically nonlinear, total Lagrangian formulation with a compressible neo-Hookean material, \(W = \tfrac{\mu}{2}(I_1 - 3) - \mu \ln J + \tfrac{\lambda}{2} (\ln J)^2\), where μ and λ follow from `E` and `nu`. Loads are dead loads in the reference configuration. 2D is plane strain. At small strain the model reduces to linear elasticity, so it suits large displacements and rotations of slender structures.
- **`"model": "plastic"`**: small-strain J2 (von Mises) plasticity with linear isotropic hardening: radial return mapping and the consistent tangent. It supports 3D and plane strain (`"plane": "strain"`). The results add the plastic fraction of the integration points and the maximum equivalent plastic strain; `results.vtu` shows the plastic zone.

Both tangents are exact, which the tests check against finite differences, so Newton converges quadratically (three iterations per increment on the uniaxial benchmarks).

```python
from osop.fem.nonlinear import NonlinearOptions, solve_hyperelastic, solve_plastic
r = solve_plastic(mesh, material, loadcase, NonlinearOptions(n_steps=10))
r.load_factors, r.u[-1], r.state["alpha"], r.converged
```

A load above the collapse load of a perfectly plastic structure has no equilibrium: the solver stops with `converged = false` and keeps the last converged state.

## Pressure loads

A load `{"type": "pressure", "set": "inner", "value": p}` acts normal to the boundary, with \(p > 0\) pushing into the body. It works in every analysis.

## Examples

| Example | Analysis |
|---|---|
| `ring_thermal_stress.json` | pipe with a hot inner surface and convective cooling: conduction, then thermal stress |
| `cantilever_dynamic.json` | suddenly applied end load, Newmark with 2% damping |
| `cantilever_harmonic.json` | frequency sweep with a loss factor |
| `cantilever_large_deflection.json` | elastica, \(PL^2/EI = 5\) |
| `pipe_plastic.json` | thick-walled pipe at 95% of the collapse pressure |
