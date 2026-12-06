# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Project-file driver of the multiphysics and nonlinear analyses (analysis.type):

  heat            steady heat conduction                     (section "thermal")
  transient_heat  transient heat conduction                  ("thermal" + analysis.dt, n_steps, ...)
  thermal_stress  steady conduction, then static analysis with the thermal strain
  dynamic         Newmark time integration of the load case  (analysis.dt, n_steps, amplitude, damping)
  harmonic        frequency response of the load case        (analysis.frequencies, damping, loss_factor)
  nonlinear       hyperelastic (large deformation) or J2 elastoplastic static analysis
"""
from __future__ import annotations

import os

import numpy as np

from . import io, viz
from .model import Material, Mesh

PHYSICS_TYPES = ("heat", "transient_heat", "thermal_stress", "dynamic", "harmonic", "nonlinear", "buckling")
THERMAL_LOADS = ("flux", "convection", "source")
AMPLITUDES = ("step", "ramp", "sine", "pulse")


def _sets(mesh: Mesh, name, kind="node"):
    names = name if isinstance(name, list) else [name]
    src = mesh.node_sets if kind == "node" else mesh.facet_sets
    return np.concatenate([np.asarray(src[n]) for n in names])


def build_thermal_case(project: dict, mesh: Mesh):
    from .fem.thermal import Convection, FixedTemperature, HeatFlux, HeatSource, ThermalCase
    th = project.get("thermal", {})
    temps = [FixedTemperature(np.unique(_sets(mesh, t["set"])), float(t.get("value", 0.0)))
             for t in th.get("temperatures", [])]
    loads = []
    for ld in th.get("loads", []):
        if ld["type"] == "flux":
            loads.append(HeatFlux(_sets(mesh, ld["set"], "facet"), float(ld["q"])))
        elif ld["type"] == "convection":
            loads.append(Convection(_sets(mesh, ld["set"], "facet"), float(ld["h"]), float(ld.get("T_inf", 0.0))))
        elif ld["type"] == "source":
            el = None
            if "region" in ld:
                el = np.concatenate([mesh.element_sets[r] for r in np.atleast_1d(ld["region"])])
            loads.append(HeatSource(float(ld["Q"]), el))
        else:
            raise ValueError(f"unknown thermal load {ld['type']!r}")
    return ThermalCase(temps, loads)


def amplitude_function(spec: dict | None):
    """Load amplitude a(t) from {"type": "step" | "ramp" (t_ramp) | "sine" (frequency) |
    "pulse" (duration, sin^2 pulse)}."""
    spec = spec or {"type": "step"}
    kind = spec.get("type", "step")
    if kind == "step":
        return lambda t: 1.0
    if kind == "ramp":
        tr = float(spec["t_ramp"])
        return lambda t: min(t / tr, 1.0)
    if kind == "sine":
        w = 2 * np.pi * float(spec["frequency"])
        return lambda t: float(np.sin(w * t))
    if kind == "pulse":
        d = float(spec["duration"])
        return lambda t: float(np.sin(np.pi * t / d) ** 2) if t < d else 0.0
    raise ValueError(f"amplitude type must be one of {AMPLITUDES}")


def _damping(an: dict):
    from .fem.dynamics import rayleigh_coefficients
    if "rayleigh" in an:
        a0, a1 = an["rayleigh"]
        return float(a0), float(a1)
    if "damping_ratio" in an:
        f1, f2 = an.get("damping_frequencies", [None, None])
        if f1 is None:
            raise ValueError("damping_ratio needs damping_frequencies [f1, f2]")
        return rayleigh_coefficients(float(an["damping_ratio"]), float(f1), float(f2))
    return 0.0, 0.0


def validate_physics(project: dict, an: dict, errors: list, warnings: list):
    """Checks of the analysis-specific keys (no mesh needed)."""
    kind = an.get("type")
    mat = project.get("material", {})
    if project.get("optimization") is not None:
        errors.append(f"analysis '{kind}' cannot be combined with an optimization")
    if kind in ("heat", "transient_heat", "thermal_stress"):
        th = project.get("thermal")
        if not th:
            errors.append(f"analysis '{kind}' needs a 'thermal' section")
        else:
            for ld in th.get("loads", []):
                if ld.get("type") not in THERMAL_LOADS:
                    errors.append(f"thermal load type must be one of {THERMAL_LOADS}")
            if kind != "transient_heat" and not th.get("temperatures") and not any(
                    ld.get("type") == "convection" for ld in th.get("loads", [])):
                errors.append("steady heat conduction needs fixed temperatures or a convection boundary")
        if float(mat.get("k", 0.0)) <= 0:
            errors.append("heat conduction needs a positive conductivity material.k")
    if kind == "transient_heat":
        if float(mat.get("rho", 0)) * float(mat.get("cp", 0)) <= 0:
            errors.append("transient heat conduction needs positive material.rho and material.cp")
        for key in ("dt", "n_steps"):
            if key not in an:
                errors.append(f"transient_heat needs analysis.{key}")
        if not 0 <= float(an.get("theta", 1.0)) <= 1:
            errors.append("analysis.theta must lie in [0, 1]")
    if kind == "buckling" and int(an.get("n_modes", 4)) < 1:
        errors.append("analysis.n_modes must be >= 1")
    if kind == "thermal_stress" and float(mat.get("alpha", 0.0)) == 0:
        warnings.append("material.alpha is 0: the temperature field produces no thermal stress")
    if kind in ("dynamic", "harmonic"):
        if float(mat.get("rho", 0.0)) <= 0:
            errors.append(f"analysis '{kind}' needs a positive material density rho")
        if "damping_ratio" in an and "damping_frequencies" not in an:
            errors.append("damping_ratio needs damping_frequencies [f1, f2]")
    if kind == "dynamic":
        for key in ("dt", "n_steps"):
            if key not in an:
                errors.append(f"dynamic analysis needs analysis.{key}")
        amp = an.get("amplitude", {"type": "step"})
        if amp.get("type", "step") not in AMPLITUDES:
            errors.append(f"analysis.amplitude.type must be one of {AMPLITUDES}")
    if kind == "harmonic" and "frequencies" not in an:
        errors.append("harmonic analysis needs analysis.frequencies ({min, max, n} or a list)")
    if kind == "nonlinear":
        model = an.get("model", "hyperelastic")
        if model not in ("hyperelastic", "plastic"):
            errors.append("analysis.model must be 'hyperelastic' or 'plastic'")
        if model == "plastic" and float(mat.get("sigma_y", 0.0)) <= 0:
            errors.append("plastic analysis needs a positive material.sigma_y")
        if model == "plastic" and project.get("geometry", {}).get("type") not in (
                "box", "bracket3d", "plate_with_hole_3d", "cad_file") and mat.get("plane", "stress") != "strain":
            warnings.append("2D plasticity runs in plane strain: set material.plane to 'strain'")


def run_physics(project: dict, mesh: Mesh, mat: Material, lcf, outdir: str, step) -> dict:
    an = project["analysis"]
    kind = an["type"]
    res = {}
    if kind == "buckling":
        from .fem.buckling import linear_buckling
        n_modes = int(an.get("n_modes", 4))
        step(f"linear buckling analysis ({n_modes} modes)")
        b = linear_buckling(mesh, mat, lcf(mesh), n_modes)
        res.update({"load_factors": b.load_factors.tolist(), "critical_load_factor": float(b.load_factors[0]),
                    "max_prebuckling_displacement": float(np.abs(b.u).max())})
        pdata = {"prebuckling_displacement": b.u.reshape(-1, mesh.dim)}
        pdata.update({f"mode_{k + 1}": b.modes[:, k].reshape(-1, mesh.dim) for k in range(len(b.load_factors))})
        io.write_vtu(os.path.join(outdir, "results.vtu"), mesh, point_data=pdata)
        if mesh.dim == 2:
            phi = b.modes[:, 0].reshape(-1, 2)
            ax = viz.plot_field(mesh, np.linalg.norm(phi, axis=1), deformed=phi,
                                scale=0.08 * np.ptp(mesh.nodes) / max(np.abs(phi).max(), 1e-30), cmap="viridis",
                                title=f"buckling mode 1: load factor {b.load_factors[0]:.5g}")
            viz.save(ax, os.path.join(outdir, "buckling_mode_1.png"))
        return res
    if kind in ("heat", "thermal_stress", "transient_heat"):
        from .fem.thermal import solve_heat, solve_heat_transient
        case = build_thermal_case(project, mesh)
        if kind == "transient_heat":
            step(f"transient heat conduction ({an['n_steps']} steps of {an['dt']})")
            tr = solve_heat_transient(mesh, mat, case, an.get("T0", 0.0), float(an["dt"]), int(an["n_steps"]),
                                      theta=float(an.get("theta", 1.0)), save_every=int(an.get("save_every", 1)))
            T = tr.T[-1]
            res.update({"times": tr.times.tolist(), "max_temperature": tr.T.max(axis=1).tolist(),
                        "min_temperature": tr.T.min(axis=1).tolist()})
            io.write_vtu(os.path.join(outdir, "results.vtu"), mesh,
                         point_data={f"T_{k:04d}": tr.T[k] for k in range(len(tr.times))})
        else:
            step("steady heat conduction")
            r = solve_heat(mesh, mat, case)
            T = r.T
            q = r.flux(mat)
            res.update({"max_temperature": float(T.max()), "min_temperature": float(T.min()),
                        "max_heat_flux": float(np.linalg.norm(q, axis=1).max())})
        if mesh.dim == 2:
            viz.save(viz.plot_field(mesh, T, title="temperature", cmap="inferno"),
                     os.path.join(outdir, "temperature.png"))
        if kind != "thermal_stress":
            if kind == "heat":
                io.write_vtu(os.path.join(outdir, "results.vtu"), mesh, point_data={"temperature": T})
            return res
        from .fem.post import von_mises
        from .fem.thermal import solve_thermal_stress, thermal_element_stress
        step("static analysis with thermal strain")
        T_ref = float(an.get("T_ref", 0.0))
        rs = solve_thermal_stress(mesh, mat, lcf(mesh), T, T_ref,
                                  method=project.get("solver", {}).get("method", "direct"))
        vm = von_mises(thermal_element_stress(mesh, mat, rs.u, T, T_ref))
        res.update({"max_displacement": float(np.abs(rs.u).max()), "max_von_mises": float(vm.max())})
        io.write_vtu(os.path.join(outdir, "results.vtu"), mesh,
                     point_data={"temperature": T, "displacement": rs.displacement}, cell_data={"von_mises": vm})
        return res
    if kind == "dynamic":
        from .fem.dynamics import newmark
        step(f"Newmark time integration ({an['n_steps']} steps of {an['dt']})")
        r = newmark(mesh, mat, lcf(mesh), float(an["dt"]), int(an["n_steps"]),
                    amplitude=amplitude_function(an.get("amplitude")), damping=_damping(an),
                    save_every=int(an.get("save_every", 1)))
        mag = np.linalg.norm(r.u.reshape(len(r.times), -1, mesh.dim), axis=2).max(axis=1)
        res.update({"times": r.times.tolist(), "max_displacement_history": mag.tolist(),
                    "peak_displacement": float(mag.max()), "time_of_peak": float(r.times[np.argmax(mag)])})
        io.write_vtu(os.path.join(outdir, "results.vtu"), mesh,
                     point_data={"displacement_final": r.u[-1].reshape(-1, mesh.dim),
                                 "displacement_at_peak": r.u[np.argmax(mag)].reshape(-1, mesh.dim)})
        return res
    if kind == "harmonic":
        from .fem.dynamics import harmonic_response
        f = an["frequencies"]
        freqs = (np.linspace(float(f["min"]), float(f["max"]), int(f.get("n", 50))) if isinstance(f, dict)
                 else np.asarray(f, float))
        step(f"harmonic response at {len(freqs)} frequencies")
        r = harmonic_response(mesh, mat, lcf(mesh), freqs, damping=_damping(an),
                              loss_factor=float(an.get("loss_factor", 0.0)))
        amp = np.abs(r.U).reshape(len(freqs), -1, mesh.dim)
        mag = np.linalg.norm(amp, axis=2).max(axis=1)
        k = int(np.argmax(mag))
        res.update({"frequencies": freqs.tolist(), "max_amplitude": mag.tolist(),
                    "peak_frequency": float(freqs[k]), "peak_amplitude": float(mag[k])})
        io.write_vtu(os.path.join(outdir, "results.vtu"), mesh,
                     point_data={"amplitude_at_peak": amp[k], "real_at_peak": r.U[k].real.reshape(-1, mesh.dim)})
        return res
    if kind == "nonlinear":
        from .fem.nonlinear import NonlinearOptions, solve_hyperelastic, solve_plastic
        model = an.get("model", "hyperelastic")
        opts = NonlinearOptions(n_steps=int(an.get("n_steps", 10)), max_iter=int(an.get("max_iter", 25)),
                                tol=float(an.get("tol", 1e-8)))
        step(f"nonlinear static analysis ({model}, {opts.n_steps} load steps)")
        fn = solve_hyperelastic if model == "hyperelastic" else solve_plastic
        r = fn(mesh, mat, lcf(mesh), opts, an.get("load_factors"))
        disp = r.u.reshape(len(r.load_factors), -1, mesh.dim)
        res.update({"converged": r.converged, "message": r.message, "load_factors": r.load_factors.tolist(),
                    "max_displacement": np.linalg.norm(disp, axis=2).max(axis=1).tolist(),
                    "newton_iterations": r.iterations})
        cell = {}
        if model == "plastic":
            res["plastic_fraction"] = float(r.state["plastic"].mean())
            res["max_equivalent_plastic_strain"] = float(r.state["alpha"].max())
            cell = {"equivalent_plastic_strain": r.state["alpha"].max(axis=1),
                    "plastic": r.state["plastic"].any(axis=1).astype(float)}
        io.write_vtu(os.path.join(outdir, "results.vtu"), mesh,
                     point_data={"displacement": disp[-1]}, cell_data=cell)
        if mesh.dim == 2:
            viz.save(viz.plot_field(mesh, np.linalg.norm(disp[-1], axis=1), deformed=disp[-1], scale=1.0,
                                    title="displacement magnitude (true scale)"),
                     os.path.join(outdir, "displacement.png"))
        return res
    raise ValueError(kind)
