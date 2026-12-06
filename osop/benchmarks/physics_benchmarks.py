# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Verification of the multiphysics and nonlinear solvers against analytical solutions:
heat conduction (steady, transient), thermal stress, structural dynamics, hyperelasticity
(large deflection) and J2 plasticity."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

from .. import mesh as M
from .. import viz
from ..fem.dynamics import harmonic_response, modal_reference, newmark, rayleigh_coefficients
from ..fem.elements import quadrature, reference_shape
from ..fem.nonlinear import NonlinearOptions, lame, solve_hyperelastic, solve_plastic
from ..fem.solver import solve
from ..fem.thermal import (Convection, FixedTemperature, HeatFlux, HeatSource, ThermalCase,
                           solve_heat, solve_heat_transient, solve_thermal_stress, thermal_element_stress)
from ..model import DirichletBC, LoadCase, Material, NodalLoad, TractionLoad
from .opt_benchmarks import _out
from .registry import benchmark


def _rate(h, e):
    return float(np.log(e[-2] / e[-1]) / np.log(h[-2] / h[-1]))


# ----------------------------------------------------------------------------- heat conduction
@benchmark("fem_heat_conduction", group="FEM", description=(
    "Steady heat conduction: radial conduction in a thick cylinder (quarter ring, curved tri6 and "
    "quad8 meshes; T = T1 ln(b/r) / ln(b/a)) with mesh convergence and the total heat rate; a bar "
    "with prescribed flux and convection; a slab with uniform heat generation."))
def heat_conduction(level: str = "full"):
    mat = Material(E=1.0, nu=0.3, k=2.0)
    a, b, T1 = 1.0, 2.0, 100.0
    hs = [0.4, 0.2, 0.1] if level == "full" else [0.4, 0.2]
    out = {}
    for name, kw in (("tri6", {"order": 2}), ("quad8", {"order": 2, "quad": True})):
        errs, qerr, dofs = [], [], []
        for h in hs:
            m = M.generate({"type": "ring", "a": a, "b": b}, h=h, **kw)
            r = solve_heat(m, mat, ThermalCase([FixedTemperature(m.node_sets["inner"], T1),
                                                FixedTemperature(m.node_sets["outer"], 0.0)]))
            ex = T1 * np.log(b / np.hypot(*m.nodes.T)) / np.log(b / a)
            errs.append(float(np.abs(r.T - ex).max() / T1))
            Q = -r.heat_rate[m.node_sets["outer"]].sum()
            qerr.append(float(abs(Q / (0.5 * np.pi * mat.k * T1 / np.log(b / a)) - 1)))
            dofs.append(int(m.n_nodes))
        out[f"ring_{name}"] = {"h": hs, "n_nodes": dofs, "max_rel_error": errs, "heat_rate_rel_error": qerr,
                               "rate": _rate(hs, errs)}
    m = M.quadratic(M.structured_quad(20, 2, 1.0, 0.1))
    q0, hc, Tinf = 5.0, 10.0, 20.0
    r = solve_heat(m, mat, ThermalCase([], [HeatFlux(m.facet_sets["left"], q0),
                                            Convection(m.facet_sets["right"], hc, Tinf)]))
    ex = Tinf + q0 / hc + q0 * (1 - m.nodes[:, 0]) / mat.k
    out["flux_convection_bar"] = {"max_error": float(np.abs(r.T - ex).max())}
    ends = np.concatenate([m.node_sets["left"], m.node_sets["right"]])
    r = solve_heat(m, mat, ThermalCase([FixedTemperature(ends, 0.0)], [HeatSource(3.0)]))
    ex = 3.0 * m.nodes[:, 0] * (1 - m.nodes[:, 0]) / (2 * mat.k)
    out["heat_source_slab"] = {"max_error": float(np.abs(r.T - ex).max())}
    ok = (all(np.all(np.diff(v["max_rel_error"]) < 0) and v["max_rel_error"][-1] < 2e-4
              and v["heat_rate_rel_error"][-1] < 1e-5 for k, v in out.items() if k.startswith("ring"))
          and out["flux_convection_bar"]["max_error"] < 1e-9 and out["heat_source_slab"]["max_error"] < 1e-9)
    return {"metrics": out, "passed": bool(ok),
            "criterion": "ring: errors decrease, finest max nodal error < 2e-4 of T1, heat rate within 1e-5; "
                         "flux/convection and heat source problems exact (< 1e-9)"}


@benchmark("fem_transient_heat", group="FEM", description=(
    "Transient conduction in a slab (theta-method): decay of the fundamental mode (Crank-Nicolson "
    "converges as dt^2, backward Euler as dt) and response to a sudden surface temperature "
    "(Fourier series solution) with backward Euler."))
def transient_heat(level: str = "full"):
    mat = Material(E=1.0, nu=0.3, k=2.0, rho=1.0, cp=1.0)
    L, kap = 1.0, 2.0
    m = M.quadratic(M.structured_quad(40, 1, L, 0.05))
    x = m.nodes[:, 0]
    T0 = np.sin(np.pi * x / (2 * L))
    out = {}
    dts = [0.04, 0.02, 0.01] if level == "full" else [0.04, 0.02]
    for name, theta in (("crank_nicolson", 0.5), ("backward_euler", 1.0)):
        errs = []
        for dt in dts:
            tr = solve_heat_transient(m, mat, ThermalCase([FixedTemperature(m.node_sets["left"], 0.0)]), T0, dt,
                                      int(round(0.2 / dt)), theta=theta)
            ex = T0 * np.exp(-(np.pi / (2 * L)) ** 2 * kap * tr.times[-1])
            errs.append(float(np.abs(tr.T[-1] - ex).max()))
        out[name] = {"dt": dts, "max_error": errs, "rate": _rate(dts, errs)}
    tr = solve_heat_transient(m, mat, ThermalCase([FixedTemperature(m.node_sets["left"], 1.0)]), 0.0, 0.002, 50)
    t = tr.times[-1]
    ex = 1 - sum(4 / ((2 * n + 1) * np.pi) * np.sin((2 * n + 1) * np.pi * x / (2 * L))
                 * np.exp(-((2 * n + 1) * np.pi / (2 * L)) ** 2 * kap * t) for n in range(400))
    out["surface_step"] = {"t": float(t), "max_error": float(np.abs(tr.T[-1] - ex).max())}
    ok = (out["crank_nicolson"]["rate"] > 1.8 and 0.8 < out["backward_euler"]["rate"] < 1.2
          and out["surface_step"]["max_error"] < 0.01)
    return {"metrics": out, "passed": bool(ok),
            "criterion": "time convergence rate > 1.8 for Crank-Nicolson and ~1 for backward Euler; sudden "
                         "surface temperature: max error < 1% with backward Euler"}


@benchmark("fem_thermal_stress", group="FEM", description=(
    "Thermal stress: (a) a free body with a linear temperature field has zero stress (plane stress, "
    "plane strain, 3D); (b) a fully constrained body has sigma = -E alpha dT / (1 - nu) (plane stress) "
    "and -E alpha dT / (1 - 2 nu) (3D); (c) a free beam with a linear temperature through the "
    "depth bends with curvature alpha dT / h (exact tip deflection)."))
def thermal_stress(level: str = "full"):
    E, nu, al = 200.0, 0.3, 1e-3
    out = {}
    m2 = M.quadratic(M.structured_quad(4, 4, 2.0, 1.0))
    m3 = M.quadratic(M.structured_hex(3, 2, 2, 2.0, 1.0, 1.0))
    for name, m, plane in (("plane_stress", m2, "stress"), ("plane_strain", m2, "strain"), ("solid_3d", m3, "stress")):
        mat = Material(E=E, nu=nu, alpha=al, plane=plane)
        d = m.dim
        T = 50 + 10 * m.nodes[:, 0] - 5 * m.nodes[:, 1]
        o = np.flatnonzero(np.all(np.abs(m.nodes) < 1e-12, axis=1))
        ex_ = np.flatnonzero((np.abs(m.nodes[:, 0] - 2.0) < 1e-12) & np.all(np.abs(m.nodes[:, 1:]) < 1e-12, axis=1))
        bcs = [DirichletBC(o, tuple(range(d))), DirichletBC(ex_, tuple(range(1, d)))]
        if d == 3:
            ey = np.flatnonzero((np.abs(m.nodes[:, 1] - 1.0) < 1e-12) & (np.abs(m.nodes[:, 0]) < 1e-12)
                                & (np.abs(m.nodes[:, 2]) < 1e-12))
            bcs.append(DirichletBC(ey, (2,)))
        r = solve_thermal_stress(m, mat, LoadCase(bcs=bcs), T, T_ref=50.0)
        s = thermal_element_stress(m, mat, r.u, T, 50.0)
        out[f"free_{name}"] = {"max_stress": float(np.abs(s).max())}
        allb = np.unique(np.concatenate([np.ravel(f) for f in m.facet_sets.values()]))
        Tu = np.full(m.n_nodes, 60.0)
        r = solve_thermal_stress(m, mat, LoadCase(bcs=[DirichletBC(allb, tuple(range(d)))]), Tu, T_ref=50.0)
        s = thermal_element_stress(m, mat, r.u, Tu, 50.0)
        exact = -E * al * 10 / ((1 - nu) if (d == 2 and plane == "stress") else
                                (1 - 2 * nu) if d == 3 else (1 - 2 * nu))
        out[f"constrained_{name}"] = {"sigma_xx": float(s[:, 0].mean()), "exact": float(exact),
                                      "rel_error": float(np.abs(s[:, 0] - exact).max() / abs(exact))}
    # (c) thermal bending of a free cantilever (clamped in a statically determinate way)
    L, hgt, dT = 10.0, 0.5, 20.0
    m = M.quadratic(M.structured_quad(20, 2, L, hgt))
    mat = Material(E=E, nu=nu, alpha=al)
    T = dT * (m.nodes[:, 1] - hgt / 2) / hgt                          # linear through the depth
    mid = np.flatnonzero((np.abs(m.nodes[:, 0]) < 1e-12) & (np.abs(m.nodes[:, 1] - hgt / 2) < 1e-12))
    left = m.node_sets["left"]
    r = solve_thermal_stress(m, mat, LoadCase(bcs=[DirichletBC(left, (0,)), DirichletBC(mid, (1,))]), T)
    tip = int(np.argmin(np.hypot(m.nodes[:, 0] - L, m.nodes[:, 1] - hgt / 2)))
    kappa = al * dT / hgt
    out["thermal_bending"] = {"tip_deflection": float(r.displacement[tip, 1]), "exact": float(-kappa * L ** 2 / 2),
                              "rel_error": float(abs(r.displacement[tip, 1] / (-kappa * L ** 2 / 2) - 1))}
    worst = max([v["max_stress"] / (E * al * 10) for k, v in out.items() if k.startswith("free")]
                + [v["rel_error"] for k, v in out.items() if k.startswith("constrained")]
                + [out["thermal_bending"]["rel_error"]])
    return {"metrics": out, "passed": bool(worst < 1e-8),
            "criterion": "all cases exact to round-off (relative error < 1e-8)"}


# ----------------------------------------------------------------------------- dynamics
@benchmark("fem_dynamics", group="FEM", description=(
    "Structural dynamics of a cantilever (quad8): Newmark average-acceleration integration of a "
    "smooth load pulse against the exact modal superposition of the same discrete system (second-"
    "order convergence in dt); step load (dynamic amplification ~2); harmonic response with Rayleigh "
    "damping against exact modal superposition; resonance at the first natural frequency."))
def dynamics(level: str = "full", outdir=None):
    mat = Material(E=1000.0, nu=0.3, rho=1.0)
    m = M.quadratic(M.structured_quad(10, 2, 10.0, 1.0))
    lc = LoadCase(bcs=[DirichletBC(m.node_sets["left"], (0, 1))],
                  loads=[TractionLoad(m.facet_sets["right"], np.array([0.0, -1.0]))])
    w, Phi, F0 = modal_reference(m, mat, lc)
    tip = int(np.argmin(np.hypot(m.nodes[:, 0] - 10.0, m.nodes[:, 1] - 0.5))) * 2 + 1
    T1 = 2 * np.pi / w[0]
    t1 = 0.8 * T1
    Om = 2 * np.pi / t1
    fm = Phi.T @ F0

    def amp(t):
        return np.sin(np.pi * t / t1) ** 2 if t < t1 else 0.0

    def exact(t):
        return Phi @ (fm / 2 * ((1 - np.cos(w * t)) / w ** 2 - (np.cos(Om * t) - np.cos(w * t)) / (w ** 2 - Om ** 2)))

    nsteps = [50, 100, 200, 400] if level == "full" else [50, 100, 200]
    errs = []
    for n in nsteps:
        r = newmark(m, mat, lc, t1 / n, n, amplitude=amp)
        Ex = np.array([exact(t) for t in r.times])
        errs.append(float(np.abs(r.u - Ex).max() / np.abs(Ex).max()))
    dts = [t1 / n for n in nsteps]
    rs = newmark(m, mat, lc, T1 / 100, 150)
    u_static = solve(m, mat, lc).u[tip]
    daf = float(rs.u[:, tip].min() / u_static)
    a0, a1 = rayleigh_coefficients(0.02, w[0] / (2 * np.pi), w[2] / (2 * np.pi))
    zeta = a0 / (2 * w) + a1 * w / 2
    f1 = w[0] / (2 * np.pi)
    freqs = np.linspace(0.0, 2.0, 81 if level == "full" else 41) * f1
    hr = harmonic_response(m, mat, lc, freqs, damping=(a0, a1))
    herr = 0.0
    for i, f in enumerate(freqs):
        W = 2 * np.pi * f
        Ue = Phi @ (fm / (w ** 2 - W ** 2 + 2j * zeta * w * W))
        herr = max(herr, float(np.abs(hr.U[i] - Ue).max() / np.abs(Ue).max()))
    peak = float(freqs[np.argmax(np.abs(hr.U[:, tip]))] / f1)
    path = _out(outdir, "dynamics_cantilever.png")
    if path:
        fig, axs = plt.subplots(1, 2, figsize=(11, 4))
        axs[0].plot(rs.times / T1, rs.u[:, tip] / u_static)
        axs[0].set_xlabel("t / T1")
        axs[0].set_ylabel("tip deflection / static")
        axs[0].set_title(f"step load, Newmark: max ratio {abs(daf):.3f}")
        axs[0].grid(alpha=0.3)
        axs[1].semilogy(freqs / f1, np.abs(hr.U[:, tip]) / abs(u_static))
        axs[1].set_xlabel("f / f1")
        axs[1].set_ylabel("|U tip| / static")
        axs[1].set_title("harmonic response, 2% Rayleigh damping")
        axs[1].grid(alpha=0.3, which="both")
        viz.save(fig, path)
    ok = _rate(dts, errs) > 1.8 and 1.85 < abs(daf) < 2.05 and herr < 1e-8 and abs(peak - 1) < 0.03
    return {"metrics": {"n_dofs": int(m.n_dofs), "f1": float(f1), "newmark_dt": dts, "newmark_max_rel_error": errs,
                        "newmark_rate": _rate(dts, errs), "step_dynamic_amplification": abs(daf),
                        "harmonic_max_rel_error": herr, "resonance_peak_f_over_f1": peak},
            "figures": [path] if path else [], "passed": bool(ok),
            "criterion": "Newmark rate > 1.8 (theory 2); step-load amplification in [1.85, 2.05] (theory 2 for "
                         "the undamped fundamental mode); harmonic response equals modal superposition (< 1e-8); "
                         "resonance peak within 3% of f1"}


# ----------------------------------------------------------------------------- hyperelasticity
MATTIASSON = {1.0: (0.30172, 0.05643), 2.0: (0.49346, 0.16064), 5.0: (0.71379, 0.38763),
              10.0: (0.81061, 0.55500)}


@benchmark("fem_hyperelastic", group="FEM", description=(
    "Geometrically nonlinear analysis (total Lagrangian, neo-Hookean): homogeneous uniaxial stretch "
    "of a cube (exact nominal stress) and the large-deflection cantilever under an end load "
    "(elastica; reference values of Mattiasson 1981 for P L^2 / EI = 1, 2, 5, 10)."))
def hyperelastic(level: str = "full", outdir=None):
    mat = Material(E=10.0, nu=0.3)
    lam, mu = lame(mat)
    m = M.structured_hex(2, 2, 2, 1.0, 1.0, 1.0)
    stretch = 1.6
    lc = LoadCase(bcs=[DirichletBC(m.node_sets["left"], (0,)), DirichletBC(m.node_sets["bottom"], (1,)),
                       DirichletBC(m.node_sets["back"], (2,)),
                       DirichletBC(m.node_sets["right"], (0,), value=stretch - 1)])
    r = solve_hyperelastic(m, mat, lc, NonlinearOptions(n_steps=5))
    P = float(-r.reactions[-1][m.node_sets["left"] * 3].sum())
    tl = brentq(lambda t: mu * (1 - 1 / t ** 2) + lam * np.log(stretch * t ** 2) / t ** 2, 0.3, 1.5)
    P_ex = stretch * (mu * (1 - 1 / stretch ** 2) + lam * np.log(stretch * tl ** 2) / stretch ** 2)
    out = {"uniaxial": {"stretch": stretch, "nominal_stress": P, "exact": float(P_ex),
                        "rel_error": abs(P / P_ex - 1), "newton_iterations": r.iterations}}
    L, h, E = 10.0, 0.1, 1.2e4
    matb = Material(E=E, nu=0.0, plane="strain")
    I = h ** 3 / 12
    m = M.quadratic(M.structured_quad(50 if level == "full" else 30, 2, L, h))
    tip = int(np.argmin(np.hypot(m.nodes[:, 0] - L, m.nodes[:, 1] - h / 2)))
    rows, shapes = {}, []
    ks = [1.0, 2.0, 5.0, 10.0] if level == "full" else [1.0, 5.0]
    for k in ks:
        lc = LoadCase(bcs=[DirichletBC(m.node_sets["left"], (0, 1))],
                      loads=[NodalLoad(m.node_sets["right"], np.array([0.0, -k * E * I / L ** 2]))])
        rb = solve_hyperelastic(m, matb, lc, NonlinearOptions(n_steps=int(4 * k)))
        d = rb.displacement[tip]
        v, uu = MATTIASSON[k]
        rows[str(k)] = {"w_over_L": float(-d[1] / L), "u_over_L": float(-d[0] / L), "ref_w": v, "ref_u": uu,
                        "err_w": float(abs(-d[1] / L - v)), "err_u": float(abs(-d[0] / L - uu)),
                        "converged": rb.converged, "newton_iterations": int(sum(rb.iterations))}
        shapes.append((k, m.nodes + rb.displacement))
    out["elastica"] = rows
    path = _out(outdir, "hyperelastic_elastica.png")
    if path:
        fig, ax = plt.subplots(figsize=(7, 5))
        line = np.flatnonzero(np.abs(m.nodes[:, 1] - h / 2) < 1e-12)
        line = line[np.argsort(m.nodes[line, 0])]
        ax.plot(m.nodes[line, 0], m.nodes[line, 1], "k--", lw=1, label="undeformed")
        for k, X in shapes:
            ax.plot(X[line, 0], X[line, 1], label=f"P L^2/EI = {k:g}")
        ax.set_aspect("equal")
        ax.legend()
        ax.set_title("large-deflection cantilever (neo-Hookean, quad8)")
        viz.save(fig, path)
    ok = (out["uniaxial"]["rel_error"] < 1e-8 and max(r.iterations) <= 6
          and all(v["converged"] and v["err_w"] < 2e-3 and v["err_u"] < 2e-3 for v in rows.values()))
    return {"metrics": out, "figures": [path] if path else [], "passed": bool(ok),
            "criterion": "uniaxial nominal stress exact (< 1e-8) with quadratic Newton convergence (<= 6 "
                         "iterations); elastica tip displacements within 0.002 L of Mattiasson's values"}


# ----------------------------------------------------------------------------- plasticity
@benchmark("fem_plasticity", group="FEM", description=(
    "Small-strain J2 plasticity: (a) uniaxial loading, unloading and reverse yielding of a cube with "
    "linear isotropic hardening (exact stress path); (b) thick-walled cylinder under internal pressure "
    "in plane strain, elastic-perfectly plastic (Hill): radius of the plastic zone, outer displacement "
    "and limit pressure 2 sigma_y ln(b/a) / sqrt(3)."))
def plasticity(level: str = "full", outdir=None):
    E, nu, sy, H = 200e3, 0.3, 250.0, 2000.0
    mat = Material(E=E, nu=nu, sigma_y=sy, H=H)
    m = M.structured_hex(2, 2, 2, 1.0, 1.0, 1.0)
    emax = 0.01
    lc = LoadCase(bcs=[DirichletBC(m.node_sets["left"], (0,)), DirichletBC(m.node_sets["bottom"], (1,)),
                       DirichletBC(m.node_sets["back"], (2,)), DirichletBC(m.node_sets["right"], (0,), value=emax)])
    lf = np.r_[np.linspace(0, 1, 11)[1:], np.linspace(1, -0.5, 16)[1:]]
    r = solve_plastic(m, mat, lc, load_factors=lf)
    sig = -r.reactions[:, m.node_sets["left"] * 3].sum(1)
    eps = r.load_factors * emax
    # exact 1D response of the uniaxial stress state with isotropic hardening
    Et = E * H / (E + H)
    ex, s, ep, alpha = [0.0], 0.0, 0.0, 0.0
    for k in range(1, len(eps)):
        s_tr = E * (eps[k] - ep)
        f = abs(s_tr) - (sy + H * alpha)
        if f > 0:
            dg = f / (E + H)
            ep += dg * np.sign(s_tr)
            alpha += dg
            s_tr -= E * dg * np.sign(s_tr)
        s = s_tr
        ex.append(s)
    ex = np.array(ex)
    err_a = float(np.abs(sig - ex).max() / sy)
    # (b) thick cylinder
    a, b, s0, nu_c = 1.0, 2.0, 1.0, 0.49
    matc = Material(E=1000.0, nu=nu_c, sigma_y=s0, H=0.0, plane="strain")
    G = matc.E / (2 * (1 + nu_c))
    pL = 2 * s0 / np.sqrt(3) * np.log(b / a)
    mc = M.generate({"type": "ring", "a": a, "b": b}, h=0.08 if level == "full" else 0.12, order=2)

    def radial(p):
        return p / np.hypot(p[:, 0], p[:, 1])[:, None]

    lcc = LoadCase(bcs=[DirichletBC(mc.node_sets["left"], (0,)), DirichletBC(mc.node_sets["bottom"], (1,))],
                   loads=[TractionLoad(mc.facet_sets["inner"], radial)])
    pts, _ = quadrature(mc.etype)
    N, _ = reference_shape(mc.etype, pts)
    rq = np.hypot(*np.einsum("qn,end->deq", N, mc.nodes[mc.elements]))
    rows = []
    for p in (0.6, 0.7, 0.78):
        rc = solve_plastic(mc, matc, lcc, load_factors=[0.4, p])
        c_fe = float(rq[rc.state["plastic"]].max())
        c_ex = brentq(lambda c: s0 / np.sqrt(3) * (2 * np.log(c / a) + 1 - c ** 2 / b ** 2) - p, a, b)
        ub = float(np.hypot(*rc.u[-1].reshape(-1, 2)[mc.node_sets["outer"]].T).mean())
        rows.append({"p": p, "c_fe": c_fe, "c_exact": float(c_ex), "u_b": ub,
                     "u_b_hill": float(s0 * c_ex ** 2 / (2 * np.sqrt(3) * G * b))})
    rl = solve_plastic(mc, matc, lcc, load_factors=[0.5, 0.7, 0.79, 1.02 * pL], opts=NonlinearOptions(max_cuts=5))
    out = {"uniaxial": {"max_stress_error_over_sigma_y": err_a, "strain": eps.tolist(), "stress": sig.tolist(),
                        "exact": ex.tolist()},
           "cylinder": {"n_dofs": int(mc.n_dofs), "rows": rows, "limit_pressure": float(pL),
                        "last_converged_pressure": float(rl.load_factors[-1]), "beyond_limit_converged": rl.converged}}
    path = _out(outdir, "plasticity.png")
    if path:
        fig, axs = plt.subplots(1, 2, figsize=(11, 4))
        axs[0].plot(eps * 100, ex, "k-", lw=2, label="exact")
        axs[0].plot(eps * 100, sig, "o", ms=4, label="OSOP (hex8)")
        axs[0].set_xlabel("strain (%)")
        axs[0].set_ylabel("stress")
        axs[0].legend()
        axs[0].grid(alpha=0.3)
        axs[0].set_title("uniaxial loading / reverse yielding")
        cs = np.linspace(a, b, 100)
        axs[1].plot(s0 / np.sqrt(3) * (2 * np.log(cs / a) + 1 - cs ** 2 / b ** 2), cs, "k-", label="Hill")
        axs[1].plot([r_["p"] for r_ in rows], [r_["c_fe"] for r_ in rows], "o", label="OSOP (tri6)")
        axs[1].axvline(pL, color="r", ls="--", label="limit pressure")
        axs[1].set_xlabel("p / sigma_y")
        axs[1].set_ylabel("plastic radius c")
        axs[1].legend()
        axs[1].grid(alpha=0.3)
        axs[1].set_title("thick cylinder, plane strain")
        viz.save(fig, path)
    tol_c = 0.01 if level == "full" else 0.03
    ok = (err_a < 1e-8 and all(abs(r_["c_fe"] / r_["c_exact"] - 1) < tol_c for r_ in rows)
          and all(abs(r_["u_b"] / r_["u_b_hill"] - 1) < 0.05 for r_ in rows)
          and not rl.converged and rl.load_factors[-1] > 0.99 * pL)
    return {"metrics": out, "figures": [path] if path else [], "passed": bool(ok),
            "criterion": "uniaxial stress path exact (< 1e-8 sigma_y); cylinder: plastic radius within 1% (3% "
                         "quick), outer displacement within 5% of Hill's incompressible solution (nu = 0.49), "
                         "equilibrium found up to > 99% of the limit pressure and not beyond it"}
