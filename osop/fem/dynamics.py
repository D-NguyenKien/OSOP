# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Structural dynamics: Newmark time integration and harmonic (frequency) response.

Semi-discrete equations  M a + C v + K u = F(t),  with consistent mass M (osop.fem.modal),
Rayleigh damping C = a0 M + a1 K and the load vector of a static load case scaled by an
amplitude function: F(t) = amplitude(t) * F0. Supports are homogeneous (u = 0 on the DOFs of
the load case's Dirichlet conditions).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import scipy.sparse.linalg as spla

from ..model import LoadCase, Material, Mesh
from .modal import MassAssembler
from .solver import Assembler, assemble_loads, dirichlet_dofs


def rayleigh_coefficients(zeta: float, f1: float, f2: float) -> tuple[float, float]:
    """(a0, a1) giving the damping ratio zeta at the frequencies f1 and f2 (Hz)."""
    w1, w2 = 2 * np.pi * f1, 2 * np.pi * f2
    a0 = 2 * zeta * w1 * w2 / (w1 + w2)
    return a0, 2 * zeta / (w1 + w2)


def _system(mesh: Mesh, material: Material, loadcase: LoadCase):
    if material.rho <= 0:
        raise ValueError("dynamic analysis needs a positive material density rho")
    asm = Assembler(mesh, material)
    K = asm.K()
    M = MassAssembler(mesh, material, asm).M()
    F0 = assemble_loads(mesh, loadcase, material.thickness)
    fixed, vals = dirichlet_dofs(mesh, loadcase.bcs)
    if len(fixed) and np.any(vals != 0):
        raise ValueError("dynamic analysis supports homogeneous supports (value 0) only")
    free = np.setdiff1d(np.arange(mesh.n_dofs), fixed)
    return K, M, F0, free


@dataclass
class DynamicResult:
    mesh: Mesh
    times: np.ndarray          # (n_saved,)
    u: np.ndarray              # (n_saved, n_dofs) displacements
    v: np.ndarray              # velocities
    a: np.ndarray              # accelerations

    def history(self, dofs) -> np.ndarray:
        return self.u[:, np.atleast_1d(dofs)]


def newmark(mesh: Mesh, material: Material, loadcase: LoadCase, dt: float, n_steps: int,
            amplitude: Callable[[float], float] | None = None, damping: tuple[float, float] = (0.0, 0.0),
            beta: float = 0.25, gamma: float = 0.5, u0: np.ndarray | None = None,
            v0: np.ndarray | None = None, save_every: int = 1) -> DynamicResult:
    """Newmark-beta time integration (default: average acceleration, beta 1/4, gamma 1/2,
    unconditionally stable and second-order accurate, no numerical damping).

    amplitude(t) scales the load case vector (default: 1, a suddenly applied constant load);
    damping = (a0, a1) are the Rayleigh coefficients. Returns the states every save_every steps.
    """
    if not (gamma >= 0.5 and beta >= 0.25 * (0.5 + gamma) ** 2 - 1e-12):
        raise ValueError("use gamma >= 1/2 and beta >= (1/2 + gamma)^2 / 4 (unconditional stability)")
    K, M, F0, free = _system(mesh, material, loadcase)
    a0, a1 = damping
    Kf, Mf = K[free][:, free].tocsc(), M[free][:, free].tocsc()
    Cf = (a0 * Mf + a1 * Kf).tocsc()
    amp = amplitude or (lambda _t: 1.0)
    Ff = F0[free]
    nf = len(free)
    u = np.zeros(nf) if u0 is None else np.asarray(u0, float)[free].copy()
    v = np.zeros(nf) if v0 is None else np.asarray(v0, float)[free].copy()
    a = spla.splu(Mf).solve(amp(0.0) * Ff - Cf @ v - Kf @ u)
    Keff = spla.splu((Kf + gamma / (beta * dt) * Cf + 1.0 / (beta * dt ** 2) * Mf).tocsc())
    c1, c2, c3 = 1.0 / (beta * dt ** 2), 1.0 / (beta * dt), 1.0 / (2 * beta) - 1.0
    d1, d2, d3 = gamma / (beta * dt), gamma / beta - 1.0, dt * (gamma / (2 * beta) - 1.0)

    def full(x):
        out = np.zeros(mesh.n_dofs)
        out[free] = x
        return out

    times, U, V, A = [0.0], [full(u)], [full(v)], [full(a)]
    for n in range(n_steps):
        t = (n + 1) * dt
        rhs = (amp(t) * Ff + Mf @ (c1 * u + c2 * v + c3 * a) + Cf @ (d1 * u + d2 * v + d3 * a))
        u_new = Keff.solve(rhs)
        a_new = c1 * (u_new - u) - c2 * v - c3 * a
        v = v + dt * ((1 - gamma) * a + gamma * a_new)
        u, a = u_new, a_new
        if (n + 1) % save_every == 0 or n == n_steps - 1:
            times.append(t)
            U.append(full(u))
            V.append(full(v))
            A.append(full(a))
    return DynamicResult(mesh, np.array(times), np.array(U), np.array(V), np.array(A))


@dataclass
class HarmonicResult:
    frequencies: np.ndarray    # Hz
    U: np.ndarray              # (n_freq, n_dofs) complex amplitudes

    def amplitude(self, dofs) -> np.ndarray:
        return np.abs(self.U[:, np.atleast_1d(dofs)])


def harmonic_response(mesh: Mesh, material: Material, loadcase: LoadCase, frequencies,
                      damping: tuple[float, float] = (0.0, 0.0), loss_factor: float = 0.0) -> HarmonicResult:
    """Steady-state response to F(t) = Re(F0 e^{i omega t}):

        (K (1 + i eta) - omega^2 M + i omega C) U = F0,   C = a0 M + a1 K,

    for each frequency (Hz); eta is a structural (hysteretic) loss factor.
    """
    K, M, F0, free = _system(mesh, material, loadcase)
    a0, a1 = damping
    Kf, Mf = K[free][:, free].tocsc(), M[free][:, free].tocsc()
    out = np.zeros((len(np.atleast_1d(frequencies)), mesh.n_dofs), complex)
    for i, f in enumerate(np.atleast_1d(frequencies)):
        w = 2 * np.pi * f
        Z = (Kf * (1 + 1j * loss_factor + 1j * w * a1) + Mf * (1j * w * a0 - w ** 2)).tocsc()
        out[i, free] = spla.spsolve(Z, F0[free].astype(complex))
    return HarmonicResult(np.atleast_1d(np.asarray(frequencies, float)), out)


def modal_reference(mesh: Mesh, material: Material, loadcase: LoadCase):
    """All eigenpairs of the (small) free system: (omega (n,), Phi (n_dofs, n) mass-normalised,
    F0). Used to verify the integrators against exact modal superposition."""
    import scipy.linalg as sla
    K, M, F0, free = _system(mesh, material, loadcase)
    if len(free) > 4000:
        raise ValueError("modal_reference is meant for small models")
    lam, V = sla.eigh(K[free][:, free].toarray(), M[free][:, free].toarray())
    Phi = np.zeros((mesh.n_dofs, len(lam)))
    Phi[free] = V
    return np.sqrt(np.maximum(lam, 0.0)), Phi, F0
