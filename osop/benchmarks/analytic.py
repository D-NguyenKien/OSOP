# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Closed-form elasticity solutions used as FEM references."""
from __future__ import annotations

import numpy as np


def kirsch_stress(xy: np.ndarray, a: float = 1.0, s0: float = 1.0) -> np.ndarray:
    """Infinite plate with hole radius a, remote uniaxial stress s0 along x.

    Returns Cartesian stresses (n, 3) = (sxx, syy, sxy).
    """
    x, y = xy[:, 0], xy[:, 1]
    r = np.hypot(x, y)
    t = np.arctan2(y, x)
    a2, a4 = (a / r) ** 2, (a / r) ** 4
    c2, s2 = np.cos(2 * t), np.sin(2 * t)
    c4, s4 = np.cos(4 * t), np.sin(4 * t)
    sxx = s0 * (1 - a2 * (1.5 * c2 + c4) + 1.5 * a4 * c4)
    syy = s0 * (-a2 * (0.5 * c2 - c4) - 1.5 * a4 * c4)
    sxy = s0 * (-a2 * (0.5 * s2 + s4) + 1.5 * a4 * s4)
    return np.column_stack([sxx, syy, sxy])


def kirsch_stress_3d(xyz: np.ndarray, a: float = 1.0, s0: float = 1.0, nu: float = 0.3) -> np.ndarray:
    """Kirsch solution in plane strain (w = 0): 3D Voigt stresses (n, 6), szz = nu (sxx + syy).

    The in-plane stresses of the Kirsch problem do not depend on the material, so this is
    the exact solution of a thick plate whose faces z = 0 and z = T cannot move in z.
    """
    s = kirsch_stress(xyz[:, :2], a, s0)
    z = np.zeros(len(s))
    return np.column_stack([s[:, 0], s[:, 1], nu * (s[:, 0] + s[:, 1]), s[:, 2], z, z])


def kirsch_displacement(xy, a=1.0, s0=1.0, E=1.0, nu=0.3):
    """Plane-stress displacement of the Kirsch problem (kappa = (3-nu)/(1+nu))."""
    x, y = xy[:, 0], xy[:, 1]
    r = np.hypot(x, y)
    t = np.arctan2(y, x)
    mu = E / (2 * (1 + nu))
    k = (3 - nu) / (1 + nu)
    c = s0 * a / (8 * mu)
    ra = r / a
    ux = c * (ra * (k + 1) * np.cos(t) + 2 / ra * ((1 + k) * np.cos(t) + np.cos(3 * t))
              - 2 / ra**3 * np.cos(3 * t))
    uy = c * (ra * (k - 3) * np.sin(t) + 2 / ra * ((1 - k) * np.sin(t) + np.sin(3 * t))
              - 2 / ra**3 * np.sin(3 * t))
    return np.column_stack([ux, uy])


def kirsch_traction(a=1.0, s0=1.0):
    """Traction functions t = sigma.n on the outer edges x=W (n=+x) and y=H (n=+y)."""
    def right(p):
        s = kirsch_stress(p, a, s0)
        return np.column_stack([s[:, 0], s[:, 2]])

    def top(p):
        s = kirsch_stress(p, a, s0)
        return np.column_stack([s[:, 2], s[:, 1]])

    return right, top


class TimoshenkoCantilever:
    """Plane-stress cantilever [0,L]x[-D/2,D/2], fixed at x=0, parabolic shear load P at x=L.

    Exact 2D elasticity solution (Timoshenko & Goodier; Augarde & Deeks 2008), unit thickness.
    """

    def __init__(self, L=48.0, D=12.0, P=1000.0, E=3e7, nu=0.3):
        self.L, self.D, self.P, self.E, self.nu = L, D, P, E, nu
        self.I = D**3 / 12.0

    def displacement(self, xy):
        L, D, P, E, nu, I = self.L, self.D, self.P, self.E, self.nu, self.I
        x, y = xy[:, 0], xy[:, 1]
        ux = -P * y / (6 * E * I) * ((6 * L - 3 * x) * x + (2 + nu) * (y**2 - D**2 / 4))
        uy = P / (6 * E * I) * (3 * nu * y**2 * (L - x) + (4 + 5 * nu) * D**2 * x / 4 + (3 * L - x) * x**2)
        return np.column_stack([ux, uy])

    def stress(self, xy):
        x, y = xy[:, 0], xy[:, 1]
        sxx = -self.P * (self.L - x) * y / self.I
        sxy = self.P / (2 * self.I) * (self.D**2 / 4 - y**2)
        return np.column_stack([sxx, np.zeros_like(x), sxy])

    def end_traction(self, p):
        s = self.stress(p)
        return np.column_stack([s[:, 0], s[:, 2]])

    @property
    def tip_deflection(self):
        L, D, P, E, nu, I = self.L, self.D, self.P, self.E, self.nu, self.I
        return P * L**3 / (3 * E * I) + (4 + 5 * nu) * P * D**2 * L / (24 * E * I)
