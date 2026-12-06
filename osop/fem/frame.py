# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Plane frames: 2D Euler-Bernoulli beam-column elements with three DOFs per node (u, v, theta).

Local element stiffness (axial EA/L and bending EI) in the member axes, rotated to the global
axes with T. Member end forces (local) are f = k_local T u_e = (N1, V1, M1, N2, V2, M2); the
axial force is N = -N1 = N2 and the bending moment varies linearly between -M1 and M2, so the
extreme fibre stresses are largest at the member ends:

    sigma = N / A +- M c / I

Cross sections are parametrised by one size variable s per member:
    'rectangle'  width b fixed, height s:   A = b s,       I = b s^3 / 12,   c = s / 2
    'circle'     solid round, diameter s:   A = pi s^2/4,  I = pi s^4 / 64,  c = s / 2
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


@dataclass
class Section:
    kind: str = "rectangle"   # 'rectangle' | 'circle'
    b: float = 1.0            # width of rectangular sections

    def __post_init__(self):
        if self.kind not in ("rectangle", "circle"):
            raise ValueError("section kind must be 'rectangle' or 'circle'")

    def properties(self, s: np.ndarray):
        """A, I, c and their derivatives with respect to the size s."""
        s = np.asarray(s, float)
        if self.kind == "rectangle":
            b = self.b
            return (b * s, b * s**3 / 12, s / 2), (np.full_like(s, b), b * s**2 / 4, np.full_like(s, 0.5))
        return (np.pi * s**2 / 4, np.pi * s**4 / 64, s / 2), (np.pi * s / 2, np.pi * s**3 / 16, np.full_like(s, 0.5))


@dataclass
class Frame:
    nodes: np.ndarray                       # (n, 2)
    members: np.ndarray                     # (m, 2) node indices
    E: float
    rho: float = 0.0
    section: Section = field(default_factory=Section)
    node_sets: dict = field(default_factory=dict)

    def __post_init__(self):
        self.nodes = np.asarray(self.nodes, float)
        self.members = np.asarray(self.members, int)
        d = self.nodes[self.members[:, 1]] - self.nodes[self.members[:, 0]]
        self.L = np.linalg.norm(d, axis=1)
        if np.any(self.L <= 0):
            raise ValueError("frame member with zero length")
        self.cs = d / self.L[:, None]                    # (cos, sin)
        n0, n1 = self.members[:, 0], self.members[:, 1]
        self.edofs = np.column_stack([3 * n0, 3 * n0 + 1, 3 * n0 + 2, 3 * n1, 3 * n1 + 1, 3 * n1 + 2])
        c, s = self.cs[:, 0], self.cs[:, 1]
        T = np.zeros((len(self.L), 6, 6))
        for k in (0, 3):
            T[:, k, k], T[:, k, k + 1] = c, s
            T[:, k + 1, k], T[:, k + 1, k + 1] = -s, c
            T[:, k + 2, k + 2] = 1.0
        self.T = T
        L = self.L
        # local stiffness = E A ka + E I ki
        ka = np.zeros((len(L), 6, 6))
        ka[:, 0, 0] = ka[:, 3, 3] = 1 / L
        ka[:, 0, 3] = ka[:, 3, 0] = -1 / L
        ki = np.zeros((len(L), 6, 6))
        blk = np.array([[12, 6, -12, 6], [6, 4, -6, 2], [-12, -6, 12, -6], [6, 2, -6, 4]], float)
        scale = np.array([[1 / L**3, 1 / L**2, 1 / L**3, 1 / L**2], [1 / L**2, 1 / L, 1 / L**2, 1 / L],
                          [1 / L**3, 1 / L**2, 1 / L**3, 1 / L**2], [1 / L**2, 1 / L, 1 / L**2, 1 / L]])
        idx = [1, 2, 4, 5]
        for a in range(4):
            for b in range(4):
                ki[:, idx[a], idx[b]] = blk[a, b] * scale[a, b]
        self.ka_loc, self.ki_loc = self.E * ka, self.E * ki
        self.Ka = np.einsum("eji,ejk,ekl->eil", T, self.ka_loc, T)     # T^T k T
        self.Ki = np.einsum("eji,ejk,ekl->eil", T, self.ki_loc, T)
        nd = 6
        self.rows = np.repeat(self.edofs, nd, axis=1).ravel()
        self.cols = np.tile(self.edofs, (1, nd)).ravel()

    @property
    def n_dofs(self) -> int:
        return 3 * len(self.nodes)

    @property
    def n_members(self) -> int:
        return len(self.members)

    def K(self, A: np.ndarray, I: np.ndarray) -> sp.csr_matrix:
        Ke = A[:, None, None] * self.Ka + I[:, None, None] * self.Ki
        K = sp.coo_matrix((Ke.ravel(), (self.rows, self.cols)), shape=(self.n_dofs, self.n_dofs)).tocsr()
        K.sum_duplicates()
        return K

    def end_forces(self, A, I, u):
        """Local member end forces (m, 6): N1, V1, M1, N2, V2, M2."""
        ul = np.einsum("eij,ej->ei", self.T, u[self.edofs])
        return np.einsum("eij,ej->ei", A[:, None, None] * self.ka_loc + I[:, None, None] * self.ki_loc, ul)

    def stresses(self, s, u):
        """Extreme fibre stresses (m, 4): [end 1 top, end 1 bottom, end 2 top, end 2 bottom]."""
        (A, I, c), _ = self.section.properties(s)
        f = self.end_forces(A, I, u)
        N = f[:, 3]                           # tension positive
        M1, M2 = -f[:, 2], f[:, 5]            # bending moment at both ends (sagging positive)
        return np.column_stack([N / A + M1 * c / I, N / A - M1 * c / I, N / A + M2 * c / I, N / A - M2 * c / I])

    def weight(self, s) -> float:
        (A, _, _), _ = self.section.properties(s)
        return float(self.rho * (A * self.L).sum())


def frame_loads(frame: Frame, loads) -> np.ndarray:
    """loads = [(node indices, (Fx, Fy[, Mz])), ...]; each force is shared equally by its nodes."""
    F = np.zeros(frame.n_dofs)
    for nodes, vec in loads:
        nodes = np.atleast_1d(np.asarray(nodes, int))
        vec = np.asarray(vec, float)
        for k in range(len(vec)):
            np.add.at(F, 3 * nodes + k, vec[k] / len(nodes))
    return F


def frame_supports(frame: Frame, supports) -> np.ndarray:
    """supports = [(node indices, components), ...], components among 0 (u), 1 (v), 2 (theta)."""
    dofs = [3 * np.atleast_1d(np.asarray(n, int)) + c for n, comps in supports for c in comps]
    return np.unique(np.concatenate(dofs)) if dofs else np.zeros(0, int)


def solve_frame(frame: Frame, s: np.ndarray, F: np.ndarray, fixed: np.ndarray):
    """Static solution: returns (K, u) for member sizes s."""
    (A, I, _), _ = frame.section.properties(s)
    K = frame.K(A, I)
    free = np.setdiff1d(np.arange(frame.n_dofs), fixed)
    if len(fixed) == 0:
        raise ValueError("frame without supports")
    u = np.zeros(frame.n_dofs)
    u[free] = spla.spsolve(K[free][:, free].tocsc(), F[free])
    return K, u
