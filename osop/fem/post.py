# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Post-processing: strains, stresses, von Mises, nodal recovery, energies."""
from __future__ import annotations

import numpy as np

from ..model import Material, Mesh
from .elements import element_B, element_dofs


def element_stress(mesh: Mesh, material: Material, u: np.ndarray, scale=None) -> np.ndarray:
    """Stress at element centroid (ne, nstrain). Bars: axial stress (ne,)."""
    if mesh.etype == "bar2":
        X = mesh.nodes[mesh.elements]
        d = X[:, 1] - X[:, 0]
        L = np.linalg.norm(d, axis=1)
        c = d / L[:, None]
        U = u.reshape(-1, mesh.dim)[mesh.elements]
        strain = np.einsum("ed,ed->e", U[:, 1] - U[:, 0], c) / L
        s = material.E * strain
        return s if scale is None else s * scale
    B, _ = element_B(mesh, points="centroid")
    ue = u[element_dofs(mesh)]
    eps = np.einsum("egsi,ei->egs", B, ue).mean(axis=1)
    sig = eps @ material.D(mesh.dim).T
    if scale is not None:
        sig = sig * np.asarray(scale)[:, None]
    return sig


def von_mises(sig: np.ndarray) -> np.ndarray:
    if sig.ndim == 1:
        return np.abs(sig)
    if sig.shape[1] == 3:  # plane stress
        sx, sy, txy = sig.T
        return np.sqrt(np.maximum(sx**2 - sx * sy + sy**2 + 3 * txy**2, 0))
    sx, sy, sz, txy, tyz, tzx = sig.T
    return np.sqrt(0.5 * ((sx - sy) ** 2 + (sy - sz) ** 2 + (sz - sx) ** 2)
                   + 3 * (txy**2 + tyz**2 + tzx**2))


def nodal_average(mesh: Mesh, values: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Volume-weighted averaging of element values to nodes (simple stress recovery)."""
    w = mesh.measures() if weights is None else weights
    vals = values.reshape(mesh.n_elements, -1)
    acc = np.zeros((mesh.n_nodes, vals.shape[1]))
    wsum = np.zeros(mesh.n_nodes)
    for k in range(mesh.elements.shape[1]):
        np.add.at(acc, mesh.elements[:, k], vals * w[:, None])
        np.add.at(wsum, mesh.elements[:, k], w)
    out = acc / np.maximum(wsum, 1e-300)[:, None]
    return out if values.ndim > 1 else out[:, 0]


def element_quad(a: np.ndarray, Ke: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a_e^T Ke_e b_e for each element (a, b: (ne, nedof); Ke: (ne, nedof, nedof)). Two
    contractions instead of one three-operand einsum, which NumPy evaluates 4x slower."""
    return np.einsum("ej,ej->e", np.einsum("eij,ej->ei", Ke, b), a)


def element_strain_energy(Ke0: np.ndarray, edofs: np.ndarray, u: np.ndarray) -> np.ndarray:
    """u_e^T Ke0 u_e for each element (twice the strain energy of the unit-scaled element)."""
    ue = u[edofs]
    return element_quad(ue, Ke0, ue)


def summarize(mesh: Mesh, material: Material, res, scale=None) -> dict:
    sig = element_stress(mesh, material, res.u, scale)
    vm = von_mises(sig)
    disp = res.u.reshape(-1, mesh.dim)
    return {
        "compliance": float(res.compliance),
        "max_displacement": float(np.linalg.norm(disp, axis=1).max()),
        "max_von_mises": float(vm.max()),
        "n_dofs": int(mesh.n_dofs),
    }
