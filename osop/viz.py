# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Matplotlib plots for meshes, fields, designs and convergence histories."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402

from .model import Mesh  # noqa: E402


def _polys(mesh: Mesh, X=None):
    X = mesh.nodes if X is None else X
    if mesh.etype == "tri6":  # draw the 6-node outline (corner, mid, corner, ...)
        return X[mesh.elements[:, [0, 3, 1, 4, 2, 5]]][:, :, :2]
    if mesh.etype in ("quad8", "quad9"):
        return X[mesh.elements[:, [0, 4, 1, 5, 2, 6, 3, 7]]][:, :, :2]
    return X[mesh.elements][:, :, :2]


def plot_mesh(mesh: Mesh, ax=None, title=None, lw=0.25, highlight: dict | None = None):
    if mesh.dim != 2:
        raise ValueError("plot_mesh supports 2D meshes")
    ax = ax or plt.subplots(figsize=(8, 4))[1]
    ax.add_collection(PolyCollection(_polys(mesh), facecolors="none", edgecolors="#3b6ea8", linewidths=lw))
    for name, color in (highlight or {}).items():
        f = mesh.facet_sets.get(name)
        if f is not None:
            seg = mesh.nodes[f]
            for s in seg:
                ax.plot(s[:, 0], s[:, 1], color=color, lw=2)
    ax.autoscale_view()
    ax.set_aspect("equal")
    ax.set_title(title or f"{mesh.etype} mesh: {mesh.n_elements} elements, {mesh.n_dofs} DOF")
    return ax


def plot_field(mesh: Mesh, values, ax=None, title="", cmap="viridis", deformed=None, scale=1.0,
               vmin=None, vmax=None, edges=False):
    ax = ax or plt.subplots(figsize=(8, 4))[1]
    X = mesh.nodes if deformed is None else mesh.nodes + scale * deformed
    values = np.asarray(values)
    if values.shape[0] == mesh.n_nodes:  # nodal -> element average for flat shading
        values = values[mesh.elements].mean(axis=1)
    pc = PolyCollection(_polys(mesh, X), array=values, cmap=cmap,
                        edgecolors="k" if edges else "face", linewidths=0.1 if edges else 0.2)
    pc.set_clim(vmin, vmax)
    ax.add_collection(pc)
    ax.autoscale_view()
    ax.set_aspect("equal")
    plt.colorbar(pc, ax=ax, shrink=0.8)
    ax.set_title(title)
    return ax


def plot_density(mesh: Mesh, xphys, ax=None, title="", threshold=None):
    ax = ax or plt.subplots(figsize=(8, 4))[1]
    vals = np.asarray(xphys) if threshold is None else (np.asarray(xphys) > threshold).astype(float)
    pc = PolyCollection(_polys(mesh), array=1 - vals, cmap="gray", edgecolors="face", linewidths=0.2)
    pc.set_clim(0, 1)
    ax.add_collection(pc)
    ax.autoscale_view()
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    return ax


def plot_frame(frame, sizes, ax=None, title=""):
    """Plane frame with line widths proportional to the member sizes."""
    ax = ax or plt.subplots(figsize=(8, 5))[1]
    s = np.asarray(sizes, float)
    w = 1.0 + 7.0 * s / max(s.max(), 1e-30)
    for (i, j), lw, si in zip(frame.members, w, s):
        p = frame.nodes[[i, j]]
        ax.plot(p[:, 0], p[:, 1], color="#3b6ea8", lw=lw, solid_capstyle="round")
        mid = p.mean(axis=0)
        ax.annotate(f"{si:.3g}", mid, fontsize=7, ha="center", va="bottom", color="#333")
    ax.plot(frame.nodes[:, 0], frame.nodes[:, 1], "o", color="k", ms=3)
    ax.set_aspect("equal")
    ax.margins(0.08)
    ax.set_title(title)
    return ax


def save(fig_or_ax, path, dpi=130):
    fig = fig_or_ax.figure if hasattr(fig_or_ax, "figure") and not isinstance(fig_or_ax, plt.Figure) else fig_or_ax
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path
