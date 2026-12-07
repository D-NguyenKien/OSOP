# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Figure docs/figures/step_files.png: two exported design.step files read back with
OpenCASCADE (through Gmsh) and drawn. Run the examples first:

    osop run examples/bracket_topology_adaptive.json -o results/bracket_adaptive
    osop run examples/lbracket3d_adaptive.json -o results/lbracket3d_adaptive
    python examples/make_step_figure.py results/bracket_adaptive results/lbracket3d_adaptive
"""
import os
import sys

import gmsh
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "docs", "figures", "step_files.png")


def read_step(path, size):
    """Import a STEP file, count its entities and mesh its surfaces for drawing."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.occ.importShapes(path)
    gmsh.model.occ.synchronize()
    count = {d: len(gmsh.model.getEntities(d)) for d in (3, 2, 1)}
    gmsh.option.setNumber("Mesh.MeshSizeMax", size)
    gmsh.model.mesh.generate(2)
    tags, X, _ = gmsh.model.mesh.getNodes()
    X = X.reshape(-1, 3)
    index = np.zeros(int(tags.max()) + 1, int)
    index[tags.astype(int)] = np.arange(len(tags))
    tris = []
    for _, t in gmsh.model.getEntities(2):
        types, _, nodes = gmsh.model.mesh.getElements(2, t)
        for e, n in zip(types, nodes):
            if e == 2:
                tris.append(index[n.astype(int)].reshape(-1, 3))
    gmsh.finalize()
    return X, np.vstack(tris), count


def draw(ax, X, T, edges, title, view):
    n = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]
    light = np.array([0.35, -0.45, 0.82]) / np.linalg.norm([0.35, -0.45, 0.82])
    ax.add_collection3d(Poly3DCollection(X[T], facecolors=plt.cm.Blues(0.3 + 0.6 * np.abs(n @ light)),
                                         edgecolor=edges, linewidths=0.05))
    lo, hi = X.min(0), X.max(0)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(tuple(hi - lo), zoom=1.1)
    ax.view_init(*view)
    ax.set_axis_off()
    ax.set_title(title, fontsize=10)


def main(run_2d, run_3d):
    fig = plt.figure(figsize=(15, 6))
    X, T, c = read_step(os.path.join(run_2d, "design.step"), 1.5)
    draw(fig.add_subplot(1, 2, 1, projection="3d"), X, T, "none",
         f"2D design extruded: {c[3]} solid, {c[2]} faces, {c[1]} edges\n(B-spline edges along the design "
         f"boundary, straight lines on the domain boundary)", (35, -60))
    X, T, c = read_step(os.path.join(run_3d, "design.step"), 50.0)
    draw(fig.add_subplot(1, 2, 2, projection="3d"), X, T, (0, 0, 0, 0.12),
         f"3D design: {c[3]} solid, {c[2]} planar triangular faces\n(faceted B-rep, the same surface as design.stl)",
         (28, -55))
    fig.tight_layout()
    fig.savefig(OUT, dpi=100, bbox_inches="tight")
    print("written", os.path.abspath(OUT))


if __name__ == "__main__":
    main(*sys.argv[1:3])
