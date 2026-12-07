# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Figure docs/figures/lbracket3d_adaptive.png: the 3D L-bracket optimized on the default
adaptive mesh and on a uniform mesh, with the exported STL designs. Run the two examples first
(about 4 minutes each):

    osop run examples/lbracket3d_adaptive.json -o results/lbracket3d_adaptive
    osop run examples/lbracket3d_uniform.json  -o results/lbracket3d_uniform
    python examples/make_lbracket3d_figure.py results/lbracket3d_adaptive results/lbracket3d_uniform

The same script draws docs/figures/lbracket3d_stress_ipopt.png from the runs of
lbracket3d_stress_ipopt.json with and without --no-adaptive (third argument: output file).
"""
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from osop.export import read_stl
from osop.io import read_vtu

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "docs", "figures", "lbracket3d_adaptive.png")   # or the 3rd argument


def front_face(run):
    """Triangles of the final tetrahedral mesh on the front face z = max, with the density
    of their tetrahedra."""
    m, _, cd = read_vtu(os.path.join(run, "results.vtu"))
    X, E = m.nodes, m.elements
    zf = X[:, 2].max()
    on = np.abs(X[:, 2] - zf) < 1e-6
    tri, dens = [], []
    for k, e in enumerate(E):
        f = [n for n in e if on[n]]
        if len(f) == 3:
            tri.append(f)
            dens.append(cd["density"][k])
    return X[:, :2], np.array(tri), np.array(dens)


def surface(ax, run, title):
    V, F = read_stl(os.path.join(run, "design.stl"))
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]
    light = np.array([0.35, -0.45, 0.82]) / np.linalg.norm([0.35, -0.45, 0.82])
    ax.add_collection3d(Poly3DCollection(V[F], facecolors=plt.cm.Blues(0.3 + 0.6 * np.abs(n @ light)),
                                         edgecolor="none"))
    lo, hi = V.min(0), V.max(0)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(tuple(hi - lo), zoom=1.15)
    ax.view_init(30, -55)
    ax.set_axis_off()
    ax.set_title(title, fontsize=10)


def main(adaptive_run, uniform_run, out=OUT):
    res = {k: json.load(open(os.path.join(r, "results.json"))) for k, r in
           (("a", adaptive_run), ("u", uniform_run))}
    fig = plt.figure(figsize=(15, 10.5))
    for col, (k, run) in enumerate((("a", adaptive_run), ("u", uniform_run))):
        P, T, d = front_face(run)
        r, mesh = res[k]["results"], res[k].get("final_mesh", res[k]["mesh"])
        ax = fig.add_subplot(2, 2, col + 1)
        ax.add_collection(PolyCollection(P[T], facecolors=plt.cm.Greys(np.clip(d, 0, 1) * 0.85),
                                         edgecolors="tab:blue", linewidths=0.12))
        ax.set_aspect("equal")
        ax.autoscale()
        ax.axis("off")
        ad = r.get("adaptive_mesh", {})
        if ad.get("used"):
            o = ad["options"]
            kind = f"adaptive mesh, h {o['h0']:g} -> {o['h_min']:g}"
        else:
            kind = f"uniform mesh, h = {json.load(open(os.path.join(run, 'project.json')))['mesh']['h']:g}"
        extra = f", max von Mises {r['max_von_mises']:.2f}" if "max_von_mises" in r else ""
        ax.set_title(f"{kind}: {mesh['n_elements']} tetrahedra, {mesh['n_dofs']} DOF; {res[k]['runtime_s']:.0f} s\n"
                     f"compliance {r['compliance']:.3f}{extra} (final mesh, front face)", fontsize=10)
        surface(fig.add_subplot(2, 2, col + 3, projection="3d"), run,
                f"exported design.stl / design.step: {r['export']['n_triangles']} triangles")
    fig.tight_layout()
    fig.savefig(out, dpi=100, bbox_inches="tight")
    print("written", os.path.abspath(out))


if __name__ == "__main__":
    main(*sys.argv[1:4])
