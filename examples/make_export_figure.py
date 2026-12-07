# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Regenerate docs/figures/export_adaptive.png (design export on an adaptive mesh), used in
docs/user-guide/export.md. Runs examples/bracket_topology_adaptive.json (about a minute).

    python examples/make_export_figure.py
"""
import os
import tempfile

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection

from osop.export import ExportOptions, design_contours
from osop.io import read_vtu
from osop.workflow import load_project, run_project

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "docs", "figures", "export_adaptive.png")

run = os.path.join(tempfile.mkdtemp(prefix="osop_"), "bracket_adaptive")
res = run_project(load_project(os.path.join(HERE, "bracket_topology_adaptive.json")), run, verbose=False)
ex = res["results"]["export"]
m, _, cd = read_vtu(os.path.join(run, "results.vtu"))
x = cd["density"]
X, T = m.nodes[:, :2], m.elements[:, :3]
grey = plt.cm.Greys(np.clip(x, 0, 1) * 0.85)

fig, axs = plt.subplots(1, 2, figsize=(15, 5.2))
axs[0].add_collection(PolyCollection(X[T], facecolors=grey, edgecolors="tab:blue", linewidths=0.15))
axs[0].set_title(f"Adaptive mesh (last cycle): {m.n_elements} triangles\n"
                 "fine along the design boundary, coarse in the void")
axs[1].add_collection(PolyCollection(X[T], facecolors=grey, edgecolors="none"))
V, rings, _, keep, _ = design_contours(m, x, ExportOptions())
for i, holes in keep:
    for k in [i] + holes:
        q = V[rings[k] + [rings[k][0]]]
        axs[1].plot(q[:, 0], q[:, 1], "r-", lw=1.2)
axs[1].set_title(f"Exported contour (red): design.step, design.stl\n"
                 f"volume fraction {ex['volume_fraction']:.3f} (design {ex['design_volume_fraction']:.3f}), "
                 f"{ex['n_holes']} holes")
for ax in axs:
    ax.set_aspect("equal")
    ax.autoscale()
    ax.axis("off")
fig.tight_layout()
fig.savefig(OUT, dpi=110, bbox_inches="tight")
print("written", os.path.abspath(OUT))
