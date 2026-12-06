# Copyright (c) 2026 Dr. D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Regenerate the CAD/mesh and FEM figures used in docs/TECHNICAL_REPORT.md.

    python examples/make_figures.py
"""
import os

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from osop import mesh as M, viz
from osop.fem import element_stress, nodal_average, solve, von_mises
from osop.workflow import build_loadcase_fn, build_material, load_project

OUT = os.path.join(os.path.dirname(__file__), "..", "docs", "figures")
os.makedirs(OUT, exist_ok=True)

# --- CAD -> mesh (2D tri, 2D quad, local refinement, 3D tet)
spec = {"type": "bracket"}
fig, axs = plt.subplots(2, 2, figsize=(12, 6.5))
m_tri = M.generate(spec, h=4.0)
viz.plot_mesh(m_tri, ax=axs[0, 0], highlight={"bolt1": "#c0392b", "bolt2": "#c0392b", "load": "#27ae60"},
              title=f"tri3, h=4: {m_tri.n_elements} elements (red: bolt holes, green: load hole)")
m_quad = M.generate(spec, h=4.0, quad=True)
viz.plot_mesh(m_quad, ax=axs[0, 1], title=f"quad4: {m_quad.n_elements} elements")
m_ref = M.generate(spec, h=4.0, refine=[{"near": n, "size": 0.6, "dist": 10} for n in ("bolt1", "bolt2", "load")])
viz.plot_mesh(m_ref, ax=axs[1, 0], lw=0.15, title=f"local refinement near holes: {m_ref.n_elements} elements")
rings = m_tri.element_sets["rings"]
c = np.zeros(m_tri.n_elements)
c[rings] = 1
viz.plot_field(m_tri, c, ax=axs[1, 1], cmap="Blues", title="regions: design (white) / solid rings (blue)",
               vmin=0, vmax=1.5, edges=True)
viz.save(fig, os.path.join(OUT, "cad_mesh_2d.png"))

m3d = M.generate({"type": "bracket3d"}, h=3.0)
fig = plt.figure(figsize=(9, 5))
ax = fig.add_subplot(projection="3d")
faces = np.sort(m3d.elements[:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]].reshape(-1, 3), axis=1)
u, cnt = np.unique(faces, axis=0, return_counts=True)
bnd = u[cnt == 1]
tri = m3d.nodes[bnd]
nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
nrm /= np.linalg.norm(nrm, axis=1)[:, None]
shade = 0.35 + 0.65 * np.abs(nrm @ np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8]))
cols = plt.cm.Blues(0.25 + 0.6 * shade)
ax.add_collection3d(Poly3DCollection(tri, facecolors=cols, edgecolor="#2c5d8f", linewidths=0.05))
ax.view_init(elev=50, azim=-70)
ax.set_xlim(0, 120)
ax.set_ylim(0, 60)
ax.set_zlim(-26, 34)
ax.set_box_aspect((2, 1, 1))
ax.set_title(f"3D bracket (OCC solid -> tet4): {m3d.n_elements} elements, {m3d.n_dofs} DOF")
viz.save(fig, os.path.join(OUT, "cad_mesh_3d.png"))

# --- FEM: stress result of the bracket project
p = load_project(os.path.join(os.path.dirname(__file__), "bracket_fem.json"))
from osop.workflow import build_mesh  # noqa: E402
m = build_mesh(p)
mat = build_material(p)
r = solve(m, mat, build_loadcase_fn(p)(m))
vm = nodal_average(m, von_mises(element_stress(m, mat, r.u)))
ax = viz.plot_field(m, vm, title=f"bracket, 1 kN: von Mises [MPa], max {vm.max():.1f}; {m.n_dofs} DOF",
                    cmap="turbo")
viz.save(ax, os.path.join(OUT, "fem_bracket_vonmises.png"))
print("figures written to", os.path.abspath(OUT))
