# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Input/output: VTK (.vtu) export for ParaView, JSON, and CalculiX cross-checking."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile

import numpy as np

from .model import Material, Mesh

VTK_CELL = {"bar2": 3, "tri3": 5, "quad4": 9, "tet4": 10, "tri6": 22, "tet10": 24, "quad8": 23,
            "quad9": 28, "hex8": 12, "hex20": 25}


def write_vtu(path: str, mesh: Mesh, point_data: dict | None = None, cell_data: dict | None = None):
    """Write an ASCII VTK UnstructuredGrid file (opens in ParaView)."""
    pts = np.zeros((mesh.n_nodes, 3))
    pts[:, : mesh.dim] = mesh.nodes
    nen = mesh.elements.shape[1]

    def arr(name, a):
        a = np.asarray(a, float)
        if a.ndim == 2 and a.shape[1] == 2:  # pad 2D vectors to 3 components for ParaView
            a = np.column_stack([a, np.zeros(len(a))])
        nc = 1 if a.ndim == 1 else a.shape[1]
        body = " ".join(f"{v:.9g}" for v in a.ravel())
        return f'<DataArray type="Float64" Name="{name}" NumberOfComponents="{nc}" format="ascii">{body}</DataArray>'

    parts = [
        '<?xml version="1.0"?>',
        '<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">',
        "<UnstructuredGrid>",
        f'<Piece NumberOfPoints="{mesh.n_nodes}" NumberOfCells="{mesh.n_elements}">',
        "<Points>", arr("Points", pts), "</Points>",
        "<Cells>",
        '<DataArray type="Int64" Name="connectivity" format="ascii">'
        + " ".join(map(str, mesh.elements.ravel())) + "</DataArray>",
        '<DataArray type="Int64" Name="offsets" format="ascii">'
        + " ".join(map(str, nen * np.arange(1, mesh.n_elements + 1))) + "</DataArray>",
        '<DataArray type="UInt8" Name="types" format="ascii">'
        + " ".join([str(VTK_CELL[mesh.etype])] * mesh.n_elements) + "</DataArray>",
        "</Cells>",
        "<PointData>", *[arr(k, v) for k, v in (point_data or {}).items()], "</PointData>",
        "<CellData>", *[arr(k, v) for k, v in (cell_data or {}).items()], "</CellData>",
        "</Piece>", "</UnstructuredGrid>", "</VTKFile>",
    ]
    with open(path, "w") as f:
        f.write("\n".join(parts))
    return path


def read_vtu(path: str) -> tuple[Mesh, dict, dict]:
    """Read a VTU file written by :func:`write_vtu` -> (mesh, point_data, cell_data)."""
    txt = open(path).read()

    def arrays(section):
        m = re.search(rf"<{section}>(.*?)</{section}>", txt, re.S)
        out = {}
        for name, nc, body in re.findall(r'<DataArray type="\w+" Name="([^"]+)" NumberOfComponents="(\d+)" '
                                         r'format="ascii">(.*?)</DataArray>', m.group(1) if m else "", re.S):
            a = np.array(body.split(), float)
            out[name] = a.reshape(-1, int(nc)) if int(nc) > 1 else a
        return out

    pts = arrays("Points")["Points"]
    conn = np.array(re.search(r'Name="connectivity" format="ascii">(.*?)</DataArray>', txt, re.S).group(1).split(), int)
    types = np.array(re.search(r'Name="types" format="ascii">(.*?)</DataArray>', txt, re.S).group(1).split(), int)
    inv = {v: k for k, v in VTK_CELL.items()}
    if len(set(types.tolist())) != 1:
        raise ValueError("mixed cell types are not supported")
    etype = inv[int(types[0])]
    from .model import NODES_PER_ELEMENT
    dim = 3 if etype in ("tet4", "tet10", "hex8", "hex20") else 2
    if dim == 2 and np.any(np.abs(pts[:, 2]) > 0):
        dim = 3
    mesh = Mesh(nodes=pts[:, :dim].copy(), elements=conn.reshape(-1, NODES_PER_ELEMENT[etype]), etype=etype)
    return mesh, arrays("PointData"), arrays("CellData")


class NumpyEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return super().default(o)


def write_json(path: str, data) -> str:
    with open(path, "w") as f:
        json.dump(data, f, indent=2, cls=NumpyEncoder, ensure_ascii=False)
    return path


# --------------------------------------------------------------------------- CalculiX
CCX_ELEMENT = {"tri3": "CPS3", "quad4": "CPS4", "tet4": "C3D4", "tri6": "CPS6", "tet10": "C3D10",
               "quad8": "CPS8", "hex8": "C3D8", "hex20": "C3D20"}


def write_ccx_inp(path: str, mesh: Mesh, material: Material, F: np.ndarray,
                  fixed: np.ndarray, values: np.ndarray):
    """Write a CalculiX input deck with the *same* nodal loads and constraints as OSOP."""
    if mesh.etype not in CCX_ELEMENT:
        raise ValueError(f"no CalculiX element for {mesh.etype}")
    if mesh.dim == 2 and material.plane != "stress":
        raise ValueError("only plane stress is exported for 2D")
    d = mesh.dim
    lines = ["*HEADING", "OSOP cross-check", "*NODE, NSET=NALL"]
    for i, x in enumerate(mesh.nodes):
        xyz = list(x) + [0.0] * (3 - d)
        lines.append(f"{i + 1}, {xyz[0]:.15g}, {xyz[1]:.15g}, {xyz[2]:.15g}")
    lines.append(f"*ELEMENT, TYPE={CCX_ELEMENT[mesh.etype]}, ELSET=EALL")
    for i, e in enumerate(mesh.elements):
        ids = [str(i + 1)] + [str(n + 1) for n in e]
        # CalculiX reads at most 16 entries per line: continue long records on the next line
        lines += [", ".join(ids[k:k + 16]) + ("," if k + 16 < len(ids) else "") for k in range(0, len(ids), 16)]
    lines += ["*MATERIAL, NAME=MAT", "*ELASTIC", f"{material.E:.15g}, {material.nu:.15g}",
              "*SOLID SECTION, ELSET=EALL, MATERIAL=MAT"]
    if d == 2:
        lines.append(f"{material.thickness:.15g}")
    lines += ["*STEP", "*STATIC", "*BOUNDARY"]
    for dof, v in zip(fixed, values):
        n, c = divmod(int(dof), d)
        lines.append(f"{n + 1}, {c + 1}, {c + 1}, {v:.15g}")
    lines.append("*CLOAD")
    for dof in np.flatnonzero(np.abs(F) > 0):
        n, c = divmod(int(dof), d)
        lines.append(f"{n + 1}, {c + 1}, {F[dof]:.15g}")
    lines += ["*NODE PRINT, NSET=NALL", "U", "*END STEP"]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return path


def ccx_available() -> bool:
    return shutil.which("ccx") is not None


def run_ccx(mesh: Mesh, material: Material, F, fixed, values, workdir: str | None = None) -> np.ndarray:
    """Solve the same discrete problem with CalculiX; returns the displacement vector."""
    wd = workdir or tempfile.mkdtemp(prefix="osop_ccx_")
    os.makedirs(wd, exist_ok=True)
    write_ccx_inp(os.path.join(wd, "job.inp"), mesh, material, F, fixed, values)
    proc = subprocess.run(["ccx", "-i", "job"], cwd=wd, capture_output=True, text=True,
                          env={**os.environ, "OMP_NUM_THREADS": "1"})
    if proc.returncode != 0 or not os.path.exists(os.path.join(wd, "job.dat")):
        raise RuntimeError("CalculiX failed:\n" + proc.stdout[-2000:] + proc.stderr[-2000:])
    u = np.zeros((mesh.n_nodes, 3))
    with open(os.path.join(wd, "job.dat")) as f:
        for line in f:
            m = re.match(r"^\s*(\d+)\s+(\S+)\s+(\S+)\s+(\S+)\s*$", line)
            if m:
                n = int(m.group(1)) - 1
                if 0 <= n < mesh.n_nodes:
                    u[n] = [float(m.group(k).replace("D", "E")) for k in (2, 3, 4)]
    return u[:, : mesh.dim].ravel()
