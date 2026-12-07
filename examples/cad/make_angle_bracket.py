# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Writes examples/cad/angle_bracket.step: an angle bracket (base plate 80 x 40 x 8 with two
bolt holes, upright web 8 x 40 x 50 with a load hole, fillet radius 6 at the inner corner),
used as an imported CAD part by the robustness campaign."""
import os
import sys

import gmsh


def main(path):
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    occ = gmsh.model.occ
    base = occ.addBox(0, 0, 0, 80, 40, 8)
    web = occ.addBox(0, 0, 0, 8, 40, 58)
    out, _ = occ.fuse([(3, base)], [(3, web)])
    occ.synchronize()
    # fillet along the inner corner edge (x = 8, z = 8, along y)
    edge = [e for _, e in gmsh.model.getEntitiesInBoundingBox(7.9, -0.1, 7.9, 8.1, 40.1, 8.1, 1)]
    out = occ.fillet([t for _, t in out], edge, [6.0])
    holes = [occ.addCylinder(x, 20, -1, 0, 0, 10, 5) for x in (40, 66)]
    load = occ.addCylinder(-1, 20, 44, 10, 0, 0, 6)
    occ.cut(out, [(3, t) for t in holes + [load]])
    occ.synchronize()
    gmsh.write(path)
    gmsh.finalize()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "angle_bracket.step"))
