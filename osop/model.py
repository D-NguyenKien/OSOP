# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Common data model shared by every OSOP module.

Geometry -> Mesh -> Material/BCs/Loads -> Results, plus provenance.
Everything here is plain numpy + dataclasses so it can be serialised and
inspected without the solver.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

# number of nodes per element type
NODES_PER_ELEMENT = {"bar2": 2, "tri3": 3, "tri6": 6, "quad4": 4, "quad8": 8, "quad9": 9,
                     "tet4": 4, "tet10": 10, "hex8": 8, "hex20": 20}
# linear element with the same corners (quadratic -> linear)
LINEAR_TYPE = {"tri6": "tri3", "tet10": "tet4", "quad8": "quad4", "quad9": "quad4", "hex20": "hex8"}


@dataclass
class Mesh:
    """Finite element mesh.

    nodes      : (n_nodes, dim) coordinates
    elements   : (n_elem, nen) connectivity (0-based)
    etype      : 'bar2' | 'tri3' | 'tri6' | 'quad4' | 'quad8' | 'quad9' | 'tet4' | 'tet10' |
                 'hex8' | 'hex20'
    node_sets  : named node index arrays (from Gmsh physical groups)
    facet_sets : named boundary facets (lines in 2D, triangles or quadrilaterals in 3D)
    element_sets : named element index arrays (regions)
    """

    nodes: np.ndarray
    elements: np.ndarray
    etype: str
    node_sets: dict[str, np.ndarray] = field(default_factory=dict)
    facet_sets: dict[str, np.ndarray] = field(default_factory=dict)
    element_sets: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self):
        self.nodes = np.asarray(self.nodes, dtype=float)
        self.elements = np.asarray(self.elements, dtype=np.int64)
        if self.etype not in NODES_PER_ELEMENT:
            raise ValueError(f"unknown element type {self.etype!r}")
        if self.elements.shape[1] != NODES_PER_ELEMENT[self.etype]:
            raise ValueError("connectivity does not match element type")

    @property
    def dim(self) -> int:
        return self.nodes.shape[1]

    @property
    def n_nodes(self) -> int:
        return self.nodes.shape[0]

    @property
    def n_elements(self) -> int:
        return self.elements.shape[0]

    @property
    def n_dofs(self) -> int:
        return self.n_nodes * self.dim

    @property
    def order(self) -> int:
        """Polynomial order of the elements (1 linear, 2 quadratic)."""
        return 2 if self.etype in LINEAR_TYPE else 1

    @property
    def corner_elements(self) -> np.ndarray:
        """Connectivity restricted to the corner (vertex) nodes."""
        return self.elements[:, : NODES_PER_ELEMENT[LINEAR_TYPE.get(self.etype, self.etype)]]

    def linear(self) -> "Mesh":
        """The linear mesh on the corner nodes (same node numbering; mid-nodes unused)."""
        if self.order == 1:
            return self
        return Mesh(self.nodes, self.corner_elements, LINEAR_TYPE[self.etype], self.node_sets,
                    {}, self.element_sets)

    def centroids(self) -> np.ndarray:
        return self.nodes[self.corner_elements].mean(axis=1)

    def measures(self) -> np.ndarray:
        """Element length (bar), area (2D) or volume (3D)."""
        if self.order == 2 or self.etype == "hex8":  # isoparametric integration (curved edges included)
            from .fem.elements import shape_gradients
            return shape_gradients(self)[1].sum(axis=1)
        X = self.nodes[self.elements]
        if self.etype == "bar2":
            return np.linalg.norm(X[:, 1] - X[:, 0], axis=1)
        if self.etype == "tri3":
            a, b = X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]
            return 0.5 * np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
        if self.etype == "quad4":
            x, y = X[..., 0], X[..., 1]
            return 0.5 * np.abs(
                (x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0])
                + (x[:, 1] * y[:, 2] - x[:, 2] * y[:, 1])
                + (x[:, 2] * y[:, 3] - x[:, 3] * y[:, 2])
                + (x[:, 3] * y[:, 0] - x[:, 0] * y[:, 3])
            )
        if self.etype == "tet4":
            a, b, c = X[:, 1] - X[:, 0], X[:, 2] - X[:, 0], X[:, 3] - X[:, 0]
            return np.abs(np.einsum("ij,ij->i", a, np.cross(b, c))) / 6.0
        raise ValueError(self.etype)

    def element_size(self) -> np.ndarray:
        """Characteristic element size h_e (comparable with the Gmsh target size)."""
        m = self.measures()
        if self.etype == "bar2":
            return m
        # edge length of the equilateral triangle / regular tetrahedron of the same measure
        factor = {"tri3": 1.52, "tri6": 1.52, "tet4": 2.04, "tet10": 2.04}.get(self.etype, 1.0)
        return m ** (1.0 / self.dim) * factor

    def nodes_where(self, predicate: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
        """Indices of nodes whose coordinates satisfy predicate(xyz)->bool array."""
        return np.flatnonzero(predicate(self.nodes))

    def summary(self) -> dict:
        return {
            "etype": self.etype,
            "dim": self.dim,
            "n_nodes": int(self.n_nodes),
            "n_elements": int(self.n_elements),
            "n_dofs": int(self.n_dofs),
            "node_sets": {k: int(len(v)) for k, v in self.node_sets.items()},
            "facet_sets": {k: int(len(v)) for k, v in self.facet_sets.items()},
        }


@dataclass
class Material:
    """Isotropic material: linear elasticity, thermal and plasticity properties."""

    E: float
    nu: float
    rho: float = 0.0
    thickness: float = 1.0  # used by 2D elements and as area for bars
    plane: str = "stress"  # 'stress' | 'strain' (2D only)
    name: str = "material"
    k: float = 0.0          # thermal conductivity
    cp: float = 0.0         # specific heat capacity (per unit mass)
    alpha: float = 0.0      # coefficient of thermal expansion
    sigma_y: float = 0.0    # initial yield stress (J2 plasticity; 0 = elastic)
    H: float = 0.0          # linear isotropic hardening modulus

    def thermal_strain(self, dim: int) -> np.ndarray:
        """Voigt strain produced by a unit temperature rise, including the plane-strain
        constraint: sigma_thermal = -D @ (thermal_strain * dT)."""
        if dim == 3:
            return self.alpha * np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
        f = 1.0 if self.plane == "stress" else 1.0 + self.nu
        return f * self.alpha * np.array([1.0, 1.0, 0.0])

    def D(self, dim: int) -> np.ndarray:
        """Constitutive matrix (Voigt notation, engineering shear strain)."""
        E, nu = self.E, self.nu
        if dim == 2:
            if self.plane == "stress":
                c = E / (1 - nu**2)
                return c * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
            c = E / ((1 + nu) * (1 - 2 * nu))
            return c * np.array([[1 - nu, nu, 0], [nu, 1 - nu, 0], [0, 0, (1 - 2 * nu) / 2]])
        lam = E * nu / ((1 + nu) * (1 - 2 * nu))
        mu = E / (2 * (1 + nu))
        D = np.zeros((6, 6))
        D[:3, :3] = lam
        D[np.arange(3), np.arange(3)] = lam + 2 * mu
        D[np.arange(3, 6), np.arange(3, 6)] = mu
        return D


@dataclass
class DirichletBC:
    nodes: np.ndarray
    components: tuple[int, ...]  # e.g. (0, 1) for ux, uy
    value: float | Callable[[np.ndarray], np.ndarray] = 0.0  # const or f(xyz)->(n, ncomp)


@dataclass
class NodalLoad:
    """Total force `vector` distributed equally over `nodes`."""

    nodes: np.ndarray
    vector: np.ndarray


@dataclass
class TractionLoad:
    """Surface traction on boundary facets.

    traction: constant vector or callable f(points (n,dim)) -> (n,dim)
    """

    facets: np.ndarray
    traction: np.ndarray | Callable[[np.ndarray], np.ndarray]


@dataclass
class PressureLoad:
    """Pressure p on boundary facets (p > 0 pushes into the body: traction -p n with the
    outward normal n). p: constant or callable f(points (n,dim)) -> (n,)."""

    facets: np.ndarray
    p: float | Callable[[np.ndarray], np.ndarray]


@dataclass
class LoadCase:
    bcs: list[DirichletBC] = field(default_factory=list)
    loads: list = field(default_factory=list)
    name: str = "loadcase"
