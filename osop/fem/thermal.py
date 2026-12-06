# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Heat conduction (steady and transient) and thermal stress.

Scalar conduction  -div(k grad T) = Q  (steady)  and  rho cp dT/dt - div(k grad T) = Q
(transient, theta-method), on any continuum element of osop.fem.elements, with:

* prescribed temperatures      FixedTemperature(nodes, value)
* prescribed heat flux         HeatFlux(facets, q)          (q > 0 enters the body)
* convection                   Convection(facets, h, T_inf) (q = h (T_inf - T))
* volumetric heat source       HeatSource(Q, elements=None)

In 2D the thickness t of the material multiplies volumes and boundary lengths, so fluxes
are per unit area of the real (thick) boundary. Thermal stress adds the equivalent nodal
forces of the free thermal strain alpha * (T - T_ref) to a static load case.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ..model import LoadCase, Material, Mesh
from .elements import _B_from_grads, element_dofs, quadrature, reference_shape, shape_gradients
from .solver import Assembler, FEResult, _facet_rule, assemble_loads, dirichlet_dofs, solve_system


@dataclass
class FixedTemperature:
    nodes: np.ndarray
    value: float | Callable[[np.ndarray], np.ndarray] = 0.0   # const or f(xyz) -> (n,)


@dataclass
class HeatFlux:
    facets: np.ndarray
    q: float | Callable[[np.ndarray], np.ndarray]             # inward flux per unit area


@dataclass
class Convection:
    facets: np.ndarray
    h: float                                                   # film coefficient
    T_inf: float = 0.0                                         # ambient temperature


@dataclass
class HeatSource:
    Q: float | Callable[[np.ndarray], np.ndarray]             # heat generated per unit volume
    elements: np.ndarray | None = None                         # default: all elements


@dataclass
class ThermalCase:
    temperatures: list = field(default_factory=list)          # FixedTemperature
    loads: list = field(default_factory=list)                 # HeatFlux, Convection, HeatSource


@dataclass
class ThermalResult:
    mesh: Mesh
    T: np.ndarray
    heat_rate: np.ndarray                                      # nodal reactions (heat entering at fixed T)
    stats: dict = field(default_factory=dict)

    def flux(self, material: Material) -> np.ndarray:
        """Heat flux -k grad T at the element centroids (ne, dim)."""
        dN, _ = shape_gradients(self.mesh, "centroid")
        return -material.k * np.einsum("egnd,en->ed", dN, self.T[self.mesh.elements])


def _thick(mesh: Mesh, material: Material) -> float:
    return material.thickness if mesh.dim == 2 else 1.0


def conductivity_matrices(mesh: Mesh, material: Material) -> np.ndarray:
    """Element conductivity matrices (ne, nen, nen): t * int k grad N grad N^T dV."""
    if material.k <= 0:
        raise ValueError("heat conduction needs a positive conductivity k")
    dN, w = shape_gradients(mesh)
    return _thick(mesh, material) * material.k * np.einsum("eg,egad,egbd->eab", w, dN, dN, optimize=True)


def capacity_matrices(mesh: Mesh, material: Material) -> np.ndarray:
    """Consistent element heat-capacity matrices (ne, nen, nen): t * int rho cp N N^T dV."""
    if material.rho * material.cp <= 0:
        raise ValueError("transient heat conduction needs positive rho and cp")
    pts, wts = quadrature(mesh.etype, "accurate")
    N, _ = reference_shape(mesh.etype, pts)
    _, jw = shape_gradients(mesh, points=(pts, wts))
    return _thick(mesh, material) * material.rho * material.cp * np.einsum("eq,qa,qb->eab", jw, N, N)


def _assemble_scalar(mesh: Mesh, Ke: np.ndarray) -> sp.csr_matrix:
    el = mesh.elements
    nen = el.shape[1]
    rows = np.repeat(el, nen, axis=1).ravel()
    cols = np.tile(el, (1, nen)).ravel()
    return sp.coo_matrix((Ke.ravel(), (rows, cols)), shape=(mesh.n_nodes, mesh.n_nodes)).tocsr()


def _facet_data(mesh: Mesh, facets: np.ndarray, thickness: float):
    """Shape functions (nq, nfn), quadrature points (nf, nq, dim) and weights*jacobian (nf, nq)."""
    fac = np.asarray(facets)
    X = mesh.nodes[fac]
    N, dNr, w = _facet_rule(mesh.dim, fac.shape[1])
    T = np.einsum("qna,fnd->fqda", dNr, X)
    if mesh.dim == 2:
        jac = np.linalg.norm(T[..., 0], axis=2) * thickness
    else:
        jac = np.linalg.norm(np.cross(T[..., 0], T[..., 1]), axis=2)
    return N, np.einsum("qn,fnd->fqd", N, X), w[None, :] * jac


def _field(value, pts: np.ndarray) -> np.ndarray:
    if callable(value):
        return np.asarray(value(pts.reshape(-1, pts.shape[-1])), float).reshape(pts.shape[:-1])
    return np.full(pts.shape[:-1], float(value))


def thermal_system(mesh: Mesh, material: Material, case: ThermalCase):
    """Conductivity matrix (with convection) and heat load vector."""
    t = _thick(mesh, material)
    K = _assemble_scalar(mesh, conductivity_matrices(mesh, material))
    q = np.zeros(mesh.n_nodes)
    extra = []
    for ld in case.loads:
        if isinstance(ld, HeatSource):
            el = np.arange(mesh.n_elements) if ld.elements is None else np.asarray(ld.elements)
            sub = Mesh(mesh.nodes, mesh.elements[el], mesh.etype)
            pts, wts = quadrature(mesh.etype, "accurate")
            N, _ = reference_shape(mesh.etype, pts)
            _, jw = shape_gradients(sub, points=(pts, wts))
            xq = np.einsum("qn,end->eqd", N, mesh.nodes[sub.elements])
            fe = t * np.einsum("eq,eq,qn->en", jw, _field(ld.Q, xq), N)
            np.add.at(q, sub.elements, fe)
        elif isinstance(ld, (HeatFlux, Convection)):
            fac = np.asarray(ld.facets)
            N, xq, jw = _facet_data(mesh, fac, t)
            if isinstance(ld, HeatFlux):
                np.add.at(q, fac, np.einsum("fq,fq,qn->fn", jw, _field(ld.q, xq), N))
            else:
                np.add.at(q, fac, ld.h * ld.T_inf * np.einsum("fq,qn->fn", jw, N))
                He = ld.h * np.einsum("fq,qa,qb->fab", jw, N, N)
                nf = fac.shape[1]
                extra.append(sp.coo_matrix((He.ravel(), (np.repeat(fac, nf, axis=1).ravel(),
                                                         np.tile(fac, (1, nf)).ravel())),
                                           shape=K.shape))
        else:
            raise TypeError(f"unknown thermal load {type(ld)}")
    for H in extra:
        K = K + H.tocsr()
    return K.tocsr(), q


def _fixed(mesh: Mesh, case: ThermalCase):
    vals = {}
    for bc in case.temperatures:
        nodes = np.atleast_1d(bc.nodes)
        v = (np.asarray(bc.value(mesh.nodes[nodes]), float).reshape(-1) if callable(bc.value)
             else np.full(len(nodes), float(bc.value)))
        vals.update(zip(nodes.tolist(), v.tolist()))
    dofs = np.array(sorted(vals), dtype=np.int64)
    return dofs, np.array([vals[d] for d in dofs])


def solve_heat(mesh: Mesh, material: Material, case: ThermalCase, method: str = "direct") -> ThermalResult:
    """Steady-state heat conduction."""
    t0 = time.perf_counter()
    K, q = thermal_system(mesh, material, case)
    fixed, vals = _fixed(mesh, case)
    if len(fixed) == 0 and not any(isinstance(ld, Convection) for ld in case.loads):
        raise ValueError("steady conduction needs a fixed temperature or a convection boundary")
    T = solve_system(K, q, fixed, vals, method)
    R = K @ T - q
    rate = np.zeros_like(R)
    rate[fixed] = R[fixed]
    return ThermalResult(mesh, T, rate, {"n_nodes": int(mesh.n_nodes), "t_solve": time.perf_counter() - t0})


@dataclass
class TransientResult:
    mesh: Mesh
    times: np.ndarray
    T: np.ndarray            # (n_saved, n_nodes)


def solve_heat_transient(mesh: Mesh, material: Material, case: ThermalCase, T0, dt: float, n_steps: int,
                         theta: float = 1.0, save_every: int = 1,
                         amplitude: Callable[[float], float] | None = None) -> TransientResult:
    """Transient conduction with the theta-method (theta = 1/2 Crank-Nicolson, 1 backward Euler):

        (C + theta dt K) T_{n+1} = (C - (1 - theta) dt K) T_n + dt (theta q_{n+1} + (1 - theta) q_n)

    T0 is a constant or an array of nodal values. The heat loads are scaled by amplitude(t)
    (default 1); fixed temperatures are imposed at every step. Backward Euler (default) is
    L-stable and suits sudden changes (e.g. a boundary temperature step); Crank-Nicolson is
    second-order accurate for smooth data but oscillates after such steps.
    """
    if not 0.0 <= theta <= 1.0:
        raise ValueError("theta must lie in [0, 1]")
    K, q = thermal_system(mesh, material, case)
    C = _assemble_scalar(mesh, capacity_matrices(mesh, material))
    fixed, vals = _fixed(mesh, case)
    T = np.full(mesh.n_nodes, float(T0)) if np.isscalar(T0) else np.asarray(T0, float).copy()
    T[fixed] = vals
    amp = amplitude or (lambda _t: 1.0)
    A = (C + theta * dt * K).tocsr()
    Bm = (C - (1 - theta) * dt * K).tocsr()
    free = np.setdiff1d(np.arange(mesh.n_nodes), fixed)
    lu = spla.splu(A[free][:, free].tocsc())
    Afx = A[free][:, fixed]
    times, saved = [0.0], [T.copy()]
    for n in range(n_steps):
        t_n, t_np1 = n * dt, (n + 1) * dt
        rhs = Bm @ T + dt * (theta * amp(t_np1) + (1 - theta) * amp(t_n)) * q
        T = T.copy()
        T[free] = lu.solve(rhs[free] - Afx @ vals)
        if (n + 1) % save_every == 0 or n == n_steps - 1:
            times.append(t_np1)
            saved.append(T.copy())
    return TransientResult(mesh, np.array(times), np.array(saved))


# ----------------------------------------------------------------------------- thermal stress
def _temperature_at_points(mesh: Mesh, T: np.ndarray, pts) -> np.ndarray:
    N, _ = reference_shape(mesh.etype, pts)
    return np.einsum("qn,en->eq", N, np.asarray(T)[mesh.elements])


def thermal_forces(mesh: Mesh, material: Material, T: np.ndarray, T_ref: float = 0.0) -> np.ndarray:
    """Equivalent nodal forces of the free thermal strain: f = int B^T D eps_th dV."""
    from .elements import quadrature as _q
    pts, wts = _q(mesh.etype, "stiffness")
    dN, w = shape_gradients(mesh, points=(pts, wts))
    B = _B_from_grads(dN)
    dT = _temperature_at_points(mesh, T, pts) - T_ref                  # (ne, ngp)
    sig_th = np.einsum("st,t->s", material.D(mesh.dim), material.thermal_strain(mesh.dim))
    fe = _thick(mesh, material) * np.einsum("eg,eg,egsi,s->ei", w, dT, B, sig_th)
    F = np.zeros(mesh.n_dofs)
    np.add.at(F, element_dofs(mesh), fe)
    return F


def solve_thermal_stress(mesh: Mesh, material: Material, loadcase: LoadCase, T: np.ndarray,
                         T_ref: float = 0.0, method: str = "direct") -> FEResult:
    """Static analysis with mechanical loads plus the thermal strain alpha (T - T_ref)."""
    t0 = time.perf_counter()
    asm = Assembler(mesh, material)
    K = asm.K()
    F = assemble_loads(mesh, loadcase, material.thickness) + thermal_forces(mesh, material, T, T_ref)
    fixed, vals = dirichlet_dofs(mesh, loadcase.bcs)
    if len(fixed) == 0:
        raise ValueError("no Dirichlet boundary conditions: system is singular")
    u = solve_system(K, F, fixed, vals, method, nodes=mesh.nodes)
    R = K @ u - F
    reactions = np.zeros_like(R)
    reactions[fixed] = R[fixed]
    return FEResult(mesh=mesh, u=u, F=F, reactions=reactions, compliance=float(F @ u),
                    stats={"n_dofs": int(mesh.n_dofs), "t_solve": time.perf_counter() - t0})


def thermal_element_stress(mesh: Mesh, material: Material, u: np.ndarray, T: np.ndarray,
                           T_ref: float = 0.0) -> np.ndarray:
    """Centroid stress sigma = D (eps - eps_th) (ne, nstrain)."""
    pts, _ = quadrature(mesh.etype, "centroid")
    dN, _ = shape_gradients(mesh, "centroid")
    eps = np.einsum("egsi,ei->egs", _B_from_grads(dN), u[element_dofs(mesh)])[:, 0]
    dT = _temperature_at_points(mesh, T, pts)[:, 0] - T_ref
    eps_th = dT[:, None] * material.thermal_strain(mesh.dim)[None]
    return (eps - eps_th) @ material.D(mesh.dim).T
