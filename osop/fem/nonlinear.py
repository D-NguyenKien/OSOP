# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""Nonlinear statics: geometric nonlinearity (hyperelasticity) and J2 plasticity.

* Hyperelasticity: total Lagrangian formulation with the compressible neo-Hookean material
      W = mu/2 (I1 - 3) - mu ln J + lambda/2 (ln J)^2,
  S = mu (I - C^-1) + lambda ln J C^-1; 2D is plane strain.
* Plasticity: small-strain J2 (von Mises) plasticity with linear isotropic hardening
  (sigma_y, H of the material), radial return mapping and the consistent tangent
  (Simo & Hughes); 3D and plane strain.

Both use Newton-Raphson with incremental load steps and automatic step cutting. Loads and
prescribed displacements of the load case are scaled by the load factor (dead loads in the
reference configuration).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from ..model import LoadCase, Material, Mesh
from .elements import _B_from_grads, element_dofs, shape_gradients
from .solver import assemble_loads, dirichlet_dofs, solve_system


def lame(material: Material) -> tuple[float, float]:
    E, nu = material.E, material.nu
    return E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))


@dataclass
class NonlinearOptions:
    n_steps: int = 10            # initial number of equal load increments
    max_iter: int = 25           # Newton iterations per increment
    tol: float = 1e-8            # relative residual tolerance
    max_cuts: int = 8            # step halvings allowed when an increment fails
    method: str = "direct"       # linear solver (see solve_system)

    def __post_init__(self):
        if self.n_steps < 1 or self.max_iter < 1:
            raise ValueError("n_steps and max_iter must be positive")


@dataclass
class NonlinearResult:
    mesh: Mesh
    load_factors: np.ndarray            # converged load factors
    u: np.ndarray                       # (n_saved, n_dofs) displacements
    reactions: np.ndarray               # (n_saved, n_dofs)
    iterations: list = field(default_factory=list)
    converged: bool = True
    message: str = ""
    state: dict = field(default_factory=dict)   # final internal variables (plasticity)
    runtime_s: float = 0.0

    @property
    def displacement(self) -> np.ndarray:
        return self.u[-1].reshape(-1, self.mesh.dim)


# ----------------------------------------------------------------------------- hyperelasticity
def _voigt_pairs(d: int):
    return [(0, 0), (1, 1), (0, 1)] if d == 2 else [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (2, 0)]


def _B0(dN: np.ndarray, Fm: np.ndarray) -> np.ndarray:
    """Variation of the Green-Lagrange strain (Voigt, engineering shear):
    dE_IJ = sym(F^T grad dN) -> (ne, ng, nstr, nen*d)."""
    ne, ng, nen, d = dN.shape
    pairs = _voigt_pairs(d)
    B = np.zeros((ne, ng, len(pairs), nen, d))
    for r, (I, J) in enumerate(pairs):
        if I == J:
            B[:, :, r] = np.einsum("egi,egn->egni", Fm[..., :, I], dN[..., I])
        else:
            B[:, :, r] = (np.einsum("egi,egn->egni", Fm[..., :, I], dN[..., J])
                          + np.einsum("egi,egn->egni", Fm[..., :, J], dN[..., I]))
    return B.reshape(ne, ng, len(pairs), nen * d)


def _neo_hooke(Fm: np.ndarray, lam: float, mu: float):
    """Second Piola-Kirchhoff stress (Voigt) and material tangent (Voigt) at each point."""
    d = Fm.shape[-1]
    C = np.einsum("...ki,...kj->...ij", Fm, Fm)
    Ci = np.linalg.inv(C)
    J = np.linalg.det(Fm)
    if np.any(J <= 0):
        raise FloatingPointError("non-positive Jacobian of the deformation")
    lnJ = np.log(J)
    I = np.eye(d)
    S = mu * (I - Ci) + (lam * lnJ)[..., None, None] * Ci
    pairs = _voigt_pairs(d)
    Sv = np.stack([S[..., i, j] for i, j in pairs], axis=-1)
    coef = (mu - lam * lnJ)[..., None, None]
    Dm = np.empty(Fm.shape[:-2] + (len(pairs), len(pairs)))
    for a, (i, j) in enumerate(pairs):
        for b, (k, l) in enumerate(pairs):
            Dm[..., a, b] = (lam * Ci[..., i, j] * Ci[..., k, l]
                             + coef[..., 0, 0] * (Ci[..., i, k] * Ci[..., j, l] + Ci[..., i, l] * Ci[..., j, k]))
    return Sv, S, Dm


class _Hyperelastic:
    def __init__(self, mesh: Mesh, material: Material):
        if mesh.etype == "bar2":
            raise ValueError("hyperelasticity needs continuum elements")
        self.mesh = mesh
        self.lam, self.mu = lame(material)
        self.dN, self.w = shape_gradients(mesh)
        self.t = material.thickness if mesh.dim == 2 else 1.0
        self.edofs = element_dofs(mesh)

    def evaluate(self, u: np.ndarray, state=None):
        d = self.mesh.dim
        ue = u[self.edofs].reshape(self.mesh.n_elements, -1, d)            # (ne, nen, d)
        Fm = np.eye(d) + np.einsum("ena,egnb->egab", ue, self.dN)          # F_ab = delta + du_a/dX_b
        Sv, S, Dm = _neo_hooke(Fm, self.lam, self.mu)
        B0 = _B0(self.dN, Fm)
        tw = self.t * self.w
        fe = np.einsum("eg,egsi,egs->ei", tw, B0, Sv)
        Km = np.einsum("eg,egsi,egst,egtj->eij", tw, B0, Dm, B0, optimize=True)
        G = np.einsum("eg,egma,egab,egnb->emn", tw, self.dN, S, self.dN, optimize=True)
        Kg = np.einsum("emn,ij->eminj", G, np.eye(d)).reshape(Km.shape)
        return fe, Km + Kg, None


# ----------------------------------------------------------------------------- J2 plasticity
_PAIRS3 = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (2, 0)]


def _to_tensor(v: np.ndarray, engineering: bool) -> np.ndarray:
    """Voigt (..., 6) -> symmetric tensor (..., 3, 3)."""
    T = np.zeros(v.shape[:-1] + (3, 3))
    f = 0.5 if engineering else 1.0
    for r, (i, j) in enumerate(_PAIRS3):
        if i == j:
            T[..., i, i] = v[..., r]
        else:
            T[..., i, j] = T[..., j, i] = f * v[..., r]
    return T


def _to_voigt(T: np.ndarray) -> np.ndarray:
    return np.stack([T[..., i, j] for i, j in _PAIRS3], axis=-1)


def j2_return_mapping(eps: np.ndarray, eps_p: np.ndarray, alpha: np.ndarray, lam: float, mu: float,
                      sigma_y: float, H: float):
    """Radial return for strain eps (..., 6, engineering shear), plastic strain eps_p (..., 3, 3)
    and equivalent plastic strain alpha. Returns (stress Voigt (..., 6), consistent tangent
    (..., 6, 6), new eps_p, new alpha, plastic flag)."""
    K = lam + 2.0 * mu / 3.0
    E = _to_tensor(eps, engineering=True)
    Ee = E - eps_p
    tr = np.trace(Ee, axis1=-2, axis2=-1)
    I = np.eye(3)
    dev = Ee - tr[..., None, None] / 3.0 * I
    s_tr = 2.0 * mu * dev
    norm = np.sqrt(np.einsum("...ij,...ij->...", s_tr, s_tr))
    q_tr = np.sqrt(1.5) * norm
    f = q_tr - (sigma_y + H * alpha)
    plastic = f > 1e-12 * max(sigma_y, 1.0)
    dgam = np.where(plastic, f / (3.0 * mu + H), 0.0)
    n = s_tr / np.maximum(norm, 1e-300)[..., None, None]
    s = s_tr - (2.0 * mu * np.sqrt(1.5) * dgam)[..., None, None] * n
    sig = s + (K * tr)[..., None, None] * I
    eps_p_new = eps_p + (np.sqrt(1.5) * dgam)[..., None, None] * n
    alpha_new = alpha + dgam
    # consistent tangent: K 1x1 + 2 mu beta I_dev - 2 mu gbar n x n
    beta = np.where(plastic, 1.0 - 3.0 * mu * dgam / np.maximum(q_tr, 1e-300), 1.0)
    gbar = np.where(plastic, 3.0 * mu / (3.0 * mu + H) - (1.0 - beta), 0.0)
    nv = _to_voigt(n)
    one = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    Idev = np.diag([1.0, 1.0, 1.0, 0.5, 0.5, 0.5]) - np.outer(one, one) / 3.0
    Ct = (K * np.outer(one, one) + 2.0 * mu * beta[..., None, None] * Idev
          - 2.0 * mu * gbar[..., None, None] * np.einsum("...a,...b->...ab", nv, nv))
    return _to_voigt(sig), Ct, eps_p_new, alpha_new, plastic


class _Plastic:
    """Small-strain J2 plasticity (3D, or 2D plane strain with eps_zz = 0)."""

    def __init__(self, mesh: Mesh, material: Material):
        if mesh.etype == "bar2":
            raise ValueError("plasticity needs continuum elements")
        if mesh.dim == 2 and material.plane != "strain":
            raise ValueError("2D plasticity is implemented for plane strain: set material.plane = 'strain'")
        if material.sigma_y <= 0:
            raise ValueError("plasticity needs a positive yield stress sigma_y")
        self.mesh, self.mat = mesh, material
        self.lam, self.mu = lame(material)
        dN, self.w = shape_gradients(mesh)
        self.B = _B_from_grads(dN)                                          # (ne, ng, ns, nedof)
        self.t = material.thickness if mesh.dim == 2 else 1.0
        self.edofs = element_dofs(mesh)
        # rows of the 6-component strain carried by the element strain vector
        self.rows = [0, 1, 3] if mesh.dim == 2 else list(range(6))

    def initial_state(self):
        ne, ng = self.w.shape
        return {"eps_p": np.zeros((ne, ng, 3, 3)), "alpha": np.zeros((ne, ng)),
                "plastic": np.zeros((ne, ng), bool), "stress": np.zeros((ne, ng, 6))}

    def evaluate(self, u: np.ndarray, state):
        e = np.einsum("egsi,ei->egs", self.B, u[self.edofs])
        eps6 = np.zeros(e.shape[:2] + (6,))
        eps6[..., self.rows] = e
        sig, Ct, eps_p, alpha, plastic = j2_return_mapping(eps6, state["eps_p"], state["alpha"], self.lam,
                                                           self.mu, self.mat.sigma_y, self.mat.H)
        r = self.rows
        tw = self.t * self.w
        fe = np.einsum("eg,egsi,egs->ei", tw, self.B, sig[..., r])
        Ke = np.einsum("eg,egsi,egst,egtj->eij", tw, self.B, Ct[..., r, :][..., :, r], self.B, optimize=True)
        return fe, Ke, {"eps_p": eps_p, "alpha": alpha, "plastic": plastic, "stress": sig}


# ----------------------------------------------------------------------------- Newton driver
def _assemble(mesh: Mesh, edofs, fe, Ke):
    n = mesh.n_dofs
    f = np.zeros(n)
    np.add.at(f, edofs, fe)
    nd = edofs.shape[1]
    K = sp.coo_matrix((Ke.ravel(), (np.repeat(edofs, nd, axis=1).ravel(), np.tile(edofs, (1, nd)).ravel())),
                      shape=(n, n)).tocsr()
    return f, K


def _newton_path(model, mesh: Mesh, material: Material, loadcase: LoadCase, opts: NonlinearOptions,
                 load_factors=None) -> NonlinearResult:
    t0 = time.perf_counter()
    F = assemble_loads(mesh, loadcase, material.thickness)
    fixed, vals = dirichlet_dofs(mesh, loadcase.bcs)
    if len(fixed) == 0:
        raise ValueError("no Dirichlet boundary conditions: system is singular")
    free = np.setdiff1d(np.arange(mesh.n_dofs), fixed)
    targets = (np.linspace(0, 1, opts.n_steps + 1)[1:] if load_factors is None
               else np.asarray(load_factors, float))
    state = model.initial_state() if hasattr(model, "initial_state") else None
    u = np.zeros(mesh.n_dofs)
    lf_done, U, R, iters = [0.0], [u.copy()], [np.zeros(mesh.n_dofs)], []
    lam = 0.0
    msg, ok = "converged", True
    queue = list(targets)
    cuts = 0
    while queue:
        lam_new = queue[0]
        un = u.copy()
        un[fixed] = lam_new * vals
        ref = max(np.linalg.norm(lam_new * F[free]), 1e-30)
        converged = False
        try:
            for it in range(opts.max_iter):
                fe, Ke, new_state = model.evaluate(un, state)
                fint, K = _assemble(mesh, model.edofs, fe, Ke)
                res = fint - lam_new * F
                ref_it = max(ref, np.linalg.norm(fint[fixed]), np.linalg.norm(fint[free]))
                if np.linalg.norm(res[free]) <= opts.tol * ref_it and it > 0:
                    converged = True
                    break
                du = solve_system(K, -res, fixed, np.zeros(len(fixed)), opts.method, nodes=mesh.nodes)
                if not np.all(np.isfinite(du)):
                    raise FloatingPointError("non-finite Newton correction")
                un = un + du
        except (FloatingPointError, np.linalg.LinAlgError, RuntimeError):
            converged = False
        if converged:
            u = un
            if new_state is not None:
                state = new_state
            lam = lam_new
            queue.pop(0)
            lf_done.append(lam)
            U.append(u.copy())
            reac = np.zeros(mesh.n_dofs)
            reac[fixed] = (fint - lam * F)[fixed]
            R.append(reac)
            iters.append(it)
            continue
        cuts += 1
        if cuts > opts.max_cuts:
            ok, msg = False, f"no convergence at load factor {lam_new:.6g} after {opts.max_cuts} step cuts"
            break
        queue.insert(0, 0.5 * (lam + lam_new))                          # bisect the increment
    return NonlinearResult(mesh=mesh, load_factors=np.array(lf_done), u=np.array(U), reactions=np.array(R),
                           iterations=iters, converged=ok, message=msg, state=state or {},
                           runtime_s=time.perf_counter() - t0)


def solve_hyperelastic(mesh: Mesh, material: Material, loadcase: LoadCase,
                       opts: NonlinearOptions | None = None, load_factors=None) -> NonlinearResult:
    """Geometrically nonlinear static analysis (total Lagrangian, neo-Hookean; 2D plane strain)."""
    return _newton_path(_Hyperelastic(mesh, material), mesh, material, loadcase, opts or NonlinearOptions(),
                        load_factors)


def solve_plastic(mesh: Mesh, material: Material, loadcase: LoadCase,
                  opts: NonlinearOptions | None = None, load_factors=None) -> NonlinearResult:
    """Small-strain elastoplastic static analysis (J2, linear isotropic hardening). load_factors
    may go up and down (loading / unloading paths)."""
    return _newton_path(_Plastic(mesh, material), mesh, material, loadcase, opts or NonlinearOptions(),
                        load_factors)
