# Linear solvers and large models

Every iteration of a topology optimization solves the equilibrium equations \(K(x)\,u = f\) once per load case, and once more for every adjoint (stress, buckling, Hessian). The matrix changes a little from one iteration to the next, while its sparsity pattern stays the same. For models above about 10⁵ degrees of freedom (DOF), these solves take most of the run time. This page explains how OSOP chooses and reuses the linear solver, and how to run large models in parallel.

## Choosing the solver

Set the solver in the project file:

```json
"solver": {"method": "auto"}
```

| `method` | Solver | When |
|---|---|---|
| `auto` (default for optimization) | `direct` up to a size limit, `petsc` (or `amg`) above | most projects |
| `direct` | PARDISO if installed (in the optimization loops above 4 000 free DOF, for a single analysis above 20 000), otherwise SuperLU | small and medium models |
| `superlu` | SciPy SuperLU, sparse LU factorization (one thread) | small models, reference |
| `pardiso` | Intel MKL PARDISO through pypardiso: multithreaded sparse Cholesky factorization; the symbolic analysis is kept across iterations | small to large models (4·10³–3·10⁵ DOF in 3D) |
| `petsc` | PETSc conjugate gradients (CG) with GAMG algebraic multigrid; with `mpiexec`, the distributed solver below | large models |
| `amg` | CG with pyamg smoothed-aggregation multigrid (pure Python) | large models without PETSc |
| `cg` | CG with a Jacobi preconditioner | tests only |

With `auto`, the direct solver is used up to 300 000 free DOF in 3D (2·10⁶ in 2D) when PARDISO is installed, and up to 60 000 (4·10⁵ in 2D) with SuperLU alone. Above these limits OSOP uses PETSc if petsc4py is installed, otherwise pyamg. Further options are `"rtol"` (relative tolerance of the iterative solvers, default 1e-8) and `"pc"` (`"gamg"`, the default, or `"hypre"` for BoomerAMG when PETSc was built with hypre).

For a plain analysis (`"type": "analysis"`), the default method stays `direct`.

`results.json` reports what was used under `linear_solver`: the methods, the number of set-ups (factorizations or multigrid hierarchies), solves, CG iterations and the time spent.

## Reuse within and across iterations

The optimizers keep one solver object for the whole run:

- **Adjoint solves reuse the factorization.** The stress constraint, the buckling constraint and the exact Hessian (IPOPT) solve with the same matrix as the state equation. The factorization of the state solve is kept and used again, instead of factorizing once more.
- **The multigrid hierarchy is kept across iterations.** With `petsc`, GAMG keeps its aggregates and prolongators from the first set-up. For each new matrix it recomputes only the coarse-grid operators and the smoothers. With `amg`, the pyamg hierarchy of an earlier matrix serves as the preconditioner for the current one. In both cases the hierarchy is rebuilt from scratch when the CG iteration count grows by more than 60 % over the count right after the last set-up.
- **CG starts from the previous solution.** This is a warm start from the solution of the same load case in the previous iteration.
- **Safe fallbacks.** If CG fails to converge, the hierarchy is rebuilt and the solve repeated. If it fails again, the solve uses a direct factorization. Fallbacks are counted in `linear_solver`.

GAMG smooths with symmetric SOR. The default Chebyshev smoother estimates eigenvalues and became indefinite on SIMP designs, whose stiffness contrast between void and solid is 10⁹.

## Parallel runs with MPI and PETSc

Launch OSOP under MPI with the PETSc method:

```bash
mpiexec -n 8 osop run project.json      # with "solver": {"method": "petsc"} or "auto"
```

Rank 0 runs OSOP as usual: geometry, mesh, optimizer, filter, adaptive mesh and output. The other ranks take part in every linear solve:

1. **Partition (once per mesh and set of supports).** The elements are ordered along a space-filling (Morton) curve and cut into one contiguous block per rank. The nodes are numbered so that each rank owns the matrix rows of the nodes of its elements. Each rank receives the element matrices of its block and creates the distributed matrix, preallocated in COO format.
2. **Parallel assembly (every iteration).** Rank 0 sends each rank one scale factor per element (the interpolated stiffness of the density). Each rank forms its element contributions, and PETSc adds them into the distributed matrix (`MatSetValuesCOO`). Only one number per element is communicated.
3. **Parallel solve.** PETSc CG runs with GAMG (rigid body modes as near-null space) or hypre BoomerAMG, using the same reuse rules as above.

The solution agrees with the direct solver to the CG tolerance. In the tests, a full SIMP run on two ranks gives the same compliance as the serial run to 2·10⁻⁹. Use `--allow-run-as-root` with Open MPI inside containers.

**Limits.** Rank 0 keeps the mesh, the design variables, the density filter and all element matrices. It also assembles a serial copy of the matrix, which the response code uses. The model size is therefore bounded by the memory of the first node, in practice a few million DOF. The sensitivity analysis, filter and optimizer update run on rank 0 only, so they do not get faster with more ranks. A fully distributed code removes these limits: every rank holds only its part of the mesh, densities, filter and optimizer, as in TopOpt_in_PETSc (Aage, Andreassen and Lazarov, 2015), which has solved problems with hundreds of millions of DOF. See [Roadmap: very large models](#roadmap-very-large-models).

## Installation

| Extra | Command | Provides |
|---|---|---|
| `pardiso` | `pip install -e ".[pardiso]"` | pypardiso and Intel MKL (x86-64 only; MKL is free to redistribute under the Intel Simplified Software License), and threadpoolctl |
| `petsc` | `pip install -e ".[petsc]"` | petsc4py; builds PETSc when no wheel is available. With conda: `conda install -c conda-forge petsc4py` |
| `mpi` | `pip install -e ".[mpi]"` | mpi4py, for `mpiexec` runs (needs an MPI library such as Open MPI or MPICH) |
| `amg` | `pip install -e ".[amg]"` | pyamg |

hypre BoomerAMG needs a PETSc built with hypre (`--download-hypre`, or the conda-forge package). The pip build used for the measurements below has GAMG but not hypre.

## Measured performance

The measurements below are 12 iterations of a SIMP-like sequence on a 3D box (tetrahedra), with densities moving from uniform 0.4 to a 0/1 design. Each iteration does a state solve and one adjoint-like solve. They were taken with OSOP 0.13.0 on an otherwise idle 4-core machine.

| Free DOF (3D) | SuperLU | PARDISO | PETSc GAMG | pyamg |
|---|---|---|---|---|
| 9 633 | 5.7 s | **1.0 s** | 3.8 s | – |
| 63 285 | 481 s¹ | **10.2 s** | 42.8 s | 560 s¹ |
| 174 060 | not run (hours) | **58.6 s** | 165 s | 327 s¹ |

¹ OSOP 0.12.0, on the same machine while it ran other jobs.

All solvers give the same compliance to 8–10 digits. In this test SuperLU spends 96 % of its time in the factorization. PARDISO computes its fill-reducing ordering (the symbolic analysis) once and only refactorizes numerically for each new matrix; this made it 7 times faster than in 0.12.0 at 63 285 DOF (74 s), and faster than PETSc GAMG at every size measured. GAMG needs 20–25 CG iterations per solve, and its hierarchy was rebuilt only once in 12 iterations. pyamg's CG runs in Python and is the slowest. With PARDISO installed, the direct solver is therefore the best choice up to the size where its memory runs out; `auto` switches to PETSc above 300 000 free DOF in 3D.

**Threads.** PARDISO uses Intel MKL's threads. NumPy's OpenBLAS keeps its own threads spinning for a while after each dense operation, and the two thread pools then slow each other down: on 4 cores a PARDISO solve inside an eigenvalue iteration took 0.11 s instead of 0.01 s. When PARDISO is used, OSOP therefore limits OpenBLAS to one thread (with `threadpoolctl`, installed with the `pardiso` extra). When several OSOP runs share a machine, give each one a share of the cores (`OMP_NUM_THREADS`, `MKL_NUM_THREADS`); the robustness matrix does this for its parallel jobs.

**Eigenvalue problems.** The frequency and buckling responses solve eigenvalue problems with the same stiffness matrix as the state equation. Their Lanczos iterations use the solver's factorization of K instead of factorizing again, and start from the modes of the previous design. A buckling evaluation of the 3D L-bracket (26 592 DOF) went from 7.6 s to 1.6 s, a frequency evaluation of the box (17 997 DOF) from 2.1 s to 0.47 s.

**MPI.** The same sequence at 174 060 DOF with the distributed solver (`mpiexec -n N`, GAMG), measured with 0.12.0 on the loaded machine:

| Ranks | Total | Linear solves | Serial assembly on rank 0 | CG iterations |
|---|---|---|---|---|
| 1 (serial PETSc) | 165 s | 140 s | 22 s | 587 |
| 2 | **87 s** | 55 s | 23 s | 637 |
| 3 | 165 s | 120 s | 35 s | 742 |

Two ranks halve the run time (the solves are 2.5 times faster). Three ranks were slower because the 4-core machine was already running two other jobs, so the measurement is limited by the machine, not by the method. The serial assembly on rank 0 (about 2 s per iteration here) does not shrink with more ranks; see the limits above.

## Roadmap: very large models

For 10⁶–10⁷ DOF and beyond, the parallel solver above leaves rank 0 as the bottleneck. Two routes are open, and both match the planned "C++/PETSc back end":

1. **Fully distributed PETSc topology optimization**, following TopOpt_in_PETSc: a structured or partitioned mesh (DMDA/DMPlex), with densities, filter (a PETSc matrix), sensitivities and the MMA update all distributed, and multigrid preconditioning (geometric on structured grids, GAMG or BoomerAMG otherwise). OSOP would keep the project file, pre-flight checks, export and reporting.
2. **An external FEM core.** FEniCSx/dolfinx (LGPL-3.0) or MFEM (BSD-3-Clause) would assemble and solve in parallel on unstructured, adaptively refined meshes. OSOP would keep the optimization, the adaptive-mesh strategy and the workflow. Both libraries handle distributed meshes with hypre or PETSc solvers. MFEM also offers parallel conforming and non-conforming refinement, which suits OSOP's adaptive topology loop.

The interface in `osop.fem.linsolve` (a solver object that receives the element scale factors and returns solutions) is the seam where such a back end would plug in.
