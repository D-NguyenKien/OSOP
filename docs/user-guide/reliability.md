# Reliability: checks, retries and diagnosis

A topology optimization can fail for reasons the user cannot see in the project file: a stress limit that no design with the allowed volume can meet, a stress singularity at a sharp corner, supports that leave the part free to move, or a run that needs more time or memory than expected. OSOP checks for these before it starts, retries automatically when a run fails, and explains the outcome in plain words.

## Pre-flight checks

Before every topology optimization, `osop run` analyses the solid part once (one factorization of the stiffness matrix) and, with a stress constraint, a short minimum-compliance design (30 SIMP iterations). It reports:

| Check | What it finds | Message |
|---|---|---|
| Rigid-body motion | translations or rotations that the supports leave free, for each separate piece of the part | the run stops before it starts, with the free motions named |
| Stress limit attainable? | the limit is below the 99th-percentile von Mises stress of the **solid** part | warning; removing material can only raise the stress, so retries are skipped |
| Stress limit vs. compliance design | the stress of the minimum-compliance design at the allowed volume | warning if a large reduction is needed, a note if the constraint will be active or inactive |
| Stress singularities | the stress peak sits at a sharp re-entrant corner or edge, or next to a point load or point support | warning: the peak grows with mesh refinement and makes a stress limit mesh-dependent |
| Time and memory | gradient-based methods: one evaluation of the run's own responses is timed, × the expected iterations, with the growth of the adaptive mesh; OC and BESO: solve time × solves per iteration × iterations (an upper bound, they usually stop early); solver memory from the factor size or the multigrid estimate. On the robustness matrix the estimate was within a factor of 1.5 of the measured time for SIMP and the gradient-based methods | the estimate (with a range) in the log and in `results.json`; a warning above 15 minutes (with advice) or near the free memory |

The checks never stop a run, except when the part is not held (the stiffness matrix would be singular). They are stored in `results.json` under `preflight`. To see them without running the optimization:

```bash
osop validate project.json --preflight
```

To skip them, set `"preflight": false` in `optimization`.

## Automatic retries

When an attempt fails with an error, or ends with a violated constraint, OSOP tries a modified project, most promising first:

1. a 1.5× coarser mesh (`mesh.h`), after a memory or time problem;
2. method `mma`, if the method was `ipopt` or `slsqp`;
3. a uniform mesh, if the adaptive mesh was used;
4. method `gcmma` (globally convergent MMA), if the result is infeasible.

The number of retries is set by `"retry"` in `optimization` (default 2; `0` disables them). Retries are skipped when the pre-flight checks show that the stress limit is below the stress of the solid part. The first attempt writes to the output directory, later attempts to `attempts/2`, `attempts/3`, …; the best attempt (feasible, or with the smallest constraint violation) is copied to the output directory. `results.json` lists every attempt (`attempts`) and the one returned (`returned_attempt`).

## Plain-language diagnosis

Solver messages such as *"Restoration phase failed"* or *"Factor is exactly singular"* are translated into an explanation and advice. If every attempt fails, `osop run` prints, for example:

```text
OSOP could not complete the run.
The stiffness matrix is singular: the part can move without deforming.
What to do: Check that the supports fix every rigid-body motion ...
```

and exits with code 2. An infeasible result gets a `diagnosis` in `results.json`, such as *"stress 72.4 exceeds the limit 60 by 20.7%"*, with advice. The MCP server returns the same fields (`warnings`, `attempts`, `diagnosis`) to AI agents.

## Mesh quality of adaptive 3D remeshing

Each remesh of the adaptive loop:

- **limits the size gradation**: the nodal target size may grow by at most `gradation − 1` (default 0.4) times the edge length between neighbouring nodes, so element sizes change smoothly from refined to coarse regions (`adaptive.gradation`, `null` to disable);
- **optimises the tetrahedra**: Gmsh's optimiser (threshold 0.3) and the Netgen optimiser run on every graded mesh, and run again while elements with a scaled Jacobian below 0.1 remain;
- **records the quality**: `q_min`, `q_mean` and `n_poor` (elements below 0.1) of the normalised mean-ratio quality (1 for a regular tetrahedron) for every cycle in `results.json` (`cycles`).

On the 3D L-bracket with a typical refinement pattern (a band refined 4×, the far end coarsened 2×), the Netgen optimiser raises the mean quality from 0.81 to 0.86 and the minimum from 0.32 to 0.35, and the gradation limit lowers the largest size jump between elements sharing a node from 3.65 to 3.2.

## Robustness test matrix

`python -m osop.benchmarks.robustness OUTDIR` runs a matrix of 3D parts × methods × constraints, each case as a separate `osop run` with a time limit, and writes `robustness.json` and a table `robustness.md` (success rate and time). See the [technical report](../TECHNICAL_REPORT.md#robustness-test-matrix) for the results.
