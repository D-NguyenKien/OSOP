# OSOP – Open Structural Optimization Platform

**An open, adaptive and AI-ready computational platform for structural optimization in mechanical and automotive engineering.**

OSOP connects the whole design chain in one reproducible workflow:

```
CAD  →  Mesh  →  FEM  →  Optimization  →  Adaptive Mesh Refinement  →  Results
```

![Adaptive topology optimization of an automotive bracket](benchmarks/amr_bracket.png)

## What OSOP does

| Stage | Capabilities |
|---|---|
| **CAD** | Parametric geometry on the OpenCASCADE kernel; STEP/IGES/BREP import; STEP export; named boundaries |
| **Mesh** | Gmsh: tri3, quad4, tet4, hex8 and quadratic tri6, tet10, quad8, quad9, hex20 (curved edges); local refinement; background size fields |
| **FEM** | Linear static elasticity (2D plane stress/strain, 3D, trusses, plane frames) modal and linear buckling analysis; heat conduction (steady, transient), thermal stress, dynamics (Newmark, harmonic response), hyperelasticity (large deformation) and J2 plasticity; AMG and PETSc solvers for large models; verified against exact solutions and CalculiX |
| **Optimization** | SIMP topology optimization (OC, Heaviside projection) and BESO with several load cases; stress-based and frequency topology optimization in 2D and 3D; several constraints, including buckling, with OSOP's own MMA / GCMMA or IPOPT (optional); truss and frame sizing (SLSQP); RBF shape optimization with adjoint gradients |
| **Adaptive mesh** | ZZ error estimator (SPR for quadratic elements), adaptive FEM with linear or quadratic elements and adaptive topology optimization in 2D and 3D (compliance, frequency, MMA or IPOPT with stress constraints) |
| **Results** | JSON results with provenance, VTU files for ParaView, PNG figures; optimized designs as STEP (CAD) and STL (3D printing) |
| **Automation** | JSON project files, command-line interface, Python API, MCP server for AI agents |

## Where to start

- **New user:** [Installation](installation.md) → [Quick start](quickstart.md) → [Tutorial 1](tutorials/01-bracket-analysis.md)
- **Topology or shape optimization:** [Tutorial 2](tutorials/02-topology-optimization.md), [Tutorial 3](tutorials/03-shape-optimization.md), [Optimization guide](user-guide/optimization.md)
- **Your own part:** [Tutorial 5 – Importing your own CAD](tutorials/05-import-cad.md), [Project file reference](user-guide/project-file.md)
- **Using an AI assistant:** [AI agents (MCP)](ai-agents-mcp.md)
- **How accurate is it?** [Benchmark Hub](benchmarks.md), [Technical report](TECHNICAL_REPORT.md)
- **Developing with OSOP:** [Python API guide](user-guide/python-api.md), [API reference](reference/model.md)

## Author

OSOP is developed by D. Nguyen Kien, lecturer at the School of Mechanical and Automotive Engineering, Hanoi University of Industry (HaUI), Hanoi, Vietnam. See [About](about.md) for contact, license and citation.
