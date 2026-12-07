# Installation

OSOP is a Python package. It needs **Python 3.10 or newer** and runs on Linux, Windows and macOS. Automated tests run on Linux with Python 3.10–3.13.

## 1. Get the source code

```bash
git clone https://github.com/D-NguyenKien/OSOP.git
cd OSOP
```

## 2. Install

A virtual environment is recommended:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e .
```

This installs OSOP with its required dependencies: NumPy, SciPy, Matplotlib and Gmsh. The `-e` (editable) mode keeps the `examples/` folder usable from the installed package.

Optional extras:

| Extra | Command | Adds |
|---|---|---|
| `dev` | `pip install -e ".[dev]"` | pytest, to run the test suite |
| `mcp` | `pip install -e ".[mcp]"` | the MCP server for AI agents ([guide](ai-agents-mcp.md)) |
| `docs` | `pip install -e ".[docs]"` | MkDocs, to build this documentation |
| `ipopt` | `pip install -e ".[ipopt]"` | cyipopt, the Python interface of the IPOPT optimizer, for gradient-based topology optimization with several constraints (`method: "ipopt"`) |
| `amg` | `pip install -e ".[amg]"` | pyamg (MIT): algebraic multigrid preconditioner for large models (`solver: {"method": "amg"}`) |
| `petsc` | `pip install -e ".[petsc]"` | petsc4py: PETSc CG + GAMG solver (`"method": "petsc"`); builds PETSc from source when no wheel is available (about 20–30 minutes) |

Several extras can be combined, e.g. `pip install -e ".[dev,mcp]"`.

### IPOPT (optional)

[IPOPT](https://github.com/coin-or/Ipopt) is an open-source interior-point optimizer of the COIN-OR project (Eclipse Public License 2.0). OSOP calls it through `cyipopt`; no IPOPT code is part of OSOP, which stays under the MIT License. The `ipopt` extra needs the Ipopt library first:

```bash
# Ubuntu / Debian
sudo apt install coinor-libipopt-dev liblapack-dev libblas-dev pkg-config
pip install -e ".[ipopt]"

# any platform with conda (Windows, macOS, Linux): prebuilt Ipopt and cyipopt
conda install -c conda-forge cyipopt
```

Check with `python -c "from osop.opt.gradient import ipopt_available; print(ipopt_available())"`. IPOPT is not required: OSOP's own `method: "mma"` (Method of Moving Asymptotes) solves the same problems on any mesh size, and is the default for problems with several constraints. `method: "slsqp"` (SciPy) works for small meshes (up to about 2000 elements).

### Solvers for large models (optional)

`pyamg` is a pure-Python package with wheels for all platforms; it makes 3D models above about 1e5 DOF several times faster to solve (see [Finite element analysis](user-guide/analysis.md#solver)). PETSc is heavier to install: with conda, `conda install -c conda-forge petsc4py` gives prebuilt binaries. Check with `python -c "from osop.fem.solver import pyamg_available, petsc_available; print(pyamg_available(), petsc_available())"`.

## 3. System libraries for Gmsh (Linux only)

The Gmsh wheel needs a few graphics libraries, even when it runs without a window. On Ubuntu/Debian:

```bash
sudo apt-get install libglu1-mesa libxcursor1 libxinerama1 libxft2 libxrender1
```

If `import gmsh` fails with `libGLU.so.1: cannot open shared object file`, these libraries are missing. Windows and macOS need nothing extra.

## 4. Optional: CalculiX

The benchmark `fem_crosscheck_calculix` compares OSOP with the CalculiX solver. Install `ccx` to enable it (Ubuntu: `sudo apt-get install calculix-ccx`). Without it, that benchmark is skipped.

## 5. Check the installation

```bash
osop about
pip install -e ".[dev]" && pytest -q
```

`osop about` prints the version, author and license. The test suite takes under a minute.

## Viewing results

OSOP writes `results.vtu` files that open in [ParaView](https://www.paraview.org/) (free). PNG figures are written next to them.
