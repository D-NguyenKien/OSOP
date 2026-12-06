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

Several extras can be combined, e.g. `pip install -e ".[dev,mcp]"`.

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
