# Command-line interface

After installation the `osop` command is on your PATH. `osop --help` lists the sub-commands, and `osop CMD --help` shows the options of each.

| Command | Purpose |
|---|---|
| `osop run PROJECT.json [-o OUTDIR] [-q] [--no-adaptive \| --adaptive]` | run a project (analysis or optimization) and write the results. Topology optimization uses an adaptive mesh by default; `--no-adaptive` runs it on a uniform mesh, `--adaptive` requires the adaptive mesh |
| `osop validate PROJECT.json [--preflight]` | check a project without solving it; exits with code 1 if it is invalid. `--preflight` adds the [pre-flight checks](reliability.md) of a topology optimization |
| `osop mesh SPEC [-s SIZE] [--quad] [-o FILE]` | mesh a geometry spec (a JSON string or file); `FILE` ending in `.vtu` or `.png` |
| `osop cad SPEC -o part.step` | export a parametric geometry to STEP or BREP |
| `osop export RESULT_DIR [-f step stl] [--iso V] [--smooth N] [-o BASE]` | export the topology design of a finished run to STEP / STL (see [Exporting designs](export.md)) |
| `osop bench list` | list the verification benchmarks |
| `osop bench run [NAMES…] [--quick] [-o DIR]` | run benchmarks and write the JSON and figures |
| `osop mcp` | start the MCP server for AI agents (see [AI agents](../ai-agents-mcp.md)) |
| `osop about` / `osop --version` | author, license and version |

## Examples

```bash
osop validate examples/bracket_topology_adaptive.json
osop run examples/bracket_topology_adaptive.json -o results/adaptive
osop mesh '{"type": "bracket"}' -s 2 -o bracket.png
osop cad '{"type": "bracket3d"}' -o bracket.step
osop export results/adaptive -f stl    # printable STL of the optimized design
osop run examples/bracket_topology_adaptive.json --no-adaptive   # same project on a uniform mesh
osop bench run fem_patch_test opt_sizing_10bar -o bench
osop bench run --quick          # all benchmarks, reduced sizes (as in CI)
```

The default output directory of `osop run` is `results/<project name>`. When a topology optimization fails, `osop run` retries with fallbacks and, if every attempt fails, prints a plain-language explanation and exits with code 2 (see [Reliability](reliability.md)). The exit code is non-zero when a run fails or a benchmark does not pass, so the commands can be used in scripts and CI.
