# AI agents (MCP server)

OSOP includes a [Model Context Protocol](https://modelcontextprotocol.io) (MCP) server. AI assistants that support MCP (Claude Desktop, Claude Code, IDE agents and others) can use it to set up, check, run and inspect OSOP models through a small set of controlled tools.

## Install and start

```bash
pip install -e ".[mcp]"      # adds the MCP Python SDK
osop-mcp                     # or: osop mcp  (speaks MCP over stdio)
```

You normally do not start the server yourself. The MCP client starts it.

### Claude Code

```bash
claude mcp add osop -e OSOP_WORKSPACE=$HOME/osop_workspace -- osop-mcp
```

### Claude Desktop

Add this to `claude_desktop_config.json`, then restart the app:

```json
{
  "mcpServers": {
    "osop": {
      "command": "osop-mcp",
      "env": {"OSOP_WORKSPACE": "/home/me/osop_workspace", "OSOP_MCP_MAX_DOFS": "300000"}
    }
  }
}
```

If `osop-mcp` is not on the client's PATH, give the full path, for example `/home/me/venv/bin/osop-mcp`, or use `"command": "python", "args": ["-m", "osop.mcp_server"]`.

## Tools

| Tool | Description |
|---|---|
| `about` | version, author and license |
| `list_capabilities` | geometry types with their parameters and named boundaries, element types, load types and optimization methods |
| `list_examples` / `get_example(name)` | the example projects, as a starting point |
| `validate_project(project)` | checks a project without solving and returns errors, warnings and the mesh size |
| `mesh_geometry(geometry, h, quad)` | meshes a geometry and returns statistics and named sets |
| `run_project(project, run_name)` | validates, then runs, and stores the outputs under `runs/<run_name>` |
| `list_runs` / `get_run_results(run_name, include_history)` | stored runs and their full results |
| `list_benchmarks` / `run_benchmark(name, quick)` | the Benchmark Hub |

A typical agent session follows the server's built-in instructions:
1. call `list_capabilities` and `get_example`;
2. edit the project (geometry, loads, volume fraction, …);
3. call `validate_project`;
4. call `run_project` and read the key results.

Example requests to an assistant:

> *"Using OSOP, optimize the bracket example for 30% volume and tell me how much the compliance changes compared with 40%."*

> *"Run the Kirsch plate benchmark and explain whether the FEM solver passes."*

## Controlled access

The server is designed so that an agent can only do structural analysis:

| Control | Detail |
|---|---|
| **Workspace** | All output goes to `$OSOP_WORKSPACE` (default `./osop_workspace`). Run names are sanitised, so `../x` becomes a folder inside `runs/`. |
| **CAD files** | `cad_file` geometries are only read from inside the workspace. Copy STEP files there first. |
| **Problem size** | Meshes above `$OSOP_MCP_MAX_DOFS` DOF (default 300 000) are rejected before solving. |
| **No code execution** | The tools only build, mesh, solve and optimize. They never run arbitrary code or shell commands. |
| **Validation first** | `run_project` always validates the project and returns the errors instead of failing half-way. |

Heavy computations run in a worker thread, and their console output goes to stderr, so the stdio protocol stream stays clean.

## Testing

`tests/test_mcp_server.py` starts the server in a subprocess and calls every tool through a real MCP client session. It runs in CI on every push.
