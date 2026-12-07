# Copyright (c) 2026 D. Nguyen Kien. Part of OSOP, released under the MIT License (see LICENSE).
"""MCP server: start `osop-mcp` over stdio and call its tools as an AI agent would."""
import json
import os
import sys

import pytest

mcp = pytest.importorskip("mcp")
import anyio  # noqa: E402
from mcp import ClientSession, StdioServerParameters  # noqa: E402
from mcp.client.stdio import stdio_client  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _payload(result):
    """Decode a tool result (structured content if present, else the JSON text)."""
    is_error = getattr(result, "is_error", None)
    if is_error is None:  # MCP SDK 1.x field name
        is_error = getattr(result, "isError", False)
    assert not is_error, result.content
    sc = getattr(result, "structuredContent", None) or getattr(result, "structured_content", None)
    if sc is not None:
        return sc.get("result", sc) if isinstance(sc, dict) and set(sc) == {"result"} else sc
    text = result.content[0].text
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _session_test(tmp_path, body):
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "osop.mcp_server"], cwd=ROOT,
        env={**os.environ, "OSOP_WORKSPACE": str(tmp_path), "OSOP_MCP_MAX_DOFS": "50000"})

    async def main():
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                await body(session)

    anyio.run(main)


def test_mcp_tools_end_to_end(tmp_path):
    async def body(s):
        names = {t.name for t in (await s.list_tools()).tools}
        assert {"about", "list_capabilities", "list_examples", "get_example", "validate_project",
                "mesh_geometry", "run_project", "list_runs", "get_run_results", "list_benchmarks",
                "run_benchmark"} <= names

        assert "D. Nguyen Kien" in _payload(await s.call_tool("about", {}))
        examples = _payload(await s.call_tool("list_examples", {}))
        assert any(e["name"] == "bracket_fem" for e in examples)

        project = _payload(await s.call_tool("get_example", {"name": "bracket_fem"}))
        project["mesh"] = {"h": 4.0}
        check = _payload(await s.call_tool("validate_project", {"project": project}))
        assert check["valid"], check

        bad = json.loads(json.dumps(project))
        bad["loads"][0]["set"] = "no_such_set"
        check = _payload(await s.call_tool("validate_project", {"project": bad}))
        assert not check["valid"] and "no_such_set" in check["errors"][0]

        res = _payload(await s.call_tool("run_project", {"project": project, "run_name": "../escape me"}))
        assert res["status"] == "ok", res
        assert res["results"]["max_von_mises"] > 0
        assert os.path.dirname(res["run_dir"]) == os.path.join(str(tmp_path), "runs")  # sanitised
        assert "results.vtu" in res["files"]

        runs = _payload(await s.call_tool("list_runs", {}))
        assert len(runs) == 1
        full = _payload(await s.call_tool("get_run_results", {"run_name": runs[0]["run_name"]}))
        assert full["provenance"]["software_author"] == "D. Nguyen Kien"

        mesh = _payload(await s.call_tool("mesh_geometry", {"geometry": {"type": "bracket"}, "h": 0.2}))
        assert mesh["n_dofs"] > 50000  # meshing is allowed; solving it is refused below
        project["mesh"] = {"h": 0.2}
        res = _payload(await s.call_tool("validate_project", {"project": project}))
        assert not res["valid"] and "limit" in res["errors"][-1]

        bench = _payload(await s.call_tool("run_benchmark", {"name": "opt_sizing_10bar", "quick": True}))
        assert bench["passed"] is True

    _session_test(tmp_path, body)


def test_mcp_rejects_cad_outside_workspace(tmp_path):
    async def body(s):
        project = {"geometry": {"type": "cad_file", "path": "/etc/passwd"},
                   "material": {"E": 1, "nu": 0.3},
                   "boundary_conditions": [{"set": "x", "components": [0]}]}
        res = _payload(await s.call_tool("validate_project", {"project": project}))
        assert not res["valid"] and "workspace" in res["errors"][0]
        project["geometry"] = {"type": "stl_file", "path": "../../outside.stl"}
        res = _payload(await s.call_tool("validate_project", {"project": project}))
        assert not res["valid"] and "workspace" in res["errors"][0]

    _session_test(tmp_path, body)
