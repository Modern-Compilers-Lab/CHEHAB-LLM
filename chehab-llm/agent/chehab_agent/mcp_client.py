"""Factory for the Chehab MCP stdio toolset used by the agent.

We use PydanticAI's ``MCPServerStdio`` so the agent process owns the server's
lifecycle. The server is launched with the workspace/build/egraphs paths
inferred from ``Settings`` so every tool call resolves against the correct
Chehab checkout — regardless of the caller's CWD.
"""

from __future__ import annotations

import copy
import os
import re
from typing import Any

from pydantic_ai.mcp import MCPServerStdio

from chehab_agent.providers import requires_gemini_schema_compat
from chehab_agent.settings import Settings


# OpenAI/Anthropic both enforce `^[a-zA-Z0-9_-]+$` on tool names they expose to
# the LLM. Chehab MCP tools use dotted names like `chehab.build`, which trip
# that pattern. We rewrite `.` → `_` in both directions: sanitized names go to
# the LLM, original names are restored before calling the MCP server.
_INVALID_TOOL_NAME_CHAR = re.compile(r"[^a-zA-Z0-9_-]")


def _sanitize_tool_name(name: str) -> str:
    return _INVALID_TOOL_NAME_CHAR.sub("_", name)


def _sanitize_schema_for_gemini(schema: Any) -> Any:
    """Strip ``enum`` from non-STRING properties in a JSON Schema.

    Gemini's function-declaration schema (``GenerateContentRequest.tools``)
    only allows ``enum`` on string-typed properties. Pydantic's
    ``Literal[0, 1]`` etc. serialize to ``{type: "integer", enum: [0, 1]}``,
    which the API rejects with a 400. We walk the schema and remove
    offending ``enum`` fields while leaving everything else intact.
    """
    if isinstance(schema, dict):
        out = {}
        for k, v in schema.items():
            out[k] = _sanitize_schema_for_gemini(v)
        if "enum" in out and out.get("type") not in (None, "string"):
            del out["enum"]
        return out
    if isinstance(schema, list):
        return [_sanitize_schema_for_gemini(item) for item in schema]
    return schema


class _ChehabMCPServer(MCPServerStdio):
    """MCPServerStdio variant with:

    1. Universal tool-name sanitization (``chehab.build`` → ``chehab_build``)
       because OpenAI/Anthropic reject dots. Reverse-mapped on every dispatch
       path (``call_tool`` / ``direct_call_tool``) so the MCP server still
       sees its original names.

    2. Optional Gemini-specific JSON-Schema sanitization (strip ``enum`` from
       non-STRING properties) when ``gemini_compat=True``.
    """

    _gemini_compat: bool = False
    _name_map: dict[str, str] = {}

    def __init__(self, *args: Any, gemini_compat: bool = False, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Bypass pydantic's __setattr__ — these are internal, not model fields.
        object.__setattr__(self, "_gemini_compat", gemini_compat)
        object.__setattr__(self, "_name_map", {})

    def _original(self, name: str) -> str:
        return self._name_map.get(name, name)

    async def list_tools(self):  # type: ignore[override]
        tools = await super().list_tools()
        for tool in tools:
            original = tool.name
            sanitized = _sanitize_tool_name(original)
            if sanitized != original:
                self._name_map[sanitized] = original
                tool.name = sanitized
            if self._gemini_compat:
                tool.inputSchema = _sanitize_schema_for_gemini(copy.deepcopy(tool.inputSchema))
        return tools

    async def call_tool(self, name, tool_args, ctx, tool):  # type: ignore[override]
        return await super().call_tool(self._original(name), tool_args, ctx, tool)

    async def direct_call_tool(self, name, args, metadata=None):  # type: ignore[override]
        return await super().direct_call_tool(self._original(name), args, metadata)


# Legacy alias for any external imports. Always safe to remove once callers update.
_GeminiCompatMCPServer = _ChehabMCPServer


def _build_mcp_subprocess_env(settings: Settings) -> dict[str, str]:
    """Env passed to the spawned ``chehab-mcp-server`` stdio subprocess.

    Forwards the parent env (needed for PATH/RUSTUP_HOME/CARGO_HOME so the
    Rust-based egraph vectorizer can run), then prepends the MCP source
    directory to ``PYTHONPATH``. The MCP server does ``from config import
    ServerConfig`` via a flat (non-namespaced) layout; without ``mcp/src``
    ahead of site-packages, ``config`` resolves to an unrelated top-level
    ``config.py`` installed by another subproject and the import fails.
    """
    env = dict(os.environ)
    workspace_root = settings.workspace_root
    prepend = [
        str(workspace_root / "mcp" / "src"),
        str(workspace_root / "chehab-llm" / "agent"),
    ]
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        os.pathsep.join([*prepend, existing]) if existing else os.pathsep.join(prepend)
    )
    return env


def build_chehab_mcp_server(settings: Settings | None = None) -> MCPServerStdio:
    """Return a configured (not-yet-started) Chehab MCP stdio server."""
    settings = settings or Settings()
    args: list[str] = [
        "--workspace-root",
        str(settings.workspace_root),
        "--build-dir",
        str(settings.build_dir),
        "--egraphs-dir",
        str(settings.egraphs_dir),
        "--default-timeout",
        str(settings.default_timeout_seconds),
    ]
    args.extend(settings.mcp_server_extra_args)
    return _ChehabMCPServer(
        command=settings.mcp_server_cmd,
        args=args,
        env=_build_mcp_subprocess_env(settings),
        gemini_compat=requires_gemini_schema_compat(settings.model),
    )
