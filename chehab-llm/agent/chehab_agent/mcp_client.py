"""Factory for the Chehab MCP stdio toolset used by the agent.

We use PydanticAI's ``MCPServerStdio`` so the agent process owns the server's
lifecycle. The server is launched with the workspace/build/egraphs paths
inferred from ``Settings`` so every tool call resolves against the correct
Chehab checkout — regardless of the caller's CWD.
"""

from __future__ import annotations

from pydantic_ai.mcp import MCPServerStdio

from chehab_agent.settings import Settings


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
    return MCPServerStdio(command=settings.mcp_server_cmd, args=args)
