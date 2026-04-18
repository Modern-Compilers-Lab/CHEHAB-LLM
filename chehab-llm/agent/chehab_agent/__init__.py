"""Chehab optimization agent — PydanticAI-based, MCP-backed.

Importing this package triggers a best-effort load of a project ``.env`` file
so that ``CHEHAB_*`` / provider credentials are available to the rest of the
agent without requiring the caller to pre-source them.
"""

from chehab_agent._env import load_project_env as _load_project_env
from chehab_agent._version import __version__

_load_project_env()

__all__ = ["__version__"]
