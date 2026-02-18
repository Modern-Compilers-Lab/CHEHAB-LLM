"""Completion handling for MCP prompts/resources/tool arguments."""

from __future__ import annotations

from typing import Any

from constants import ALLOWED_ARTIFACTS
from errors import JsonRpcError
from jsonrpc import INVALID_PARAMS

from .responses import require_dict


def rank_completion_candidates(candidates: list[str], query: str, limit: int = 100) -> dict[str, Any]:
    unique = sorted({item for item in candidates if item})
    if query:
        lower_query = query.lower()
        starts_with = [item for item in unique if item.lower().startswith(lower_query)]
        contains = [item for item in unique if lower_query in item.lower() and not item.lower().startswith(lower_query)]
        ordered = starts_with + contains
    else:
        ordered = unique

    total = len(ordered)
    values = ordered[:limit]
    return {
        "values": values,
        "total": total,
        "hasMore": total > len(values),
    }


class CompletionMixin:
    """Implements `completion/complete` behavior."""

    def _handle_completion(self, params: Any) -> dict[str, Any]:
        param_map = require_dict(params)
        ref = require_dict(param_map.get("ref"))
        argument = require_dict(param_map.get("argument"))

        argument_name = argument.get("name")
        if not isinstance(argument_name, str):
            raise JsonRpcError(INVALID_PARAMS, "completion/complete requires string argument.name")

        argument_value = argument.get("value", "")
        if argument_value is None:
            argument_value = ""
        if not isinstance(argument_value, str):
            raise JsonRpcError(INVALID_PARAMS, "completion/complete requires string argument.value")

        ref_type = ref.get("type")
        if ref_type == "ref/prompt":
            prompt_name = ref.get("name")
            if not isinstance(prompt_name, str):
                raise JsonRpcError(INVALID_PARAMS, "ref/prompt requires string ref.name")
            completion = self._complete_prompt_argument(prompt_name, argument_name, argument_value)
            return {"completion": completion}

        if ref_type == "ref/resource":
            uri = ref.get("uri")
            if not isinstance(uri, str):
                raise JsonRpcError(INVALID_PARAMS, "ref/resource requires string ref.uri")
            completion = self._complete_resource_argument(uri, argument_name, argument_value)
            return {"completion": completion}

        # Non-standard extension for clients that request tool argument completion.
        if ref_type == "ref/tool":
            tool_name = ref.get("name")
            if not isinstance(tool_name, str):
                raise JsonRpcError(INVALID_PARAMS, "ref/tool requires string ref.name")
            completion = self._complete_tool_argument(tool_name, argument_name, argument_value)
            return {"completion": completion}

        raise JsonRpcError(INVALID_PARAMS, f"Unsupported completion ref type: {ref_type!r}")

    def _complete_prompt_argument(self, prompt_name: str, argument_name: str, query: str) -> dict[str, Any]:
        prompt_names = {entry["name"] for entry in self.prompts.list_prompts() if isinstance(entry.get("name"), str)}
        if prompt_name not in prompt_names:
            raise JsonRpcError(INVALID_PARAMS, f"Unknown prompt: {prompt_name}")

        candidates: list[str] = []
        if argument_name == "benchmark":
            candidates = self.runner.list_benchmarks()
        elif prompt_name == "suggest_optimization_config" and argument_name == "optimization_method":
            candidates = ["egraph", "rl"]
        elif prompt_name == "suggest_optimization_config" and argument_name == "slot_count":
            candidates = ["1", "2", "4", "8", "16", "32"]

        return rank_completion_candidates(candidates, query)

    def _complete_resource_argument(self, uri: str, argument_name: str, query: str) -> dict[str, Any]:
        candidates: list[str] = []
        if uri == "chehab://benchmark/{name}/artifact/{artifact}":
            if argument_name == "name":
                candidates = self.runner.list_benchmarks()
            elif argument_name == "artifact":
                candidates = sorted(ALLOWED_ARTIFACTS)
        elif uri == "chehab://jobs/{job_id}/log" and argument_name == "job_id":
            candidates = [record.job_id for record in self.jobs.list()]

        return rank_completion_candidates(candidates, query)

    def _complete_tool_argument(self, tool_name: str, argument_name: str, query: str) -> dict[str, Any]:
        if tool_name not in self._tools:
            raise JsonRpcError(INVALID_PARAMS, f"Unknown tool: {tool_name}")

        candidates: list[str] = []
        if argument_name == "benchmark":
            candidates = self.runner.list_benchmarks()
        elif argument_name == "artifact" and tool_name == "chehab.get_artifact":
            candidates = sorted(ALLOWED_ARTIFACTS)
        elif argument_name == "optimization_method" and tool_name == "chehab.compile_benchmark":
            candidates = ["0", "1"]
        elif argument_name == "tokenizer_type" and tool_name == "chehab.rl_optimize":
            candidates = ["dynamic", "bpe"]

        return rank_completion_candidates(candidates, query)


__all__ = ["CompletionMixin", "rank_completion_candidates"]
