"""Shared action formatting helpers for SFT and GRPO."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional, Sequence

_BARE_INT_RE = re.compile(r"^\s*(\d+)\s*$")
_ACTION_INDEX_RE = re.compile(r"(?im)^\s*Action\s*:\s*(\d+)\b")


def parse_action_index(text: object) -> Optional[int]:
    """Parse an action index from a model response.

    Expected format is either a bare integer (e.g. ``3``) or a line like
    ``Action: 3``. We intentionally do *not* accept arbitrary digits found
    elsewhere in the text (expressions often contain many numeric IDs).
    """

    if not isinstance(text, str) or not text:
        return None

    stripped = text.strip()
    match = _BARE_INT_RE.match(stripped)
    if match:
        try:
            return int(match.group(1))
        except ValueError:
            return None

    matches = _ACTION_INDEX_RE.findall(text)
    if not matches:
        return None
    try:
        return int(matches[-1])
    except ValueError:
        return None


def format_numbered_actions(actions: Sequence[Dict[str, Any]]) -> str:
    if not actions:
        return "(none)"
    lines = []
    for idx, action in enumerate(actions, start=1):
        lines.append(
            f"{idx}. rule={action['rule']}, target_id={action['target_id']}, direction={action['direction']}"
        )
    return "\n".join(lines)


def find_action_index(actions: Sequence[Dict[str, Any]], prediction: Dict[str, Any]) -> Optional[int]:
    try:
        pred_target = int(str(prediction.get("target_id")))
        pred_rule = str(prediction.get("rule"))
        pred_dir = str(prediction.get("direction"))
    except (TypeError, ValueError):
        return None

    for idx, action in enumerate(actions, start=1):
        try:
            target = int(str(action.get("target_id")))
        except (TypeError, ValueError):
            continue
        if (
            str(action.get("rule")) == pred_rule
            and target == pred_target
            and str(action.get("direction")) == pred_dir
        ):
            return idx
    return None


def render_json_assistant(prediction: Dict[str, Any], reasoning: str, include_cot: bool) -> str:
    json_block = json.dumps(prediction, indent=4)
    if include_cot:
        return f"<think>\n{reasoning.strip()}\n</think>\n```json\n{json_block}\n```"
    return f"```json\n{json_block}\n```"


def render_index_assistant(action_index: int, reasoning: str, include_cot: bool) -> str:
    if include_cot:
        return f"<think>\n{reasoning.strip()}\n</think>\nAction: {action_index}"
    return f"Action: {action_index}"
