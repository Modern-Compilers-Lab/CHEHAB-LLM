from __future__ import annotations

import os
from typing import Optional

_TRUE_STRINGS = {"1", "true", "yes", "y", "on"}
_FALSE_STRINGS = {"0", "false", "no", "n", "off"}


def _parse_bool(value: Optional[str]) -> Optional[bool]:
    if value is None:
        return None
    normalized = str(value).strip().lower()
    if normalized in _TRUE_STRINGS:
        return True
    if normalized in _FALSE_STRINGS:
        return False
    return None


def resolve_action_mode(value: Optional[str] = None) -> str:
    raw = value or os.getenv("GRPO_PROMPT_ACTION_MODE") or os.getenv("GRPO_PREP_ACTION_MODE")
    if raw is None:
        return "json"
    normalized = str(raw).strip().lower()
    if normalized in {"json", "indexed"}:
        return normalized
    return "json"


def resolve_include_cot(value: Optional[bool] = None) -> bool:
    if isinstance(value, bool):
        return value
    env_value = os.getenv("GRPO_PROMPT_INCLUDE_COT")
    if env_value is None:
        env_value = os.getenv("GRPO_PREP_INCLUDE_COT")
    parsed = _parse_bool(env_value)
    return bool(parsed) if parsed is not None else False


def add_prompt_args(parser) -> None:
    parser.add_argument(
        "--prompt_action_mode",
        choices=["json", "indexed"],
        default=None,
        help="Prompt mode to use (overrides GRPO_PROMPT_ACTION_MODE/GRPO_PREP_ACTION_MODE).",
    )
    include_group = parser.add_mutually_exclusive_group()
    include_group.add_argument(
        "--prompt_include_cot",
        dest="prompt_include_cot",
        action="store_true",
        help="Use CoT-style indexed prompts (overrides GRPO_PROMPT_INCLUDE_COT/GRPO_PREP_INCLUDE_COT).",
    )
    include_group.add_argument(
        "--prompt_no_include_cot",
        dest="prompt_include_cot",
        action="store_false",
        help="Use no-CoT indexed prompts (overrides GRPO_PROMPT_INCLUDE_COT/GRPO_PREP_INCLUDE_COT).",
    )
    parser.set_defaults(prompt_include_cot=None)
