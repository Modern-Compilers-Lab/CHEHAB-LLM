#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

from training.grpo.expr_utils import list_applicable_actions


def _extract_input(payload: Dict[str, Any]) -> Optional[str]:
    value = payload.get("input")
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _extract_prediction(payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    output = payload.get("output")
    if not isinstance(output, dict):
        return None
    prediction = output.get("prediction")
    if not isinstance(prediction, dict):
        return None
    if not {"target_id", "rule", "direction"}.issubset(prediction.keys()):
        return None
    return prediction


def _find_action_index(actions, prediction: Dict[str, Any]) -> Optional[int]:
    prediction_target_raw = prediction.get("target_id")
    if prediction_target_raw is None:
        return None
    try:
        prediction_target = int(str(prediction_target_raw))
    except (TypeError, ValueError):
        return None

    for idx, action in enumerate(actions, start=1):
        action_target_raw = action.get("target_id")
        if action_target_raw is None:
            continue
        try:
            action_target = int(str(action_target_raw))
        except (TypeError, ValueError):
            continue
        if (
            str(action.get("rule")) == str(prediction.get("rule"))
            and action_target == prediction_target
            and str(action.get("direction")) == str(prediction.get("direction"))
        ):
            return idx
    return None


def _format_actions(actions) -> str:
    lines = []
    for idx, action in enumerate(actions, start=1):
        lines.append(
            f"{idx}. rule={action['rule']}, target_id={action['target_id']}, direction={action['direction']}"
        )
    return "\n".join(lines)


def _reformat_record(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    expression = _extract_input(record)
    prediction = _extract_prediction(record)
    if expression is None or prediction is None:
        return None

    actions = list_applicable_actions(expression)
    if not actions:
        return None

    action_index = _find_action_index(actions, prediction)
    if action_index is None:
        return None

    prompt = (
        "Optimize this expression by selecting one numbered action.\\n\\n"
        "Available actions:\\n"
        f"{_format_actions(actions)}\\n\\n"
        "Expression:\\n"
        "```\\n"
        f"{expression}\\n"
        "```\\n\\n"
        "Output ONLY: Action: <number>"
    )

    return {
        "messages": [
            {"role": "system", "content": "Return only numbered action selections."},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": f"Action: {action_index}"},
        ],
        "expression": expression,
        "action_index": action_index,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Reformat SFT data for numbered action selection")
    parser.add_argument("--input", required=True, help="Input JSONL path")
    parser.add_argument("--output", required=True, help="Output JSONL path")
    args = parser.parse_args()

    in_path = Path(args.input)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    kept = 0
    skipped = 0
    with in_path.open("r", encoding="utf-8") as src, out_path.open("w", encoding="utf-8") as dst:
        for line in src:
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                skipped += 1
                continue
            transformed = _reformat_record(payload)
            if transformed is None:
                skipped += 1
                continue
            dst.write(json.dumps(transformed, ensure_ascii=True) + "\n")
            kept += 1

    print(f"Reformatted examples: {kept}")
    print(f"Skipped examples: {skipped}")


if __name__ == "__main__":
    main()
