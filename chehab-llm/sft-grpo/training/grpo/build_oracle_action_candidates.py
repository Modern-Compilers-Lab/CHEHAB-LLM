#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

try:
    from . import expr_utils
except ImportError:  # Supports running as a script.
    import sys

    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from training.grpo import expr_utils


def _iter_jsonl(path: Path) -> Iterable[Tuple[int, Dict]]:
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                yield line_number, obj


def _stable_int_hash(text: str) -> int:
    digest = hashlib.md5(text.encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def _payload_to_action(payload: Dict[str, object]) -> Optional[expr_utils.RewriteAction]:
    rule = payload.get("rule")
    target_id = payload.get("target_id")
    direction = payload.get("direction", "forward")
    if rule is None or target_id is None:
        return None
    try:
        target_id_int = int(target_id)  # type: ignore[arg-type]
    except Exception:
        return None
    direction_str = str(direction).lower()
    if direction_str not in {"forward", "backward"}:
        return None
    return expr_utils.RewriteAction(
        rule=str(rule),
        target_id=target_id_int,
        direction=direction_str,
    )


def _best_action_by_immediate_cost(
    state: expr_utils.RewriteState,
    actions: List[Dict[str, object]],
    *,
    weights: expr_utils.CostWeights,
) -> Tuple[Optional[int], Optional[Dict[str, object]], float, float]:
    before = float(expr_utils.compute_cost(state.root, weights))
    best_idx: Optional[int] = None
    best_payload: Optional[Dict[str, object]] = None
    best_after = before
    best_improvement = float("-inf")

    denom = max(1.0, before)
    for idx, payload in enumerate(actions, start=1):
        action = _payload_to_action(payload)
        if action is None:
            continue
        new_root, applied = expr_utils.apply_action(state, action)
        if not applied or new_root is None:
            continue
        after = float(expr_utils.compute_cost(new_root, weights))
        improvement = (before - after) / denom
        if improvement > best_improvement:
            best_improvement = improvement
            best_idx = idx
            best_payload = payload
            best_after = after

    if best_improvement == float("-inf"):
        return None, None, before, before
    return best_idx, best_payload, before, best_after


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build an oracle-labeled JSONL for indexed action selection by enumerating a capped "
            "candidate action set and choosing the action with the best 1-step cost improvement."
        )
    )
    parser.add_argument("--input", "-i", required=True, help="Input JSONL with an 'input' field (expression).")
    parser.add_argument("--output", "-o", required=True, help="Output JSONL path.")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on number of processed rows.")
    parser.add_argument(
        "--max_actions",
        type=int,
        default=128,
        help="Max candidate actions per example (0 = no cap).",
    )
    parser.add_argument(
        "--actions_seed",
        type=int,
        default=0,
        help="Seed mixed into per-example candidate sampling when --max_actions is set.",
    )
    parser.add_argument(
        "--shuffle_actions",
        action="store_true",
        help="Shuffle target ids / rule order during capped action enumeration.",
    )
    parser.add_argument(
        "--no_unconditional_identity_rules",
        action="store_true",
        help="Exclude unconditional identity-expansion rules when enumerating candidates.",
    )
    parser.add_argument(
        "--min_improvement",
        type=float,
        default=None,
        help="Optional minimum improvement to keep an example (e.g., 0.0).",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    max_actions = int(args.max_actions) if int(args.max_actions) > 0 else None
    include_unconditional = not bool(args.no_unconditional_identity_rules)
    weights = expr_utils.CostWeights()

    processed = 0
    kept = 0
    skipped = 0

    with output_path.open("w", encoding="utf-8") as out_f:
        for line_no, obj in _iter_jsonl(input_path):
            if args.limit is not None and processed >= args.limit:
                break
            processed += 1

            expr = obj.get("input")
            if not isinstance(expr, str) or not expr.strip():
                skipped += 1
                continue

            state = expr_utils.parse_state(expr)
            if state is None:
                skipped += 1
                continue

            seed = _stable_int_hash(expr) ^ int(args.actions_seed)
            candidates = expr_utils.list_applicable_actions_for_state_limited(
                state,
                max_actions=max_actions,
                seed=seed,
                shuffle=bool(args.shuffle_actions),
                include_unconditional_identities=bool(include_unconditional),
            )
            if not candidates:
                skipped += 1
                continue

            best_idx, best_payload, before, after = _best_action_by_immediate_cost(
                state,
                candidates,
                weights=weights,
            )
            if best_idx is None or best_payload is None:
                skipped += 1
                continue

            denom = max(1.0, before)
            improvement = float((before - after) / denom)
            if args.min_improvement is not None and improvement < float(args.min_improvement):
                skipped += 1
                continue

            record = {
                "input": expr,
                "action_candidates": candidates,
                "output": {
                    "reasoning": "",
                    "prediction": {
                        "target_id": best_payload.get("target_id"),
                        "rule": best_payload.get("rule"),
                        "direction": best_payload.get("direction", "forward"),
                    },
                },
                "oracle": {
                    "best_index": int(best_idx),
                    "before_cost": float(before),
                    "after_cost": float(after),
                    "improvement": float(improvement),
                    "source_line": int(line_no),
                },
            }
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            kept += 1

    print(
        f"[build_oracle_action_candidates] processed={processed} kept={kept} skipped={skipped} "
        f"output={output_path}"
    )


if __name__ == "__main__":
    main()
