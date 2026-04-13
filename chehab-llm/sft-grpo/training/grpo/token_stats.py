import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from training.common.prompting import (
    GRPO_JSON_USER_PROMPT_TEMPLATE,
    INDEX_SYSTEM_PROMPT,
    INDEX_USER_PROMPT_COT_TEMPLATE,
    INDEX_USER_PROMPT_NO_COT_TEMPLATE,
    SYSTEM_PROMPT,
)


def _load_expr_utils():
    try:
        from training.grpo import expr_utils

        return expr_utils
    except ImportError:
        repo_root = Path(__file__).resolve().parents[2]
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        from training.grpo import expr_utils

        return expr_utils


def _load_tokenizer(tokenizer_name: str):
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "This script requires `transformers` to compute token lengths. "
            "Install it in the remote environment first."
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True)
    if getattr(tokenizer, "chat_template", None) is None:
        raise ValueError(
            f"Tokenizer '{tokenizer_name}' is missing a chat_template, so "
            "chat-template token counting cannot be reproduced."
        )
    try:
        tokenizer.model_max_length = int(1e9)
    except Exception:
        pass
    return tokenizer


def _chat_template_token_len(tokenizer, messages, *, add_generation_prompt: bool) -> int:
    try:
        tokens = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=add_generation_prompt,
        )
    except TypeError:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )
        return int(len(tokenizer(text).get("input_ids", [])))

    if isinstance(tokens, dict):
        input_ids = tokens.get("input_ids")
        if isinstance(input_ids, list):
            return int(len(input_ids))
        if hasattr(input_ids, "shape"):
            return int(input_ids.shape[-1])

    if isinstance(tokens, (list, tuple)):
        return int(len(tokens))
    if hasattr(tokens, "shape"):
        return int(tokens.shape[-1])

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
    )
    return int(len(tokenizer(text).get("input_ids", [])))


def _summarize_lengths(lengths: List[int]) -> Dict[str, float]:
    if not lengths:
        return {
            "count": 0,
            "sum": 0,
            "min": 0,
            "p50": 0,
            "p90": 0,
            "p95": 0,
            "p99": 0,
            "max": 0,
            "mean": 0.0,
        }

    try:
        import numpy as np

        arr = np.asarray(lengths, dtype=np.int64)
        return {
            "count": int(arr.size),
            "sum": int(arr.sum()),
            "min": int(arr.min()),
            "p50": int(np.percentile(arr, 50)),
            "p90": int(np.percentile(arr, 90)),
            "p95": int(np.percentile(arr, 95)),
            "p99": int(np.percentile(arr, 99)),
            "max": int(arr.max()),
            "mean": float(arr.mean()),
        }
    except Exception:
        sorted_vals = sorted(int(x) for x in lengths)
        n = len(sorted_vals)

        def pct(p: float) -> int:
            if n == 1:
                return sorted_vals[0]
            rank = int(round((p / 100.0) * (n - 1)))
            rank = max(0, min(n - 1, rank))
            return sorted_vals[rank]

        return {
            "count": n,
            "sum": int(sum(sorted_vals)),
            "min": sorted_vals[0],
            "p50": pct(50),
            "p90": pct(90),
            "p95": pct(95),
            "p99": pct(99),
            "max": sorted_vals[-1],
            "mean": float(sum(sorted_vals) / n),
        }


def _iter_jsonl(path: Path) -> Iterable[Dict]:
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                obj["_source_line"] = line_number
                yield obj


def _parse_conf_var(conf_path: Path, key: str) -> Optional[str]:
    pattern = re.compile(rf"^\s*{re.escape(key)}\s*=\s*(.+?)\s*$")
    for raw_line in conf_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = pattern.match(raw_line)
        if not match:
            continue
        val = match.group(1).strip()
        if len(val) >= 2 and ((val[0] == '"' and val[-1] == '"') or (val[0] == "'" and val[-1] == "'")):
            val = val[1:-1]
        return val
    return None


def _resolve_tokenizer_id(args) -> str:
    if args.tokenizer_name:
        return args.tokenizer_name

    if args.policy_model:
        return args.policy_model

    if args.grpo_config:
        conf_path = Path(args.grpo_config)
        if not conf_path.exists():
            raise FileNotFoundError(f"GRPO config not found: {conf_path}")
        policy_model = _parse_conf_var(conf_path, "POLICY_MODEL")
        if policy_model:
            return policy_model

    return "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"


def _build_messages(example: Dict, *, action_mode: str, include_cot: bool, expr_utils) -> Dict:
    input_code = example.get("input")
    if not isinstance(input_code, str):
        return {}

    available_actions_block = None
    if action_mode == "indexed":
        state = expr_utils.parse_state(input_code)
        if state is None:
            available_actions_block = "(none)"
        else:
            actions = expr_utils.list_applicable_actions_for_state_limited(
                state,
                max_actions=example.get("_max_actions") or None,
                seed=example.get("_stable_seed"),
                shuffle=bool(example.get("_shuffle_actions")),
                include_unconditional_identities=bool(example.get("_include_unconditional_identities", True)),
            )
            available_actions_block = expr_utils.format_available_actions_block_from_actions(
                actions,
                state=state,
                include_target_preview=bool(example.get("_include_target_preview")),
                target_preview_depth=int(example.get("_target_preview_depth", 2)),
                target_preview_max_nodes=int(example.get("_target_preview_max_nodes", 64)),
            )
    else:
        available_actions_block = expr_utils.format_available_actions_block(input_code)
    if action_mode == "indexed":
        system_prompt = INDEX_SYSTEM_PROMPT
        user_prompt = (
            INDEX_USER_PROMPT_COT_TEMPLATE if include_cot else INDEX_USER_PROMPT_NO_COT_TEMPLATE
        ).format(
            input_code=(
                "[Expression omitted: use action target previews above.]"
                if bool(example.get("_omit_expression"))
                else input_code
            ),
            available_actions_block=available_actions_block,
        )
    else:
        system_prompt = SYSTEM_PROMPT
        user_prompt = GRPO_JSON_USER_PROMPT_TEMPLATE.format(
            input_code=input_code,
            available_actions_block=available_actions_block,
        )

    return {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "expression": input_code,
    }


_BENCHMARK_PATTERNS = [
    ("sort", re.compile(r"\bsort_\d")),
    ("matrix_mul", re.compile(r"\bmatrix_mul_\d")),
    ("hamming_dist", re.compile(r"\bhamming_dist_\d")),
    ("l2_distance", re.compile(r"\b_distance_\d")),
    ("dot_product", re.compile(r"\bdot_product_\d")),
    ("lin_reg", re.compile(r"\blin_reg_\d")),
    ("poly_reg", re.compile(r"\bpoly_reg_\d")),
    ("max", re.compile(r"\bmax_\d")),
    ("box_blur", re.compile(r"\bbox_blur_\d")),
    ("gx_kernel", re.compile(r"\bgx_kernel_\d")),
    ("gy_kernel", re.compile(r"\bgy_kernel_\d")),
    ("polynomials_coyote", re.compile(r"\btree_\d")),
    ("sobel", re.compile(r"\bsobel_\d")),
    ("roberts_cross", re.compile(r"\broberts_\d")),
    ("cryptonets", re.compile(r"\bcryptonets_\d")),
    ("discrete_cosin_transform", re.compile(r"\bdct_\d")),
    ("poly_derivative", re.compile(r"\bpoly_deriv_\d")),
]


def _infer_benchmark(expression: str) -> str:
    for name, pattern in _BENCHMARK_PATTERNS:
        if pattern.search(expression):
            return name
    return "unknown"


def _top_k_examples(values: List[int], source_lines: List[int], k: int) -> List[Dict[str, int]]:
    if k <= 0 or not values:
        return []
    ranked = sorted(range(len(values)), key=lambda i: values[i], reverse=True)[:k]
    out = []
    for rank, idx in enumerate(ranked, start=1):
        out.append(
            {
                "rank": rank,
                "tokens": int(values[idx]),
                "source_line": int(source_lines[idx]),
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute GRPO token statistics from a JSONL dataset using GRPO prompt formatting."
    )
    parser.add_argument("--input", "-i", required=True, help="Input JSONL path.")
    parser.add_argument(
        "--tokenizer_name",
        type=str,
        default=None,
        help=(
            "Tokenizer/model id to use. If omitted, the script uses --policy_model, then "
            "POLICY_MODEL from --grpo_config, then the GRPO default tokenizer."
        ),
    )
    parser.add_argument(
        "--policy_model",
        type=str,
        default=None,
        help="Policy model path/id used in GRPO train.py (used as tokenizer id when --tokenizer_name is omitted).",
    )
    parser.add_argument(
        "--grpo_config",
        type=str,
        default=None,
        help="Optional GRPO .conf file to auto-read POLICY_MODEL.",
    )
    parser.add_argument(
        "--action_mode",
        choices=["json", "indexed"],
        default="json",
        help="Prompt action representation (must match training prep settings).",
    )
    parser.add_argument(
        "--include_cot",
        action="store_true",
        default=True,
        help="Include CoT-oriented indexed prompt wording.",
    )
    parser.add_argument(
        "--no_include_cot",
        dest="include_cot",
        action="store_false",
        help="Disable CoT wording for indexed prompts.",
    )
    parser.add_argument(
        "--max_actions",
        type=int,
        default=0,
        help="For indexed prompts, cap the number of actions included when computing token stats.",
    )
    parser.add_argument(
        "--actions_seed",
        type=int,
        default=0,
        help="Seed mixed into per-example action-candidate sampling when --max_actions is set.",
    )
    parser.add_argument(
        "--shuffle_actions",
        action="store_true",
        help="Shuffle target ids / rule order during capped action enumeration (indexed mode).",
    )
    parser.add_argument(
        "--no_unconditional_identity_rules",
        action="store_true",
        help="Exclude unconditional identity-expansion rules when enumerating candidates (indexed mode).",
    )
    parser.add_argument(
        "--include_target_preview",
        action="store_true",
        help="Include a small subtree preview for each action target (indexed mode).",
    )
    parser.add_argument(
        "--target_preview_depth",
        type=int,
        default=2,
        help="Depth limit for per-action target previews (indexed mode).",
    )
    parser.add_argument(
        "--target_preview_max_nodes",
        type=int,
        default=64,
        help="Node budget for per-action target previews (indexed mode).",
    )
    parser.add_argument(
        "--omit_expression",
        action="store_true",
        help="Replace the full expression with a short placeholder in indexed prompts.",
    )
    parser.add_argument("--max_context", type=int, default=8192, help="Max context length in tokens (default 8192). Examples exceeding this are marked as omitted.")
    parser.add_argument("--max_samples", type=int, default=None, help="Optional cap on number of JSONL rows.")
    parser.add_argument("--length_top_k", type=int, default=5, help="Top-k longest prompts to report.")
    parser.add_argument("--report_path", type=str, default=None, help="Optional JSON output report path.")
    parser.add_argument(
        "--include_system_prompt_text",
        action="store_true",
        help="Include full system prompt text in the JSON report (disabled by default).",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    tokenizer_id = _resolve_tokenizer_id(args)
    tokenizer = _load_tokenizer(tokenizer_id)
    expr_utils = _load_expr_utils()

    prompt_tokens: List[int] = []
    total_tokens: List[int] = []
    source_lines: List[int] = []
    benchmarks: List[str] = []

    processed = 0
    skipped = 0

    def _stable_seed_for_expression(expr: str) -> int:
        digest = hashlib.md5(expr.encode("utf-8")).hexdigest()
        return int(digest[:8], 16)

    max_actions = int(args.max_actions) if int(args.max_actions) > 0 else None
    include_unconditional = not bool(args.no_unconditional_identity_rules)

    for example in _iter_jsonl(input_path):
        if args.max_samples is not None and processed >= args.max_samples:
            break

        input_code = example.get("input")
        if isinstance(input_code, str):
            stable_seed = _stable_seed_for_expression(input_code) ^ int(args.actions_seed)
        else:
            stable_seed = int(args.actions_seed)
        example["_stable_seed"] = stable_seed
        example["_max_actions"] = max_actions
        example["_shuffle_actions"] = bool(args.shuffle_actions)
        example["_include_unconditional_identities"] = bool(include_unconditional)
        example["_include_target_preview"] = bool(args.include_target_preview)
        example["_target_preview_depth"] = int(args.target_preview_depth)
        example["_target_preview_max_nodes"] = int(args.target_preview_max_nodes)
        example["_omit_expression"] = bool(args.omit_expression)

        formatted = _build_messages(
            example,
            action_mode=args.action_mode,
            include_cot=args.include_cot,
            expr_utils=expr_utils,
        )
        if not formatted:
            skipped += 1
            continue

        messages = formatted["messages"]
        prompt_len = _chat_template_token_len(
            tokenizer,
            messages,
            add_generation_prompt=True,
        )
        total_len = _chat_template_token_len(
            tokenizer,
            messages,
            add_generation_prompt=False,
        )

        prompt_tokens.append(prompt_len)
        total_tokens.append(total_len)
        source_lines.append(int(example.get("_source_line", -1)))
        benchmarks.append(_infer_benchmark(formatted.get("expression", "")))
        processed += 1

        if processed == 1 or processed % 500 == 0:
            print(f"Processed {processed} rows...")

    if processed == 0:
        raise RuntimeError("No valid examples were processed from the input file.")

    # Benchmark-level stats with context filtering
    max_ctx = args.max_context
    benchmark_stats: Dict[str, Dict[str, int]] = {}
    total_included = 0
    total_omitted = 0
    for i in range(processed):
        bm = benchmarks[i]
        if bm not in benchmark_stats:
            benchmark_stats[bm] = {"total": 0, "included": 0, "omitted": 0}
        benchmark_stats[bm]["total"] += 1
        if prompt_tokens[i] <= max_ctx:
            benchmark_stats[bm]["included"] += 1
            total_included += 1
        else:
            benchmark_stats[bm]["omitted"] += 1
            total_omitted += 1

    system_prompt_text = INDEX_SYSTEM_PROMPT if args.action_mode == "indexed" else SYSTEM_PROMPT
    report: Dict[str, object] = {
        "input_path": str(input_path),
        "tokenizer_name": tokenizer_id,
        "action_mode": args.action_mode,
        "include_cot": bool(args.include_cot),
        "max_context": max_ctx,
        "processed_examples": processed,
        "skipped_examples": skipped,
        "included_examples": total_included,
        "omitted_examples": total_omitted,
        "system_prompt_sha256": hashlib.sha256(system_prompt_text.encode("utf-8")).hexdigest(),
        "prompt_tokens": _summarize_lengths(prompt_tokens),
        "total_tokens": _summarize_lengths(total_tokens),
        "top_longest_prompts": _top_k_examples(prompt_tokens, source_lines, args.length_top_k),
        "top_longest_totals": _top_k_examples(total_tokens, source_lines, args.length_top_k),
        "benchmark_stats": benchmark_stats,
    }
    if args.include_system_prompt_text:
        report["system_prompt_text"] = system_prompt_text

    print("\nToken stats summary:")
    print(f"- tokenizer_name: {report['tokenizer_name']}")
    print(f"- max_context: {max_ctx}")
    print(f"- processed_examples: {report['processed_examples']}")
    print(f"- skipped_examples: {report['skipped_examples']}")
    print(f"- included (≤{max_ctx} tokens): {total_included}")
    print(f"- omitted  (>{max_ctx} tokens): {total_omitted}")
    print(f"- system_prompt_sha256: {report['system_prompt_sha256']}")
    print(f"- prompt_tokens: {report['prompt_tokens']}")
    print(f"- total_tokens: {report['total_tokens']}")

    print(f"\nBenchmark breakdown (max_context={max_ctx}):")
    print(f"  {'Benchmark':<30} {'Total':>6} {'Included':>9} {'Omitted':>8} {'% Kept':>7}")
    print(f"  {'-'*30} {'-'*6} {'-'*9} {'-'*8} {'-'*7}")
    for bm in sorted(benchmark_stats.keys()):
        s = benchmark_stats[bm]
        pct = 100.0 * s["included"] / s["total"] if s["total"] else 0
        print(f"  {bm:<30} {s['total']:>6} {s['included']:>9} {s['omitted']:>8} {pct:>6.1f}%")

    if args.report_path:
        report_path = Path(args.report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Wrote report to: {report_path}")


if __name__ == "__main__":
    main()
