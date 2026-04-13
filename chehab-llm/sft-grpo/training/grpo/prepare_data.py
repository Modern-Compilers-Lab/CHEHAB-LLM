import json
import argparse
import sys
import hashlib
from importlib import import_module
from pathlib import Path
from datasets import Dataset, Features, Value


from training.common.prompting import (
    GRPO_JSON_USER_PROMPT_TEMPLATE,
    INDEX_SYSTEM_PROMPT,
    INDEX_USER_PROMPT_COT_TEMPLATE,
    INDEX_USER_PROMPT_NO_COT_TEMPLATE,
    SYSTEM_PROMPT,
)


def _load_expr_utils():
    try:
        return import_module("training.grpo.expr_utils")
    except ImportError:
        repo_root = Path(__file__).resolve().parents[2]
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        return import_module("training.grpo.expr_utils")


_expr_utils = _load_expr_utils()


def _stable_int_hash(text: str) -> int:
    digest = hashlib.md5(text.encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def format_example(example, *, action_mode: str, include_cot: bool):
    input_code = example["input"]

    action_candidates = None
    available_actions_block = None
    if action_mode == "indexed":
        state = _expr_utils.parse_state(input_code)
        if state is None:
            action_candidates = []
            available_actions_block = "(none)"
        else:
            seed = _stable_int_hash(input_code) ^ int(getattr(format_example, "_actions_seed", 0))
            max_actions = getattr(format_example, "_max_actions", None)
            shuffle = bool(getattr(format_example, "_shuffle_actions", False))
            include_unconditional = bool(getattr(format_example, "_include_unconditional_identities", True))
            action_candidates = _expr_utils.list_applicable_actions_for_state_limited(
                state,
                max_actions=max_actions,
                seed=seed,
                shuffle=shuffle,
                include_unconditional_identities=include_unconditional,
            )
            available_actions_block = _expr_utils.format_available_actions_block_from_actions(
                action_candidates,
                state=state,
                include_target_preview=bool(getattr(format_example, "_include_target_preview", False)),
                target_preview_depth=int(getattr(format_example, "_target_preview_depth", 2)),
                target_preview_max_nodes=int(getattr(format_example, "_target_preview_max_nodes", 64)),
            )
    else:
        available_actions_block = _expr_utils.format_available_actions_block(input_code)

    if action_mode == "indexed":
        system_prompt = INDEX_SYSTEM_PROMPT
        user_prompt = (
            INDEX_USER_PROMPT_COT_TEMPLATE if include_cot else INDEX_USER_PROMPT_NO_COT_TEMPLATE
        ).format(
            input_code=(
                "[Expression omitted: use action target previews above.]"
                if bool(getattr(format_example, "_omit_expression", False))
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

    out = {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "expression": input_code,
    }
    if action_candidates is not None:
        out["action_candidates"] = action_candidates
    source_line = example.get("_source_line")
    if isinstance(source_line, int):
        out["source_line"] = source_line
    return out


def _build_raw_dataset(input_path: Path):
    stats = {"loaded": 0, "invalid_json": 0, "skipped": 0}

    def _iter():
        with open(input_path, "r", encoding="utf-8") as f:
            for line_number, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    print("Skipping invalid line")
                    stats["invalid_json"] += 1
                    continue

                if not isinstance(obj, dict):
                    stats["skipped"] += 1
                    continue

                input_text = obj.get("input")
                if not isinstance(input_text, str):
                    stats["skipped"] += 1
                    continue

                stats["loaded"] += 1
                yield {"input": input_text, "_source_line": line_number}

    features = Features(
        {
            "input": Value("string"),
            "_source_line": Value("int64"),
        }
    )

    if hasattr(Dataset, "from_generator"):
        try:
            dataset = Dataset.from_generator(_iter, features=features)
        except TypeError:
            dataset = Dataset.from_generator(_iter)
    else:
        data = list(_iter())
        dataset = Dataset.from_list(data)

    return dataset, stats


def _load_tokenizer(tokenizer_name: str):
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "Token length reporting/filtering requires `transformers`. "
            "Install it or run without --report_token_lengths/--max_*_tokens."
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True)
    if getattr(tokenizer, "chat_template", None) is None:
        raise ValueError(
            f"Tokenizer '{tokenizer_name}' is missing a chat_template, so token lengths "
            "cannot be computed via apply_chat_template."
        )
    # Avoid spurious warnings during length reporting when sequences exceed the model max.
    # We only measure lengths here; filtering happens explicitly later.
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
        # Older/odd tokenizers: fall back to text rendering then tokenization.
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

    # Last resort: tokenize rendered text.
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
    )
    return int(len(tokenizer(text).get("input_ids", [])))


def _summarize_lengths(lengths):
    try:
        import numpy as np
    except ImportError:
        np = None

    if not lengths:
        return {}

    if np is None:
        sorted_vals = sorted(int(x) for x in lengths)
        n = len(sorted_vals)

        def pct(p):
            if n == 1:
                return sorted_vals[0]
            rank = int(round((p / 100.0) * (n - 1)))
            return sorted_vals[max(0, min(n - 1, rank))]

        mean = sum(sorted_vals) / n
        return {
            "count": n,
            "min": sorted_vals[0],
            "p50": pct(50),
            "p90": pct(90),
            "p95": pct(95),
            "p99": pct(99),
            "max": sorted_vals[-1],
            "mean": mean,
        }

    arr = np.asarray(lengths, dtype=np.int64)
    return {
        "count": int(arr.size),
        "min": int(arr.min()),
        "p50": int(np.percentile(arr, 50)),
        "p90": int(np.percentile(arr, 90)),
        "p95": int(np.percentile(arr, 95)),
        "p99": int(np.percentile(arr, 99)),
        "max": int(arr.max()),
        "mean": float(arr.mean()),
    }


def _progress_iter(iterable, *, total: int, desc: str):
    try:
        from tqdm import tqdm
    except Exception:
        tqdm = None

    if tqdm is None:
        print(f"{desc} (no tqdm installed)")
        for idx, item in enumerate(iterable, start=1):
            if idx == 1 or idx % 500 == 0 or idx == total:
                print(f"{desc}: {idx}/{total}")
            yield item
        return

    yield from tqdm(iterable, total=total, desc=desc)


def main():
    base_dir = Path(__file__).resolve().parent
    default_output = base_dir / "data" / "hf_dataset"

    parser = argparse.ArgumentParser(description="Convert generated JSONL to GRPO dataset")
    parser.add_argument("--input", "-i", type=str, required=True, help="Input JSONL file")
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=str(default_output),
        help="Output HF Dataset path (disk directory)",
    )
    parser.add_argument("--split", type=float, default=0.1, help="Validation split ratio")
    parser.add_argument("--seed", type=int, default=3407, help="Random seed for train/test split")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite output directory if it exists")
    parser.add_argument(
        "--report_token_lengths",
        action="store_true",
        default=True,
        help="Print prompt/total token-length stats (requires transformers). Enabled by default.",
    )
    parser.add_argument(
        "--tokenizer_name",
        type=str,
        default="unsloth/Qwen2.5-7B-Instruct-bnb-4bit",
        help="Tokenizer/model name to use for token-length estimation.",
    )
    parser.add_argument(
        "--length_report_path",
        type=str,
        default=None,
        help="Optional path to write a JSON token-length report.",
    )
    parser.add_argument(
        "--length_top_k",
        type=int,
        default=3,
        help="Show top-k longest prompts in the report.",
    )
    parser.add_argument(
        "--max_prompt_tokens",
        type=int,
        default=8064,
        help="Drop examples whose prompt (system+user with generation prompt) exceeds this many tokens.",
    )
    parser.add_argument(
        "--max_total_tokens",
        type=int,
        default=8192,
        help="Drop examples whose full conversation (system+user) exceeds this many tokens.",
    )
    parser.add_argument(
        "--keep_length_columns",
        action="store_true",
        help="Keep computed prompt_tokens/total_tokens columns in the saved dataset.",
    )
    parser.add_argument(
        "--writer_batch_size",
        type=int,
        default=64,
        help=(
            "Arrow writer batch size for dataset.map. "
            "Lower values reduce peak RAM at the cost of minor overhead."
        ),
    )
    parser.add_argument(
        "--map_num_proc",
        type=int,
        default=1,
        help="Number of processes for dataset.map (>=2 uses more RAM).",
    )
    parser.add_argument(
        "--action_mode",
        choices=["json", "indexed"],
        default="json",
        help="Prompt action representation to train GRPO policy on.",
    )
    parser.add_argument(
        "--include_cot",
        action="store_true",
        default=True,
        help="Include reasoning-oriented wording in indexed prompts.",
    )
    parser.add_argument(
        "--no_include_cot",
        dest="include_cot",
        action="store_false",
        help="Use concise indexed prompts without CoT wording.",
    )
    parser.add_argument(
        "--max_actions",
        type=int,
        default=0,
        help=(
            "For indexed prompting, cap the number of actions included in the prompt/dataset. "
            "0 means no cap (full action enumeration)."
        ),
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
        help="Include a small subtree preview for each action target in the action list (indexed mode).",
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
    args = parser.parse_args()

    # Stash formatting knobs onto the map function without changing the HF dataset schema.
    format_example._max_actions = int(args.max_actions) if int(args.max_actions) > 0 else None  # type: ignore[attr-defined]
    format_example._actions_seed = int(args.actions_seed)  # type: ignore[attr-defined]
    format_example._shuffle_actions = bool(args.shuffle_actions)  # type: ignore[attr-defined]
    format_example._include_unconditional_identities = not bool(args.no_unconditional_identity_rules)  # type: ignore[attr-defined]
    format_example._include_target_preview = bool(args.include_target_preview)  # type: ignore[attr-defined]
    format_example._target_preview_depth = int(args.target_preview_depth)  # type: ignore[attr-defined]
    format_example._target_preview_max_nodes = int(args.target_preview_max_nodes)  # type: ignore[attr-defined]
    format_example._omit_expression = bool(args.omit_expression)  # type: ignore[attr-defined]

    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file {input_path} does not exist")

    print(f"Loading data from {input_path}...")

    raw_dataset, stats = _build_raw_dataset(input_path)

    print(f"Loaded {stats['loaded']} examples.")
    if stats["invalid_json"] or stats["skipped"]:
        print(
            f"Skipped {stats['invalid_json']} invalid JSON lines "
            f"and {stats['skipped']} malformed examples."
        )

    map_kwargs = {
        "remove_columns": raw_dataset.column_names,
        "writer_batch_size": args.writer_batch_size,
        "keep_in_memory": False,
        "desc": "Formatting examples",
    }
    if args.map_num_proc and args.map_num_proc > 1:
        map_kwargs["num_proc"] = args.map_num_proc

    def _format_with_mode(example):
        return format_example(
            example,
            action_mode=args.action_mode,
            include_cot=args.include_cot,
        )

    formatted_dataset = raw_dataset.map(_format_with_mode, **map_kwargs)

    wants_lengths = (
        args.report_token_lengths
        or args.length_report_path is not None
        or args.max_prompt_tokens is not None
        or args.max_total_tokens is not None
    )
    length_report = None
    if wants_lengths:
        tokenizer = _load_tokenizer(args.tokenizer_name)

        prompt_tokens = []
        total_tokens = []
        total_examples = len(formatted_dataset)
        for ex in _progress_iter(formatted_dataset, total=total_examples, desc="Computing token lengths"):
            messages = ex["messages"]
            prompt_messages = messages
            if messages and isinstance(messages[-1], dict) and messages[-1].get("role") == "assistant":
                prompt_messages = messages[:-1]

            prompt_tokens.append(
                _chat_template_token_len(
                    tokenizer,
                    prompt_messages,
                    add_generation_prompt=True,
                )
            )
            total_tokens.append(
                _chat_template_token_len(
                    tokenizer,
                    messages,
                    add_generation_prompt=False,
                )
            )

        formatted_dataset = formatted_dataset.add_column("prompt_tokens", prompt_tokens)
        formatted_dataset = formatted_dataset.add_column("total_tokens", total_tokens)

        prompt_summary = _summarize_lengths(prompt_tokens)
        total_summary = _summarize_lengths(total_tokens)
        length_report = {
            "tokenizer_name": args.tokenizer_name,
            "prompt_tokens": prompt_summary,
            "total_tokens": total_summary,
        }

        if args.max_prompt_tokens is not None:
            length_report["max_prompt_tokens"] = int(args.max_prompt_tokens)
        if args.max_total_tokens is not None:
            length_report["max_total_tokens"] = int(args.max_total_tokens)

        if args.report_token_lengths:
            print("\nToken length report (before filtering):")
            print(f"  prompt_tokens: {prompt_summary}")
            print(f"  total_tokens:  {total_summary}")

            if args.length_top_k > 0:
                top_k = min(args.length_top_k, len(prompt_tokens))
                ranked = sorted(
                    range(len(prompt_tokens)),
                    key=lambda i: prompt_tokens[i],
                    reverse=True,
                )[:top_k]
                print(f"\nTop {top_k} longest prompts:")
                has_source_line = "source_line" in formatted_dataset.column_names
                for rank, i in enumerate(ranked, start=1):
                    source_line = formatted_dataset[i].get("source_line") if has_source_line else None
                    source_part = f", source_line={source_line}" if isinstance(source_line, int) else ""
                    print(
                        f"  {rank:>2}. prompt_tokens={prompt_tokens[i]}, total_tokens={total_tokens[i]}{source_part}"
                    )

        if args.max_prompt_tokens is not None or args.max_total_tokens is not None:
            before = len(formatted_dataset)

            def _keep(ex):
                if args.max_prompt_tokens is not None and ex["prompt_tokens"] > args.max_prompt_tokens:
                    return False
                if args.max_total_tokens is not None and ex["total_tokens"] > args.max_total_tokens:
                    return False
                return True

            formatted_dataset = formatted_dataset.filter(_keep)
            after = len(formatted_dataset)
            removed = before - after
            print(
                f"\nFiltered dataset by token lengths: kept {after}/{before} examples "
                f"(removed {removed})."
            )

        if not args.keep_length_columns:
            formatted_dataset = formatted_dataset.remove_columns(["prompt_tokens", "total_tokens"])
    split_dataset = formatted_dataset.train_test_split(
        test_size=args.split,
        seed=args.seed,
        shuffle=True,
    )

    output_path = Path(args.output)
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"Output path {output_path} already exists. "
            "Pass --overwrite to replace it."
        )

    print(f"Saving dataset to {args.output}...")
    split_dataset.save_to_disk(args.output)
    print(f"Done. Train: {len(split_dataset['train'])}, Test: {len(split_dataset['test'])}")

    if args.length_report_path and length_report is not None:
        report_path = Path(args.length_report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(length_report, indent=2), encoding="utf-8")
        print(f"Wrote token-length report to: {report_path}")


if __name__ == "__main__":
    main()
