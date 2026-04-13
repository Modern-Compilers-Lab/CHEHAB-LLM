#!/usr/bin/env python3
import argparse
import json
import logging
import re
import hashlib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

try:
    from unsloth import FastLanguageModel as _FastLanguageModel
except Exception:
    _FastLanguageModel = None

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

try:
    from peft import PeftModel
except ImportError:  # Optional unless using adapters
    PeftModel = None

try:
    from .prompts import (
        COT_INDEX_USER_PROMPT_TEMPLATE,
        INDEX_SYSTEM_PROMPT,
        NO_COT_INDEX_USER_PROMPT_TEMPLATE,
        SYSTEM_PROMPT,
        USER_PROMPT_TEMPLATE,
    )
    from .prompting_config import (
        add_prompt_args,
        resolve_action_mode,
        resolve_include_cot,
    )
    from .environment import (
        CostWeights,
        GRPOEnvironment,
        RewriteAction,
        compute_cost,
    )
    from .expr_utils import (
        expression_from_root,
        format_available_actions_block_for_state,
        format_available_actions_block_from_actions,
        list_applicable_actions_for_state,
        list_applicable_actions_for_state_limited,
        parse_state,
    )
    from ..common.action_formats import parse_action_index
except ImportError:
    from prompts import (
        COT_INDEX_USER_PROMPT_TEMPLATE,
        INDEX_SYSTEM_PROMPT,
        NO_COT_INDEX_USER_PROMPT_TEMPLATE,
        SYSTEM_PROMPT,
        USER_PROMPT_TEMPLATE,
    )
    from prompting_config import (
        add_prompt_args,
        resolve_action_mode,
        resolve_include_cot,
    )
    from environment import (
        CostWeights,
        GRPOEnvironment,
        RewriteAction,
        compute_cost,
    )
    from expr_utils import (
        expression_from_root,
        format_available_actions_block_for_state,
        format_available_actions_block_from_actions,
        list_applicable_actions_for_state,
        list_applicable_actions_for_state_limited,
        parse_state,
    )
    from training.common.action_formats import parse_action_index


DEFAULT_SAMPLE = (
    "(Vec <ID:0> (+ <ID:1> "
    "(* <ID:2> (o3214 <ID:3>) (- <ID:4> (1 <ID:5>) (c34 <ID:6>))) "
    "(* <ID:7> (c24 <ID:8>) (o4321 <ID:9>))))"
)
DEFAULT_LOAD_IN_4BIT = True
JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def _configure_logger(log_path: Path, verbose: bool) -> logging.Logger:
    logger = logging.getLogger("grpo_opt_loop")
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    logger.propagate = False
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(logging.DEBUG if verbose else logging.INFO)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path)
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def _is_adapter_dir(path: Path) -> bool:
    return path.exists() and (path / "adapter_config.json").exists()


def _find_latest_model_dir(base_dir: Path) -> Optional[Path]:
    candidates = []
    for root in (base_dir / "artifacts", base_dir / "outputs"):
        if not root.exists():
            continue
        for path in root.rglob("final_model"):
            if not path.is_dir():
                continue
            if (path / "config.json").exists() or (
                path / "adapter_config.json"
            ).exists():
                candidates.append(path)
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def _extract_json(text: str):
    if not isinstance(text, str) or not text:
        return None
    for match in JSON_BLOCK_RE.finditer(text):
        try:
            obj = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text[idx:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def _extract_action_index(text: str) -> Optional[int]:
    return parse_action_index(text)


def _parse_benchmarks(path: Path) -> List[Tuple[str, str]]:
    """Parse a benchmarks file.

    Each non-empty line has the format ``<expression>:<name>``.
    Returns a list of ``(name, expression)`` tuples.
    """
    benchmarks: List[Tuple[str, str]] = []
    text = path.read_text()
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        idx = line.rfind(":")
        if idx == -1:
            raise ValueError(
                f"{path}:{lineno}: expected format '<expression>:<name>', "
                f"but no ':' separator found"
            )
        expr = line[:idx].strip()
        name = line[idx + 1 :].strip()
        if not expr or not name:
            raise ValueError(f"{path}:{lineno}: empty expression or name")
        benchmarks.append((name, expr))
    return benchmarks


@dataclass
class BenchmarkResult:
    """Result of running the opt loop on a single benchmark."""

    name: str
    initial_cost: Optional[float] = None
    final_cost: Optional[float] = None
    steps_taken: int = 0
    stopped_reason: str = ""
    initial_expr: str = ""
    final_expr: str = ""
    # Each entry: {"step": int, "rule": str, "target_id": int, "direction": str,
    #              "expr_before": str, "expr_after": str,
    #              "cost_before": float, "cost_after": float}
    steps: List[Dict] = None  # type: ignore[assignment]

    def __post_init__(self):
        if self.steps is None:
            self.steps = []

    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "initial_expr": self.initial_expr,
            "final_expr": self.final_expr,
            "initial_cost": self.initial_cost,
            "final_cost": self.final_cost,
            "cost_delta": (
                (self.final_cost - self.initial_cost)
                if self.initial_cost is not None and self.final_cost is not None
                else None
            ),
            "steps_taken": self.steps_taken,
            "stopped_reason": self.stopped_reason,
            "steps": self.steps,
        }


def _infer_model_max_length(model, tokenizer):
    candidates = []
    config = getattr(model, "config", None)
    if config is not None:
        for attr in (
            "max_position_embeddings",
            "n_positions",
            "seq_length",
            "max_seq_len",
        ):
            value = getattr(config, attr, None)
            if isinstance(value, int) and value > 0:
                candidates.append(value)
    tok_max = getattr(tokenizer, "model_max_length", None)
    if isinstance(tok_max, int) and 0 < tok_max < 10_000_000:
        candidates.append(tok_max)
    return min(candidates) if candidates else None


def _patch_tokenizer_config_bug():
    """Monkey-patch a transformers bug where ``_from_pretrained`` loads
    ``config.json`` via ``json.load`` (plain dict) then accesses
    ``.model_type`` with attribute syntax.

    Fixed upstream in transformers >=4.57.3 (PR #42389).  This patch is a
    no-op when the bug is already fixed.
    """
    import inspect
    from transformers import PreTrainedTokenizerBase

    src = inspect.getsource(PreTrainedTokenizerBase._from_pretrained)
    if "_config.model_type" not in src:
        return  # already patched or different version

    original = PreTrainedTokenizerBase._from_pretrained

    @classmethod  # type: ignore[misc]
    def _patched_from_pretrained(cls, *args, **kwargs):
        try:
            return original.__func__(cls, *args, **kwargs)
        except AttributeError as exc:
            if "model_type" in str(exc):
                # Retry after converting any dict config to support attribute access
                import types as _types

                class _AttrDict(dict):
                    """Dict subclass that supports attribute access."""
                    def __getattr__(self, name):
                        try:
                            return self[name]
                        except KeyError:
                            raise AttributeError(name)

                # Patch json.load temporarily so the dict comes back as _AttrDict
                import json as _json
                _orig_load = _json.load

                def _patched_load(fp, **kw):
                    result = _orig_load(fp, **kw)
                    if isinstance(result, dict):
                        return _AttrDict(result)
                    return result

                _json.load = _patched_load
                try:
                    return original.__func__(cls, *args, **kwargs)
                finally:
                    _json.load = _orig_load
            raise

    PreTrainedTokenizerBase._from_pretrained = _patched_from_pretrained


_patch_tokenizer_config_bug()


def _load_model_and_tokenizer(
    model_dir: Path,
    base_model: Optional[str],
    tokenizer_path: Optional[str],
    load_in_4bit: bool,
    torch_dtype: Optional[str],
    device_map: Optional[str],
):
    adapter_mode = _is_adapter_dir(model_dir)
    if adapter_mode and not base_model:
        try:
            adapter_cfg = json.loads((model_dir / "adapter_config.json").read_text())
        except Exception:
            adapter_cfg = {}
        base_model = adapter_cfg.get("base_model_name_or_path")
        if not base_model:
            raise ValueError(
                "Detected a PEFT adapter but no base model was provided. "
                "Pass --base_model or make sure adapter_config.json has base_model_name_or_path."
            )

    dtype = getattr(torch, torch_dtype) if torch_dtype else None
    load_kwargs = {"device_map": device_map or "auto"}
    if load_in_4bit:
        load_kwargs["load_in_4bit"] = True
    if dtype is not None:
        load_kwargs["torch_dtype"] = dtype

    tokenizer_id = tokenizer_path or base_model or str(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_id, trust_remote_code=True,
    )
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if getattr(tokenizer, "chat_template", None) is None:
        # Some save pipelines (e.g. Unsloth) strip the chat_template.
        # Fall back to the standard Qwen/ChatML template used by
        # Qwen3-Instruct models.  This covers the system + user + assistant
        # pattern that _build_prompt requires.
        tokenizer.chat_template = (
            "{% for message in messages %}"
            "{% if message['role'] == 'system' %}"
            "{{'<|im_start|>system\n' + message['content'] + '<|im_end|>\n'}}"
            "{% elif message['role'] == 'user' %}"
            "{{'<|im_start|>user\n' + message['content'] + '<|im_end|>\n'}}"
            "{% elif message['role'] == 'assistant' %}"
            "{{'<|im_start|>assistant\n' + message['content'] + '<|im_end|>\n'}}"
            "{% endif %}"
            "{% endfor %}"
            "{% if add_generation_prompt %}"
            "{{'<|im_start|>assistant\n'}}"
            "{% endif %}"
        )

    if adapter_mode:
        if PeftModel is None:
            raise ImportError(
                "peft is required to load adapter-based models. "
                "Install it or provide a full merged model path."
            )
        base = AutoModelForCausalLM.from_pretrained(base_model, **load_kwargs)
        model = PeftModel.from_pretrained(base, str(model_dir))
    else:
        model = AutoModelForCausalLM.from_pretrained(str(model_dir), **load_kwargs)

    model.eval()
    return model, tokenizer


def _build_prompt(
    input_code: str,
    tokenizer,
    available_actions_block: str,
    system_prompt: str,
    user_prompt_template: str,
):
    user_prompt = user_prompt_template.format(
        input_code=input_code,
        available_actions_block=available_actions_block,
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def _coerce_int(value: object) -> Optional[int]:
    try:
        if isinstance(value, bool):
            return None
        if isinstance(value, str) and value.strip().startswith("+"):
            value = value.strip()[1:]
        return int(value)
    except (TypeError, ValueError):
        return None


def _parse_action(payload: Dict[str, object]) -> Optional[RewriteAction]:
    rule = None
    for key in ("rule", "rewrite_rule", "rule_name"):
        if payload.get(key):
            rule = str(payload[key]).strip()
            break
    if "target_id" in payload:
        target_value = payload.get("target_id")
    else:
        target_value = payload.get("target")
    target_id = _coerce_int(target_value)
    direction = payload.get("direction") or payload.get("dir") or "forward"
    direction = str(direction).strip().lower()
    if direction not in {"forward", "backward"}:
        return None
    if not rule or target_id is None:
        return None
    return RewriteAction(rule=rule, target_id=target_id, direction=direction)


def _action_from_index(
    actions: Sequence[Dict[str, object]], idx: Optional[int]
) -> Optional[RewriteAction]:
    if idx is None or idx < 1 or idx > len(actions):
        return None
    payload = actions[idx - 1]
    rule = payload.get("rule")
    target_id = payload.get("target_id")
    direction = payload.get("direction", "forward")
    if rule is None or target_id is None:
        return None
    return RewriteAction(
        rule=str(rule), target_id=int(target_id), direction=str(direction)
    )


def _log_block(logger: logging.Logger, title: str, lines: Sequence[str]) -> None:
    logger.info(title)
    for line in lines:
        logger.info(line)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Iterative GRPO optimization loop: generate -> apply rule -> repeat."
    )
    parser.add_argument(
        "--model_dir",
        type=str,
        default="auto",
        help="Path to the final model (or 'auto' to pick latest).",
    )
    parser.add_argument(
        "--base_model",
        type=str,
        default=None,
        help="Base model id/path (required if model_dir is a PEFT adapter).",
    )
    parser.add_argument(
        "--tokenizer", type=str, default=None, help="Tokenizer path or HF id."
    )
    parser.add_argument(
        "--input", type=str, default=None, help="Expression string to test."
    )
    parser.add_argument(
        "--input_file", type=str, default=None, help="Read expression from a file."
    )
    parser.add_argument(
        "--benchmarks_file",
        type=str,
        default=None,
        help="Path to benchmarks file (one 'expr:name' per line). "
        "Runs the opt loop on every expression and prints a summary.",
    )
    parser.add_argument(
        "--max_iters", type=int, default=5, help="Max optimization iterations."
    )
    parser.add_argument(
        "--max_actions",
        type=int,
        default=0,
        help="Cap the number of available actions shown/used in indexed mode (0 = no cap).",
    )
    parser.add_argument(
        "--actions_seed",
        type=int,
        default=0,
        help="Seed mixed into per-iteration action-candidate sampling when --max_actions is set.",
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
    parser.add_argument("--max_new_tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--device_map", type=str, default="auto")
    parser.add_argument(
        "--torch_dtype",
        type=str,
        default=None,
        help="Optional torch dtype (e.g., float16, bfloat16). Defaults to auto.",
    )
    parser.add_argument(
        "--log_file",
        type=str,
        default=None,
        help="Optional log file path (default: chehab-llm/sft-grpo/training/grpo/outputs/opt_loop_logs/...).",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default=None,
        help="Optional JSON output file path. Stores each benchmark's steps, "
        "initial/final expressions, and costs. "
        "Default: same directory as --log_file, with .json extension.",
    )
    parser.add_argument("--verbose", action="store_true", help="Verbose logging.")
    add_prompt_args(parser)
    load_group = parser.add_mutually_exclusive_group()
    load_group.add_argument(
        "--load_in_4bit",
        dest="load_in_4bit",
        action="store_true",
        help="Enable 4-bit loading (default; matches GRPO training).",
    )
    load_group.add_argument(
        "--no_load_in_4bit",
        dest="load_in_4bit",
        action="store_false",
        help="Disable 4-bit loading.",
    )
    parser.set_defaults(load_in_4bit=DEFAULT_LOAD_IN_4BIT)
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    if args.model_dir == "auto":
        model_dir = _find_latest_model_dir(base_dir)
        if model_dir is None:
            default_hint = base_dir / "artifacts" / "final_model"
            raise FileNotFoundError(
                "Could not find a final_model directory under chehab-llm/sft-grpo/training/grpo/artifacts or chehab-llm/sft-grpo/training/grpo/outputs. "
                f"Pass --model_dir explicitly (e.g., {default_hint})."
            )
    else:
        model_dir = Path(args.model_dir).expanduser()

    if not model_dir.exists():
        raise FileNotFoundError(f"Model directory does not exist: {model_dir}")

    # ----- resolve input(s) -----
    benchmarks: List[Tuple[str, str]]  # list of (name, expression)
    if args.benchmarks_file:
        bpath = Path(args.benchmarks_file).expanduser()
        if not bpath.exists():
            raise FileNotFoundError(f"Benchmarks file not found: {bpath}")
        benchmarks = _parse_benchmarks(bpath)
        if not benchmarks:
            raise ValueError(f"No benchmarks found in {bpath}")
    elif args.input:
        benchmarks = [("cli_input", args.input.strip())]
    elif args.input_file:
        benchmarks = [("file_input", Path(args.input_file).read_text().strip())]
    else:
        benchmarks = [("default", DEFAULT_SAMPLE)]

    if args.log_file:
        log_path = Path(args.log_file).expanduser()
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = base_dir / "outputs" / "opt_loop_logs" / f"grpo_opt_loop_{ts}.log"

    if args.output_file:
        output_path = Path(args.output_file).expanduser()
    else:
        output_path = log_path.with_suffix(".json")

    logger = _configure_logger(log_path, args.verbose)
    logger.info("[test_grpo_opt_loop] Starting optimization loop")
    logger.info("Model dir: %s", model_dir)
    logger.info("Log file: %s", log_path)
    logger.info("Output file: %s", output_path)
    logger.info("Benchmarks to run: %d", len(benchmarks))
    prompt_action_mode = resolve_action_mode(args.prompt_action_mode)
    include_cot = resolve_include_cot(args.prompt_include_cot)
    if prompt_action_mode == "indexed":
        system_prompt = INDEX_SYSTEM_PROMPT
        user_prompt_template = (
            COT_INDEX_USER_PROMPT_TEMPLATE
            if include_cot
            else NO_COT_INDEX_USER_PROMPT_TEMPLATE
        )
    else:
        system_prompt = SYSTEM_PROMPT
        user_prompt_template = USER_PROMPT_TEMPLATE

    logger.info("Max iters: %s", args.max_iters)
    logger.info("Prompt mode: %s, include_cot=%s", prompt_action_mode, include_cot)

    model, tokenizer = _load_model_and_tokenizer(
        model_dir=model_dir,
        base_model=args.base_model,
        tokenizer_path=args.tokenizer,
        load_in_4bit=args.load_in_4bit,
        torch_dtype=args.torch_dtype,
        device_map=args.device_map,
    )

    if _FastLanguageModel is not None:
        try:
            _FastLanguageModel.for_inference(model)
        except Exception:
            pass

    weights = CostWeights()

    # ----- run each benchmark -----
    all_results: List[BenchmarkResult] = []

    for bench_idx, (bench_name, bench_expr) in enumerate(benchmarks, 1):
        try:
            result = _run_opt_loop(
                bench_name=bench_name,
                bench_idx=bench_idx,
                total_benchmarks=len(benchmarks),
                input_code=bench_expr,
                model=model,
                tokenizer=tokenizer,
                weights=weights,
                max_iters=args.max_iters,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                prompt_action_mode=prompt_action_mode,
                system_prompt=system_prompt,
                user_prompt_template=user_prompt_template,
                logger=logger,
                max_actions=int(args.max_actions),
                no_unconditional_identity_rules=bool(args.no_unconditional_identity_rules),
                actions_seed=int(args.actions_seed),
                shuffle_actions=bool(args.shuffle_actions),
                include_target_preview=bool(args.include_target_preview),
                target_preview_depth=int(args.target_preview_depth),
                target_preview_max_nodes=int(args.target_preview_max_nodes),
                omit_expression=bool(args.omit_expression),
            )
        except Exception as bench_err:
            logger.error("Benchmark %d/%d (%s) crashed: %s", bench_idx, len(benchmarks), bench_name, bench_err)
            result = BenchmarkResult(name=bench_name, initial_expr=bench_expr)
            result.stopped_reason = "crash"
        all_results.append(result)

        # Write incremental JSON output so results are not lost if job is killed
        _write_json_output(all_results, output_path, logger)

    # ----- summary table -----
    _print_summary(all_results, logger)
    _write_json_output(all_results, output_path, logger)
    logger.info("[test_grpo_opt_loop] Done.")


def _run_opt_loop(
    *,
    bench_name: str,
    bench_idx: int,
    total_benchmarks: int,
    input_code: str,
    model,
    tokenizer,
    weights: CostWeights,
    max_iters: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    prompt_action_mode: str,
    system_prompt: str,
    user_prompt_template: str,
    logger: logging.Logger,
    max_actions: int = 0,
    no_unconditional_identity_rules: bool = False,
    actions_seed: int = 0,
    shuffle_actions: bool = False,
    include_target_preview: bool = False,
    target_preview_depth: int = 1,
    target_preview_max_nodes: int = 48,
    omit_expression: bool = False,
) -> BenchmarkResult:
    """Run the optimization loop for a single expression and return the result."""

    logger.info("")
    logger.info("################################################################")
    logger.info("# Benchmark %d/%d: %s", bench_idx, total_benchmarks, bench_name)
    logger.info("################################################################")

    # Auto-assign IDs to the expression if it lacks them by parsing and re-serializing.
    try:
        tmp_state = parse_state(input_code)
        if tmp_state is not None:
            input_code = expression_from_root(tmp_state.root)
    except Exception as exc:
        logger.warning("Failed to auto-assign IDs for %s: %s", bench_name, exc)

    result = BenchmarkResult(name=bench_name, initial_expr=input_code)

    env = GRPOEnvironment(
        cost_weights=weights,
        max_steps=max_iters,
        stop_on_invalid=True,
        stop_on_noop=True,
    )
    current_expr = input_code
    env.reset(current_expr)
    current_cost_before: Optional[float] = None

    for step in range(1, max(max_iters, 0) + 1):
        logger.info("=== [%s] Iteration %d ===", bench_name, step)
        logger.info("Current expression: %s", current_expr)

        state = env.state
        if state is None:
            logger.error("Environment has no state. Stopping.")
            result.stopped_reason = "no_state"
            break

        current_cost = compute_cost(state.root, weights)
        logger.info("Current cost: %.4f", current_cost)
        if step == 1:
            result.initial_cost = current_cost
        current_cost_before = current_cost

        if prompt_action_mode == "indexed":
            _max_actions = int(max_actions) if int(max_actions) > 0 else None
            include_unconditional = not bool(no_unconditional_identity_rules)
            try:
                digest = hashlib.md5(current_expr.encode("utf-8")).hexdigest()
                stable_seed = int(digest[:8], 16) ^ int(actions_seed)
            except Exception:
                stable_seed = int(actions_seed)

            if _max_actions is None:
                available_actions = list_applicable_actions_for_state(state)
            else:
                available_actions = list_applicable_actions_for_state_limited(
                    state,
                    max_actions=_max_actions,
                    seed=stable_seed,
                    shuffle=bool(shuffle_actions),
                    include_unconditional_identities=bool(include_unconditional),
                )

            if not available_actions:
                logger.error("No available actions. Stopping.")
                result.stopped_reason = "no_actions"
                break

            available_actions_block = format_available_actions_block_from_actions(
                available_actions,
                state=state,
                include_target_preview=bool(include_target_preview),
                target_preview_depth=int(target_preview_depth),
                target_preview_max_nodes=int(target_preview_max_nodes),
            )
            expr_for_prompt = (
                "[Expression omitted: use action target previews above.]"
                if bool(omit_expression)
                else current_expr
            )
        else:
            available_actions = list_applicable_actions_for_state(state)
            available_actions_block = format_available_actions_block_for_state(state)
            expr_for_prompt = current_expr

        prompt = _build_prompt(
            expr_for_prompt,
            tokenizer,
            available_actions_block,
            system_prompt,
            user_prompt_template,
        )
        _log_block(logger, "--- Prompt ---", prompt.splitlines())

        inputs = tokenizer(prompt, return_tensors="pt")
        try:
            device = next(model.parameters()).device
            inputs = inputs.to(device)
        except Exception:
            pass

        model_max = _infer_model_max_length(model, tokenizer)
        prompt_len = int(inputs["input_ids"].shape[-1])
        effective_max_new = max_new_tokens
        if model_max is not None:
            available = max(model_max - prompt_len, 1)
            effective_max_new = min(effective_max_new, available)

        try:
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=effective_max_new,
                    do_sample=temperature > 0,
                    temperature=temperature,
                    top_p=top_p,
                    use_cache=True,
                    pad_token_id=tokenizer.pad_token_id,
                )
        except Exception as gen_err:
            logger.error("model.generate() failed: %s", gen_err)
            # After a CUDA assert the device is poisoned; reset it so
            # subsequent benchmarks can still run.
            if torch.cuda.is_available():
                try:
                    torch.cuda.synchronize()
                except Exception:
                    pass
                torch.cuda.empty_cache()
            result.stopped_reason = "generation_error"
            break

        new_tokens = outputs[0][prompt_len:]
        generated = tokenizer.decode(new_tokens, skip_special_tokens=True)
        _log_block(logger, "--- Model Output ---", generated.splitlines())

        if prompt_action_mode == "indexed":
            idx = _extract_action_index(generated)
            logger.info("Parsed action index: %s", idx)
            action = _action_from_index(available_actions, idx)
            if action is None:
                logger.error(
                    "Invalid action index %s (valid range: 1..%d). Stopping.",
                    idx,
                    len(available_actions),
                )
                result.stopped_reason = "invalid_index"
                break
        else:
            payload = _extract_json(generated)
            logger.info("Parsed JSON: %s", payload)
            if not isinstance(payload, dict):
                logger.error("No JSON payload found. Stopping.")
                result.stopped_reason = "no_json"
                break

            action = _parse_action(payload)
            if action is None:
                logger.error("Missing rule/target_id in payload. Stopping.")
                result.stopped_reason = "bad_payload"
                break

        logger.info(
            "Action: rule=%s target_id=%s direction=%s",
            action.rule,
            action.target_id,
            action.direction,
        )
        step_result = env.step(action)
        result.steps_taken = step

        if not step_result.info.get("applied"):
            logger.error("Rule application failed. Stopping.")
            result.stopped_reason = "apply_failed"
            break

        logger.info("New expression: %s", step_result.expression)
        new_cost = step_result.info.get("after_cost")
        if isinstance(new_cost, (int, float)):
            logger.info("New cost: %.4f", new_cost)
            result.final_cost = new_cost

        # Record this step
        result.steps.append(
            {
                "step": step,
                "rule": action.rule,
                "target_id": action.target_id,
                "direction": action.direction,
                "expr_before": current_expr,
                "expr_after": step_result.expression,
                "cost_before": current_cost_before,
                "cost_after": new_cost if isinstance(new_cost, (int, float)) else None,
            }
        )

        if step_result.done:
            logger.info("Environment signaled done. Stopping.")
            result.stopped_reason = "done"
            break

        current_expr = step_result.expression
    else:
        result.stopped_reason = "max_iters"

    result.final_expr = current_expr
    if result.final_cost is None:
        result.final_cost = result.initial_cost

    logger.info(
        "[%s] Finished — steps=%d  initial_cost=%.4f  final_cost=%.4f  reason=%s",
        bench_name,
        result.steps_taken,
        result.initial_cost if result.initial_cost is not None else float("nan"),
        result.final_cost if result.final_cost is not None else float("nan"),
        result.stopped_reason,
    )
    return result


def _write_json_output(
    results: List[BenchmarkResult],
    output_path: Path,
    logger: logging.Logger,
) -> None:
    """Write benchmark results to a JSON file (overwrites on each call for incremental updates)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "total_benchmarks": len(results),
        "benchmarks": [r.to_dict() for r in results],
    }
    try:
        output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
        logger.info("JSON output written to: %s", output_path)
    except Exception as exc:
        logger.warning("Failed to write JSON output: %s", exc)


def _print_summary(results: List[BenchmarkResult], logger: logging.Logger) -> None:
    """Print a summary table of all benchmark results."""
    logger.info("")
    logger.info("================================================================")
    logger.info("=                    BENCHMARK SUMMARY                         =")
    logger.info("================================================================")

    header = f"{'Benchmark':<30s} {'Steps':>5s} {'Init Cost':>10s} {'Final Cost':>10s} {'Δ Cost':>10s} {'Reason':<15s}"
    logger.info(header)
    logger.info("-" * len(header))

    total_improvement = 0.0
    improved_count = 0

    for r in results:
        ic = r.initial_cost if r.initial_cost is not None else float("nan")
        fc = r.final_cost if r.final_cost is not None else float("nan")
        delta = (
            fc - ic
            if r.initial_cost is not None and r.final_cost is not None
            else float("nan")
        )
        line = f"{r.name:<30s} {r.steps_taken:>5d} {ic:>10.4f} {fc:>10.4f} {delta:>+10.4f} {r.stopped_reason:<15s}"
        logger.info(line)
        if r.initial_cost is not None and r.final_cost is not None:
            total_improvement += delta
            if delta < 0:
                improved_count += 1

    logger.info("-" * len(header))
    logger.info(
        "Total: %d benchmarks | %d improved | sum(Δ cost) = %+.4f",
        len(results),
        improved_count,
        total_improvement,
    )
    logger.info("================================================================")


if __name__ == "__main__":
    main()
