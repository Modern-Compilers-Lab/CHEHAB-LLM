#!/usr/bin/env python3
import argparse
import json
import re
from pathlib import Path
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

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
    from .prompting_config import add_prompt_args, resolve_action_mode, resolve_include_cot
    from .expr_utils import format_available_actions_block
    from ..common.action_formats import parse_action_index
except ImportError:
    from prompts import (
        COT_INDEX_USER_PROMPT_TEMPLATE,
        INDEX_SYSTEM_PROMPT,
        NO_COT_INDEX_USER_PROMPT_TEMPLATE,
        SYSTEM_PROMPT,
        USER_PROMPT_TEMPLATE,
    )
    from prompting_config import add_prompt_args, resolve_action_mode, resolve_include_cot
    from expr_utils import format_available_actions_block
    from training.common.action_formats import parse_action_index


DEFAULT_SAMPLE = (
    "(Vec <ID:0> (+ <ID:1> "
    "(* <ID:2> (o3214 <ID:3>) (- <ID:4> (1 <ID:5>) (c34 <ID:6>))) "
    "(* <ID:7> (c24 <ID:8>) (o4321 <ID:9>))))"
)
DEFAULT_LOAD_IN_4BIT = True
JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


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
            if (path / "config.json").exists() or (path / "adapter_config.json").exists():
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


def _infer_model_max_length(model, tokenizer):
    candidates = []
    config = getattr(model, "config", None)
    if config is not None:
        for attr in ("max_position_embeddings", "n_positions", "seq_length", "max_seq_len"):
            value = getattr(config, attr, None)
            if isinstance(value, int) and value > 0:
                candidates.append(value)
    tok_max = getattr(tokenizer, "model_max_length", None)
    if isinstance(tok_max, int) and 0 < tok_max < 10_000_000:
        candidates.append(tok_max)
    return min(candidates) if candidates else None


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
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_id)
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if getattr(tokenizer, "chat_template", None) is None:
        raise ValueError(
            "Tokenizer is missing a chat_template. "
            "Please set one or provide a custom prompt formatter."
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


def _build_prompt(input_code: str, tokenizer, system_prompt: str, user_prompt_template: str):
    available_actions_block = format_available_actions_block(input_code)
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


def main():
    parser = argparse.ArgumentParser(description="Quick sanity test for the final GRPO model.")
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
    parser.add_argument("--tokenizer", type=str, default=None, help="Tokenizer path or HF id.")
    parser.add_argument("--input", type=str, default=None, help="Expression string to test.")
    parser.add_argument("--input_file", type=str, default=None, help="Read expression from a file.")
    parser.add_argument("--max_new_tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top_p", type=float, default=0.9)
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
    parser.add_argument(
        "--torch_dtype",
        type=str,
        default=None,
        help="Optional torch dtype (e.g., float16, bfloat16). Defaults to auto.",
    )
    parser.add_argument("--device_map", type=str, default="auto")
    parser.add_argument("--show_prompt", action="store_true")
    add_prompt_args(parser)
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

    if args.input:
        input_code = args.input.strip()
    elif args.input_file:
        input_code = Path(args.input_file).read_text().strip()
    else:
        input_code = DEFAULT_SAMPLE

    prompt_action_mode = resolve_action_mode(args.prompt_action_mode)
    include_cot = resolve_include_cot(args.prompt_include_cot)
    if prompt_action_mode == "indexed":
        system_prompt = INDEX_SYSTEM_PROMPT
        user_prompt_template = (
            COT_INDEX_USER_PROMPT_TEMPLATE if include_cot else NO_COT_INDEX_USER_PROMPT_TEMPLATE
        )
    else:
        system_prompt = SYSTEM_PROMPT
        user_prompt_template = USER_PROMPT_TEMPLATE

    print(f"[test_grpo_model] Using model: {model_dir}")
    print(f"[test_grpo_model] Prompt mode: {prompt_action_mode}, include_cot={include_cot}")
    model, tokenizer = _load_model_and_tokenizer(
        model_dir=model_dir,
        base_model=args.base_model,
        tokenizer_path=args.tokenizer,
        load_in_4bit=args.load_in_4bit,
        torch_dtype=args.torch_dtype,
        device_map=args.device_map,
    )

    prompt = _build_prompt(input_code, tokenizer, system_prompt, user_prompt_template)
    if args.show_prompt:
        print("\n--- Prompt ---")
        print(prompt)

    inputs = tokenizer(prompt, return_tensors="pt")
    try:
        device = next(model.parameters()).device
        inputs = inputs.to(device)
    except Exception:
        pass

    model_max = _infer_model_max_length(model, tokenizer)
    prompt_len = int(inputs["input_ids"].shape[-1])
    max_new_tokens = args.max_new_tokens
    if model_max is not None:
        available = max(model_max - prompt_len, 1)
        max_new_tokens = min(max_new_tokens, available)

    try:
        from unsloth import FastLanguageModel as _FastLanguageModel

        _FastLanguageModel.for_inference(model)
    except Exception:
        pass

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=args.temperature > 0,
            temperature=args.temperature,
            top_p=args.top_p,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
        )

    new_tokens = outputs[0][prompt_len:]
    generated = tokenizer.decode(new_tokens, skip_special_tokens=True)

    print("\n--- Input ---")
    print(input_code)
    print("\n--- Output ---")
    print(generated)

    if prompt_action_mode == "indexed":
        parsed = _extract_action_index(generated)
        print("\n--- Parsed Action Index ---")
        print(parsed)
    else:
        parsed = _extract_json(generated)
        print("\n--- Parsed JSON ---")
        print(parsed)


if __name__ == "__main__":
    main()
