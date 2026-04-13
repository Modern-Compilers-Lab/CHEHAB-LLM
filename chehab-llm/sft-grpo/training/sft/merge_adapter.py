#!/usr/bin/env python3
"""Merge a LoRA adapter with its base model into a full-weight 16-bit checkpoint.

Usage (on the cluster):
    python -m training.sft.merge_adapter \
        --adapter_path /scratch/ylm5958/chehab/chehab-llm/sft-grpo/training/sft/artifacts_cod/final_model \
        --output_path /scratch/ylm5958/chehab/chehab-llm/sft-grpo/training/sft/artifacts_cod/final_model_merged_16bit

The script reads `base_model_name_or_path` from the adapter's adapter_config.json,
loads the base model via Unsloth, applies the adapter, and exports a merged 16-bit
checkpoint that downstream jobs (GRPO) can load directly.
"""

import argparse
import gc
import json
import os
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Merge a LoRA adapter into a full-weight 16-bit model."
    )
    parser.add_argument(
        "--adapter_path",
        type=str,
        required=True,
        help="Path to the saved LoRA adapter directory (must contain adapter_config.json).",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        required=True,
        help="Directory to write the merged 16-bit model.",
    )
    parser.add_argument(
        "--max_seq_length",
        type=int,
        default=8192,
        help="Maximum sequence length (must match the value used during SFT).",
    )
    args = parser.parse_args()

    adapter_dir = Path(args.adapter_path)
    output_dir = Path(args.output_path)

    # Validate adapter directory.
    adapter_config_file = adapter_dir / "adapter_config.json"
    if not adapter_config_file.exists():
        print(f"ERROR: No adapter_config.json found in {adapter_dir}", file=sys.stderr)
        sys.exit(1)

    with open(adapter_config_file) as f:
        adapter_config = json.load(f)

    base_model = adapter_config.get("base_model_name_or_path")
    if not base_model:
        print(
            "ERROR: adapter_config.json does not contain 'base_model_name_or_path'.",
            file=sys.stderr,
        )
        sys.exit(1)

    print(f"Base model:   {base_model}")
    print(f"Adapter:      {adapter_dir}")
    print(f"Output:       {output_dir}")
    print(f"Seq length:   {args.max_seq_length}")

    # Import after arg parsing so --help is fast even without CUDA.
    import torch
    from unsloth import FastLanguageModel

    if not torch.cuda.is_available():
        print("ERROR: CUDA is not available. Run this on a GPU node.", file=sys.stderr)
        sys.exit(1)

    # Set offline mode to prevent Unsloth from attempting online HuggingFace resolution.
    # This ensures the merge uses only local cached models.
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    
    print("Loading base model + adapter...")
    try:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(adapter_dir),
            max_seq_length=args.max_seq_length,
            dtype=None,  # auto
            load_in_4bit=True,
        )
    except Exception as e:
        print(f"ERROR: Failed to load model from {adapter_dir}: {e}", file=sys.stderr)
        sys.exit(1)

    # Bypass Unsloth's save_pretrained_merged which silently produces no weight
    # files in offline mode (it can't resolve the model name via HF Hub).
    # Instead: merge LoRA with PEFT, dequantize 4-bit to float16, save directly.
    import bitsandbytes as bnb
    from safetensors.torch import save_file

    print("Merging LoRA adapter into base model...")
    model = model.merge_and_unload()

    print("Dequantizing 4-bit weights to float16...")
    state_dict = {}
    for name, param in model.named_parameters():
        if hasattr(param, "quant_state"):
            w = bnb.functional.dequantize_4bit(param.data, param.quant_state)
            state_dict[name] = w.to(torch.float16).contiguous().cpu()
            del w
        else:
            state_dict[name] = param.data.to(torch.float16).contiguous().cpu()

    for name, buf in model.named_buffers():
        if name not in state_dict:
            state_dict[name] = buf.contiguous().cpu()

    gc.collect()
    torch.cuda.empty_cache()

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Saving merged 16-bit model to: {output_dir}")
    save_file(state_dict, str(output_dir / "model.safetensors"))
    del state_dict
    gc.collect()

    # Save config without quantization info (this is now a float16 model).
    if hasattr(model.config, "quantization_config"):
        delattr(model.config, "quantization_config")
    model.config.torch_dtype = "float16"
    model.config.save_pretrained(str(output_dir))

    # Save tokenizer.
    tokenizer.save_pretrained(str(output_dir))

    # Verify output.
    config_file = output_dir / "config.json"
    safetensors_files = list(output_dir.glob("*.safetensors"))
    if not config_file.exists():
        print(f"ERROR: config.json not found at {config_file}", file=sys.stderr)
        sys.exit(1)
    if not safetensors_files:
        print(f"ERROR: No .safetensors files found in {output_dir}", file=sys.stderr)
        sys.exit(1)

    total_size = sum(f.stat().st_size for f in safetensors_files)
    print(f"SUCCESS: Merged model saved to {output_dir}")
    print(f"  Weight files: {len(safetensors_files)} ({total_size / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
