import os
import math
import argparse
import inspect
from datetime import datetime
from pathlib import Path

import torch
from typing import Optional
from datasets import load_from_disk, DatasetDict
import unsloth
try:
    from unsloth import FastLanguageModel
    _UNSLOTH_IMPORT_ERROR = None
except Exception as exc:
    FastLanguageModel = None
    _UNSLOTH_IMPORT_ERROR = exc

from transformers import (
    TrainingArguments,
    GenerationConfig,
    set_seed,
)

from trl import GRPOTrainer, GRPOConfig

try:
    from .rewards import RewardWeights, build_reward_fn
except ImportError:
    from rewards import RewardWeights, build_reward_fn


def _log_info(message: str):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] [INFO] {message}")


def _resolve_torch_dtype(torch_dtype: Optional[str]):
    return getattr(torch, torch_dtype) if torch_dtype else None


def _configure_cuda_autocast(dtype) -> None:
    if dtype is None or not torch.cuda.is_available():
        return
    if hasattr(torch, "set_autocast_dtype"):
        torch.set_autocast_dtype("cuda", dtype)
    elif hasattr(torch, "set_autocast_gpu_dtype"):
        torch.set_autocast_gpu_dtype(dtype)
    _log_info(f"Set CUDA autocast dtype to {dtype}.")


def _normalize_trainable_param_dtypes(model, dtype) -> None:
    if dtype is None:
        return
    converted = 0
    for name, param in model.named_parameters():
        if not param.is_floating_point():
            continue
        if not (param.requires_grad or "lora_" in name.lower()):
            continue
        if param.dtype == dtype:
            continue
        param.data = param.data.to(dtype=dtype)
        converted += 1
    if converted:
        _log_info(f"Normalized {converted} trainable/LoRA parameters to {dtype}.")


def _is_peft_adapter_dir(model_path: str) -> bool:
    path = Path(model_path).expanduser()
    return path.is_dir() and (path / "adapter_config.json").exists()


def _should_disable_trainer_mixed_precision(args) -> bool:
    # 4-bit QLoRA always produces FP16 gradients (from bitsandbytes
    # dequantization), regardless of whether the model was loaded from a PEFT
    # adapter or a merged checkpoint.  The GradScaler cannot unscale FP16
    # gradients, so we must disable AMP whenever load_in_4bit is active.
    return args.load_in_4bit


def _disable_accelerate_mixed_precision_env() -> None:
    os.environ["ACCELERATE_MIXED_PRECISION"] = "no"


def _patch_trainer_accelerator_for_no_amp(trainer) -> None:
    accelerator = getattr(trainer, "accelerator", None)
    if accelerator is None:
        return
    if hasattr(trainer, "args"):
        if hasattr(trainer.args, "fp16"):
            trainer.args.fp16 = False
        if hasattr(trainer.args, "bf16"):
            trainer.args.bf16 = False
        if hasattr(trainer.args, "half_precision_backend"):
            trainer.args.half_precision_backend = "auto"
        if hasattr(trainer.args, "max_grad_norm"):
            trainer.args.max_grad_norm = 0.0
    if hasattr(accelerator, "native_amp"):
        try:
            accelerator.native_amp = False
        except Exception:
            pass
    if hasattr(accelerator, "scaler"):
        try:
            accelerator.scaler = None
        except Exception:
            pass
    if hasattr(accelerator, "unscale_gradients"):
        accelerator.unscale_gradients = lambda *args, **kwargs: None
    if hasattr(accelerator, "clip_grad_norm_"):
        accelerator.clip_grad_norm_ = lambda *args, **kwargs: None
    if hasattr(trainer, "_clip_grad_norm"):
        trainer._clip_grad_norm = lambda *args, **kwargs: None
    _log_info(
        "Patched trainer accelerator to bypass AMP scaler paths and disable "
        "gradient clipping for 4-bit PEFT float16 training."
    )


def _load_model_and_tokenizer(
    policy_model: str,
    max_seq_length: int,
    load_in_4bit: bool,
    gradient_checkpointing: bool,
    lora_rank: int,
    gpu_memory_utilization: float,
    local_files_only: bool,
    torch_dtype: Optional[str],
):
    """Load model and tokenizer via Unsloth FastLanguageModel."""
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError(
            "Torch cannot see any CUDA device from this process. "
            f"torch={torch.__version__}, torch.version.cuda={torch.version.cuda}, "
            f"cuda.is_available={torch.cuda.is_available()}, "
            f"device_count={torch.cuda.device_count()}, "
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '')}. "
            "Install/use a CUDA-enabled torch build and verify GPU visibility in the job env."
        )

    if _UNSLOTH_IMPORT_ERROR is not None or FastLanguageModel is None:
        raise RuntimeError(
            "Failed to import unsloth after CUDA preflight. "
            f"torch={torch.__version__}, torch.version.cuda={torch.version.cuda}, "
            f"cuda.is_available={torch.cuda.is_available()}, "
            f"device_count={torch.cuda.device_count()}, "
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '')}."
        ) from _UNSLOTH_IMPORT_ERROR

    # Pre-flight: verify that a local model path actually exists and looks valid.
    model_path = Path(policy_model)
    if model_path.is_absolute() or model_path.exists():
        if not model_path.is_dir():
            raise FileNotFoundError(
                f"Policy model path does not exist: {policy_model}\n"
                "If this is an SFT-merged model, ensure the SFT training job "
                "completed successfully with --export_merged_16bit enabled."
            )
        config_file = model_path / "config.json"
        if not config_file.exists():
            existing = sorted(f.name for f in model_path.iterdir())[:20]
            raise FileNotFoundError(
                f"Policy model directory exists but has no config.json: {policy_model}\n"
                f"Directory contents (first 20): {existing}\n"
                "The SFT merge step may have failed or been skipped. "
                "Re-run SFT training with --export_merged_16bit."
            )

    dtype = _resolve_torch_dtype(torch_dtype)
    _configure_cuda_autocast(dtype)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=policy_model,
        max_seq_length=max_seq_length,
        dtype=dtype,
        load_in_4bit=load_in_4bit,
        max_lora_rank=lora_rank,
        fast_inference=True,
        gpu_memory_utilization=gpu_memory_utilization,
        local_files_only=local_files_only,
    )

    tokenizer.model_max_length = max_seq_length
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    if getattr(tokenizer, "chat_template", None) is None:
        raise ValueError(
            "Tokenizer is missing a chat_template. "
            "Please set one or provide a custom prompt formatter."
        )

    model.config.use_cache = False
    return model, tokenizer


def _prepare_dataset(
    dataset_path: str,
    tokenizer,
    max_prompt_length: Optional[int],
    max_eval_prompt_length: Optional[int] = None,
):
    dataset = load_from_disk(dataset_path)
    if not isinstance(dataset, DatasetDict):
        raise ValueError(
            "Expected a DatasetDict with train/test (or validation) splits. "
            "Please run prepare_data.py to generate the split dataset."
        )

    if "train" not in dataset:
        raise ValueError("Dataset is missing a 'train' split.")
    if "test" not in dataset and "validation" not in dataset:
        raise ValueError("Dataset is missing an eval split ('test' or 'validation').")

    train_dataset = dataset["train"]
    if "test" in dataset:
        eval_dataset = dataset["test"]
    else:
        eval_dataset = dataset["validation"]

    required_columns = {"messages", "expression"}
    if not required_columns.issubset(set(train_dataset.column_names)):
        raise ValueError(
            f"Dataset must contain {required_columns}. "
            f"Found columns: {train_dataset.column_names}"
        )

    def add_prompt(example):
        prompt = tokenizer.apply_chat_template(
            example["messages"],
            tokenize=False,
            add_generation_prompt=True,
        )
        return {"prompt": prompt}

    dataset = dataset.map(add_prompt)
    # Keep optional columns used by reward functions (e.g. capped action candidates for indexed mode).
    keep_columns = {"prompt", "expression", "action_candidates"}
    remove_columns = [c for c in dataset["train"].column_names if c not in keep_columns]
    if remove_columns:
        dataset = dataset.remove_columns(remove_columns)

    def add_prompt_length(example):
        prompt_ids = tokenizer(example["prompt"], add_special_tokens=False).input_ids
        return {"prompt_length": len(prompt_ids)}

    dataset = dataset.map(add_prompt_length)

    eval_split = "test" if "test" in dataset else "validation"
    eval_max_len = (
        max_prompt_length if max_eval_prompt_length is None else max_eval_prompt_length
    )

    def _filter_split(split, max_len: Optional[int], name: str):
        if max_len is None:
            return split
        total = split.num_rows
        split = split.filter(lambda ex: ex["prompt_length"] <= max_len)
        kept = split.num_rows
        dropped = total - kept
        pct = (dropped / total * 100) if total else 0.0
        _log_info(
            f"Filtered {name} prompts longer than {max_len} tokens. "
            f"Kept {kept}/{total} (dropped {dropped}, {pct:.2f}%)."
        )
        return split

    train_dataset = _filter_split(dataset["train"], max_prompt_length, "train")
    eval_dataset = _filter_split(dataset[eval_split], eval_max_len, "eval")

    if "prompt_length" in train_dataset.column_names:
        train_dataset = train_dataset.remove_columns(["prompt_length"])
    if "prompt_length" in eval_dataset.column_names:
        eval_dataset = eval_dataset.remove_columns(["prompt_length"])

    return train_dataset, eval_dataset


def _build_args(
    args, output_dir: Path, eval_steps: int, save_steps: int, do_eval: bool
):
    bf16_supported = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    if _should_disable_trainer_mixed_precision(args):
        use_bf16 = False
        use_fp16 = False
    elif args.torch_dtype == "bfloat16":
        use_bf16 = True
        use_fp16 = False
    elif args.torch_dtype == "float16":
        use_bf16 = False
        use_fp16 = True
    else:
        use_bf16 = bf16_supported
        use_fp16 = torch.cuda.is_available() and not bf16_supported

    base_kwargs = {
        "output_dir": str(output_dir),
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.eval_batch_size or args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "gradient_checkpointing": args.gradient_checkpointing,
        "warmup_steps": args.warmup_steps,
        "num_train_epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "logging_steps": args.logging_steps,
        "eval_steps": eval_steps,
        "save_steps": save_steps,
        "report_to": args.report_to,
        "seed": args.seed,
        "weight_decay": args.weight_decay,
        "lr_scheduler_type": args.lr_scheduler_type,
        "max_grad_norm": args.max_grad_norm,
        "bf16": use_bf16,
        "fp16": use_fp16,
        "remove_unused_columns": False,
        "max_prompt_length": args.max_prompt_length,
        "max_completion_length": args.max_new_tokens,
        "num_generations": args.num_generations,
        "beta": args.beta,
        "num_processes": args.num_processes,
        "use_vllm": True,
        "vllm_sampling_params": getattr(args, "vllm_sampling_params", None),
    }
    if getattr(args, "use_lagrangian_constraints", False):
        # We return already-normalized per-group advantages from the reward function.
        # Disable std-based scaling so GRPOTrainer doesn't re-normalize magnitudes.
        # (Mean-centering is fine because scalarized advantages are ~zero-mean per group.)
        base_kwargs.setdefault("scale_rewards", False)
    if args.optim is not None:
        base_kwargs["optim"] = args.optim
    if not do_eval:
        base_kwargs.pop("eval_steps", None)
        base_kwargs.pop("per_device_eval_batch_size", None)

    config_cls = GRPOConfig if GRPOConfig is not None else TrainingArguments
    params = inspect.signature(config_cls.__init__).parameters

    if "eval_strategy" in params and "evaluation_strategy" not in params:
        base_kwargs["eval_strategy"] = "steps" if do_eval else "no"
    elif "evaluation_strategy" in params:
        base_kwargs["evaluation_strategy"] = "steps" if do_eval else "no"
    if "save_strategy" in params:
        base_kwargs["save_strategy"] = "steps"

    filtered = {k: v for k, v in base_kwargs.items() if k in params}
    return config_cls(**filtered)


def _validate_grpo_batch_config(args) -> int:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if (args.batch_size * world_size) % args.num_generations != 0:
        raise ValueError(
            "GRPO requires global per-step batch size (batch_size * world_size) "
            "to be divisible by num_generations. "
            f"Got batch_size={args.batch_size}, world_size={world_size}, "
            f"num_generations={args.num_generations}."
        )
    return world_size


def train():
    base_dir = Path(__file__).resolve().parent
    default_output_dir = base_dir / "outputs"
    default_artifact_dir = base_dir / "artifacts"
    default_dataset = base_dir / "data" / "hf_dataset"
    default_policy = base_dir.parent / "sft" / "artifacts" / "final_model"

    parser = argparse.ArgumentParser(
        description="GRPO Training for FHE Optimizer (Unsloth)"
    )
    parser.add_argument(
        "--dataset_path",
        type=str,
        default=str(default_dataset),
        help="Path to HF dataset directory",
    )
    parser.add_argument(
        "--policy_model",
        type=str,
        default=str(default_policy),
        help="Policy model path or HF hub id (SFT output, must be full weights)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(default_output_dir),
        help="Output directory",
    )
    parser.add_argument(
        "--artifact_dir",
        type=str,
        default=str(default_artifact_dir),
        help="Directory to export the final model for downstream usage (set to 'none' to skip)",
    )
    parser.add_argument("--artifact_name", type=str, default="final_model")
    parser.add_argument(
        "--run_name", type=str, default=None, help="Optional run name subfolder"
    )
    parser.add_argument("--max_seq_length", type=int, default=8192)
    # Default raised from 128 → 256 so CoD reasoning + final "Action: N"
    # line fits within the budget. nocod runs that pass an explicit smaller
    # value via slurm (e.g. --max_new_tokens 64) are unaffected.
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument(
        "--max_prompt_length",
        type=int,
        default=None,
        help="Optional max prompt length (defaults to max_seq_length - max_new_tokens)",
    )
    parser.add_argument(
        "--eval_max_prompt_length",
        type=int,
        default=None,
        help="Optional max prompt length for the eval split (defaults to max_prompt_length)",
    )
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument(
        "--eval_batch_size",
        type=int,
        default=None,
        help="Optional per-device eval batch size (defaults to batch_size)",
    )
    parser.add_argument("--num_processes", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=2e-6)
    parser.add_argument("--warmup_steps", type=int, default=100)
    parser.add_argument("--max_grad_norm", type=float, default=0.5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--lr_scheduler_type", type=str, default="linear")
    parser.add_argument(
        "--optim",
        type=str,
        default=None,
        help="Optimizer for TrainingArguments (e.g., adamw_torch, paged_adamw_8bit)",
    )
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument(
        "--eval_steps",
        type=int,
        default=None,
        help="Evaluation frequency in steps (set to 0 to disable evaluation).",
    )
    parser.add_argument("--save_steps", type=int, default=None)
    parser.add_argument(
        "--num_generations",
        type=int,
        default=16,
        help="Number of completions per prompt",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=0.01,
        help="KL penalty coefficient (set to 0 to disable the reference model)",
    )
    parser.add_argument("--temperature", type=float, default=1.3)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument(
        "--report_to",
        type=str,
        default="none",
        help="Logging backend: 'wandb' or 'none'",
    )
    parser.add_argument(
        "--load_in_4bit", action="store_true", help="Enable 4-bit loading via Unsloth"
    )
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="Enable gradient checkpointing to reduce memory",
    )
    # LoRA settings
    parser.add_argument("--lora_r", type=int, default=32)
    parser.add_argument("--lora_alpha", type=int, default=64)
    parser.add_argument("--lora_dropout", type=float, default=0.0)
    parser.add_argument(
        "--lora_target_modules",
        type=str,
        default=None,
        help="Comma separated list of target modules",
    )
    # Rewards settings
    parser.add_argument("--reward_valid_json", type=float, default=0.0)
    parser.add_argument("--reward_applicable", type=float, default=0.0)
    parser.add_argument("--reward_improvement", type=float, default=1.0)
    parser.add_argument(
        "--use_lagrangian_constraints",
        action="store_true",
        help=(
            "Use constrained GRPO scalarized advantages with adaptive Lagrange multipliers "
            "(separate per-component normalization within each prompt group)."
        ),
    )
    parser.add_argument("--lambda_r", type=float, default=1.0)
    parser.add_argument("--lambda_validity", type=float, default=0.2)
    parser.add_argument("--lambda_format", type=float, default=0.1)
    parser.add_argument("--lagrangian_lr", type=float, default=0.01)
    parser.add_argument("--lagrangian_validity_threshold", type=float, default=0.05)
    parser.add_argument("--lagrangian_format_threshold", type=float, default=0.01)
    # Reward version selector. v1 (default) uses the cost-only signal
    # implemented in pipeline/constrained_advantage.py. v2_structural
    # uses the fhe-evolve-inspired combined structural signal
    # (mul_depth + rotations + weighted_cost + vec_ratio) implemented
    # in pipeline/constrained_advantage_v2.py. Only active when
    # --use_lagrangian_constraints is also set.
    parser.add_argument(
        "--reward_version",
        choices=("v1", "v2_structural"),
        default="v1",
        help="Which constrained reward to use (default v1 = cost only).",
    )
    # v2_structural-only weights. Ignored when --reward_version=v1.
    # Defaults sum to 1.0 so the resulting improvement stays in
    # [-1, +1] like v1, keeping z-scores / Lagrangian dynamics
    # comparable across versions.
    parser.add_argument("--structural_w_cost",      type=float, default=0.3)
    parser.add_argument("--structural_w_mul_depth", type=float, default=0.4)
    parser.add_argument("--structural_w_rotations", type=float, default=0.2)
    parser.add_argument("--structural_w_vec_ratio", type=float, default=0.1)
    parser.add_argument("--structural_noop_penalty", type=float, default=-0.05)
    # vLLM settings (always enabled)
    parser.add_argument(
        "--vllm_gpu_memory_utilization",
        type=float,
        default=0.5,
        help="vLLM GPU memory utilization fraction",
    )
    parser.add_argument(
        "--local_files_only",
        action="store_true",
        help="Only resolve model files from local disk / local HF cache.",
    )
    parser.add_argument(
        "--torch_dtype",
        type=str,
        default=None,
        choices=["float16", "bfloat16"],
        help="Optional torch dtype override for model loading and trainer precision.",
    )
    args = parser.parse_args()

    set_seed(args.seed)

    output_dir = Path(args.output_dir).expanduser()
    artifact_dir = None
    if args.artifact_dir and args.artifact_dir.lower() != "none":
        artifact_dir = Path(args.artifact_dir).expanduser()

    if args.run_name:
        output_dir = output_dir / args.run_name
        if artifact_dir is not None:
            artifact_dir = artifact_dir / args.run_name

    output_dir.mkdir(parents=True, exist_ok=True)
    if artifact_dir is not None:
        artifact_dir.mkdir(parents=True, exist_ok=True)

    if args.max_prompt_length is None:
        args.max_prompt_length = max(1, args.max_seq_length - args.max_new_tokens)
    if args.max_new_tokens >= args.max_seq_length:
        raise ValueError(
            "max_new_tokens must be smaller than max_seq_length "
            f"(got {args.max_new_tokens} >= {args.max_seq_length})."
        )
    if args.max_prompt_length + args.max_new_tokens > args.max_seq_length:
        raise ValueError(
            "max_prompt_length + max_new_tokens must be <= max_seq_length "
            f"(got {args.max_prompt_length} + {args.max_new_tokens} > {args.max_seq_length})."
        )
    if (
        args.eval_max_prompt_length is not None
        and args.eval_max_prompt_length + args.max_new_tokens > args.max_seq_length
    ):
        raise ValueError(
            "eval_max_prompt_length + max_new_tokens must be <= max_seq_length "
            f"(got {args.eval_max_prompt_length} + {args.max_new_tokens} > {args.max_seq_length})."
        )
    if args.load_in_4bit and args.torch_dtype == "bfloat16":
        _log_info(
            "4-bit QLoRA active with bfloat16 requested. "
            "Falling back to float16 because bitsandbytes 4-bit dequantization "
            "produces FP16 compute and LoRA gradients, regardless of model source."
        )
        args.torch_dtype = "float16"
    if _should_disable_trainer_mixed_precision(args):
        _log_info(
            "Disabling Trainer AMP for 4-bit QLoRA training to avoid "
            "GradScaler unscale errors on FP16 LoRA gradients."
        )
        _disable_accelerate_mixed_precision_env()
    world_size = _validate_grpo_batch_config(args)

    # Parse target modules (can be a comma-separated string)
    target_modules = args.lora_target_modules
    if isinstance(target_modules, str) and "," in target_modules:
        target_modules = [m.strip() for m in target_modules.split(",")]

    model, tokenizer = _load_model_and_tokenizer(
        policy_model=args.policy_model,
        max_seq_length=args.max_seq_length,
        load_in_4bit=args.load_in_4bit,
        gradient_checkpointing=args.gradient_checkpointing,
        lora_rank=args.lora_r,
        gpu_memory_utilization=args.vllm_gpu_memory_utilization,
        local_files_only=args.local_files_only,
        torch_dtype=args.torch_dtype,
    )

    # Import here to avoid module import-time failure before CUDA preflight.
    from unsloth import FastLanguageModel

    if hasattr(model, "peft_config"):
        _log_info(
            "Model already has PEFT adapters loaded. Skipping FastLanguageModel.get_peft_model()."
        )
        _normalize_trainable_param_dtypes(model, _resolve_torch_dtype(args.torch_dtype))
        if args.gradient_checkpointing:
            _log_info("Enabling gradient checkpointing for existing PEFT model.")
            model.gradient_checkpointing_enable()
    else:
        model = FastLanguageModel.get_peft_model(
            model,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            # Using string based list or default target modules
            target_modules=target_modules
            if target_modules
            else [
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            lora_dropout=args.lora_dropout,
            use_gradient_checkpointing="unsloth"
            if args.gradient_checkpointing
            else False,
            random_state=args.seed,
        )
        _normalize_trainable_param_dtypes(model, _resolve_torch_dtype(args.torch_dtype))

    train_dataset, eval_dataset = _prepare_dataset(
        args.dataset_path,
        tokenizer,
        args.max_prompt_length,
        args.eval_max_prompt_length,
    )

    effective_batch = args.batch_size * args.grad_accum * max(1, world_size)
    steps_per_epoch = max(1, math.ceil(len(train_dataset) / effective_batch))
    eval_steps = steps_per_epoch if args.eval_steps is None else args.eval_steps
    do_eval = eval_steps > 0 and eval_dataset is not None and len(eval_dataset) > 0

    # Unsloth's compiled grpo_accumulated_loss has a chunking bug that crashes
    # during evaluation (IndexError on empty factors list). Disable eval when
    # Unsloth is active to avoid losing an entire training run.
    if do_eval:
        _log_info(
            "Disabling evaluation during training because Unsloth is active. "
            "Unsloth's compiled GRPO evaluation path has a known chunking bug "
            "(IndexError in grpo_accumulated_loss). "
            "Run evaluation separately on the saved checkpoint after training."
        )
        do_eval = False
    if not do_eval:
        _log_info("Evaluation disabled (eval_steps <= 0 or empty eval split).")
    save_steps = args.save_steps or steps_per_epoch

    grpo_args = _build_args(args, output_dir, eval_steps, save_steps, do_eval)

    reward_weights = RewardWeights(
        valid_json=args.reward_valid_json,
        applicable=args.reward_applicable,
        improvement=args.reward_improvement,
    )
    lagrangian_callback = None
    if args.use_lagrangian_constraints:
        # Shared Lagrangian imports (identical schema in v1 and v2).
        try:
            from .pipeline.lagrangian import (
                LagrangianConfig,
                LagrangianState,
                normalize_lambdas,
            )
        except ImportError:
            from pipeline.lagrangian import (
                LagrangianConfig,
                LagrangianState,
                normalize_lambdas,
            )

        lag_state = normalize_lambdas(
            LagrangianState(
                lambda_r=float(args.lambda_r),
                lambda_validity=float(args.lambda_validity),
                lambda_format=float(args.lambda_format),
            )
        )
        lag_cfg = LagrangianConfig(
            lr=float(args.lagrangian_lr),
            validity_threshold=float(args.lagrangian_validity_threshold),
            format_threshold=float(args.lagrangian_format_threshold),
        )

        if args.reward_version == "v2_structural":
            # Option 5a: fhe-evolve-inspired structural reward combining
            # cost, multiplicative depth, rotation count, and vec_ratio.
            try:
                from .pipeline.constrained_advantage_v2 import (
                    ConstrainedAdvantageConfigV2,
                    StructuralRewardWeights,
                    build_constrained_reward_fn_and_callback_v2,
                )
            except ImportError:
                from pipeline.constrained_advantage_v2 import (
                    ConstrainedAdvantageConfigV2,
                    StructuralRewardWeights,
                    build_constrained_reward_fn_and_callback_v2,
                )
            structural_weights = StructuralRewardWeights(
                w_cost=float(args.structural_w_cost),
                w_mul_depth=float(args.structural_w_mul_depth),
                w_rotations=float(args.structural_w_rotations),
                w_vec_ratio=float(args.structural_w_vec_ratio),
                noop_penalty=float(args.structural_noop_penalty),
            )
            reward_fn, lagrangian_callback = build_constrained_reward_fn_and_callback_v2(
                ConstrainedAdvantageConfigV2(
                    group_size=int(args.num_generations),
                    lagrangian=lag_cfg,
                    lagrangian_state=lag_state,
                    structural_weights=structural_weights,
                )
            )
        else:
            # Default: v1 cost-only reward. Identical wiring as before.
            try:
                from .pipeline.constrained_advantage import (
                    ConstrainedAdvantageConfig,
                    build_constrained_reward_fn_and_callback,
                )
            except ImportError:
                from pipeline.constrained_advantage import (
                    ConstrainedAdvantageConfig,
                    build_constrained_reward_fn_and_callback,
                )
            reward_fn, lagrangian_callback = build_constrained_reward_fn_and_callback(
                ConstrainedAdvantageConfig(
                    group_size=int(args.num_generations),
                    lagrangian=lag_cfg,
                    lagrangian_state=lag_state,
                )
            )
    else:
        reward_fn = build_reward_fn(reward_weights)

    generation_kwargs = {
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "do_sample": True,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }

    # Passing to GRPOConfig / GRPOTrainer for advanced sampling if needed by engine
    from vllm import SamplingParams

    vllm_sampling_params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_new_tokens,
        stop=[tokenizer.eos_token],
        include_stop_str_in_output=True,
    )
    args.vllm_sampling_params = vllm_sampling_params

    trainer_sig = inspect.signature(GRPOTrainer.__init__).parameters
    trainer_kwargs = {
        "model": model,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset if do_eval else None,
        "args": grpo_args,
        "dataset_text_field": "prompt",
        "generation_kwargs": generation_kwargs,
        "generation_config": GenerationConfig(**generation_kwargs),
        "max_prompt_length": args.max_prompt_length,
        "max_completion_length": args.max_new_tokens,
        "num_generations": args.num_generations,
        "beta": args.beta,
        "vllm_sampling_params": getattr(args, "vllm_sampling_params", None),
    }

    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_sig:
        trainer_kwargs["tokenizer"] = tokenizer

    if "reward_funcs" in trainer_sig:
        trainer_kwargs["reward_funcs"] = [reward_fn]
    elif "reward_fn" in trainer_sig:
        trainer_kwargs["reward_fn"] = reward_fn
    if (
        args.use_lagrangian_constraints
        and lagrangian_callback is not None
        and "callbacks" in trainer_sig
    ):
        trainer_kwargs["callbacks"] = [lagrangian_callback]

    trainer_kwargs = {k: v for k, v in trainer_kwargs.items() if k in trainer_sig}

    print("Starting GRPO Training...")
    trainer = GRPOTrainer(**trainer_kwargs)
    if _should_disable_trainer_mixed_precision(args):
        _patch_trainer_accelerator_for_no_amp(trainer)
    trainer.train()

    print("Training complete. Saving model...")
    final_model_dir = output_dir / "final_model"
    model.save_pretrained(str(final_model_dir))
    tokenizer.save_pretrained(str(final_model_dir))

    if artifact_dir is not None:
        artifact_path = artifact_dir / args.artifact_name
        if artifact_path.resolve() != final_model_dir.resolve():
            print(f"Exporting model to artifacts: {artifact_path}")
            model.save_pretrained(str(artifact_path))
            tokenizer.save_pretrained(str(artifact_path))

    # Clean up distributed resources to avoid segfaults at exit
    import gc
    import torch.distributed as dist
    try:
        import ray
    except ImportError:
        ray = None

    del trainer
    del model
    gc.collect()
    torch.cuda.empty_cache()

    if ray is not None and ray.is_initialized():
        ray.shutdown()

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    train()
    # Workaround for Unsloth/vLLM/4-bit C++ destructor segfault on interpreter
    # shutdown. All saves happen inside train(); force a clean exit so that
    # dependency-gated downstream slurm jobs don't see ExitCode 139.
    import os, sys
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
