
import os
import math
import torch
import argparse
import inspect
from pathlib import Path
from unsloth import FastLanguageModel
from datasets import load_from_disk, DatasetDict
from trl import SFTTrainer
from transformers import TrainingArguments, set_seed
try:
    from .callbacks import CustomEvalCallback
except ImportError:
    from callbacks import CustomEvalCallback

def train():
    base_dir = Path(__file__).resolve().parent
    default_output_dir = base_dir / "outputs"
    default_artifact_dir = base_dir / "artifacts"

    parser = argparse.ArgumentParser(description="SFT Training for FHE Optimizer")
    parser.add_argument("--dataset_path", type=str, required=True, help="Path to the HF dataset directory")
    parser.add_argument("--output_dir", type=str, default=str(default_output_dir), help="Output directory")
    parser.add_argument(
        "--artifact_dir",
        type=str,
        default=str(default_artifact_dir),
        help="Directory to export the final model for GRPO (set to 'none' to skip)",
    )
    parser.add_argument(
        "--artifact_name",
        type=str,
        default="final_model",
        help="Subdirectory name inside artifact_dir for the exported model",
    )
    parser.add_argument(
        "--export_merged_16bit",
        action="store_true",
        help="Also export a merged full-weight model for offline/local downstream use.",
    )
    parser.add_argument(
        "--merged_artifact_name",
        type=str,
        default="final_model_merged_16bit",
        help="Subdirectory name for the merged full-weight export.",
    )
    parser.add_argument(
        "--run_name",
        type=str,
        default=None,
        help="Optional run name to create subfolders under output/artifact dirs",
    )
    parser.add_argument("--model_name", type=str, default="unsloth/Qwen2.5-7B-Instruct-bnb-4bit", help="Base model")
    parser.add_argument("--max_seq_length", type=int, default=8192)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--warmup_steps", type=int, default=5)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--eval_steps", type=int, default=None)
    parser.add_argument("--save_steps", type=int, default=None)
    parser.add_argument("--eval_samples", type=int, default=10)
    parser.add_argument("--eval_max_new_tokens", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--report_to", type=str, default="wandb", help="Logging backend: 'wandb' or 'none'")
    parser.add_argument(
        "--local_files_only",
        action="store_true",
        help="Load the base model from local files only to avoid Hub calls at runtime.",
    )
    args = parser.parse_args()

    if args.report_to.lower() == "none":
        os.environ.setdefault("WANDB_DISABLED", "true")
        os.environ.setdefault("WANDB_MODE", "disabled")
        os.environ.setdefault("WANDB_SILENT", "true")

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

    set_seed(args.seed)

    max_seq_length = args.max_seq_length
    dtype = None # None for auto detection. Float16 for Tesla T4, V100, Bfloat16 for Ampere+
    load_in_4bit = True 

    print(f"Loading model: {args.model_name}")
    
    # Try loading with local_files_only first, fall back if tokenizer config is corrupted
    try:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name = args.model_name,
            max_seq_length = max_seq_length,
            dtype = dtype,
            load_in_4bit = load_in_4bit,
            local_files_only = args.local_files_only,
        )
    except (AttributeError, TypeError) as e:
        if "model_type" in str(e) and args.local_files_only:
            print(f"WARNING: Local tokenizer cache appears corrupt ({e}). Retrying without local_files_only...")
            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name = args.model_name,
                max_seq_length = max_seq_length,
                dtype = dtype,
                load_in_4bit = load_in_4bit,
                local_files_only = False,
            )
        else:
            raise

    if getattr(tokenizer, "chat_template", None) is None:
        raise ValueError(
            "Tokenizer is missing a chat_template. "
            "Please set one or provide a custom formatting_func."
        )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Configuring LoRA adapters...")
    model = FastLanguageModel.get_peft_model(
        model,
        r = 16, # Choose any number > 0 ! Suggested 8, 16, 32, 64, 128
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                          "gate_proj", "up_proj", "down_proj",],
        lora_alpha = 16,
        lora_dropout = 0, # Supports any, but = 0 is optimized
        bias = "none",    # Supports any, but = "none" is optimized
        use_gradient_checkpointing = "unsloth", # True or "unsloth" for very long context
        random_state = args.seed,
        use_rslora = False,  # We support rank stabilized LoRA
        loftq_config = None, # And LoftQ
    )

    print(f"Loading dataset from {args.dataset_path}")
    dataset = load_from_disk(args.dataset_path)

    if not isinstance(dataset, DatasetDict):
        raise ValueError(
            "Expected a DatasetDict with train/test (or validation) splits. "
            "Please run prepare_data.py to generate the split dataset."
        )

    if "train" not in dataset:
        raise ValueError(
            "Dataset is missing a 'train' split. "
            "Please run prepare_data.py to generate the split dataset."
        )

    if "test" not in dataset and "validation" not in dataset:
        raise ValueError(
            "Dataset is missing an eval split ('test' or 'validation'). "
            "Please run prepare_data.py to generate the split dataset."
        )

    train_dataset = dataset["train"]
    if "test" in dataset:
        eval_dataset = dataset["test"]
    elif "validation" in dataset:
        eval_dataset = dataset["validation"]
    else:
        raise ValueError("Dataset must contain a validation split after processing.")

    required_columns = {"messages"}
    if not required_columns.issubset(set(train_dataset.column_names)):
        raise ValueError(
            f"Dataset must contain {required_columns}. "
            f"Found columns: {train_dataset.column_names}"
        )
    if not required_columns.issubset(set(eval_dataset.column_names)):
        raise ValueError(
            f"Eval dataset must contain {required_columns}. "
            f"Found columns: {eval_dataset.column_names}"
        )

    def formatting_func(example):
        messages = example["messages"]
        # When batched=True, datasets passes a list of conversations.
        if isinstance(messages, list) and messages and isinstance(messages[0], list):
            rendered_batch = []
            for convo in messages:
                rendered_batch.append(
                    tokenizer.apply_chat_template(
                        convo,
                        tokenize=False,
                        add_generation_prompt=False,
                    )
                )
            return rendered_batch

        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
        return [rendered]

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    effective_batch = args.batch_size * args.grad_accum * max(1, world_size)
    steps_per_epoch = max(1, math.ceil(len(train_dataset) / effective_batch))
    eval_steps = args.eval_steps or steps_per_epoch
    save_steps = args.save_steps or steps_per_epoch

    print("Starting Training...")
    
    training_args_kwargs = {
        "per_device_train_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "warmup_steps": args.warmup_steps,
        "num_train_epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "fp16": not torch.cuda.is_bf16_supported(),
        "bf16": torch.cuda.is_bf16_supported(),
        "logging_steps": args.logging_steps,
        "optim": "adamw_8bit",
        "weight_decay": 0.01,
        "lr_scheduler_type": "linear",
        "seed": args.seed,
        "output_dir": str(output_dir),
        "eval_steps": eval_steps,
        "save_steps": save_steps,
        "report_to": args.report_to,
    }

    # Transformers 4.57+ renamed evaluation_strategy -> eval_strategy.
    training_args_params = inspect.signature(TrainingArguments.__init__).parameters
    if "eval_strategy" in training_args_params and "evaluation_strategy" not in training_args_params:
        training_args_kwargs["eval_strategy"] = "steps"
    else:
        training_args_kwargs["evaluation_strategy"] = "steps"
    training_args_kwargs["save_strategy"] = "steps"

    # Filter out args not supported by the installed Transformers version.
    training_args_kwargs = {
        key: value for key, value in training_args_kwargs.items()
        if key in training_args_params
    }

    trainer = SFTTrainer(
        model = model,
        tokenizer = tokenizer,
        train_dataset = train_dataset,
        eval_dataset = eval_dataset,
        dataset_text_field = "text",
        max_seq_length = max_seq_length,
        formatting_func = formatting_func,
        dataset_num_proc = 2,
        packing = False, # Can set to True for speedup
        args = TrainingArguments(**training_args_kwargs),
    )

    # Add custom callback
    custom_eval = CustomEvalCallback(
        model,
        tokenizer,
        eval_dataset,
        num_samples=args.eval_samples,
        max_new_tokens=args.eval_max_new_tokens,
        max_seq_length=max_seq_length,
        seed=args.seed,
        enable_wandb=args.report_to.lower() == "wandb",
    )
    trainer.add_callback(custom_eval)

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

    if args.export_merged_16bit:
        merged_parent = artifact_dir if artifact_dir is not None else output_dir
        merged_artifact_path = merged_parent / args.merged_artifact_name
        
        adapter_path = artifact_dir / args.artifact_name if artifact_dir is not None else final_model_dir
        
        print(f"\n⚠️  Merged 16-bit model export requested.")
        print(f"To merge the adapter with the base model, run:")
        print(f"  python -m training.sft.merge_adapter \\")
        print(f"    --adapter_path {adapter_path} \\")
        print(f"    --output_path {merged_artifact_path}")
        print(f"\nNote: This must be run on a GPU node with TRANSFORMERS_OFFLINE=1 set.")

if __name__ == "__main__":
    train()
