
import json
import torch
import numpy as np
from typing import Optional
from transformers import TrainerCallback, TrainerState, TrainerControl
import re

class CustomEvalCallback(TrainerCallback):
    """
    Callback to evaluate the model on a subset of the validation set during training.
    It generates actual responses, parses the JSON, and computes task-specific metrics.
    """
    
    def __init__(
        self,
        model,
        tokenizer,
        eval_dataset,
        num_samples: int = 10,
        max_new_tokens: int = 512,
        max_seq_length: Optional[int] = None,
        seed: Optional[int] = None,
        enable_wandb: bool = False,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.eval_dataset = eval_dataset
        self.num_samples = num_samples
        self.max_new_tokens = max_new_tokens
        self.max_seq_length = max_seq_length
        self.seed = seed
        self.enable_wandb = enable_wandb
        self._wandb = None
        # Accept fenced JSON blocks with or without explicit language tag.
        self.pattern = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)

    def _get_wandb(self):
        if not self.enable_wandb:
            return None
        if self._wandb is None:
            try:
                import wandb as _wandb
            except ImportError:
                self._wandb = False
                return None
            self._wandb = _wandb
        if self._wandb is False:
            return None
        return self._wandb

    def on_evaluate(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        """
        Run custom evaluation when the trainer evaluates.
        """
        if state.is_local_process_zero:
            self._run_eval(state)

    def _extract_json(self, text):
        """Extract JSON block from the generated text."""
        if not isinstance(text, str) or not text:
            return None

        # 1) Prefer fenced JSON blocks for highest precision.
        for match in self.pattern.finditer(text):
            try:
                obj = json.loads(match.group(1))
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                return obj

        # 2) Fallback: scan for the first decodable JSON object anywhere in the text.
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

    def _infer_model_max_length(self) -> Optional[int]:
        candidates = []

        config = getattr(self.model, "config", None)
        if config is not None:
            for attr in ("max_position_embeddings", "n_positions", "seq_length", "max_seq_len"):
                value = getattr(config, attr, None)
                if isinstance(value, int) and value > 0:
                    candidates.append(value)

        tok_max = getattr(self.tokenizer, "model_max_length", None)
        # Some tokenizers use a very large sentinel value when the limit is unknown.
        if isinstance(tok_max, int) and 0 < tok_max < 10_000_000:
            candidates.append(tok_max)

        if not candidates:
            return None
        return min(candidates)

    def _model_max_context(self) -> int:
        inferred = self._infer_model_max_length()
        if inferred is not None:
            return inferred
        if isinstance(self.max_seq_length, int) and self.max_seq_length > 0:
            return self.max_seq_length
        # Conservative fallback: avoid crashing training if we cannot infer limits.
        return 4096

    def _run_eval(self, state):
        print("\n[CustomEval] Running generation-based evaluation...")

        model_max_context = self._model_max_context()
        if model_max_context < 2:
            print("[CustomEval] Skipping generation eval: model max context is too small.")
            return

        max_seq_length = None
        if isinstance(self.max_seq_length, int) and self.max_seq_length > 0:
            max_seq_length = self.max_seq_length

        rng = np.random.default_rng(self.seed)
        total_examples = len(self.eval_dataset)
        desired_samples = min(self.num_samples, total_examples)
        # Over-sample candidates to avoid rare long-context outliers crashing eval.
        candidate_count = min(total_examples, max(desired_samples * 50, desired_samples))
        candidate_indices = rng.choice(total_examples, size=candidate_count, replace=False)

        metrics = {
            "valid_json_rate": 0.0,
            "rule_match_rate": 0.0,
            "target_match_rate": 0.0,
            "direction_match_rate": 0.0,
        }
        processed = 0
        skipped_too_long = 0
        skipped_generate_errors = 0
        skipped_other_errors = 0
        printed_generation_error = False
        printed_other_error = False

        FastLanguageModel = None
        try:
            from unsloth import FastLanguageModel as _FastLanguageModel
            _FastLanguageModel.for_inference(self.model)
            FastLanguageModel = _FastLanguageModel
        except Exception:
            FastLanguageModel = None

        self.model.eval()

        device = getattr(self.model, "device", None)
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        try:
            with torch.no_grad():
                for idx in candidate_indices:
                    try:
                        sample = self.eval_dataset[int(idx)]

                        messages = sample.get("messages")
                        if not isinstance(messages, list) or len(messages) < 2:
                            continue

                        prompt_messages = messages
                        if isinstance(messages[-1], dict) and messages[-1].get("role") == "assistant":
                            prompt_messages = messages[:-1]

                        input_text = self.tokenizer.apply_chat_template(
                            prompt_messages,
                            tokenize=False,
                            add_generation_prompt=True,
                        )
                        inputs = self.tokenizer(input_text, return_tensors="pt")
                        input_len = int(inputs["input_ids"].shape[-1])

                        max_prompt_len = model_max_context
                        if max_seq_length is not None:
                            max_prompt_len = min(max_prompt_len, max_seq_length)

                        if input_len > max_prompt_len:
                            skipped_too_long += 1
                            continue

                        available_new_tokens = model_max_context - input_len
                        if max_seq_length is not None:
                            available_new_tokens = min(available_new_tokens, max_seq_length - input_len)
                        if available_new_tokens < 1:
                            skipped_too_long += 1
                            continue

                        max_new_tokens = min(self.max_new_tokens, int(available_new_tokens))

                        inputs = inputs.to(device)

                        try:
                            outputs = self.model.generate(
                                **inputs,
                                max_new_tokens=max_new_tokens,
                                use_cache=True,
                                pad_token_id=self.tokenizer.pad_token_id,
                            )
                        except Exception as exc:
                            skipped_generate_errors += 1
                            # Do not crash training because of eval.
                            if not printed_generation_error:
                                print(f"[CustomEval] Generation failed for one sample: {type(exc).__name__}: {exc}")
                                printed_generation_error = True
                            continue

                        prompt_len = int(inputs["input_ids"].shape[-1])
                        new_tokens = outputs[0][prompt_len:]
                        generated_text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)

                        pred_json = self._extract_json(generated_text)

                        true_json = None
                        if isinstance(messages[-1], dict) and messages[-1].get("role") == "assistant":
                            true_content = messages[-1].get("content")
                            if isinstance(true_content, str):
                                true_json = self._extract_json(true_content)

                        if pred_json:
                            metrics["valid_json_rate"] += 1.0

                            if true_json:
                                if pred_json.get("rule") == true_json.get("rule"):
                                    metrics["rule_match_rate"] += 1.0

                                if str(pred_json.get("target_id")) == str(true_json.get("target_id")):
                                    metrics["target_match_rate"] += 1.0

                                if pred_json.get("direction") == true_json.get("direction"):
                                    metrics["direction_match_rate"] += 1.0

                        if processed < 2:
                            print(f"\nExample {processed}:")
                            print(f"Pred JSON: {pred_json}")
                            print(f"True JSON: {true_json}")

                        processed += 1
                        if processed >= desired_samples:
                            break
                    except Exception as exc:
                        skipped_other_errors += 1
                        if not printed_other_error:
                            print(f"[CustomEval] Skipping one sample due to error: {type(exc).__name__}: {exc}")
                            printed_other_error = True
                        continue
        finally:
            if FastLanguageModel is not None:
                try:
                    FastLanguageModel.for_training(self.model)
                except Exception:
                    pass
            self.model.train()

        if processed == 0:
            print(
                "[CustomEval] No samples evaluated "
                f"(skipped_too_long={skipped_too_long}, skipped_generate_errors={skipped_generate_errors}, "
                f"skipped_other_errors={skipped_other_errors})."
            )
            return

        for key in metrics:
            metrics[key] /= processed

        extra = {
            "processed_samples": processed,
            "skipped_too_long": skipped_too_long,
            "skipped_generate_errors": skipped_generate_errors,
            "skipped_other_errors": skipped_other_errors,
            "model_max_context": model_max_context,
            "max_seq_length": max_seq_length,
            "max_new_tokens": int(self.max_new_tokens),
        }

        print(f"[CustomEval] Metrics: {metrics} | Meta: {extra}")

        wandb = self._get_wandb()
        if wandb and wandb.run:
            wandb.log(
                {**{f"eval/{k}": v for k, v in metrics.items()}, **{f"eval/{k}": v for k, v in extra.items()}},
                step=state.global_step,
            )
