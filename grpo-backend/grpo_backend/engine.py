"""Process-long inference engine with **per-variant** model slots.

The backend holds up to two loaded models at once — ``cot`` and ``no_cot``
— so clients can hit either without reloading. Both share a single GPU
lock so generate() calls serialize correctly on one physical device.

Design rules:

* **Single source of truth for inference**: we import
  ``training.grpo.test_grpo_opt_loop`` and reuse its helpers
  (``_build_prompt``, ``_load_model_and_tokenizer``, action parsing). No
  prompt / tokenizer / environment logic is re-implemented here.

* **Variant ↔ include_cot is enforced**: if the caller picks
  ``variant="cot"`` we set ``include_cot=True`` regardless of the request's
  ``prompt_include_cot``. The model was trained for a specific prompt
  format; mismatching the format would silently produce garbage.

* **Concurrency**: one GPU lock across all variants + heartbeat. Model
  load/unload is guarded by a separate lifecycle lock per variant.
"""

from __future__ import annotations

# CRITICAL IMPORT ORDER — DO NOT CHANGE.
#
# Unsloth patches transformers/peft at import time to:
#   - translate the deprecated ``load_in_4bit=True`` kwarg on
#     ``from_pretrained`` into a ``BitsAndBytesConfig(...)`` (required by
#     transformers >= 5.x; otherwise the kwarg is forwarded to the model
#     ``__init__`` and raises ``TypeError: got an unexpected keyword
#     argument 'load_in_4bit'``).
#   - enable its fast attention / quant kernels.
# The patches only take effect if unsloth is imported BEFORE transformers
# and peft. ``training.grpo.test_grpo_opt_loop`` does this correctly but
# only as a ``try/except``; we must make sure it's imported here first.
try:
    import unsloth as _unsloth  # noqa: F401
except Exception as _unsloth_exc:  # pragma: no cover - dev-machine fallback
    _unsloth = None

import hashlib  # noqa: E402
import logging  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Optional  # noqa: E402

# _sys_path puts ``chehab-llm/sft-grpo`` on sys.path so ``training.grpo``
# resolves. Must run before any ``from training.grpo ...`` below. It does
# NOT import transformers, so import order relative to unsloth is fine.
from . import _sys_path  # noqa: F401, E402

import json  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402, F401

try:
    from transformers import BitsAndBytesConfig  # noqa: E402
except ImportError:
    BitsAndBytesConfig = None  # type: ignore[assignment]

try:
    from peft import PeftModel  # noqa: F401
except ImportError:
    PeftModel = None  # type: ignore[assignment]

# Safe to re-import: if the top-level ``import unsloth`` succeeded, this is
# just an attribute lookup on the cached module; if it failed, we fall
# through to None and the engine runs without unsloth-specific helpers.
try:
    from unsloth import FastLanguageModel as _FastLanguageModel
except Exception:
    _FastLanguageModel = None  # type: ignore[assignment]

from training.grpo import test_grpo_opt_loop as _loop  # type: ignore[import-not-found]
from training.grpo.environment import (  # type: ignore[import-not-found]
    CostWeights,
    GRPOEnvironment,
    compute_cost,
)
from training.grpo.expr_utils import (  # type: ignore[import-not-found]
    expression_from_root,
    format_available_actions_block_for_state,
    format_available_actions_block_from_actions,
    list_applicable_actions_for_state,
    list_applicable_actions_for_state_limited,
    parse_state,
)
from training.grpo.prompting_config import (  # type: ignore[import-not-found]
    resolve_action_mode,
    resolve_include_cot,
)
from training.grpo.prompts import (  # type: ignore[import-not-found]
    COT_INDEX_USER_PROMPT_TEMPLATE,
    INDEX_SYSTEM_PROMPT,
    NO_COT_INDEX_USER_PROMPT_TEMPLATE,
    SYSTEM_PROMPT,
    USER_PROMPT_TEMPLATE,
)

from .config import Settings
from .schemas import (
    GenerationParams,
    ModelInfo,
    OptimizeRequest,
    OptimizeResponse,
    OptimizeStep,
    ParsedAction,
    PredictRequest,
    PredictResponse,
    PromptParams,
    Variant,
)

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #


VARIANTS: tuple[Variant, ...] = ("cot", "no_cot", "cot_v2")


def _pick(v, default):
    return default if v is None else v


def _normalize_include_cot(value) -> Optional[bool]:
    """'auto'/'yes'/'no'/bool/None → Optional[bool] for resolve_include_cot."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    s = str(value).strip().lower()
    if s in {"auto", ""}:
        return None
    if s in {"yes", "true", "1", "on", "y"}:
        return True
    if s in {"no", "false", "0", "off", "n"}:
        return False
    return None


def _normalize_action_mode(value) -> Optional[str]:
    if value is None:
        return None
    s = str(value).strip().lower()
    if s in {"auto", ""}:
        return None
    if s in {"json", "indexed"}:
        return s
    return None


# The Qwen ChatML fallback template — copied verbatim from
# test_grpo_opt_loop._load_model_and_tokenizer so tokenizer behaviour matches
# training exactly when the saved tokenizer lacks a chat_template (Unsloth
# strips it on some save pipelines).
_QWEN_CHATML_FALLBACK = (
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


def _load_model_and_tokenizer_compat(
    model_dir: Path,
    base_model: Optional[str],
    tokenizer_path: Optional[str],
    load_in_4bit: bool,
    torch_dtype: Optional[str],
    device_map: Optional[str],
):
    """Exact equivalent of ``test_grpo_opt_loop._load_model_and_tokenizer``
    with one surgical change for transformers >= 5.x compatibility.

    The training helper passes ``load_in_4bit=True`` as a top-level kwarg to
    ``from_pretrained``. Older transformers auto-translated this into a
    ``BitsAndBytesConfig`` internally, but transformers 5.3 removed that
    shim, so the kwarg now surfaces as
        TypeError: Qwen3ForCausalLM.__init__() got an unexpected keyword
                   argument 'load_in_4bit'
    The ``unsloth`` package can also patch this, but only when imported
    before transformers — a fragile contract in a FastAPI process with
    many indirect imports.

    Every other line here — adapter discovery, base-model resolution,
    tokenizer padding/truncation/pad_token, Qwen chat-template fallback,
    PEFT wrapping, ``eval()`` — is a byte-for-byte copy of the training
    helper to guarantee inference parity.
    """
    adapter_mode = _loop._is_adapter_dir(model_dir)
    if adapter_mode and not base_model:
        try:
            adapter_cfg = json.loads((model_dir / "adapter_config.json").read_text())
        except Exception:
            adapter_cfg = {}
        base_model = adapter_cfg.get("base_model_name_or_path")
        if not base_model:
            raise ValueError(
                "Detected a PEFT adapter but no base model was provided. "
                "Pass base_model or make sure adapter_config.json has "
                "base_model_name_or_path."
            )

    dtype = getattr(torch, torch_dtype) if torch_dtype else None
    load_kwargs: dict[str, Any] = {"device_map": device_map or "auto"}
    if load_in_4bit:
        if BitsAndBytesConfig is None:
            raise ImportError(
                "load_in_4bit=True requires bitsandbytes + a transformers "
                "build with BitsAndBytesConfig support."
            )
        # Mirror the old kwarg's default behaviour: nf4 + double-quant + fp16
        # compute dtype, which is what unsloth / bitsandbytes apply when the
        # bare ``load_in_4bit=True`` shim was still around. Matches the
        # quantisation training used.
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
    if dtype is not None:
        load_kwargs["torch_dtype"] = dtype

    tokenizer_id = tokenizer_path or base_model or str(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_id, trust_remote_code=True)
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if getattr(tokenizer, "chat_template", None) is None:
        tokenizer.chat_template = _QWEN_CHATML_FALLBACK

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


def _resolve_model_dir(model_dir: str, settings: Settings) -> Path:
    if not model_dir or model_dir.strip().lower() in {"auto", "xx"}:
        if model_dir and model_dir.strip().lower() == "xx":
            raise ValueError(
                "Model path is set to placeholder 'xx'. Edit the SLURM config "
                "(configs/grpo_backend_server.conf) and set the real checkpoint path."
            )
        base_dir = Path(settings.repo_root) / "chehab-llm" / "sft-grpo" / "training" / "grpo"
        found = _loop._find_latest_model_dir(base_dir)
        if found is None:
            raise FileNotFoundError(
                "No 'final_model' directory found under "
                f"{base_dir}/artifacts or {base_dir}/outputs. "
                "Set the explicit path via GRPO_MODEL_DIR_COT / GRPO_MODEL_DIR_NO_COT."
            )
        return found
    path = Path(model_dir).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"model_dir does not exist: {path}")
    return path


def _select_prompts(mode: str, include_cot: bool):
    if mode == "indexed":
        system_prompt = INDEX_SYSTEM_PROMPT
        user_prompt_template = (
            COT_INDEX_USER_PROMPT_TEMPLATE if include_cot else NO_COT_INDEX_USER_PROMPT_TEMPLATE
        )
    else:
        system_prompt = SYSTEM_PROMPT
        user_prompt_template = USER_PROMPT_TEMPLATE
    return system_prompt, user_prompt_template


def _variant_include_cot(variant: Variant) -> bool:
    """The ``variant`` choice dictates the prompt format — always.

    Both ``cot`` and ``cot_v2`` are CoT-trained checkpoints and use the
    chain-of-thought prompt format.
    """
    return variant in ("cot", "cot_v2")


# --------------------------------------------------------------------------- #
# Engine
# --------------------------------------------------------------------------- #


@dataclass
class _LoadedModel:
    model: Any
    tokenizer: Any
    info: ModelInfo


class GRPOEngine:
    """Holds up to two (variant → LoadedModel) slots on a single GPU."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._loaded: dict[Variant, _LoadedModel] = {}
        # One GPU lock for ALL variants + heartbeat. generate() is not
        # re-entrant on a shared GPU even across different model instances.
        # RLock so optimize() can call predict() internally without deadlock.
        self._gpu_lock = threading.RLock()
        # Per-variant lifecycle lock keeps load/unload of one variant from
        # blocking reads of the other.
        self._lifecycle_locks: dict[Variant, threading.Lock] = {
            v: threading.Lock() for v in VARIANTS
        }

    # ---- introspection -------------------------------------------------- #

    def is_loaded(self, variant: Optional[Variant] = None) -> bool:
        if variant is None:
            return len(self._loaded) > 0
        return variant in self._loaded

    def loaded_variants(self) -> list[Variant]:
        return list(self._loaded.keys())

    def info(self, variant: Variant) -> Optional[ModelInfo]:
        m = self._loaded.get(variant)
        return m.info if m else None

    def all_infos(self) -> list[ModelInfo]:
        # Only loaded + enabled variants. A variant disabled after load is
        # still in self._loaded; we filter here so the public surface is
        # consistent with the operator's intent.
        return [
            self._loaded[v].info
            for v in VARIANTS
            if v in self._loaded and self.settings.is_enabled(v)
        ]

    def enabled_variants(self) -> list[Variant]:
        """Subset of ``VARIANTS`` the operator has turned on via config."""
        return [v for v in VARIANTS if self.settings.is_enabled(v)]

    def default_variant(self) -> Variant:
        """Pick a sensible default when the caller omits ``variant``.

        Order: configured default (if enabled) → first enabled and loaded →
        any enabled variant → configured default (the request will 503).
        """
        enabled = self.enabled_variants()
        prefer = self.settings.default_variant
        if prefer in enabled and prefer in self._loaded:
            return prefer
        for v in enabled:
            if v in self._loaded:
                return v
        return enabled[0] if enabled else prefer  # type: ignore[return-value]

    def resolve_variant(self, req_variant: Optional[Variant]) -> Variant:
        """Resolve the variant for a request.

        1. Explicit ``variant`` in the request → use it (even if not loaded;
           we'll raise a 503 in _require_loaded).
        2. Otherwise: use server default if loaded; else any loaded variant.
        3. Otherwise: return server default (the caller will get 503).
        """
        if req_variant is not None:
            return req_variant
        return self.default_variant()

    # ---- load / unload -------------------------------------------------- #

    def load(
        self,
        variant: Variant,
        *,
        model_dir: Optional[str] = None,
        base_model: Optional[str] = None,
        tokenizer_path: Optional[str] = None,
        load_in_4bit: Optional[bool] = None,
        torch_dtype: Optional[str] = None,
        device_map: Optional[str] = None,
        force: bool = False,
    ) -> ModelInfo:
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant {variant!r}; expected one of {VARIANTS}.")

        s = self.settings
        if not s.is_enabled(variant):
            raise ValueError(
                f"Variant {variant!r} is disabled. Set GRPO_ENABLE_{variant.upper()}=true "
                f"in the SLURM config and restart before loading."
            )
        if variant == "cot":
            default_dir = s.model_dir_cot
        elif variant == "cot_v2":
            default_dir = s.model_dir_cot_v2
        else:
            default_dir = s.model_dir_no_cot
        target_model_dir = _resolve_model_dir(_pick(model_dir, default_dir), s)

        lifecycle = self._lifecycle_locks[variant]
        with lifecycle:
            existing = self._loaded.get(variant)
            if existing and not force:
                if Path(existing.info.model_dir) == target_model_dir:
                    log.info("[%s] already loaded at %s; skipping.", variant, target_model_dir)
                    return existing.info

            t0 = time.perf_counter()
            is_adapter = _loop._is_adapter_dir(target_model_dir)

            effective_base = _pick(base_model, s.base_model)
            effective_tok = _pick(tokenizer_path, s.tokenizer_path)
            effective_4bit = _pick(load_in_4bit, s.load_in_4bit)
            effective_dtype = _pick(torch_dtype, s.torch_dtype)
            effective_device_map = _pick(device_map, s.device_map)

            log.info(
                "[%s] loading model_dir=%s is_adapter=%s 4bit=%s dtype=%s device_map=%s",
                variant, target_model_dir, is_adapter, effective_4bit,
                effective_dtype, effective_device_map,
            )

            # Hold the global GPU lock for the ENTIRE swap+load. Swapping
            # weights under the nose of a concurrent generate() on the other
            # variant risks OOM and CUDA-context races. Pauses inference on
            # both variants during a load, which we accept because loads are
            # rare (startup + explicit POST /v1/models/load).
            with self._gpu_lock:
                if existing is not None:
                    log.info("[%s] unloading old model at %s", variant, existing.info.model_dir)
                    del self._loaded[variant]
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                model, tokenizer = _load_model_and_tokenizer_compat(
                    model_dir=target_model_dir,
                    base_model=effective_base,
                    tokenizer_path=effective_tok,
                    load_in_4bit=bool(effective_4bit),
                    torch_dtype=effective_dtype,
                    device_map=effective_device_map,
                )

                if _FastLanguageModel is not None:
                    try:
                        _FastLanguageModel.for_inference(model)
                        log.info("[%s] applied unsloth for_inference.", variant)
                    except Exception as exc:
                        log.warning("[%s] unsloth for_inference failed (non-fatal): %s", variant, exc)

            try:
                device = str(next(model.parameters()).device)
            except StopIteration:
                device = "unknown"
            try:
                dtype = str(next(model.parameters()).dtype)
            except StopIteration:
                dtype = "unknown"

            chat_template_source = (
                "tokenizer" if getattr(tokenizer, "chat_template", None) else "fallback_qwen"
            )

            info = ModelInfo(
                variant=variant,
                model_dir=str(target_model_dir),
                base_model=effective_base,
                tokenizer_path=effective_tok,
                is_adapter=is_adapter,
                load_in_4bit=bool(effective_4bit),
                torch_dtype=effective_dtype,
                device_map=effective_device_map,
                device=device,
                dtype=dtype,
                loaded=True,
                load_seconds=time.perf_counter() - t0,
                chat_template_source=chat_template_source,
            )
            self._loaded[variant] = _LoadedModel(model=model, tokenizer=tokenizer, info=info)
            log.info(
                "[%s] loaded: device=%s dtype=%s is_adapter=%s seconds=%.2f",
                variant, info.device, info.dtype, info.is_adapter, info.load_seconds,
            )
            return info

    def unload(self, variant: Variant) -> bool:
        lifecycle = self._lifecycle_locks[variant]
        with lifecycle:
            if variant not in self._loaded:
                return False
            with self._gpu_lock:
                del self._loaded[variant]
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            log.info("[%s] unloaded.", variant)
            return True

    def _require_loaded(self, variant: Variant) -> _LoadedModel:
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant {variant!r}; expected one of {VARIANTS}.")
        if not self.settings.is_enabled(variant):
            raise RuntimeError(
                f"Variant {variant!r} is disabled by GRPO_ENABLE_{variant.upper()}=false. "
                f"Enable it in the SLURM config and restart."
            )
        m = self._loaded.get(variant)
        if m is None:
            loaded = list(self._loaded.keys()) or "none"
            raise RuntimeError(
                f"Variant {variant!r} is not loaded (currently loaded: {loaded}). "
                f"POST /v1/models/load with variant={variant!r} or set "
                f"GRPO_MODEL_DIR_{variant.upper()} and restart."
            )
        return m

    # ---- heartbeat hook ------------------------------------------------- #

    def heartbeat_matmul(self, size: int) -> None:
        """Tiny GPU op so nvidia-smi reports > 0% util between requests."""
        if not torch.cuda.is_available():
            return
        device = "cuda"
        # Pick the device of any loaded model so the op actually lands on
        # the right GPU when device_map routes to a specific index.
        for v in VARIANTS:
            m = self._loaded.get(v)
            if m is not None:
                try:
                    device = str(next(m.model.parameters()).device)
                    break
                except StopIteration:
                    continue
        with self._gpu_lock:
            a = torch.randn((size, size), device=device, dtype=torch.float16)
            b = torch.randn((size, size), device=device, dtype=torch.float16)
            (a @ b).sum().item()  # .item() forces sync so util registers

    # ---- generate ------------------------------------------------------- #

    def _generate_once(
        self,
        *,
        variant: Variant,
        prompt: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
    ) -> tuple[str, int, float]:
        m = self._require_loaded(variant)
        tokenizer = m.tokenizer
        model = m.model

        inputs = tokenizer(prompt, return_tensors="pt")
        try:
            device = next(model.parameters()).device
            inputs = inputs.to(device)
        except StopIteration:
            pass

        model_max = _loop._infer_model_max_length(model, tokenizer)
        prompt_len = int(inputs["input_ids"].shape[-1])
        effective_max_new = max_new_tokens
        if model_max is not None:
            available = max(model_max - prompt_len, 1)
            effective_max_new = min(effective_max_new, available)

        t0 = time.perf_counter()
        with self._gpu_lock, torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=effective_max_new,
                do_sample=temperature > 0,
                temperature=temperature,
                top_p=top_p,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
            )
        seconds = time.perf_counter() - t0
        new_tokens = outputs[0][prompt_len:]
        text = tokenizer.decode(new_tokens, skip_special_tokens=True)
        return text, int(new_tokens.shape[-1]), seconds

    # ---- predict (single step) ----------------------------------------- #

    def predict(self, variant: Variant, req: PredictRequest) -> PredictResponse:
        m = self._require_loaded(variant)
        s = self.settings
        gen = req.generation or GenerationParams()
        pp = req.prompt or PromptParams()

        # Resolve action mode from request -> settings.
        mode = resolve_action_mode(
            _normalize_action_mode(_pick(pp.prompt_action_mode, s.prompt_action_mode))
        )
        # include_cot is determined by the VARIANT the caller chose —
        # overriding any request value. The model was trained for one format.
        include_cot = _variant_include_cot(variant)
        # Sanity warning if caller's request disagrees with variant.
        req_cot = _normalize_include_cot(pp.prompt_include_cot)
        if req_cot is not None and req_cot != include_cot:
            log.warning(
                "[%s] request prompt_include_cot=%s overridden to %s to match variant.",
                variant, req_cot, include_cot,
            )

        system_prompt, user_prompt_template = _select_prompts(mode, include_cot)

        expr = req.expression.strip()
        try:
            tmp = parse_state(expr)
            if tmp is not None:
                expr = expression_from_root(tmp.root)
        except Exception:
            pass

        state = parse_state(expr)
        if state is None:
            raise ValueError(f"Failed to parse expression: {expr!r}")

        if mode == "indexed":
            max_actions = int(_pick(pp.max_actions, s.max_actions))
            include_unconditional = not bool(
                _pick(pp.no_unconditional_identity_rules, s.no_unconditional_identity_rules)
            )
            actions_seed = int(_pick(pp.actions_seed, s.actions_seed))
            try:
                digest = hashlib.md5(expr.encode("utf-8")).hexdigest()
                stable_seed = int(digest[:8], 16) ^ actions_seed
            except Exception:
                stable_seed = actions_seed

            if max_actions > 0:
                actions = list_applicable_actions_for_state_limited(
                    state,
                    max_actions=max_actions,
                    seed=stable_seed,
                    shuffle=bool(_pick(pp.shuffle_actions, s.shuffle_actions)),
                    include_unconditional_identities=include_unconditional,
                )
            else:
                actions = list_applicable_actions_for_state(state)

            if not actions:
                raise ValueError("No applicable actions for this expression.")

            actions_block = format_available_actions_block_from_actions(
                actions,
                state=state,
                include_target_preview=bool(_pick(pp.include_target_preview, s.include_target_preview)),
                target_preview_depth=int(_pick(pp.target_preview_depth, s.target_preview_depth)),
                target_preview_max_nodes=int(_pick(pp.target_preview_max_nodes, s.target_preview_max_nodes)),
            )
            expr_for_prompt = (
                "[Expression omitted: use action target previews above.]"
                if bool(_pick(pp.omit_expression, s.omit_expression))
                else expr
            )
        else:
            actions = list_applicable_actions_for_state(state)
            actions_block = format_available_actions_block_for_state(state)
            expr_for_prompt = expr

        prompt = _loop._build_prompt(
            expr_for_prompt, m.tokenizer, actions_block, system_prompt, user_prompt_template,
        )

        raw, n_tokens, seconds = self._generate_once(
            variant=variant,
            prompt=prompt,
            max_new_tokens=int(_pick(gen.max_new_tokens, s.max_new_tokens)),
            temperature=float(_pick(gen.temperature, s.temperature)),
            top_p=float(_pick(gen.top_p, s.top_p)),
        )

        parsed_action: Optional[ParsedAction] = None
        parsed_index: Optional[int] = None
        if mode == "indexed":
            parsed_index = _loop._extract_action_index(raw)
            action_obj = _loop._action_from_index(actions, parsed_index)
        else:
            payload = _loop._extract_json(raw)
            action_obj = _loop._parse_action(payload) if isinstance(payload, dict) else None
        if action_obj is not None:
            parsed_action = ParsedAction(
                rule=action_obj.rule,
                target_id=int(action_obj.target_id),
                direction=action_obj.direction,
            )

        resp = PredictResponse(
            variant=variant,
            expression=expr,
            prompt_action_mode=mode,
            prompt_include_cot=include_cot,
            raw_output=raw,
            parsed_action=parsed_action,
            parsed_action_index=parsed_index,
            generate_seconds=seconds,
            tokens_generated=n_tokens,
        )

        if req.apply_action and action_obj is not None:
            weights = CostWeights()
            env = GRPOEnvironment(cost_weights=weights, max_steps=1)
            env.reset(expr)
            cost_before = compute_cost(env.state.root, weights)
            sr = env.step(action_obj)
            resp.applied = bool(sr.info.get("applied"))
            resp.new_expression = sr.expression
            resp.cost_before = float(cost_before)
            after = sr.info.get("after_cost")
            resp.cost_after = float(after) if isinstance(after, (int, float)) else None

        return resp

    # ---- optimize (multi-iteration) ------------------------------------ #

    def optimize(self, variant: Variant, req: OptimizeRequest) -> OptimizeResponse:
        m = self._require_loaded(variant)
        s = self.settings
        gen = req.generation or GenerationParams()
        pp = req.prompt or PromptParams()

        mode = resolve_action_mode(
            _normalize_action_mode(_pick(pp.prompt_action_mode, s.prompt_action_mode))
        )
        include_cot = _variant_include_cot(variant)
        req_cot = _normalize_include_cot(pp.prompt_include_cot)
        if req_cot is not None and req_cot != include_cot:
            log.warning(
                "[%s] request prompt_include_cot=%s overridden to %s to match variant.",
                variant, req_cot, include_cot,
            )
        system_prompt, user_prompt_template = _select_prompts(mode, include_cot)

        max_iters = int(_pick(req.max_iters, s.max_iters))
        max_new_tokens = int(_pick(gen.max_new_tokens, s.max_new_tokens))
        temperature = float(_pick(gen.temperature, s.temperature))
        top_p = float(_pick(gen.top_p, s.top_p))
        max_actions = int(_pick(pp.max_actions, s.max_actions))
        include_unconditional = not bool(
            _pick(pp.no_unconditional_identity_rules, s.no_unconditional_identity_rules)
        )
        actions_seed = int(_pick(pp.actions_seed, s.actions_seed))
        shuffle_actions = bool(_pick(pp.shuffle_actions, s.shuffle_actions))
        include_target_preview = bool(_pick(pp.include_target_preview, s.include_target_preview))
        target_preview_depth = int(_pick(pp.target_preview_depth, s.target_preview_depth))
        target_preview_max_nodes = int(_pick(pp.target_preview_max_nodes, s.target_preview_max_nodes))
        omit_expression = bool(_pick(pp.omit_expression, s.omit_expression))

        input_code = req.expression.strip()
        try:
            tmp = parse_state(input_code)
            if tmp is not None:
                input_code = expression_from_root(tmp.root)
        except Exception:
            pass

        weights = CostWeights()
        env = GRPOEnvironment(
            cost_weights=weights,
            max_steps=max_iters,
            stop_on_invalid=True,
            stop_on_noop=True,
        )
        env.reset(input_code)

        initial_cost = compute_cost(env.state.root, weights)
        current_expr = input_code
        current_cost_before: Optional[float] = float(initial_cost) if initial_cost is not None else None
        steps_out: list[OptimizeStep] = []
        stopped_reason = "max_iters"
        steps_taken = 0
        final_cost: Optional[float] = None

        t_all = time.perf_counter()
        for step in range(1, max(max_iters, 0) + 1):
            state = env.state
            if state is None:
                stopped_reason = "no_state"
                break

            if mode == "indexed":
                try:
                    digest = hashlib.md5(current_expr.encode("utf-8")).hexdigest()
                    stable_seed = int(digest[:8], 16) ^ actions_seed
                except Exception:
                    stable_seed = actions_seed

                if max_actions > 0:
                    actions = list_applicable_actions_for_state_limited(
                        state,
                        max_actions=max_actions,
                        seed=stable_seed,
                        shuffle=shuffle_actions,
                        include_unconditional_identities=include_unconditional,
                    )
                else:
                    actions = list_applicable_actions_for_state(state)
                if not actions:
                    stopped_reason = "no_actions"
                    break
                actions_block = format_available_actions_block_from_actions(
                    actions,
                    state=state,
                    include_target_preview=include_target_preview,
                    target_preview_depth=target_preview_depth,
                    target_preview_max_nodes=target_preview_max_nodes,
                )
                expr_for_prompt = (
                    "[Expression omitted: use action target previews above.]"
                    if omit_expression else current_expr
                )
            else:
                actions = list_applicable_actions_for_state(state)
                actions_block = format_available_actions_block_for_state(state)
                expr_for_prompt = current_expr

            prompt = _loop._build_prompt(
                expr_for_prompt, m.tokenizer, actions_block, system_prompt, user_prompt_template,
            )

            try:
                raw, _tok, gen_seconds = self._generate_once(
                    variant=variant,
                    prompt=prompt,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                )
            except Exception as exc:
                log.error("[%s] generate failed at step %d: %s", variant, step, exc)
                if torch.cuda.is_available():
                    try:
                        torch.cuda.synchronize()
                    except Exception:
                        pass
                    torch.cuda.empty_cache()
                stopped_reason = "generation_error"
                break

            idx: Optional[int] = None
            if mode == "indexed":
                idx = _loop._extract_action_index(raw)
                action = _loop._action_from_index(actions, idx)
                if action is None:
                    stopped_reason = "invalid_index"
                    break
            else:
                payload = _loop._extract_json(raw)
                if not isinstance(payload, dict):
                    stopped_reason = "no_json"
                    break
                action = _loop._parse_action(payload)
                if action is None:
                    stopped_reason = "bad_payload"
                    break

            sr = env.step(action)
            steps_taken = step
            if not sr.info.get("applied"):
                stopped_reason = "apply_failed"
                break

            new_cost = sr.info.get("after_cost")
            after_cost_f: Optional[float] = float(new_cost) if isinstance(new_cost, (int, float)) else None
            if after_cost_f is not None:
                final_cost = after_cost_f

            steps_out.append(
                OptimizeStep(
                    step=step,
                    rule=action.rule,
                    target_id=int(action.target_id),
                    direction=action.direction,
                    expr_before=current_expr,
                    expr_after=sr.expression,
                    cost_before=current_cost_before,
                    cost_after=after_cost_f,
                    prompt=prompt if req.include_prompts else None,
                    raw_output=raw if req.include_raw_output else None,
                    parsed_action_index=idx,
                    generate_seconds=gen_seconds,
                )
            )

            current_expr = sr.expression
            current_cost_before = after_cost_f
            if sr.done:
                stopped_reason = "done"
                break

        if final_cost is None:
            final_cost = float(initial_cost) if initial_cost is not None else None

        return OptimizeResponse(
            variant=variant,
            prompt_include_cot=include_cot,
            initial_expression=input_code,
            final_expression=current_expr,
            initial_cost=float(initial_cost) if initial_cost is not None else None,
            final_cost=final_cost,
            cost_delta=(
                (final_cost - float(initial_cost))
                if initial_cost is not None and final_cost is not None
                else None
            ),
            steps_taken=steps_taken,
            stopped_reason=stopped_reason,
            steps=steps_out,
            total_seconds=time.perf_counter() - t_all,
        )
