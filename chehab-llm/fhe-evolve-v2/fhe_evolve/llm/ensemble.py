"""
Model ensemble for LLMs.

Purpose
-------
Wraps a list of concrete :class:`LLMInterface` clients (typically
:class:`OpenAILLM` instances) and exposes the same interface, picking one
underlying model per call by weighted-random sampling. This lets the
evolutionary controller mix multiple providers / model sizes / sampling
temperatures in a single run.

Routing strategy
----------------
**Weighted random**, NOT round-robin and NOT failover. On each call, one
model is sampled with probability proportional to its configured
``weight``; if any call to that model raises, the exception propagates up
(no automatic retry on a different model). Retries are handled inside
each individual ``OpenAILLM`` via its ``retries`` / ``retry_delay``
config; the ensemble itself is intentionally simple.

Where it sits in the call stack
-------------------------------
::

    Controller / process_parallel worker / reflection.*
        --> LLMEnsemble.generate(_with_context)        <- THIS FILE
            --> _sample_model() picks one OpenAILLM by weight
                --> OpenAILLM.generate(_with_context)  (HTTP call out)

Call sites for ``LLMEnsemble(...)`` constructor:
  * ``fhe_evolve.controller.FHEEvolve.__init__``           (mutation LLM)
  * ``fhe_evolve.process_parallel`` (multiple sites: mutation,
    evaluator, stagnation, memory, guidance — each worker creates its
    own ensembles).
  * ``tests/test_llm_ensemble.py``                          (unit tests)
"""

# ``asyncio.gather`` is used to fan out parallel ``generate`` calls.
import asyncio
# Module-level logger for ensemble diagnostics (initial-models log,
# per-call sampled-model debug log).
import logging
# ``random.Random`` is used as a *seedable* RNG so model selection can be
# made deterministic when ``random_seed`` is configured. We do NOT use the
# global ``random`` module to avoid interfering with other RNGs in the
# pipeline.
import random
from typing import Dict, List, Optional, Tuple

# ``LLMInterface`` is the contract every entry in ``self.models`` must
# satisfy (used for the return type of ``_sample_model``).
from fhe_evolve.llm.base import LLMInterface
# Default concrete client used when a model config doesn't supply its own
# ``init_client`` factory.
from fhe_evolve.llm.openai import OpenAILLM
# ``LLMModelConfig`` is the per-model config dataclass — carries name,
# weight, temperature, api_base, init_client factory, random_seed, etc.
from fhe_evolve.config import LLMModelConfig

logger = logging.getLogger(__name__)


class LLMEnsemble:
    """Ensemble of LLMs with weighted random model selection.

    Purpose:
        Drop-in :class:`LLMInterface` replacement that load-balances
        across multiple concrete clients by weighted-random sampling.

    Role / lifecycle:
        Instantiated once per logical role (mutation, evaluator,
        reflection, etc.) by the controller or by
        ``process_parallel`` workers. Lives for the entire run.
        Internally builds and caches one client per model config in
        ``self.models``; weights are normalized to sum to 1.

    Determinism:
        If the *first* model config carries a ``random_seed``, that seed
        is used to seed an internal :class:`random.Random` so that the
        sequence of sampled models is reproducible. Per-model RNGs (e.g.
        the OpenAI ``seed`` parameter) are handled separately inside
        each :class:`OpenAILLM`.

    Failure semantics:
        No failover: if a sampled model errors, the error propagates.
        This is intentional — retries are scoped per-model so failure
        signals (e.g. an invalid response from a buggy provider) reach
        the controller instead of being silently masked by sibling
        models.
    """

    def __init__(self, models_cfg: List[LLMModelConfig]):
        """Build the ensemble: validate weights, instantiate clients, set up RNG.

        WHAT:
            Validates the weight distribution, eagerly instantiates one
            :class:`LLMInterface` per config (using each config's
            ``init_client`` factory if provided, else
            :class:`OpenAILLM`), normalizes the weights to sum to 1.0,
            and seeds the deterministic model-selection RNG.

        Args:
            models_cfg: Non-empty list of :class:`LLMModelConfig`. Each
                config must have a non-negative ``weight``; at least one
                must be strictly positive.

        Returns:
            None (constructor).

        Raises:
            ValueError:
              - if ``models_cfg`` is empty,
              - if any weight is negative,
              - if all weights sum to zero.

        Called by:
            - ``fhe_evolve.controller.FHEEvolve.__init__``
            - ``fhe_evolve.process_parallel`` (multiple sites: per-worker
              setup for mutation, evaluator, stagnation, memory, guidance
              ensembles).
            - ``tests/test_llm_ensemble.py``.

        Calls:
            - ``LLMModelConfig.init_client`` (optional factory hook) or
              ``OpenAILLM(model_cfg)`` for each model.
            - ``random.Random.seed`` for reproducibility.
        """
        # An empty list would make weighted sampling undefined — surface
        # this as a developer-facing error rather than crashing later.
        if not models_cfg:
            raise ValueError("LLMEnsemble requires at least one model configuration.")

        self.models_cfg = models_cfg

        # Validate weights: must be non-negative with at least one positive
        # Negative weights are nonsensical for a probability distribution;
        # an all-zero distribution would also lead to a divide-by-zero
        # in the normalization step below.
        raw_weights = [model.weight for model in models_cfg]
        if any(w < 0 for w in raw_weights):
            raise ValueError(
                f"Model weights must be non-negative, got: {raw_weights}"
            )
        total = sum(raw_weights)
        if total <= 0:
            raise ValueError(
                f"Sum of model weights must be positive, got: {raw_weights}"
            )

        # Initialize models from the configuration
        # ``init_client`` is an optional factory on the model config (e.g.
        # for tests or non-OpenAI providers); when missing we fall back
        # to the default OpenAI-compatible client.
        self.models = [
            model_cfg.init_client(model_cfg) if model_cfg.init_client else OpenAILLM(model_cfg)
            for model_cfg in models_cfg
        ]

        # Normalize model weights
        # Stored as a probability distribution so ``random.choices`` can
        # consume them directly. We keep the original raw values implicit
        # in ``self.models_cfg`` if anyone needs them.
        self.weights = [w / total for w in raw_weights]

        # Track which model was last used (for per-iteration logging)
        # Read by the controller after each call to attribute outputs to
        # the actual provider that produced them.
        self.last_model_used: Optional[str] = None

        # Set up random state for deterministic model selection
        # We instantiate a *private* ``random.Random`` so seeding here
        # does not perturb global random state (which other parts of the
        # pipeline — e.g. MAP-Elites sampling — may rely on).
        self.random_state = random.Random()
        if (
            models_cfg
            and hasattr(models_cfg[0], "random_seed")
            and models_cfg[0].random_seed is not None
        ):
            # Convention: the *first* model's ``random_seed`` is taken as
            # the ensemble-level seed. This matches the broader controller
            # convention where the first model is the primary mutation model.
            self.random_state.seed(models_cfg[0].random_seed)
            logger.debug(
                f"LLMEnsemble: Set random seed to {models_cfg[0].random_seed} for deterministic model selection"
            )

        # Only log if we have multiple models or this is the first ensemble
        # Workers re-create ensembles on every iteration, which would
        # otherwise spam INFO logs. The ``_ensemble_logged`` flag stuck on
        # the logger object dedupes the line across instances in the
        # current process.
        if len(models_cfg) > 1 or not hasattr(logger, "_ensemble_logged"):
            logger.info(
                f"Initialized LLM ensemble with models: "
                + ", ".join(
                    f"{model.name} (weight: {weight:.2f})"
                    for model, weight in zip(models_cfg, self.weights)
                )
            )
            logger._ensemble_logged = True

    async def generate(self, prompt: str, **kwargs) -> str:
        """Generate text using a randomly selected model based on weights.

        WHAT:
            Single-prompt convenience wrapper. Samples one model via
            :meth:`_sample_model` and forwards a one-shot call to it.
            Production paths (the parallel worker, reflection engines,
            pattern extractor, stagnation engine) all use the
            full-context entry points :meth:`generate_with_context` /
            :meth:`generate_n_with_context` instead — this method exists
            for tests and ad-hoc one-liners.

        Args:
            prompt: Single user-turn prompt.
            **kwargs: Forwarded verbatim to the sampled model's
                :meth:`LLMInterface.generate` (e.g. ``temperature``,
                ``max_tokens``, ``timeout``, ``seed``). ``tools`` are
                NOT supported here — call :meth:`generate_with_context`
                directly when tool-calling is needed.

        Returns:
            str: Text produced by the sampled model.

        Raises:
            Whatever the sampled model raises (no failover).

        Called by:
            - Tests and notebook-style one-liners. The hot path uses
              :meth:`generate_with_context` / :meth:`generate_n_with_context`.

        Calls:
            - :meth:`_sample_model`
            - sampled model's ``generate``.
        """
        model = self._sample_model()
        return await model.generate(prompt, **kwargs)

    async def generate_with_context(
        self, system_message: str, messages: List[Dict[str, str]], **kwargs
    ) -> str:
        """Generate text using a system message and conversational context.

        WHAT:
            The main hot path used by the rest of the pipeline. Samples
            a model and forwards the full conversational state plus
            kwargs (which may include ``tools``, ``tool_executor``,
            ``tool_context``, ``max_tool_rounds`` for the OpenAI client's
            tool-calling loop).

        Args:
            system_message: The system-role instruction.
            messages: List of ``{"role": ..., "content": ...}`` dicts.
            **kwargs: Forwarded to the sampled model.

        Returns:
            str: Final assistant text.

        Raises:
            Whatever the sampled model raises.

        Called by:
            - ``fhe_evolve.process_parallel`` (mutation calls and
              guidance LLM in :func:`_evaluate_program`).
            - ``fhe_evolve.reflection.ReflectionEngine``.
            - ``fhe_evolve.reflection_stagnation.StagnationDiagnosisEngine``.

        Calls:
            - :meth:`_sample_model`
            - sampled model's ``generate_with_context``.
        """
        model = self._sample_model()
        return await model.generate_with_context(system_message, messages, **kwargs)

    def _sample_model(self) -> LLMInterface:
        """Sample a model from the ensemble based on weights.

        WHAT:
            Uses :py:meth:`random.Random.choices` with the normalized
            weight distribution to draw a single index, looks up the
            corresponding pre-built client, records the model name in
            :attr:`last_model_used` for downstream logging, and returns
            the client.

        Args:
            (none).

        Returns:
            LLMInterface: One of the entries in ``self.models``.

        Raises:
            None directly. ``random.choices`` raises ``ValueError`` if
            weights are invalid, but the constructor already validated
            them so this should not occur in practice.

        Called by:
            - :meth:`generate`, :meth:`generate_with_context`.

        Calls:
            - :py:meth:`random.Random.choices`.
        """
        # ``choices`` returns a list of size ``k=1``; we unpack [0] to
        # get the integer index. Using indices (rather than passing
        # ``self.models`` directly to ``choices``) lets us cross-reference
        # ``self.models_cfg`` for the human-readable name.
        index = self.random_state.choices(range(len(self.models)), weights=self.weights, k=1)[0]
        sampled_model = self.models[index]
        # Concrete clients (``OpenAILLM``) expose a ``model`` attribute
        # carrying the API model id; if a custom client doesn't, fall
        # back to the config's ``name`` field.
        model_name = getattr(sampled_model, "model", None) or self.models_cfg[index].name
        self.last_model_used = model_name
        logger.debug(f"Sampled model: {model_name}")
        return sampled_model

    async def generate_n_with_context(
        self,
        system_message: str,
        messages: List[Dict[str, str]],
        n: int,
        **kwargs,
    ) -> List[str]:
        """Single-call ``n=N`` completion: cheaper than firing N requests.

        Samples one model from the ensemble and forwards to its
        ``generate_n_with_context``. The chosen client issues a single
        Chat Completions request with ``n=N`` so the prompt is paid once
        and only the output tokens scale with N. Returns the resulting
        ``N`` completions in API order. Records the sampled model id in
        ``self.last_model_used``.

        Falls back to ``generate_with_context`` (one call) when ``n <= 1``.

        Args:
            system_message: Shared system instruction.
            messages: Pre-built message turns.
            n: Number of completions to draw.
            **kwargs: Forwarded to the underlying client. ``tools`` are
                not supported here — the caller must keep using the
                per-candidate path when tools are enabled.

        Returns:
            ``List[str]`` of completions, length ``n`` (or 1 when n<=1).

        Raises:
            AttributeError: If the sampled client lacks
                ``generate_n_with_context`` (custom subclasses).
        """
        n = max(1, int(n))
        client = self._sample_model()
        if n == 1:
            text = await client.generate_with_context(
                system_message=system_message, messages=messages, **kwargs
            )
            return [text]
        fn = getattr(client, "generate_n_with_context", None)
        if fn is None:
            # Conservative fallback: caller probably plugged in a custom
            # client without n=N support. Issue N independent calls
            # against the same sampled client.
            tasks = [
                client.generate_with_context(
                    system_message=system_message, messages=messages, **kwargs
                )
                for _ in range(n)
            ]
            return await asyncio.gather(*tasks)
        return await fn(
            system_message=system_message, messages=messages, n=n, **kwargs
        )

    async def generate_all_with_context(
        self, system_message: str, messages: List[Dict[str, str]], **kwargs
    ) -> List[str]:
        """Generate text from *every* model in the ensemble in parallel.

        WHAT:
            Bypasses the weighted sampler and queries every model in
            ``self.models`` concurrently via ``asyncio.gather``. Returns
            completions in ``self.models`` order. Used for committee-style
            diversity experiments — the modern fast counterpart to
            :meth:`generate_n_with_context` (which fans out *one* model
            ``n`` ways via the API's ``n=N`` parameter; this method fans
            out across DIFFERENT models with one call each).

            Both fan-out paths now use ``asyncio.gather`` for the I/O
            overlap that ``generate_n_with_context`` already provided.
            Tools are not supported here — pass them only via the
            per-call :meth:`generate_with_context` path.

        Args:
            system_message: Shared system instruction.
            messages: Shared conversation prefix.
            **kwargs: Forwarded to each model. ``tools`` is rejected.

        Returns:
            List[str]: One completion per model, in the order of
            ``self.models``. Length equals ``len(self.models)``.

        Raises:
            ValueError: If ``tools`` is in ``kwargs``.
            First exception from any model — :func:`asyncio.gather` with
            the default ``return_exceptions=False`` re-raises immediately
            on any failure. Other in-flight tasks are cancelled.

        Called by:
            - Tests and committee-style diversity experiments.

        Calls:
            - Each model's :meth:`LLMInterface.generate_with_context`,
              run concurrently via :func:`asyncio.gather`.
        """
        if kwargs.get("tools"):
            raise ValueError(
                "generate_all_with_context does not support tools — "
                "use per-model generate_with_context loops when tools are enabled"
            )
        return await asyncio.gather(
            *(
                model.generate_with_context(system_message, messages, **kwargs)
                for model in self.models
            )
        )
