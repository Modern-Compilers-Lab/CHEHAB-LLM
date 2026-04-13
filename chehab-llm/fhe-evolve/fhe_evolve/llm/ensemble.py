"""
Model ensemble for LLMs
"""

import asyncio
import logging
import random
from typing import Dict, List, Optional, Tuple

from fhe_evolve.llm.base import LLMInterface
from fhe_evolve.llm.openai import OpenAILLM
from fhe_evolve.config import LLMModelConfig

logger = logging.getLogger(__name__)


class LLMEnsemble:
    """Ensemble of LLMs with weighted random model selection."""

    def __init__(self, models_cfg: List[LLMModelConfig]):
        if not models_cfg:
            raise ValueError("LLMEnsemble requires at least one model configuration.")

        self.models_cfg = models_cfg

        # Validate weights: must be non-negative with at least one positive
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
        self.models = [
            model_cfg.init_client(model_cfg) if model_cfg.init_client else OpenAILLM(model_cfg)
            for model_cfg in models_cfg
        ]

        # Normalize model weights
        self.weights = [w / total for w in raw_weights]

        # Track which model was last used (for per-iteration logging)
        self.last_model_used: Optional[str] = None

        # Set up random state for deterministic model selection
        self.random_state = random.Random()
        if (
            models_cfg
            and hasattr(models_cfg[0], "random_seed")
            and models_cfg[0].random_seed is not None
        ):
            self.random_state.seed(models_cfg[0].random_seed)
            logger.debug(
                f"LLMEnsemble: Set random seed to {models_cfg[0].random_seed} for deterministic model selection"
            )

        # Only log if we have multiple models or this is the first ensemble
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
        """Generate text using a randomly selected model based on weights"""
        model = self._sample_model()
        return await model.generate(prompt, **kwargs)

    async def generate_with_context(
        self, system_message: str, messages: List[Dict[str, str]], **kwargs
    ) -> str:
        """Generate text using a system message and conversational context"""
        model = self._sample_model()
        return await model.generate_with_context(system_message, messages, **kwargs)

    def _sample_model(self) -> LLMInterface:
        """Sample a model from the ensemble based on weights"""
        index = self.random_state.choices(range(len(self.models)), weights=self.weights, k=1)[0]
        sampled_model = self.models[index]
        model_name = getattr(sampled_model, "model", None) or self.models_cfg[index].name
        self.last_model_used = model_name
        logger.debug(f"Sampled model: {model_name}")
        return sampled_model

    async def generate_multiple(self, prompt: str, n: int, **kwargs) -> List[str]:
        """Generate multiple texts in parallel"""
        tasks = [self.generate(prompt, **kwargs) for _ in range(n)]
        return await asyncio.gather(*tasks)

    async def parallel_generate(self, prompts: List[str], **kwargs) -> List[str]:
        """Generate responses for multiple prompts in parallel"""
        tasks = [self.generate(prompt, **kwargs) for prompt in prompts]
        return await asyncio.gather(*tasks)

    async def generate_all_with_context(
        self, system_message: str, messages: List[Dict[str, str]], **kwargs
    ) -> List[str]:
        """Generate text using all available models and return their responses."""
        responses = []
        for model in self.models:
            responses.append(await model.generate_with_context(system_message, messages, **kwargs))
        return responses
