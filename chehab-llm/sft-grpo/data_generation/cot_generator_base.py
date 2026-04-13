"""
Base class for Chain-of-Thought generators.
Provides shared functionality for FHE optimization reasoning generation.
"""

import re
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List

from llm_providers import LLMProviderFactory, ProviderConfig
from logger import logger
from schemas import TraceStep, TrainingExample
from prompts.common import SYSTEM_CONTEXT


class BaseCoTGenerator(ABC):
    """Abstract base class for Chain-of-Thought generators."""
    
    # Generator type identifier
    generator_type: str = "base"
    
    def __init__(
        self,
        provider: str = "openai",
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 8192,  # Balanced for concise but complete reasoning
        **llm_kwargs
    ):
        self.provider = provider.lower()
        self.model_name = model or ProviderConfig.get_default_model(provider)
        self.max_tokens = max_tokens
        self.temperature = temperature
        
        self.llm = LLMProviderFactory.create_llm(
            provider=provider,
            model=self.model_name,
            api_key=api_key,
            base_url=base_url,
            temperature=temperature,
            max_tokens=max_tokens,
            **llm_kwargs
        )
        
        logger.info(f"Initialized {self.generator_type} generator with {provider}/{self.model_name}")
    
    def _get_system_context(self) -> str:
        """The actual rules and conditions for FHE optimization."""
        return SYSTEM_CONTEXT

    def extract_decision(self, reasoning: str) -> Dict[str, Any]:
        """Extract target_id, rule, and direction from LLM reasoning."""
        decision = {
            "target_id": None,
            "rule": None,
            "direction": None
        }
        
        # Extract target ID
        target_match = re.search(r"Target\s*[=:]\s*(\d+)", reasoning, re.IGNORECASE)
        if target_match:
            decision["target_id"] = int(target_match.group(1))
        
        # Extract rule name
        rule_match = re.search(r"Rule\s*[=:]\s*([\w+\-]+)", reasoning, re.IGNORECASE)
        if rule_match:
            decision["rule"] = rule_match.group(1)
        
        # Extract direction
        direction_match = re.search(r"Direction\s*[=:]\s*(forward|backward)", reasoning, re.IGNORECASE)
        if direction_match:
            decision["direction"] = direction_match.group(1).lower()
        
        return decision

    def validate_reasoning_format(self, reasoning: str) -> bool:
        """Check if reasoning has minimum content length."""
        return len((reasoning or "").strip()) > 100

    def clean_reasoning(self, reasoning: str) -> Optional[str]:
        """Clean and validate reasoning output."""
        if not reasoning:
            return None
            
        reasoning = reasoning.strip()

        if len(reasoning) > 200:
            return reasoning
            
        return None

    @abstractmethod
    def create_prompt(self, step: TraceStep) -> str:
        """Create the prompt for the LLM. Must be implemented by subclasses."""
        pass

    @abstractmethod
    async def generate_reasoning(
        self,
        step: TraceStep,
        callbacks: Optional[List[Any]] = None
    ) -> str:
        """Generate reasoning for a trace step. Must be implemented by subclasses."""
        pass

    @abstractmethod
    async def process_trace_step(
        self,
        step: TraceStep,
        vector_width: int,
        callbacks: Optional[List[Any]] = None,
        max_retries: int = 3
    ) -> Optional[TrainingExample]:
        """Process a trace step and generate a training example. Must be implemented by subclasses."""
        pass


# Factory function to create appropriate generator
def create_cot_generator(
    method: str = "rationalization",
    provider: str = "openai",
    model: Optional[str] = None,
    **kwargs
) -> BaseCoTGenerator:
    """
    Factory function to create a CoT generator.
    
    Args:
        method: "rationalization" or "rejection_sampling"
        provider: LLM provider (openai, anthropic, etc.)
        model: Model name
        **kwargs: Additional arguments passed to the generator
    
    Returns:
        Appropriate CoT generator instance
    """
    # Import here to avoid circular dependencies
    from cot_generator_rationalization import RationalizationCoTGenerator
    from cot_generator_rejection import RejectionSamplingCoTGenerator
    
    method = method.lower().replace("-", "_").replace(" ", "_")
    
    if method in ("rationalization", "rationalize"):
        return RationalizationCoTGenerator(
            provider=provider,
            model=model,
            **kwargs
        )
    elif method in ("rejection_sampling", "rejection", "sample"):
        return RejectionSamplingCoTGenerator(
            provider=provider,
            model=model,
            **kwargs
        )
    else:
        raise ValueError(
            f"Unknown method '{method}'. "
            f"Choose 'rationalization' or 'rejection_sampling'"
        )
