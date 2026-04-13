"""
Rationalization Chain-of-Thought Generator.

This generator provides the ground truth (target rule) to the LLM and asks it to
generate reasoning that explains WHY that rule should be applied. This is called
"rationalization" because the LLM is rationalizing a known-correct decision.

For the alternative approach (rejection sampling), see cot_generator_rejection.py
"""

import asyncio
import backoff
from typing import Any, Optional, List
from langchain_core.messages import HumanMessage, SystemMessage
from logger import logger
from schemas import TraceStep, TrainingExample, TrainingExampleOutput, TrainingExampleMetadata, QualityMetrics
from validators import validate_reasoning
from cot_generator_base import BaseCoTGenerator
from prompts.rationalization import RATIONALIZATION_USER_TEMPLATE


def _is_retryable_llm_error(exc: BaseException) -> bool:
    message = str(exc).lower()
    exc_name = type(exc).__name__.lower()

    non_retryable_markers = (
        "invalid api key",
        "incorrect api key",
        "unauthorized",
        "authentication",
        "permission denied",
        "forbidden",
        "model not found",
        "bad request",
        "invalid request",
        "context length",
        "maximum context length",
        "context_length_exceeded",
        "insufficient credits",
        "insufficient funds",
        "payment required",
        "billing",
    )
    if any(marker in message for marker in non_retryable_markers):
        return False

    retryable_markers = (
        "rate limit",
        "ratelimit",
        "too many requests",
        "429",
        "quota",
        "timeout",
        "timed out",
        "connection",
        "server error",
        "bad gateway",
        "service unavailable",
        "gateway timeout",
        "overloaded",
        "temporarily unavailable",
        "try again",
        "retry",
    )
    if any(marker in message for marker in retryable_markers):
        return True

    retryable_exc_names = (
        "ratelimit",
        "timeout",
        "apiconnection",
        "httpstatus",
    )
    if any(name in exc_name for name in retryable_exc_names):
        return True

    if any(code in message for code in (" 500", " 502", " 503", " 504")):
        return True

    return False


class RationalizationCoTGenerator(BaseCoTGenerator):
    """
    Rationalization-based CoT Generator.
    
    This generator provides the ground truth (target rule, target node, direction) to the LLM
    and asks it to generate reasoning that explains the decision process. The LLM essentially
    "rationalizes" why the known-correct optimization step should be taken.
    
    Advantages:
    - Always produces aligned reasoning (matches ground truth)
    - Good for generating large amounts of training data quickly
    
    Disadvantages:
    - May produce post-hoc rationalizations that don't reflect genuine reasoning
    - LLM may learn to pattern-match to expected output rather than actually reason
    """
    
    generator_type = "rationalization"
    
    def __init__(
        self,
        provider: str = "openai",
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.3,  # Lower temperature for more consistent reasoning
        max_tokens: int = 8192,  # Sufficient for concise reasoning without truncation
        **llm_kwargs
    ):
        super().__init__(
            provider=provider,
            model=model,
            api_key=api_key,
            base_url=base_url,
            temperature=temperature,
            max_tokens=max_tokens,
            **llm_kwargs
        )

    def create_prompt(self, step: TraceStep) -> str:
        """Prompt that enforces concise, pattern-driven optimization reasoning."""
        
        target_id = step.target_id or 'UNKNOWN'
        rule = step.rule
        direction = step.type
        expression = step.whole_before_ids or step.whole_before
        local_expression = step.local_before
        local_result = step.local_after
        

        prompt = RATIONALIZATION_USER_TEMPLATE.format(
            expression=expression,
            target_id=target_id,
            rule=rule,
            direction=direction,
            local_expression=local_expression,
            local_result=local_result
        )
        return prompt
    
    @backoff.on_exception(
        backoff.expo,
        (Exception),
        max_tries=5,
        jitter=backoff.full_jitter,
        giveup=lambda e: not _is_retryable_llm_error(e)
    )
    async def generate_reasoning(
        self,
        step: TraceStep,
        callbacks: Optional[List[Any]] = None
    ) -> str:
        """Generate optimization-aligned reasoning asynchronously."""
        
        prompt = self.create_prompt(step)
        
        messages = [
            SystemMessage(content=self._get_system_context()),
            HumanMessage(content=prompt)
        ]

        response = await self.llm.ainvoke(messages, config={"callbacks": callbacks})
        reasoning = response.content.strip()

        cleaned = self.clean_reasoning(reasoning)
        return cleaned or reasoning
    
    async def process_trace_step(
        self,
        step: TraceStep,
        vector_width: int,
        callbacks: Optional[List[Any]] = None,
        max_retries: int = 3
    ) -> Optional[TrainingExample]:
        """Process trace step with quality validation.

        Note: we no longer retry on low validator scores; retries are reserved
        for transient/exceptional failures only.
        """
        
        for retry in range(max_retries):
            try:
                reasoning = await self.generate_reasoning(step, callbacks=callbacks)
                
                input_code = step.whole_before_ids or step.whole_before
                
                prediction = {
                    "target_id": step.target_id,
                    "rule": step.rule,
                    "direction": step.type
                }
                
                # Run validation and compute quality metrics
                overall_score, quality_metrics = validate_reasoning(
                    reasoning=reasoning,
                    expression=input_code,
                    target_id=step.target_id,
                    rule=step.rule,
                    direction=step.type,
                    vector_width=vector_width,
                )
                
                quality = QualityMetrics(**quality_metrics)
                
                if overall_score < 0.5:
                    logger.warning(
                        f"Quality low for rule {step.rule}: "
                        f"score={overall_score:.2f}, issues={quality_metrics.get('issues', [])}. "
                        "Keeping example."
                    )
                
                return TrainingExample(
                    input=input_code,
                    output=TrainingExampleOutput(
                        reasoning=reasoning,
                        prediction=prediction
                    ),
                    metadata=TrainingExampleMetadata(
                        vector_width=vector_width,
                        path=step.path,
                        provider=self.provider,
                        model=self.model_name,
                        rule_type=step.rule.split('-')[0] if step.rule else None  # e.g., "mul" from "mul-vectorize-2"
                    ),
                    quality=quality
                )
                
            except Exception as e:
                logger.error(f"Error processing step on attempt {retry + 1}: {e}")
                if retry == max_retries - 1:
                    logger.error(f"Failed to process step after {max_retries} attempts")
                    return None
                await asyncio.sleep(2 ** retry)
        
        return None


# Backward compatibility alias
LLMCoTGenerator = RationalizationCoTGenerator

# Re-export for convenience (import at bottom to avoid circular imports)
from cot_generator_base import create_cot_generator  # noqa: E402
from cot_generator_rejection import RejectionSamplingCoTGenerator  # noqa: E402

__all__ = [
    "RationalizationCoTGenerator",
    "RejectionSamplingCoTGenerator", 
    "LLMCoTGenerator",  # Backward compatibility
    "create_cot_generator",
]
