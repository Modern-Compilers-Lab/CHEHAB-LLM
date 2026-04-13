"""
Rejection Sampling Chain-of-Thought Generator.

This generator does NOT provide the ground truth to the LLM. Instead, it:
1. Gives the LLM the source expression + list of available rules
2. Asks the LLM to analyze and decide which rule to apply
3. Compares the LLM's decision against ground truth
4. If match: saves the reasoning (high quality data)
5. If mismatch: retries or discards (prevents hallucination)

This produces higher quality training data because the LLM must genuinely
reason through the problem rather than rationalize a given answer.
"""

import asyncio
import backoff
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass
from langchain_core.messages import HumanMessage, SystemMessage

from logger import logger
from schemas import TraceStep, TrainingExample, TrainingExampleOutput, TrainingExampleMetadata, QualityMetrics
from validators import validate_reasoning
from cot_generator_base import BaseCoTGenerator
from prompts.rejection_sampling import REJECTION_SAMPLING_USER_TEMPLATE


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


@dataclass
class RejectionSamplingStats:
    """Statistics for rejection sampling process."""
    total_attempts: int = 0
    successful_matches: int = 0
    rule_mismatches: int = 0
    target_mismatches: int = 0
    direction_mismatches: int = 0
    format_failures: int = 0
    
    @property
    def match_rate(self) -> float:
        """Percentage of attempts that matched ground truth."""
        if self.total_attempts == 0:
            return 0.0
        return self.successful_matches / self.total_attempts
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_attempts": self.total_attempts,
            "successful_matches": self.successful_matches,
            "rule_mismatches": self.rule_mismatches,
            "target_mismatches": self.target_mismatches,
            "direction_mismatches": self.direction_mismatches,
            "format_failures": self.format_failures,
            "match_rate": self.match_rate
        }


class RejectionSamplingCoTGenerator(BaseCoTGenerator):
    """
    Rejection Sampling-based CoT Generator.
    
    This generator hides the ground truth from the LLM and asks it to independently
    analyze the expression and decide which rule to apply. Only when the LLM's
    decision matches the ground truth is the reasoning accepted.
    
    Advantages:
    - Produces genuine reasoning (not post-hoc rationalization)
    - Higher quality training data
    - LLM must actually understand the problem to succeed
    
    Disadvantages:
    - Lower yield rate (many samples may be discarded)
    - More expensive (requires more LLM calls per accepted sample)
    - May be biased toward "easier" examples that the LLM can solve
    """
    
    generator_type = "rejection_sampling"
    
    def __init__(
        self,
        provider: str = "openai",
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.7,  # Higher temperature for more diverse reasoning
        max_tokens: int = 8192,  # Sufficient for concise reasoning without truncation
        max_samples_per_step: int = 5,  # Max attempts before giving up on a step
        require_exact_match: bool = True,  # Require rule AND target to match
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
        
        self.max_samples_per_step = max_samples_per_step
        self.require_exact_match = require_exact_match
        self.stats = RejectionSamplingStats()
    
    def get_stats(self) -> RejectionSamplingStats:
        """Get current rejection sampling statistics."""
        return self.stats
    
    def reset_stats(self):
        """Reset statistics."""
        self.stats = RejectionSamplingStats()

    def create_prompt(self, step: TraceStep) -> str:
        """
        Create a prompt that does NOT reveal the ground truth.
        The LLM must independently analyze and decide.
        """
        expression = step.whole_before_ids or step.whole_before
        
        prompt = REJECTION_SAMPLING_USER_TEMPLATE.format(
            expression=expression
        )

        return prompt

    def _check_decision_match(
        self,
        llm_decision: Dict[str, Any],
        ground_truth_target: Optional[int],
        ground_truth_rule: str,
        ground_truth_direction: str
    ) -> Tuple[bool, List[str]]:
        """
        Check if LLM's decision matches ground truth.
        
        Returns:
            Tuple of (is_match, list_of_mismatch_reasons)
        """
        mismatches = []
        
        # Check rule match (most important)
        if llm_decision.get("rule") != ground_truth_rule:
            mismatches.append(
                f"Rule mismatch: LLM chose '{llm_decision.get('rule')}' vs ground truth '{ground_truth_rule}'"
            )
        
        # Check target match (if exact match required)
        if self.require_exact_match and ground_truth_target is not None:
            if llm_decision.get("target_id") != ground_truth_target:
                mismatches.append(
                    f"Target mismatch: LLM chose '{llm_decision.get('target_id')}' vs ground truth '{ground_truth_target}'"
                )
        
        # Check direction match
        if llm_decision.get("direction") != ground_truth_direction:
            mismatches.append(
                f"Direction mismatch: LLM chose '{llm_decision.get('direction')}' vs ground truth '{ground_truth_direction}'"
            )
        
        return len(mismatches) == 0, mismatches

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
        """
        Generate reasoning WITHOUT knowing the ground truth.
        This is a single sampling attempt.
        """
        prompt = self.create_prompt(step)
        
        messages = [
            SystemMessage(content=self._get_system_context()),
            HumanMessage(content=prompt)
        ]
        
        # Single attempt at generation
        response = await self.llm.ainvoke(messages, config={"callbacks": callbacks})
        reasoning = response.content.strip()
        
        # Clean reasoning output
        cleaned = self.clean_reasoning(reasoning)
        if cleaned:
            return cleaned
            
        # If cleaning failed, return raw reasoning (will likely fail validation)
        return reasoning

    async def sample_until_match(
        self,
        step: TraceStep,
        callbacks: Optional[List[Any]] = None
    ) -> Tuple[Optional[str], Dict[str, Any]]:
        """
        Keep sampling until LLM's decision matches ground truth or max attempts reached.
        
        Returns:
            Tuple of (reasoning if matched, sampling_info dict)
        """
        ground_truth_target = step.target_id
        ground_truth_rule = step.rule
        ground_truth_direction = step.type
        
        sampling_info = {
            "attempts": 0,
            "matched": False,
            "mismatch_history": [],
            "final_decision": None
        }
        
        for attempt in range(self.max_samples_per_step):
            sampling_info["attempts"] += 1
            self.stats.total_attempts += 1
            
            try:
                # Generate reasoning
                reasoning = await self.generate_reasoning(step, callbacks=callbacks)
                
                # Check format
                if not self.validate_reasoning_format(reasoning):
                    self.stats.format_failures += 1
                    sampling_info["mismatch_history"].append({
                        "attempt": attempt + 1,
                        "reason": "Invalid format (too short)"
                    })
                    logger.debug(f"Attempt {attempt + 1}: Invalid format, retrying...")
                    continue
                
                # Extract decision
                llm_decision = self.extract_decision(reasoning)
                sampling_info["final_decision"] = llm_decision
                
                # Check if decision matches ground truth
                is_match, mismatches = self._check_decision_match(
                    llm_decision,
                    ground_truth_target,
                    ground_truth_rule,
                    ground_truth_direction
                )
                
                if is_match:
                    self.stats.successful_matches += 1
                    sampling_info["matched"] = True
                    logger.debug(
                        f"Attempt {attempt + 1}: MATCH! "
                        f"Rule={llm_decision.get('rule')}, Target={llm_decision.get('target_id')}"
                    )
                    return reasoning, sampling_info
                else:
                    # Track mismatch types
                    for mismatch in mismatches:
                        if "Rule mismatch" in mismatch:
                            self.stats.rule_mismatches += 1
                        elif "Target mismatch" in mismatch:
                            self.stats.target_mismatches += 1
                        elif "Direction mismatch" in mismatch:
                            self.stats.direction_mismatches += 1
                    
                    sampling_info["mismatch_history"].append({
                        "attempt": attempt + 1,
                        "reasons": mismatches,
                        "llm_decision": llm_decision
                    })
                    logger.debug(
                        f"Attempt {attempt + 1}: Mismatch - {mismatches}"
                    )
                    
            except Exception as e:
                logger.warning(f"Attempt {attempt + 1} failed with error: {e}")
                sampling_info["mismatch_history"].append({
                    "attempt": attempt + 1,
                    "reason": f"Error: {str(e)}"
                })
            
            # Brief pause between attempts
            if attempt < self.max_samples_per_step - 1:
                await asyncio.sleep(0.5)
        
        # All attempts exhausted without match
        logger.warning(
            f"Failed to get matching decision after {self.max_samples_per_step} attempts "
            f"for rule {ground_truth_rule}"
        )
        return None, sampling_info

    async def process_trace_step(
        self,
        step: TraceStep,
        vector_width: int,
        callbacks: Optional[List[Any]] = None,
        max_retries: int = 3  # This is now max_samples_per_step in rejection sampling
    ) -> Optional[TrainingExample]:
        """
        Process a trace step using rejection sampling.
        
        Only returns a TrainingExample if the LLM independently arrives at the
        correct decision that matches the ground truth.
        """
        # Override max_samples if provided via max_retries
        original_max = self.max_samples_per_step
        self.max_samples_per_step = max(max_retries, self.max_samples_per_step)
        
        try:
            # Sample until match or exhaustion
            reasoning, sampling_info = await self.sample_until_match(step, callbacks)
            
            if reasoning is None:
                # No match found after all attempts
                logger.info(
                    f"Rejected: Could not get matching decision for rule {step.rule} "
                    f"after {sampling_info['attempts']} attempts"
                )
                return None
            
            # We have a matching reasoning!
            input_code = step.whole_before_ids or step.whole_before
            
            prediction = {
                "target_id": step.target_id,
                "rule": step.rule,
                "direction": step.type
            }
            
            # Validate reasoning quality
            overall_score, quality_metrics = validate_reasoning(
                reasoning=reasoning,
                expression=input_code,
                target_id=step.target_id,
                rule=step.rule,
                direction=step.type,
                vector_width=vector_width,
            )
            
            quality = QualityMetrics(**quality_metrics)
            
            # For rejection sampling, we already know the decision is correct
            # so we can be more lenient on quality score (focus on structure)
            if overall_score < 0.3:
                logger.warning(
                    f"Matched but quality too low: score={overall_score:.2f}, "
                    f"issues={quality_metrics.get('issues', [])}"
                )
                return None
            
            # Add rejection sampling metadata
            metadata = TrainingExampleMetadata(
                vector_width=vector_width,
                path=step.path,
                provider=self.provider,
                model=self.model_name,
                rule_type=step.rule.split('-')[0] if step.rule else None
            )

            return TrainingExample(
                input=input_code,
                output=TrainingExampleOutput(
                    reasoning=reasoning,
                    prediction=prediction
                ),
                metadata=metadata,
                quality=quality
            )
            
        finally:
            # Restore original max samples
            self.max_samples_per_step = original_max
