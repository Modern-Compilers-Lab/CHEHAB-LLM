import asyncio
import hashlib
import json
import random
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Optional

from logger import logger
from schemas import OptimizationTrace, TrainingExample, Checkpoint

DEFAULT_CHECKPOINT_IGNORE_FIELDS = {"vector_width"}


def normalize_trace_for_checkpoint(
    trace: Dict[str, Any],
    ignore_fields: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Return a shallow copy of trace with ignored fields removed."""
    ignored = set(ignore_fields or DEFAULT_CHECKPOINT_IGNORE_FIELDS)
    normalized = dict(trace)
    for key in ignored:
        normalized.pop(key, None)
    return normalized


def get_checkpoint_id(
    trace: Dict[str, Any],
    ignore_fields: Optional[Iterable[str]] = None,
) -> str:
    """Generate a deterministic checkpoint ID from normalized trace content."""
    normalized = normalize_trace_for_checkpoint(trace, ignore_fields=ignore_fields)
    content = json.dumps(normalized, sort_keys=True)
    hash_obj = hashlib.md5(content.encode())
    return hash_obj.hexdigest()


class DatasetBuilder:
    """Enterprise-grade async dataset builder with checkpointing and Langfuse tracing.
    
    Supports two generation methods:
    - "rationalization": Provide ground truth to LLM, have it explain the decision
    - "rejection_sampling": Hide ground truth, only accept if LLM matches it
    """
    
    def __init__(
        self,
        provider: str = "openai",
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        max_concurrency: int = 5,
        # Step-level pacing to avoid provider rate limits.
        max_step_concurrency: int = 10,
        step_batch_size: int = 20,
        inter_batch_delay_seconds: float = 0.0,
        inter_batch_jitter_seconds: float = 0.0,
        checkpoint_path: str = ".checkpoint.json",
        use_langfuse: bool = True,
        generation_method: Literal["rationalization", "rejection_sampling"] = "rationalization",
        max_samples_per_step: int = 5,  # For rejection sampling
        **llm_kwargs
    ):
        self.generation_method = generation_method

        from cot_generator_rationalization import RationalizationCoTGenerator
        from cot_generator_rejection import RejectionSamplingCoTGenerator
        
        # Create appropriate generator based on method
        if generation_method == "rejection_sampling":
            self.generator = RejectionSamplingCoTGenerator(
                provider=provider,
                model=model,
                api_key=api_key,
                base_url=base_url,
                temperature=temperature,
                max_tokens=max_tokens,
                max_samples_per_step=max_samples_per_step,
                **llm_kwargs
            )
        else:
            self.generator = RationalizationCoTGenerator(
                provider=provider,
                model=model,
                api_key=api_key,
                base_url=base_url,
                temperature=temperature,
                max_tokens=max_tokens,
                **llm_kwargs
            )
        
        # Trace-level semaphore (currently the trace loop is sequential, but keep this
        # to avoid breaking callers that expect the option to exist).
        self.trace_semaphore = asyncio.Semaphore(max_concurrency)

        # Step-level throttling: this is what actually controls how many LLM calls
        # we make concurrently.
        if max_step_concurrency < 1:
            raise ValueError("max_step_concurrency must be >= 1")
        if step_batch_size < 1:
            raise ValueError("step_batch_size must be >= 1")
        if inter_batch_delay_seconds < 0 or inter_batch_jitter_seconds < 0:
            raise ValueError("inter-batch delay/jitter must be >= 0")

        self.step_semaphore = asyncio.Semaphore(max_step_concurrency)
        self.step_batch_size = step_batch_size
        self.inter_batch_delay_seconds = inter_batch_delay_seconds
        self.inter_batch_jitter_seconds = inter_batch_jitter_seconds
        logger.info(
            "Step pacing configured: "
            f"max_step_concurrency={max_step_concurrency}, "
            f"step_batch_size={step_batch_size}, "
            f"inter_batch_delay_seconds={inter_batch_delay_seconds}, "
            f"inter_batch_jitter_seconds={inter_batch_jitter_seconds}"
        )

        self.checkpoint_path = Path(checkpoint_path)
        self.checkpoint = self._load_checkpoint()
        self._stop_event = asyncio.Event()
        
        # Initialize Langfuse for tracing with robustness
        self.langfuse = None
        self.use_langfuse = use_langfuse
        self._propagate_attributes = None
        self._callback_handler_cls = None
        
        if use_langfuse:
            import os
            public_key = os.environ.get("LANGFUSE_PUBLIC_KEY")
            secret_key = os.environ.get("LANGFUSE_SECRET_KEY")
            
            if public_key and secret_key:
                try:
                    from langfuse import get_client, propagate_attributes
                    from langfuse.langchain import CallbackHandler

                    # Configure longer timeout for OTLP exporter (default is 5s, we use 60s)
                    os.environ.setdefault("OTEL_EXPORTER_OTLP_TIMEOUT", "60000")  # milliseconds
                    
                    # Use get_client() for v3 SDK - it returns a globally configured client
                    self._propagate_attributes = propagate_attributes
                    self._callback_handler_cls = CallbackHandler
                    self.langfuse = get_client()
                    logger.info("Langfuse tracing enabled and initialized (v3 SDK with 60s timeout).")
                except ImportError:
                    logger.warning("Langfuse package not found. Install with: pip install langfuse")
                    self.langfuse = None
                except Exception as e:
                    logger.warning(f"Failed to initialize Langfuse: {e}. Tracing will be disabled.")
                    self.langfuse = None
            else:
                logger.warning("Langfuse credentials not found in environment. Tracing will be disabled.")
        else:
            logger.info("Langfuse tracing is disabled by configuration.")
        
    def stop(self):
        """Signal the builder to stop processing."""
        logger.info("Shutdown signal received. Stopping after current traces finish...")
        self._stop_event.set()

    def get_generation_stats(self) -> Optional[Dict[str, Any]]:
        """Get generation statistics.
        
        For rejection sampling, returns match rates and mismatch breakdown.
        For rationalization, returns None (no special stats).
        """
        if self.generation_method == "rejection_sampling":
            if hasattr(self.generator, 'get_stats'):
                return self.generator.get_stats().to_dict()
        return None

    def _load_checkpoint(self) -> Checkpoint:
        if self.checkpoint_path.exists():
            try:
                with open(self.checkpoint_path, 'r') as f:
                    checkpoint = Checkpoint.model_validate_json(f.read())
                    logger.info(
                        f"OK: Checkpoint loaded from {self.checkpoint_path} "
                        f"with {len(checkpoint.processed_trace_ids)} processed traces."
                    )
                    return checkpoint
            except Exception as e:
                logger.error(f"WARN: Failed to load checkpoint: {e}")
        else:
            logger.info(f"OK: No checkpoint found at {self.checkpoint_path}; starting fresh.")
        return Checkpoint(last_updated=datetime.now().isoformat())

    def _save_checkpoint(self):
        self.checkpoint.last_updated = datetime.now().isoformat()
        with open(self.checkpoint_path, 'w') as f:
            f.write(self.checkpoint.model_dump_json(indent=2))
        logger.info(
            f"OK: Checkpoint saved to {self.checkpoint_path} "
            f"with {len(self.checkpoint.processed_trace_ids)} processed traces."
        )

    def _get_checkpoint_id(self, trace: Dict[str, Any]) -> str:
        """Generate a stable checkpoint ID for tracking processed traces.

        Vector width and external IDs are ignored to avoid duplicate processing
        when traces only differ by those fields.
        """
        return get_checkpoint_id(trace)

    async def process_single_trace(
        self,
        trace_data: Dict[str, Any],
    ) -> List[TrainingExample]:
        """Process a single optimization trace asynchronously with Langfuse v3 tracing."""
        
        # Validate input schema
        try:
            trace = OptimizationTrace.model_validate(trace_data)
        except Exception as e:
            logger.error(f"Invalid trace format: {e}")
            return []

        examples = []
        
        # Create the root span for this optimization sequence using v3 API
        if self.langfuse and self.use_langfuse:
            try:
                # Use start_as_current_observation to create the root trace span
                with self.langfuse.start_as_current_observation(
                    as_type="span",
                    name="optimization-sequence",
                    input={
                        "original_expression": trace.original_expression,
                        "expression": trace.expression,
                        "vector_width": trace.vector_width,
                        "starting_ruleset_id": trace.starting_ruleset_id,
                        "num_steps": len(trace.trace),
                    },
                    metadata={
                        "provider": self.generator.provider,
                        "model": self.generator.model_name,
                        "trace_type": "dataset_generation",
                        "vector_width": str(trace.vector_width),
                        "starting_ruleset_id": str(trace.starting_ruleset_id),
                        "num_steps": str(len(trace.trace)),
                        "timestamp": datetime.now().isoformat(),
                        "original_expression": trace.original_expression,
                        "expression": trace.expression,
                    }
                ) as root_span:
                    # Set trace-level attributes
                    if self._propagate_attributes:
                        with self._propagate_attributes(
                            user_id="dataset-builder",
                            metadata={
                                "provider": self.generator.provider,
                                "model": self.generator.model_name,
                                "trace_type": "dataset_generation",
                                "vector_width": str(trace.vector_width),
                                "starting_ruleset_id": str(trace.starting_ruleset_id),
                                "num_steps": str(len(trace.trace)),
                            },
                            tags=["dataset-generation", "optimization", f"vw-{trace.vector_width}"]
                        ):
                            # Process all steps within this context
                            examples = await self._process_trace_steps(trace, root_span)
                    else:
                        examples = await self._process_trace_steps(trace, root_span)
                    
                    # Update root span with final output and comprehensive metadata
                    root_span.update(
                        output={
                            "examples_generated": len(examples),
                            "steps_processed": len(trace.trace),
                            "steps_successful": len(examples),
                            "success_rate": len(examples) / len(trace.trace) if trace.trace else 0,
                        },
                        metadata={
                            "provider": self.generator.provider,
                            "model": self.generator.model_name,
                            "trace_type": "dataset_generation",
                            "vector_width": trace.vector_width,
                            "starting_ruleset_id": trace.starting_ruleset_id,
                            "num_steps": len(trace.trace),
                            "timestamp_completed": datetime.now().isoformat(),
                            "examples_generated": len(examples),
                            "steps_processed": len(trace.trace),
                            "steps_successful": len(examples),
                            "success_rate": len(examples) / len(trace.trace) if trace.trace else 0,
                        }
                    )
                    
            except Exception as e:
                logger.warning(f"Langfuse tracing error: {e}. Continuing without tracing.")
                # Fall back to processing without tracing
                examples = await self._process_trace_steps(trace, None)
        else:
            # Process without Langfuse tracing
            examples = await self._process_trace_steps(trace, None)
        
        return examples

    async def _process_trace_steps(
        self, 
        trace: OptimizationTrace,
        root_span
    ) -> List[TrainingExample]:
        """Process all steps in a trace with proper span nesting."""
        examples = []
        
        async def process_step_with_span(step_idx, step_obj, vw):
            """Process a single step with its own span."""
            async with self.step_semaphore:
                if self.langfuse and self.use_langfuse and root_span:
                    try:
                        # Create a nested span for this step
                        with self.langfuse.start_as_current_observation(
                            as_type="span",
                            name=f"step_{step_idx}_{step_obj.rule}",
                            input={
                                "local_before": step_obj.local_before,
                                "whole_before": step_obj.whole_before,
                            },
                            metadata={
                                "step_index": step_idx,
                                "rule": step_obj.rule,
                                "type": step_obj.type,
                                "path": str(step_obj.path),
                                "target_id": step_obj.target_id,
                                "vector_width": vw,
                                "whole_before_ids": step_obj.whole_before_ids,
                                "whole_after_ids": step_obj.whole_after_ids,
                                "local_after": step_obj.local_after,
                                "whole_after": step_obj.whole_after,
                            }
                        ) as step_span:
                            # Create CallbackHandler for LangChain integration
                            # This will automatically nest under the current span
                            callbacks = [self._callback_handler_cls()] if self._callback_handler_cls else None

                            # Process the step
                            result = await self.generator.process_trace_step(
                                step_obj,
                                vw,
                                callbacks=callbacks
                            )

                            # Update span with output and complete metadata
                            step_span.update(
                                output={
                                    "local_after": step_obj.local_after,
                                    "whole_after": step_obj.whole_after,
                                },
                                metadata={
                                    "step_index": step_idx,
                                    "rule": step_obj.rule,
                                    "type": step_obj.type,
                                    "path": str(step_obj.path),
                                    "target_id": step_obj.target_id,
                                    "vector_width": vw,
                                    "whole_before_ids": step_obj.whole_before_ids,
                                    "whole_after_ids": step_obj.whole_after_ids,
                                    "local_before": step_obj.local_before,
                                    "local_after": step_obj.local_after,
                                    "whole_before": step_obj.whole_before,
                                    "whole_after": step_obj.whole_after,
                                    "processing_complete": True,
                                }
                            )

                            return result
                    except Exception as e:
                        logger.warning(f"Error in step span creation: {e}")
                        # Fall back to processing without span
                        return await self.generator.process_trace_step(step_obj, vw, callbacks=None)

                # Process without tracing
                return await self.generator.process_trace_step(step_obj, vw, callbacks=None)

        # Process steps in bounded batches so we don't fire off a huge number of LLM
        # requests at once (a common source of rate limiting).
        total_steps = len(trace.trace)
        for batch_start in range(0, total_steps, self.step_batch_size):
            if self._stop_event.is_set():
                logger.info("WARN: Stop requested; finishing current trace early.")
                break

            batch_end = min(batch_start + self.step_batch_size, total_steps)
            batch_tasks = [
                process_step_with_span(i, step, trace.vector_width)
                for i, step in enumerate(trace.trace[batch_start:batch_end], start=batch_start)
            ]

            try:
                results = await asyncio.gather(*batch_tasks, return_exceptions=True)
            except asyncio.CancelledError:
                logger.warning("Trace processing task was cancelled.")
                raise

            for res in results:
                if isinstance(res, Exception):
                    logger.error(f"Error processing step: {res}")
                else:
                    examples.append(res)

            # Optional inter-batch delay (useful for strict RPM limits).
            if batch_end < total_steps and (self.inter_batch_delay_seconds or self.inter_batch_jitter_seconds):
                delay = self.inter_batch_delay_seconds
                if self.inter_batch_jitter_seconds:
                    delay += random.uniform(0.0, self.inter_batch_jitter_seconds)
                await asyncio.sleep(delay)
        
        return examples

    async def build_dataset(
        self,
        input_file: str,
        output_file: str,
        max_traces: Optional[int] = None,
        max_trace_steps: Optional[int] = None,
        resume: bool = True
    ):
        """Build dataset with concurrency control and checkpointing."""
        import aiofiles
        from tqdm.asyncio import tqdm
        
        input_path = Path(input_file)
        if not input_path.exists():
            raise FileNotFoundError(f"Input file not found: {input_file}")

        with open(input_path, 'r') as f:
            data = json.load(f)
        
        traces = data if isinstance(data, list) else [data]

        skipped_by_max_steps = 0
        if max_trace_steps is not None:
            if max_trace_steps < 1:
                raise ValueError("max_trace_steps must be >= 1 when provided.")
            filtered_traces = []
            for trace_index, trace_data in enumerate(traces):
                if isinstance(trace_data, dict) and isinstance(trace_data.get("trace"), list):
                    step_count = len(trace_data.get("trace", []))
                    if step_count > max_trace_steps:
                        skipped_by_max_steps += 1
                        trace_id = None
                        try:
                            trace_id = self._get_checkpoint_id(trace_data)
                        except Exception:
                            trace_id = None
                        if trace_id:
                            logger.info(
                                f"OK: Skipping trace {trace_id} (index {trace_index}) "
                                f"with {step_count} steps > max_trace_steps={max_trace_steps}."
                            )
                        else:
                            logger.info(
                                f"OK: Skipping trace (index {trace_index}) "
                                f"with {step_count} steps > max_trace_steps={max_trace_steps}."
                            )
                        continue
                filtered_traces.append(trace_data)
            traces = filtered_traces
            logger.info(
                f"OK: Filtered traces by max steps = {max_trace_steps}. "
                f"Skipped {skipped_by_max_steps} trace(s). Remaining: {len(traces)}."
            )

        if max_traces:
            traces = traces[:max_traces]
            
        logger.info(f"OK: Loaded {len(traces)} traces from {input_file}")
        if not resume:
            logger.info("OK: Resume disabled; all traces will be processed.")

        all_examples = []
        skipped_by_checkpoint = 0
        
        try:
            async with aiofiles.open(output_file, mode='a' if resume else 'w') as out_f:
                for trace_index, trace_data in enumerate(tqdm(traces, desc="Processing traces")):
                    # Check for shutdown signal
                    if self._stop_event.is_set():
                        logger.info("WARN: Graceful shutdown: stopped accepting new traces.")
                        break

                    trace_id = self._get_checkpoint_id(trace_data)
                    
                    if resume and trace_id in self.checkpoint.processed_trace_ids:
                        skipped_by_checkpoint += 1
                        logger.info(
                            f"OK: Skipping trace {trace_id} (index {trace_index}) "
                            f"already in checkpoint."
                        )
                        continue

                    async with self.trace_semaphore:
                        try:
                            logger.info(f"OK: Processing trace {trace_id} (index {trace_index}).")
                            examples = await self.process_single_trace(trace_data)
                            
                            if examples:
                                for ex in examples:
                                    if ex is None:
                                        continue
                                    # Save line by line to JSONL for persistence
                                    await out_f.write(ex.model_dump_json() + '\n')
                                    all_examples.append(ex)
                                
                                # Update checkpoint
                                self.checkpoint.processed_trace_ids.append(trace_id)
                                self._save_checkpoint()
                                logger.info(
                                    f"OK: Trace {trace_id} yielded {len(examples)} examples."
                                )
                            else:
                                is_empty_trace = (
                                    isinstance(trace_data, dict)
                                    and isinstance(trace_data.get("trace"), list)
                                    and len(trace_data.get("trace", [])) == 0
                                )
                                if is_empty_trace:
                                    logger.warning(
                                        f"WARN: Trace {trace_id} has empty trace; "
                                        "marking as processed with 0 examples."
                                    )
                                    self.checkpoint.processed_trace_ids.append(trace_id)
                                    self._save_checkpoint()
                                else:
                                    logger.warning(
                                        f"WARN: Trace {trace_id} yielded 0 examples; "
                                        "checkpoint not updated."
                                    )
                        except asyncio.CancelledError:
                            logger.info(
                                f"WARN: Cancellation during trace {trace_id}. "
                                "Saving checkpoint before exit."
                            )
                            self._save_checkpoint()
                            raise
        except (asyncio.CancelledError, KeyboardInterrupt):
            logger.warning("WARN: Process interrupted. Cleaning up...")
            raise
        finally:
            logger.info(
                "OK: Dataset build summary. "
                f"Total examples in this session: {len(all_examples)}"
            )
            if skipped_by_checkpoint:
                logger.info(
                    f"OK: Skipped {skipped_by_checkpoint} trace(s) due to checkpoint resume."
                )
            if skipped_by_max_steps:
                logger.info(
                    f"OK: Skipped {skipped_by_max_steps} trace(s) due to max-trace-steps."
                )
            
            # Final flush of Langfuse data
            if self.langfuse:
                try:
                    self.langfuse.flush()
                    logger.info("OK: Langfuse data flushed.")
                except Exception as e:
                    logger.warning(f"WARN: Failed to flush Langfuse: {e}")
        
        return all_examples

    def generate_statistics(self, examples: List[TrainingExample]) -> Dict:
        """Generate statistics using Pydantic-validated data."""
        from collections import Counter
        
        rules = Counter()
        rule_types = Counter()
        providers = Counter()
        
        for example in examples:
            rule_name = example.output.prediction.get("rule", "unknown")
            rules[rule_name] += 1
            rule_types[example.metadata.rule_type or "unknown"] += 1
            providers[example.metadata.provider] += 1
        
        return {
            "total_examples": len(examples),
            "unique_rules": len(rules),
            "rules": dict(rules.most_common(10)),
            "providers": dict(providers),
            "avg_reasoning_length": sum(len(ex.output.reasoning) for ex in examples) / len(examples) if examples else 0
        }
