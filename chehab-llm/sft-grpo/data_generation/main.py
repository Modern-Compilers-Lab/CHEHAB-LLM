import argparse
import json
import asyncio
import signal
from pathlib import Path
from dotenv import load_dotenv

from dataset_builder import DatasetBuilder
from llm_providers import ProviderConfig
from logger import logger

# Load environment variables from .env if present
load_dotenv()

async def main():
    parser = argparse.ArgumentParser(
        description="Enterprise-grade CoT training data generator"
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to input JSON file with optimization traces"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="cot_dataset.jsonl",
        help="Path to output JSONL file"
    )
    parser.add_argument(
        "--max-traces",
        type=int,
        default=None,
        help="Maximum number of traces to process"
    )
    parser.add_argument(
        "--max-trace-steps",
        type=int,
        default=None,
        help="Optional max steps per trace (skip traces longer than this)"
    )
    parser.add_argument(
        "--provider",
        type=str,
        default="openai",
        choices=["openai", "anthropic", "groq", "openrouter", "vllm"],
        help="LLM provider"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model name"
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="Base URL for API (required for vLLM and OpenRouter)"
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Max concurrent traces"
    )
    parser.add_argument(
        "--step-concurrency",
        type=int,
        default=10,
        help="Max concurrent LLM calls (trace steps) across the whole run"
    )
    parser.add_argument(
        "--step-batch-size",
        type=int,
        default=20,
        help="How many steps to schedule at a time per trace (helps avoid bursty rate limits)"
    )
    parser.add_argument(
        "--inter-batch-delay",
        type=float,
        default=0.0,
        help="Seconds to sleep between step batches (optional rate limit mitigation)"
    )
    parser.add_argument(
        "--inter-batch-jitter",
        type=float,
        default=0.0,
        help="Add up to this many random seconds to the inter-batch delay"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=".checkpoint.json",
        help="Path to checkpoint file"
    )
    parser.add_argument(
        "--no-resume",
        action="store_false",
        dest="resume",
        help="Do not resume from checkpoint"
    )
    parser.set_defaults(resume=True)
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature"
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=8192,
        help="Maximum tokens to generate (defaults to the 8k project context budget)"
    )
    parser.add_argument(
        "--stats-file",
        type=str,
        default=None,
        help="Path to save stats"
    )
    parser.add_argument(
        "--use-langfuse",
        action="store_true",
        dest="use_langfuse",
        help="Enable Langfuse tracing"
    )
    parser.add_argument(
        "--no-langfuse",
        action="store_false",
        dest="use_langfuse",
        help="Disable Langfuse tracing"
    )
    parser.set_defaults(use_langfuse=True)
    parser.add_argument(
        "--generation-method",
        type=str,
        default="rationalization",
        choices=["rationalization", "rejection_sampling"],
        help="CoT generation method: rationalization (provide ground truth) or rejection_sampling (hide ground truth)"
    )
    parser.add_argument(
        "--max-samples-per-step",
        type=int,
        default=5,
        help="Maximum samples per step for rejection sampling (ignored for rationalization)"
    )
    
    args = parser.parse_args()
    
    # Display configuration
    model_name = args.model or ProviderConfig.get_default_model(args.provider)
    logger.info("Starting CoT Dataset Generation")
    logger.info(f"Input: {args.input} | Output: {args.output}")
    logger.info(f"Provider: {args.provider} | Model: {model_name}")
    logger.info(f"Generation Method: {args.generation_method}")
    if args.generation_method == "rejection_sampling":
        logger.info(f"Max Samples Per Step: {args.max_samples_per_step}")
    logger.info(f"Concurrency: {args.concurrency} | Resume: {args.resume}")
    logger.info(
        "Step pacing: "
        f"step_concurrency={args.step_concurrency}, "
        f"step_batch_size={args.step_batch_size}, "
        f"inter_batch_delay={args.inter_batch_delay}, "
        f"inter_batch_jitter={args.inter_batch_jitter}"
    )
    
    # Create dataset builder
    builder = DatasetBuilder(
        provider=args.provider,
        model=args.model,
        base_url=args.base_url,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        max_concurrency=args.concurrency,
        max_step_concurrency=args.step_concurrency,
        step_batch_size=args.step_batch_size,
        inter_batch_delay_seconds=args.inter_batch_delay,
        inter_batch_jitter_seconds=args.inter_batch_jitter,
        checkpoint_path=args.checkpoint,
        use_langfuse=args.use_langfuse,
        generation_method=args.generation_method,
        max_samples_per_step=args.max_samples_per_step
    )
    
    # Signal handling for graceful shutdown
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, builder.stop)

    # Build dataset
    try:
        examples = await builder.build_dataset(
            input_file=args.input,
            output_file=args.output,
            max_traces=args.max_traces,
            max_trace_steps=args.max_trace_steps,
            resume=args.resume
        )
        
        # Generate statistics
        stats = builder.generate_statistics(examples)
        logger.info(f"Generation finished. Total examples in this session: {stats['total_examples']}")
        
        # Add generation-specific stats (e.g., rejection sampling metrics)
        gen_stats = builder.get_generation_stats()
        if gen_stats:
            stats['generation_stats'] = gen_stats
            logger.info(f"Generation method stats: {gen_stats}")
        
        if args.stats_file:
            with open(args.stats_file, 'w') as f:
                json.dump(stats, f, indent=2)
            logger.info(f"Saved statistics to: {args.stats_file}")
            
    except asyncio.CancelledError:
        logger.info("Main loop cancelled. Finalizing cleanup...")
    except Exception as e:
        logger.exception(f"Fatal error during dataset generation: {e}")
        return
    finally:
        if 'builder' in locals() and hasattr(builder, 'langfuse') and builder.langfuse:
            builder.langfuse.flush()
            logger.info("Langfuse traces flushed.")

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
