"""
Command-line interface for FHE-Evolve.
"""

import argparse
import asyncio
import logging
import os
import sys
from typing import Dict, List, Optional

from fhe_evolve import FHEEvolve
from fhe_evolve.config import Config, load_config
from fhe_evolve.logging_utils import ensure_console_logging

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FHE-Evolve - Evolutionary FHE expression optimizer")

    parser.add_argument("initial_program", help="Path to the initial expression file")
    parser.add_argument("evaluation_file", help="Path to the evaluation file")
    parser.add_argument("--config", "-c", help="Path to configuration file (YAML)", default=None)
    parser.add_argument("--output", "-o", help="Output directory for results", default=None)
    parser.add_argument("--iterations", "-i", help="Maximum number of iterations", type=int, default=None)
    parser.add_argument("--target-score", "-t", help="Target score to reach", type=float, default=None)
    parser.add_argument(
        "--log-level", "-l",
        help="Logging level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        default=None,
    )
    parser.add_argument("--checkpoint", help="Path to checkpoint directory to resume from", default=None)
    parser.add_argument("--api-base", help="Base URL for the LLM API", default=None)
    parser.add_argument("--primary-model", help="Primary LLM model name", default=None)
    parser.add_argument("--secondary-model", help="Secondary LLM model name", default=None)

    return parser.parse_args()


async def main_async() -> int:
    args = parse_args()
    ensure_console_logging(args.log_level or logging.INFO)
    logger.info(
        "CLI start | initial_program=%s evaluation_file=%s output=%s iterations=%s target_score=%s checkpoint=%s",
        args.initial_program,
        args.evaluation_file,
        args.output,
        args.iterations,
        args.target_score,
        args.checkpoint,
    )

    if not os.path.exists(args.initial_program):
        logger.error("Initial expression file not found | path=%s", args.initial_program)
        return 1

    if not os.path.exists(args.evaluation_file):
        logger.error("Evaluation file not found | path=%s", args.evaluation_file)
        return 1

    config = load_config(args.config)
    logger.info("Loaded configuration | config_path=%s log_level=%s", args.config, config.log_level)

    if args.api_base or args.primary_model or args.secondary_model:
        if args.api_base:
            config.llm.api_base = args.api_base
        if args.primary_model:
            config.llm.primary_model = args.primary_model
        if args.secondary_model:
            config.llm.secondary_model = args.secondary_model
        if args.primary_model or args.secondary_model:
            config.llm.rebuild_models()
            logger.info("Applied CLI model overrides")
            for i, model in enumerate(config.llm.models):
                logger.info("Model override | index=%d name=%s weight=%s", i + 1, model.name, model.weight)

    try:
        fhe_evolve = FHEEvolve(
            initial_program_path=args.initial_program,
            evaluation_file=args.evaluation_file,
            config=config,
            output_dir=args.output,
        )

        if args.checkpoint:
            if not os.path.exists(args.checkpoint):
                logger.error("Checkpoint directory not found | path=%s", args.checkpoint)
                return 1
            logger.info("Loading checkpoint | path=%s", args.checkpoint)
            fhe_evolve.database.load(args.checkpoint)
            logger.info("Checkpoint loaded | iteration=%d", fhe_evolve.database.last_iteration)

        if args.log_level:
            logging.getLogger().setLevel(getattr(logging, args.log_level))
            logger.info("Applied CLI log level override | level=%s", args.log_level)

        best_program = await fhe_evolve.run(
            iterations=args.iterations,
            target_score=args.target_score,
            checkpoint_path=args.checkpoint,
        )
        logger.info(
            "Evolution run finished | best_program_id=%s output_dir=%s",
            best_program.id if best_program else None,
            fhe_evolve.output_dir,
        )

        checkpoint_dir = os.path.join(fhe_evolve.output_dir, "checkpoints")
        latest_checkpoint = None
        if os.path.exists(checkpoint_dir):
            checkpoints = [
                os.path.join(checkpoint_dir, d)
                for d in os.listdir(checkpoint_dir)
                if os.path.isdir(os.path.join(checkpoint_dir, d))
            ]
            if checkpoints:
                latest_checkpoint = sorted(
                    checkpoints, key=lambda x: int(x.split("_")[-1]) if "_" in x else 0
                )[-1]

        print("\nEvolution complete!")
        print("Best expression metrics:")
        best_metrics = best_program.metrics if best_program else {}
        for name, value in best_metrics.items():
            if isinstance(value, (int, float)):
                print(f"  {name}: {value:.4f}")
            else:
                print(f"  {name}: {value}")

        if latest_checkpoint:
            print(f"\nLatest checkpoint: {latest_checkpoint}")
            print(f"To resume: --checkpoint {latest_checkpoint}")

        return 0

    except Exception as e:
        logger.exception("CLI execution failed: %s", e)
        return 1


def main() -> int:
    return asyncio.run(main_async())


if __name__ == "__main__":
    sys.exit(main())
