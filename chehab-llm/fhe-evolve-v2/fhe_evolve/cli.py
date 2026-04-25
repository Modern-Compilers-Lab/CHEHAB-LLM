"""Command-line interface for FHE-Evolve.

Thin wrapper around the :class:`fhe_evolve.controller.FHEEvolve`
controller. Parses CLI arguments, loads YAML config, applies optional
model / API-base overrides, optionally resumes from a checkpoint, runs
the evolution loop, then prints best-program metrics and the latest
checkpoint path.

Where it fits in the algorithm:
    Top-level entry point for batch / scripted runs. The controller and
    sub-modules (database, sampler, evaluator, LLM clients) do the
    actual work — this module is purely orchestration glue. The
    high-level Python API in ``fhe_evolve.api`` is the equivalent for
    in-process / library use.

Talks to:
    - ``fhe_evolve.FHEEvolve`` (controller).
    - ``fhe_evolve.config.load_config`` for YAML loading.
    - ``fhe_evolve.logging_utils.ensure_console_logging`` for log setup.
    - The on-disk checkpoint directory (``<output_dir>/checkpoints``).

Called by:
    - The ``fhe-evolve`` console script entry point (see
      ``pyproject.toml``).
    - ``__main__`` block when executed as ``python -m fhe_evolve.cli``.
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
    """Define and parse the FHE-Evolve CLI arguments.

    Builds an :class:`argparse.ArgumentParser` covering the required
    positional inputs (initial program file, evaluator file) plus
    optional flags for config, output dir, iteration count, log level,
    checkpoint resume, and LLM endpoint / model overrides.

    Returns:
        Parsed :class:`argparse.Namespace` with attributes corresponding
        to each flag.

    Called by:
        - :func:`main_async`.
    """
    parser = argparse.ArgumentParser(description="FHE-Evolve - Evolutionary FHE expression optimizer")

    # Positional args: a starting VecLang program and the evaluator
    # script that scores each candidate.
    parser.add_argument("initial_program", help="Path to the initial expression file")
    parser.add_argument("evaluation_file", help="Path to the evaluation file")
    # Optional config file. When omitted, ``load_config`` returns
    # defaults — useful for smoke tests but rarely sufficient for real
    # runs (you almost always need to point at an LLM model at minimum).
    parser.add_argument("--config", "-c", help="Path to configuration file (YAML)", default=None)
    parser.add_argument("--output", "-o", help="Output directory for results", default=None)
    parser.add_argument("--iterations", "-i", help="Maximum number of iterations", type=int, default=None)
    parser.add_argument(
        "--log-level", "-l",
        help="Logging level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        default=None,
    )
    # Resume-from-checkpoint flag — the controller restores the database
    # state and continues iterating from there.
    parser.add_argument("--checkpoint", help="Path to checkpoint directory to resume from", default=None)
    # Quick LLM overrides without editing the config file. Useful for
    # CI / experimentation.
    parser.add_argument("--api-base", help="Base URL for the LLM API", default=None)
    parser.add_argument("--primary-model", help="Primary LLM model name", default=None)
    parser.add_argument("--secondary-model", help="Secondary LLM model name", default=None)

    return parser.parse_args()


async def main_async() -> int:
    """Async CLI entry point — runs a full evolution from CLI args.

    Performs in order: argument parsing, console logging setup, input
    file existence checks, config loading, optional CLI overrides,
    controller construction, optional checkpoint resume, evolution run,
    and post-run summary printing (best metrics + latest checkpoint
    pointer).

    Returns:
        ``0`` on success, ``1`` on any failure (missing input file,
        missing checkpoint, controller exception). The integer becomes
        the process exit code via :func:`main`.

    Called by:
        - :func:`main`.

    Calls:
        - :func:`parse_args`, :func:`ensure_console_logging`,
          :func:`load_config`, :class:`FHEEvolve` constructor and
          ``run`` coroutine, ``database.load`` for checkpoint resume.
    """
    args = parse_args()
    # Stand up a console handler before any other module logs. We honour
    # ``--log-level`` here so the very first INFO line below is visible.
    ensure_console_logging(args.log_level or logging.INFO)
    logger.info(
        "CLI start | initial_program=%s evaluation_file=%s output=%s iterations=%s checkpoint=%s",
        args.initial_program,
        args.evaluation_file,
        args.output,
        args.iterations,
        args.checkpoint,
    )

    # Fail fast on missing inputs — the controller would error later but
    # the CLI is the friendlier place to print actionable messages.
    if not os.path.exists(args.initial_program):
        logger.error("Initial expression file not found | path=%s", args.initial_program)
        return 1

    if not os.path.exists(args.evaluation_file):
        logger.error("Evaluation file not found | path=%s", args.evaluation_file)
        return 1

    # YAML config (or defaults). The returned object is a populated
    # ``Config`` dataclass — see ``fhe_evolve.config``.
    config = load_config(args.config)
    logger.info("Loaded configuration | config_path=%s log_level=%s", args.config, config.log_level)

    # Apply CLI overrides for the LLM endpoint / model names. We only
    # call ``rebuild_models`` if a model name was actually supplied;
    # otherwise the existing model list (from YAML) stands.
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
        # Construct the controller. ``FHEEvolve.__init__`` wires up the
        # database, evaluator, sampler, LLM stack and prepares the
        # output directory.
        fhe_evolve = FHEEvolve(
            initial_program_path=args.initial_program,
            evaluation_file=args.evaluation_file,
            config=config,
            output_dir=args.output,
        )

        # Optional checkpoint resume — restores the program database
        # (population, archive, iteration counter) into ``fhe_evolve``.
        if args.checkpoint:
            if not os.path.exists(args.checkpoint):
                logger.error("Checkpoint directory not found | path=%s", args.checkpoint)
                return 1
            logger.info("Loading checkpoint | path=%s", args.checkpoint)
            fhe_evolve.database.load(args.checkpoint)
            logger.info("Checkpoint loaded | iteration=%d", fhe_evolve.database.last_iteration)

        # ``--log-level`` overrides any level set by the config file
        # (config takes effect via ``ensure_console_logging`` defaults
        # earlier; here we bump the root logger explicitly).
        if args.log_level:
            logging.getLogger().setLevel(getattr(logging, args.log_level))
            logger.info("Applied CLI log level override | level=%s", args.log_level)

        # The actual evolution loop. Awaits until the loop has run
        # through ``iterations`` (or the configured stopping criterion).
        best_program = await fhe_evolve.run(
            iterations=args.iterations,
            checkpoint_path=args.checkpoint,
        )
        logger.info(
            "Evolution run finished | best_program_id=%s output_dir=%s",
            best_program.id if best_program else None,
            fhe_evolve.output_dir,
        )

        # Identify the most recent checkpoint so the user can resume the
        # run later. Checkpoints are named like ``checkpoint_<n>``; we
        # pick the one with the highest trailing integer.
        checkpoint_dir = os.path.join(fhe_evolve.output_dir, "checkpoints")
        latest_checkpoint = None
        if os.path.exists(checkpoint_dir):
            checkpoints = [
                os.path.join(checkpoint_dir, d)
                for d in os.listdir(checkpoint_dir)
                if os.path.isdir(os.path.join(checkpoint_dir, d))
            ]
            if checkpoints:
                # Sort by trailing integer (after the final "_"); items
                # without a trailing "_<int>" sort as 0 to be safe.
                latest_checkpoint = sorted(
                    checkpoints, key=lambda x: int(x.split("_")[-1]) if "_" in x else 0
                )[-1]

        # Friendly stdout summary for the operator. ``print`` rather than
        # ``logger`` so it always shows even if logging is muted.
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
        # Top-level catch so we always exit with a clean code rather
        # than dumping a traceback to the user.
        logger.exception("CLI execution failed: %s", e)
        return 1


def main() -> int:
    """Synchronous entry point — wraps :func:`main_async` for ``asyncio``.

    Returns:
        Process exit code from :func:`main_async`.

    Called by:
        - The ``fhe-evolve`` console script (see ``pyproject.toml``).
        - The ``__main__`` block at the bottom of this file.
    """
    return asyncio.run(main_async())


if __name__ == "__main__":
    # When invoked as ``python -m fhe_evolve.cli`` (or directly), exit
    # with the code returned by ``main`` so shell pipelines see success
    # vs. failure correctly.
    sys.exit(main())
