"""Startup benchmark describer.

Run once at controller startup. Reads the reference ``.vec`` file,
asks an LLM to describe what the benchmark is computing in plain
prose + structural call-outs, and writes the result to
``fhe_memory/skills/benchmarks/{benchmark_name}/SKILL.md``.

Re-running the controller is idempotent: if the benchmark skill
already exists, the describer is a no-op (skills persist across
runs). To force a refresh, set ``cfg.reset_benchmark_skill = True``
or pass ``--reset-benchmark-skill`` from the CLI (the latter sets the
config flag).

Failure mode
============
On timeout, missing API key, or any exception the describer logs and
returns silently. Evolution continues without a benchmark skill —
``context_provider`` will simply omit the ``### Benchmark`` section.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Optional

from fhe_evolve.skill_memory.config import SkillMemoryConfig
from fhe_evolve.skill_memory.models import SkillType
from fhe_evolve.skill_memory.skill_writer import (
    benchmark_skill_path,
    create_skill,
)

logger = logging.getLogger(__name__)


_SYSTEM_PROMPT = """\
You are a benchmark analyst for an FHE-VecLang optimiser. You are
given the reference VecLang expression of a single benchmark. Produce
a structured Markdown description that the mutation LLM will read
every iteration as domain context.

Required sections (in this order):
- ## What this benchmark computes — 2–4 sentences in plain language
  describing the mathematical operation (e.g. "2-D box blur", "matrix-
  vector product", "Horner-evaluated polynomial").
- ## Structural call-outs — bullet list naming the dominant ops,
  approximate arithmetic depth, and any clear vectorisable patterns
  (e.g. "long chains of additions", "multiplications dominate cost").
- ## Optimisation hints — bullet list of high-yield directions
  (e.g. "fold + chains into VecAddRot reductions", "pre-vectorise
  shared subexpressions").

Keep the whole document under 250 words. Do not invent operations
that are not in the input. Do not include the input expression
verbatim.
"""


def _user_prompt(initial_program_code: str) -> str:
    return (
        "Reference VecLang expression:\n"
        "```\n"
        f"{initial_program_code[:6000]}\n"
        "```\n"
        "Produce the Markdown description as specified."
    )


async def _describe_async(
    cfg: SkillMemoryConfig,
    initial_program_code: str,
) -> Optional[str]:
    """Single LLM call → markdown body string, or ``None`` on failure."""
    try:
        from pydantic_ai import Agent
        from pydantic_ai.models.openai import OpenAIChatModel
        from pydantic_ai.providers.openai import OpenAIProvider

        # Describer-specific model override; falls back to ``cfg.model``
        # when unset. The describer fires once per benchmark and emits
        # the retrieval key every later skill lookup uses, so quality
        # here is foundational — Opus-tier recommended.
        model_id = cfg.describer_model or cfg.model
        provider = OpenAIProvider(
            base_url=cfg.api_base,
            api_key=cfg.api_key,
        )
        model = OpenAIChatModel(model_id, provider=provider)
        # Plain-text output (no structured schema) — the body of a
        # SKILL.md is unstructured Markdown by design.
        agent = Agent(model, system_prompt=_SYSTEM_PROMPT)
        run = agent.run(_user_prompt(initial_program_code))
        result = await asyncio.wait_for(run, timeout=cfg.timeout)
    except asyncio.TimeoutError:
        logger.info("benchmark_describer: timeout after %.1fs", cfg.timeout)
        return None
    except Exception as exc:  # noqa: BLE001
        logger.info("benchmark_describer: agent failed %r", exc)
        return None

    body = getattr(result, "output", None)
    if not isinstance(body, str) or not body.strip():
        logger.info("benchmark_describer: empty output")
        return None
    return body.strip() + "\n"


def describe_benchmark_at_startup(
    cfg: SkillMemoryConfig,
    *,
    benchmark_name: str,
    initial_program_code: str,
) -> Optional[Path]:
    """Synchronous startup hook — runs the async describer once.

    Behaviour matrix:

    * ``cfg.enabled == False`` → no-op, returns ``None``.
    * Existing benchmark skill + ``reset_benchmark_skill == False``
      → log "skipping describer" and return the existing path.
    * Existing skill + ``reset_benchmark_skill == True`` → call the
      LLM and overwrite the SKILL.md.
    * No existing skill → call the LLM, write the SKILL.md.

    Args:
        cfg: Subsystem config.
        benchmark_name: Stem of the initial program path
            (``Path(initial_program_path).stem``).
        initial_program_code: Full text of the reference ``.vec``
            file.

    Returns:
        The path to the (possibly newly created) SKILL.md, or
        ``None`` when the call was skipped or the LLM failed.
    """
    if not cfg.enabled:
        return None
    if not benchmark_name:
        return None

    target = benchmark_skill_path(cfg.skills_dir, benchmark_name)
    if target.exists() and not cfg.reset_benchmark_skill:
        # Validate the existing file before deciding to skip. A prior
        # describer crash (or a partial manual edit that bypassed the
        # atomic-rename guard) could have left a SKILL.md without a
        # valid YAML frontmatter on disk; if we trust ``.exists()``
        # alone we'd skip the LLM call AND inject a malformed file
        # into the loader's index, polluting every subsequent prompt.
        # Re-parse defensively and treat a parse failure as
        # "regenerate" rather than "skip".
        from fhe_evolve.skill_memory.models import SkillType as _SkillType
        from fhe_evolve.skill_memory.skill_loader import _parse_file as _parse

        try:
            parsed = _parse(target, _SkillType.BENCHMARK)
        except Exception:
            parsed = None
        if parsed is not None:
            logger.info(
                "benchmark_describer: %s already exists; skipping describer",
                target,
            )
            return target
        logger.warning(
            "benchmark_describer: existing %s is malformed; regenerating",
            target,
        )

    # ``FHEEvolve.__init__`` is reached from inside ``cli.main_async`` —
    # the calling thread already owns a running event loop, so a naive
    # ``asyncio.run`` would crash with "cannot be called from a running
    # event loop". Mirror :mod:`context_provider`'s pattern: fast path
    # when no loop is running, thread-with-fresh-loop fallback otherwise.
    def _build_coro():
        return _describe_async(cfg, initial_program_code)

    try:
        asyncio.get_running_loop()
        running_in_loop = True
    except RuntimeError:
        running_in_loop = False

    if not running_in_loop:
        body = asyncio.run(_build_coro())
    else:
        import threading

        result_holder: dict = {"value": None}

        def _runner() -> None:
            loop = asyncio.new_event_loop()
            try:
                asyncio.set_event_loop(loop)
                result_holder["value"] = loop.run_until_complete(_build_coro())
            except Exception as exc:  # noqa: BLE001
                logger.info(
                    "benchmark_describer: thread runner failed %r", exc,
                )
                result_holder["value"] = None
            finally:
                try:
                    loop.close()
                except Exception:  # noqa: BLE001
                    pass

        t = threading.Thread(
            target=_runner, name="benchmark-describer", daemon=True,
        )
        t.start()
        t.join(timeout=max(1.0, cfg.timeout * 2 + 5.0))
        if t.is_alive():
            logger.warning(
                "benchmark_describer: thread runner exceeded timeout",
            )
            body = None
        else:
            body = result_holder["value"]

    if body is None:
        return None

    description = (
        f"LLM-generated description of the {benchmark_name} benchmark"
    )
    # Allow overwrite either when the user opted in via the config
    # flag OR when we already detected a malformed file above and
    # decided to regenerate. The second case is invisible to the
    # caller — ``target.exists() == True`` and parsing failed, so
    # ``overwrite=True`` is the only path that does not raise
    # ``FileExistsError``.
    overwrite_existing = cfg.reset_benchmark_skill or target.exists()
    return create_skill(
        cfg.skills_dir,
        SkillType.BENCHMARK,
        benchmark_name,
        description,
        body,
        benchmarks=[benchmark_name],
        author="benchmark_describer",
        overwrite=overwrite_existing,
    )
