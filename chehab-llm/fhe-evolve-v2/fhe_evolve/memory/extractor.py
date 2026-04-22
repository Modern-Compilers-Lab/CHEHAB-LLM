"""
Pattern extraction engine for FHE-Evolve Phase 3.

When a mutation produces a program whose ``combined_score`` crosses a threshold
(default 85) *or* settles into a previously-unseen feature cell, the
:class:`PatternExtractor` asks an LLM to describe the reusable structural
optimisation that made the program good. The response is parsed into a
:class:`Pattern` and saved under ``pattern_memory/extractions/`` — it does NOT
flow into the live KB until a human reviews and promotes it to
``pattern_memory/patterns/``.

Design mirrors the Phase 2 stagnation engine:

- Async-first with a sync wrapper for the process-parallel controller.
- Strict rate limit per window to bound LLM cost.
- Silent on API errors (returns ``None`` — failures never stop the search).
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from fhe_evolve.memory.kb import Pattern, PatternDetection

logger = logging.getLogger(__name__)


@dataclass
class PatternExtractorConfig:
    """Configuration for :class:`PatternExtractor`."""

    enabled: bool = False
    timeout: float = 45.0
    max_tokens: int = 1200
    # Gate: only extract when combined_score crosses this.
    min_score_for_extraction: float = 85.0
    # Rate-limit: at most this many extractions per meta_pattern_window iters.
    max_extractions_per_window: int = 3
    # Max chars of program code to include (very long exprs are summarised).
    max_code_chars: int = 6000


_SYSTEM_PROMPT = """\
You are an FHE optimisation analyst cataloguing reusable structural patterns \
from successful VecLang expressions. A pattern is a generalisation of a \
concrete optimisation — it should describe the STRUCTURE that made the program \
good, not the specific benchmark it ran on.

VecLang cost model:
- Ciphertext-ciphertext multiplication (VecMul, *): cost 200.
- Rotation (<<, VecAddRot, VecMinusRot, VecMulRot): cost 150.
- Multiplication by a constant: cost 15.
- Addition (VecAdd, +): cost 1.

You will be shown one high-scoring program plus its metrics and the benchmark \
name. Reply with YAML frontmatter *only*, no prose, no code fences:

pattern_name: <lowercase_snake_case_name>
description: |
  <2-3 sentences on what structural optimisation this pattern captures>
detection:
  keywords:
    - <substring that would appear in an input expression this pattern applies to>
    - ...
  regex:
    - pattern: <regex matching a key syntactic signature>
      description: <what the regex detects>
      weight: <float, default 1.0>
example_benchmark: <the benchmark name given to you>
example_score: <the combined_score given to you, as a number>
applies_when: |
  <one or two sentences on the INPUT-expression shape this pattern applies to>
does_not_apply_when: |
  <one or two sentences on cases where the pattern should NOT fire>
tags:
  - <tag>
  - ...

Follow the schema EXACTLY. If you cannot confidently name a reusable pattern, \
return pattern_name: none and fill every other field with a short "n/a" string.\
"""


def _truncate(code: str, max_chars: int) -> str:
    if len(code) <= max_chars:
        return code
    half = max_chars // 2 - 20
    return code[:half] + f"\n... ({len(code) - max_chars} chars elided) ...\n" + code[-half:]


def _build_extraction_user_prompt(
    code: str,
    metrics: Dict[str, Any],
    benchmark: str,
    max_code_chars: int,
) -> str:
    """Assemble the extraction prompt around one successful program."""
    fields = [
        f"combined_score={metrics.get('combined_score', '?')}",
        f"mul_depth={metrics.get('raw_mul_depth', '?')}",
        f"weighted_cost={metrics.get('raw_weighted_cost', '?')}",
        f"rotations={metrics.get('raw_rotation_count', '?')}",
        f"total_ops={metrics.get('raw_total_ops', '?')}",
    ]
    ops = metrics.get("operation_counts") or {}
    if ops:
        ops_summary = ", ".join(
            f"{k}={v}" for k, v in sorted(ops.items(), key=lambda kv: -abs(kv[1]))[:8]
        )
    else:
        ops_summary = "(none)"

    return (
        f"## Benchmark\n{benchmark or '(unknown)'}\n\n"
        f"## Metrics\n- {'; '.join(fields)}\n- operation_counts: {ops_summary}\n\n"
        f"## Program\n```veclang\n{_truncate(code, max_code_chars)}\n```\n\n"
        "Now respond with the pattern YAML (frontmatter body only, no ``` fences)."
    )


def _parse_extraction_response(response: str, fallback_benchmark: str) -> Optional[Pattern]:
    """Parse the LLM's YAML response into a :class:`Pattern`.

    Accepts both bare YAML and YAML wrapped in Markdown fences (we've seen both
    in the wild). Returns ``None`` when the response is too malformed to
    identify a pattern name.
    """
    if not response or not response.strip():
        return None

    text = response.strip()
    # Strip wrapping fences if the LLM ignored our instruction.
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[-1].strip().startswith("```"):
            text = "\n".join(lines[1:-1])
        else:
            text = "\n".join(lines[1:])
    # Strip "---" frontmatter delimiters if present.
    text = text.strip()
    if text.startswith("---"):
        text = text.lstrip("-").lstrip()
        idx = text.find("\n---")
        if idx > 0:
            text = text[:idx]

    try:
        import yaml  # type: ignore

        parsed = yaml.safe_load(text)
    except Exception as exc:
        logger.warning("Pattern extraction YAML parse failed: %s", exc)
        return None

    if not isinstance(parsed, dict):
        return None

    name = str(parsed.get("pattern_name") or "").strip()
    if not name or name.lower() == "none":
        # Extractor explicitly declined — respect that.
        return None

    example_score_raw = parsed.get("example_score")
    try:
        example_score = float(example_score_raw) if example_score_raw is not None else None
    except (TypeError, ValueError):
        example_score = None

    return Pattern(
        pattern_name=name,
        description=str(parsed.get("description") or "").strip(),
        detection=PatternDetection.from_raw(parsed.get("detection")),
        example_benchmark=str(parsed.get("example_benchmark") or fallback_benchmark).strip(),
        example_score=example_score,
        applies_when=str(parsed.get("applies_when") or "").strip(),
        does_not_apply_when=str(parsed.get("does_not_apply_when") or "").strip(),
        tags=[str(t) for t in (parsed.get("tags") or [])],
    )


class PatternExtractor:
    """Issues LLM pattern-extraction calls on successful programs."""

    def __init__(self, llm_ensemble, config: PatternExtractorConfig) -> None:
        self.llm = llm_ensemble
        self.config = config
        self._extractions_in_window: int = 0
        self._window_start_iteration: int = 0

    def reset_window(self, iteration: int) -> None:
        self._extractions_in_window = 0
        self._window_start_iteration = iteration

    def should_extract(self, combined_score: float) -> bool:
        """Check whether a given program is extraction-eligible right now."""
        if not self.config.enabled:
            return False
        if combined_score < self.config.min_score_for_extraction:
            return False
        if self._extractions_in_window >= self.config.max_extractions_per_window:
            return False
        return True

    async def extract_async(
        self,
        code: str,
        metrics: Dict[str, Any],
        benchmark: str = "",
    ) -> Optional[Pattern]:
        """Fire one extraction call. Returns the parsed pattern or ``None``."""
        if not self.config.enabled:
            return None
        user_prompt = _build_extraction_user_prompt(
            code=code,
            metrics=metrics,
            benchmark=benchmark,
            max_code_chars=self.config.max_code_chars,
        )
        try:
            response = await asyncio.wait_for(
                self.llm.generate_with_context(
                    system_message=_SYSTEM_PROMPT,
                    messages=[{"role": "user", "content": user_prompt}],
                    temperature=0.3,
                    max_tokens=self.config.max_tokens,
                ),
                timeout=self.config.timeout,
            )
        except asyncio.TimeoutError:
            logger.warning(
                "Pattern extraction timed out after %.1fs", self.config.timeout
            )
            return None
        except Exception as exc:
            logger.warning("Pattern extraction LLM call failed: %s", exc)
            return None

        pattern = _parse_extraction_response(response or "", benchmark)
        if pattern is not None:
            self._extractions_in_window += 1
            logger.info(
                "Pattern extracted | name=%s benchmark=%s score=%s",
                pattern.pattern_name, benchmark, pattern.example_score,
            )
        return pattern

    def extract_sync(
        self,
        code: str,
        metrics: Dict[str, Any],
        benchmark: str = "",
    ) -> Optional[Pattern]:
        """Synchronous wrapper; safe to call from inside or outside an event loop."""
        coro = self.extract_async(code=code, metrics=metrics, benchmark=benchmark)
        try:
            asyncio.get_running_loop()
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(asyncio.run, coro)
                return future.result(timeout=self.config.timeout + 5)
        except RuntimeError:
            return asyncio.run(coro)
        except Exception as exc:
            logger.warning("Pattern extraction sync wrapper failed: %s", exc)
            return None
