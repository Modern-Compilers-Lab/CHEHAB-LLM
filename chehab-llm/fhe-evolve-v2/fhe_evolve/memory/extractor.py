"""
Pattern extraction engine for FHE-Evolve Phase 3.

When a mutation produces a notable MOQD-score gain (relative HV delta
above ``min_moqd_delta_for_extraction``), the :class:`PatternExtractor`
asks an LLM to describe the reusable structural optimisation that made
the program good. The response is parsed into a :class:`Pattern` and
saved under ``pattern_memory/extractions/`` — it does NOT flow into the
live KB until a human reviews and promotes it to
``pattern_memory/patterns/``.

Design mirrors the Phase 2 stagnation engine:

- Async-first with a sync wrapper for the process-parallel controller.
- Strict rate limit per window to bound LLM cost.
- Silent on API errors (returns ``None`` — failures never stop the search).

Trigger:
    A child program is candidate-extractable when its relative MOQD-score
    gain (``(moqd_after - moqd_before) / |moqd_before|``) exceeds
    :attr:`PatternExtractorConfig.min_moqd_delta_for_extraction` (default
    2%). The parallel controller calls :meth:`PatternExtractor.should_extract`
    to gate the firing, then :meth:`PatternExtractor.extract_sync` to do the
    work. See ``fhe_evolve/process_parallel.py`` around line 1564 for the
    integration point.

Output flow:
    LLM prompt -> YAML response -> :func:`_parse_extraction_response` ->
    :class:`fhe_evolve.memory.kb.Pattern` -> :meth:`PatternKB.save_extraction`
    -> ``pattern_memory/extractions/<safe_name>__<uuid8>.md``.

What lives in this module:
    - :class:`PatternExtractorConfig` — gating + budget knobs.
    - :data:`_SYSTEM_PROMPT` — the verbatim instructions the LLM follows.
    - :func:`_truncate` — keeps program code under a char budget for the
      prompt.
    - :func:`_build_extraction_user_prompt` — assembles the per-call user
      message around metrics + program + benchmark.
    - :func:`_parse_extraction_response` — YAML-with-fence-tolerance parser
      that returns a :class:`Pattern` or ``None``.
    - :class:`PatternExtractor` — orchestrates rate-limit, async LLM call,
      response parsing, and per-window counter bookkeeping.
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
    """Configuration for :class:`PatternExtractor`.

    Attributes:
        enabled: Master switch. ``False`` disables every extraction call —
          :meth:`PatternExtractor.should_extract` and the public
          :meth:`extract_async` / :meth:`extract_sync` short-circuit
          immediately. Default ``False`` so vanilla runs incur no LLM cost.
        timeout: Per-call wall-clock cap in seconds for the LLM extraction
          call. Wraps the ``llm.generate_with_context`` coroutine in
          ``asyncio.wait_for``.
        max_tokens: Forwarded to the LLM ensemble. 1200 tokens is enough
          for the YAML schema (no long prose) plus a safety margin.
        min_moqd_delta_for_extraction: Threshold on the relative MOQD-score
          gain. Extraction fires only when the child's relative gain meets
          or exceeds this. Default 2%.
        max_extractions_per_window: Hard rate-limit. The parallel controller
          calls :meth:`PatternExtractor.reset_window` once per
          ``meta_pattern_window`` iterations; this counter resets at the
          same time. Bounds LLM spend regardless of how many children
          improve the front in a single window.
        max_code_chars: Soft cap on the VecLang program code embedded in
          the user prompt. Long expressions are middle-elided via
          :func:`_truncate` so the head and tail (where the structural
          giveaways usually live) are preserved.
    """

    enabled: bool = False
    timeout: float = 45.0
    max_tokens: int = 1200
    # Gate: extract only when this child's relative MOQD-score gain
    # (``moqd_after - moqd_before`` / ``|moqd_before|``) is at least this.
    # Default 2% — large enough to filter routine refinements, small enough
    # to fire on every meaningful Pareto front improvement.
    min_moqd_delta_for_extraction: float = 0.02
    # Rate-limit: at most this many extractions per meta_pattern_window iters.
    max_extractions_per_window: int = 3
    # Max chars of program code to include (very long exprs are summarised).
    max_code_chars: int = 6000


# System prompt sent verbatim to the LLM on every extraction call. It is a
# strict instructions-only block: it lists the VecLang cost model so the LLM
# knows which moves are expensive (hence which structural rewrites are
# worth cataloguing), then specifies the EXACT YAML schema we expect back.
# Schema mismatch is recovered from in :func:`_parse_extraction_response`,
# but we still ask for a ``pattern_name: none`` opt-out so the LLM can
# decline cleanly when nothing reusable is observed.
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
example_objectives: <"mul_depth=N, weighted_cost=N" using the values given to you>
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
    """Middle-elide a long VecLang program down to ``max_chars``.

    Keeps the first and last halves intact and stitches in a one-line
    ``... (N chars elided) ...`` marker. Preserves head + tail because the
    structural giveaways for FHE optimisations (top-level operator, base
    case, accumulation pattern) often live at one end or the other.

    Args:
        code: The raw VecLang source.
        max_chars: Target maximum length. Shorter inputs are returned
            unchanged.

    Returns:
        ``code`` itself if already short enough; otherwise the head/tail
        join. The ``- 20`` slack on ``half`` reserves room for the elision
        marker so the final string stays close to (but doesn't exceed) the
        target.

    Called by:
        - :func:`_build_extraction_user_prompt`.
    """
    if len(code) <= max_chars:
        return code
    # Reserve ~20 chars of slack for the elision marker formatting.
    half = max_chars // 2 - 20
    return code[:half] + f"\n... ({len(code) - max_chars} chars elided) ...\n" + code[-half:]


def _build_extraction_user_prompt(
    code: str,
    metrics: Dict[str, Any],
    benchmark: str,
    max_code_chars: int,
) -> str:
    """Assemble the extraction prompt around one successful program.

    The user message has three Markdown sections in fixed order:

    - ``## Benchmark`` — context for the LLM ("what task was this solving?").
    - ``## Metrics`` — depth/cost/rotation summary plus a top-8 operation
      histogram, sorted by absolute count descending so dominant ops appear
      first.
    - ``## Program`` — the (possibly truncated) VecLang source in a fenced
      ``veclang`` block.

    A trailing instruction reminds the LLM to emit raw YAML, no fences.

    Args:
        code: The successful child's VecLang code.
        metrics: Dict with at least ``raw_mul_depth``, ``raw_weighted_cost``,
            ``raw_rotation_count``, ``raw_total_ops`` and (optionally)
            ``operation_counts`` (a ``Dict[str, int]``). Missing fields render
            as ``"?"``.
        benchmark: Human-readable benchmark name. Empty string renders as
            ``"(unknown)"``.
        max_code_chars: Char budget for the program block (passed to
            :func:`_truncate`).

    Returns:
        A single ``str`` ready to be sent as the user message in a chat
        completion.

    Called by:
        - :meth:`PatternExtractor.extract_async`.

    Calls:
        - :func:`_truncate`.
    """
    # Headline metrics: short, fixed-order, unit-aware.
    fields = [
        f"mul_depth={metrics.get('raw_mul_depth', '?')}",
        f"weighted_cost={metrics.get('raw_weighted_cost', '?')}",
        f"rotations={metrics.get('raw_rotation_count', '?')}",
        f"total_ops={metrics.get('raw_total_ops', '?')}",
    ]
    # Operation histogram. Cap at the top 8 so the prompt doesn't bloat;
    # sort by absolute value descending so dominant ops surface first
    # regardless of sign (negative counts can appear when ``operation_counts``
    # is a delta vs a baseline).
    ops = metrics.get("operation_counts") or {}
    if ops:
        ops_summary = ", ".join(
            f"{k}={v}" for k, v in sorted(ops.items(), key=lambda kv: -abs(kv[1]))[:8]
        )
    else:
        ops_summary = "(none)"

    # ``\n`` joins keep the markdown literal so the LLM sees clean section
    # headings; the trailing instruction nudges away from common formatting
    # mistakes (extra fences, prose preamble).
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

    Defensive cleanup applied (in order):
        1. Empty / whitespace-only responses -> ``None``.
        2. `````...````` Markdown fences are stripped (sometimes the LLM
           ignores the "no fences" instruction).
        3. Leading ``---`` and a matching trailing ``---`` (frontmatter
           delimiters) are removed so the inner YAML can be parsed standalone.
        4. ``yaml.safe_load`` is invoked. Any exception is logged + becomes
           ``None``.
        5. ``pattern_name`` of ``"none"`` is treated as an explicit decline.
        6. ``example_score`` is coerced to float (``None`` on failure).
        7. ``example_benchmark`` falls back to the supplied
           ``fallback_benchmark`` when the LLM omits it.

    Args:
        response: Raw LLM completion text.
        fallback_benchmark: Used as ``example_benchmark`` when the LLM didn't
            echo back the benchmark name.

    Returns:
        A :class:`Pattern` on success, or ``None`` for empty / unparseable /
        explicitly-declined responses.

    Called by:
        - :meth:`PatternExtractor.extract_async`.
        - ``tests/test_pattern_memory.py::TestPatternExtractorParser``.

    Calls:
        - ``yaml.safe_load`` (lazy-imported here so the module loads even
          without PyYAML — the caller paths still work, only this parser
          is unavailable).
        - :meth:`PatternDetection.from_raw`.
    """
    # Step 1: empty inputs short-circuit.
    if not response or not response.strip():
        return None

    text = response.strip()
    # Step 2: peel off ``````` fences if any. We trust the LLM didn't
    # nest them. The opening fence line is dropped unconditionally; the
    # closing fence is only dropped when actually present so partial
    # responses don't lose their last line.
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[-1].strip().startswith("```"):
            text = "\n".join(lines[1:-1])
        else:
            text = "\n".join(lines[1:])
    # Step 3: strip "---" frontmatter delimiters if present.
    text = text.strip()
    if text.startswith("---"):
        # Drop ALL leading dashes plus any trailing whitespace, then look
        # for the closing "\n---" (whose presence is optional — short
        # responses sometimes omit it).
        text = text.lstrip("-").lstrip()
        idx = text.find("\n---")
        if idx > 0:
            text = text[:idx]

    # Step 4: parse. Lazy yaml import so this module is still importable
    # in YAML-less environments — the caller will simply see ``None``.
    try:
        import yaml  # type: ignore

        parsed = yaml.safe_load(text)
    except Exception as exc:
        logger.warning("Pattern extraction YAML parse failed: %s", exc)
        return None

    if not isinstance(parsed, dict):
        # YAML parsed to a scalar / list — not the schema we asked for.
        return None

    name = str(parsed.get("pattern_name") or "").strip()
    if not name or name.lower() == "none":
        # Extractor explicitly declined — respect that.
        return None

    # Step 6: example_score coercion. Same defensive pattern as
    # :func:`fhe_evolve.memory.kb.load_pattern_file`.
    example_score_raw = parsed.get("example_score")
    try:
        example_score = float(example_score_raw) if example_score_raw is not None else None
    except (TypeError, ValueError):
        example_score = None

    # Build the Pattern. ``optimal_structure_template`` is intentionally left
    # at the dataclass default — the extractor does NOT ask the LLM for a
    # template (those are added during human review when the pattern is
    # promoted from extractions/ to patterns/).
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
    """Issues LLM pattern-extraction calls on successful programs.

    Lifecycle in the search loop:
        1. Constructed by the parallel controller alongside the
           :class:`fhe_evolve.memory.kb.PatternKB`
           (process_parallel.py around line 996).
        2. The controller calls :meth:`should_extract` to gate firing on
           every Pareto-improving child.
        3. On a "yes", :meth:`extract_sync` is invoked; the parsed pattern
           is then handed to :meth:`PatternKB.save_extraction` for disk
           persistence.
        4. Once per ``meta_pattern_window`` iterations the controller calls
           :meth:`reset_window` to refresh the per-window budget counter.

    Attributes:
        llm: The LLM ensemble (must expose ``generate_with_context``). Held
            by reference; this class never mutates the ensemble.
        config: A :class:`PatternExtractorConfig`.
        _extractions_in_window: Counter incremented on every successfully
            parsed pattern; checked by :meth:`should_extract`.
        _window_start_iteration: Iteration index recorded at the last
            :meth:`reset_window` call. Diagnostic only — the counter alone
            does the gating.

    Called by:
        - :class:`fhe_evolve.process_parallel.ParallelController` (created
          at process_parallel.py:996; ``should_extract`` at line 1564,
          ``extract_sync`` at 1566, ``reset_window`` at 1603).
        - ``tests/test_pattern_memory.py``, ``tests/_audit_e2e.py``.
    """

    def __init__(self, llm_ensemble, config: PatternExtractorConfig) -> None:
        """Capture the LLM ensemble and config; zero the per-window counter.

        Args:
            llm_ensemble: An object exposing
                ``async generate_with_context(system_message, messages,
                temperature, max_tokens) -> str``.
            config: A :class:`PatternExtractorConfig`. ``config.enabled=False``
                makes every public method an effective no-op.
        """
        self.llm = llm_ensemble
        self.config = config
        # Per-window state. Updated by :meth:`extract_async` on success and
        # zeroed by :meth:`reset_window`.
        self._extractions_in_window: int = 0
        self._window_start_iteration: int = 0

    def reset_window(self, iteration: int) -> None:
        """Begin a new rate-limit window starting at ``iteration``.

        The parallel controller calls this once per
        ``meta_pattern_window`` iterations so the
        ``max_extractions_per_window`` budget refreshes on a regular cadence.

        Args:
            iteration: The iteration number entering the new window.
                Stored for diagnostics; not used for gating.

        Called by:
            - :class:`fhe_evolve.process_parallel.ParallelController`
              (process_parallel.py:1603).
            - ``tests/test_pattern_memory.py``.
        """
        self._extractions_in_window = 0
        self._window_start_iteration = iteration

    def should_extract(self, moqd_delta: float) -> bool:
        """Check whether a child's MOQD-score gain warrants extraction.

        Three gates, all must pass:
            1. ``config.enabled`` is True.
            2. ``moqd_delta`` ≥ ``config.min_moqd_delta_for_extraction``.
            3. The current per-window counter is below
               ``config.max_extractions_per_window``.

        Args:
            moqd_delta: Relative MOQD-score gain of the child over its
                parent (``(after - before) / |before|``).

        Returns:
            ``True`` only if extraction should fire.

        Called by:
            - :class:`fhe_evolve.process_parallel.ParallelController`
              (process_parallel.py:1564).
            - ``tests/test_pattern_memory.py``, ``tests/_audit_e2e.py``.
        """
        if not self.config.enabled:
            return False
        if moqd_delta < self.config.min_moqd_delta_for_extraction:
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
        """Fire one extraction call. Returns the parsed pattern or ``None``.

        Wraps the LLM call in ``asyncio.wait_for`` for hard timeout
        enforcement. Both timeout and arbitrary exceptions during the
        LLM call are caught and converted to ``None`` so an extraction
        failure NEVER stops the search loop.

        On success, increments the per-window counter so subsequent
        :meth:`should_extract` calls see the new total.

        Args:
            code: VecLang source of the successful child.
            metrics: Metrics dict (see :func:`_build_extraction_user_prompt`
                for the keys it reads).
            benchmark: Benchmark name, surfaced in the prompt and used as a
                fallback when the LLM doesn't echo it back.

        Returns:
            A :class:`Pattern` on success, or ``None`` when the extractor is
            disabled, the LLM times out, the LLM raises, or the response
            can't be parsed.

        Called by:
            - :meth:`PatternExtractor.extract_sync` (the same coroutine is
              wrapped for sync callers).

        Calls:
            - :func:`_build_extraction_user_prompt`.
            - ``llm_ensemble.generate_with_context`` (LLM API call).
            - :func:`_parse_extraction_response`.
        """
        if not self.config.enabled:
            return None
        user_prompt = _build_extraction_user_prompt(
            code=code,
            metrics=metrics,
            benchmark=benchmark,
            max_code_chars=self.config.max_code_chars,
        )
        try:
            # Low temperature: we want disciplined schema output, not creative
            # prose. ``asyncio.wait_for`` enforces the hard timeout.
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
            # Logged but not raised — the search loop never blocks on an
            # extraction failure.
            logger.warning(
                "Pattern extraction timed out after %.1fs", self.config.timeout
            )
            return None
        except Exception as exc:
            # Catch-all: network, auth, schema, anything. Same fail-soft policy.
            logger.warning("Pattern extraction LLM call failed: %s", exc)
            return None

        # ``response or ""`` guards the parser against ``None`` returns from
        # the ensemble.
        pattern = _parse_extraction_response(response or "", benchmark)
        if pattern is not None:
            # Charge this extraction against the per-window budget. Failures
            # (parse error, declined) do NOT charge — the LLM cost is sunk
            # but the budget is reserved for SUCCESSFUL extractions only.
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
        """Synchronous wrapper; safe to call from inside or outside an event loop.

        Detection logic:
            - ``asyncio.get_running_loop()`` raises ``RuntimeError`` when no
              loop is running -> we use ``asyncio.run`` directly (the simple
              case, e.g. unit tests, audit script).
            - When a loop IS running (e.g. inside an async server), running
              ``asyncio.run`` would throw, so we offload to a one-shot
              ``ThreadPoolExecutor`` thread and ``asyncio.run`` inside that
              thread. The future is given ``timeout + 5`` seconds — slightly
              more than the inner LLM timeout so the thread always wins
              the race.

        Args:
            code: VecLang source.
            metrics: Metrics dict (see :meth:`extract_async`).
            benchmark: Benchmark name.

        Returns:
            Same as :meth:`extract_async`. Additional defensive ``None``
            return on any unexpected wrapper-level error.

        Called by:
            - :class:`fhe_evolve.process_parallel.ParallelController`
              (process_parallel.py:1566).
            - ``tests/test_pattern_memory.py``, ``tests/_audit_e2e.py``.

        Calls:
            - :meth:`PatternExtractor.extract_async` (the underlying coroutine).
            - ``asyncio.run`` (directly or via thread pool).
        """
        coro = self.extract_async(code=code, metrics=metrics, benchmark=benchmark)
        try:
            # Probe for a running loop. ``RuntimeError`` here means "no loop"
            # which is the easy path.
            asyncio.get_running_loop()
            import concurrent.futures

            # A loop IS running — bridge across threads to avoid nested-run.
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(asyncio.run, coro)
                # +5s slack so the inner timeout always fires first.
                return future.result(timeout=self.config.timeout + 5)
        except RuntimeError:
            # No running loop — safe to ``asyncio.run`` directly.
            return asyncio.run(coro)
        except Exception as exc:
            # Belt-and-braces: any wrapper-level failure becomes ``None``.
            logger.warning("Pattern extraction sync wrapper failed: %s", exc)
            return None
