"""Prompt template loading and rendering helpers for FHE-Evolve.

This module is the *file-system* side of the prompt construction layer. It
exposes :class:`TemplateManager`, a tiny key/value store for two kinds of
artefacts that every LLM call in the system depends on:

1. **Templates** — large multi-line ``str.format``-style strings loaded from
   ``*.txt`` files. Each template corresponds to one logical section that
   :mod:`fhe_evolve.prompt.sampler` later interpolates and concatenates::

       system_message.txt              the system prompt the LLM receives
       evaluator_system_message.txt    system prompt for the LLM-as-judge eval call
       full_rewrite_user.txt           the main user-side mutation prompt skeleton
       evolution_history.txt           wraps previous attempts + top + inspirations
       previous_attempt.txt            one-attempt block inside evolution_history
       top_program.txt                 one top/diverse program block
       inspirations_section.txt        wraps the diverse-approach (inspiration) list
       inspiration_program.txt         one inspiration block
       evaluation.txt                  used by the evaluator subsystem
       break_basin_user.txt            stagnation-escape prompt (no parent shown)
       breakthrough_guidance.txt       guidance fragment after a breakthrough
       guidance_system_message.txt     system prompt for separate guidance-LLM
       guidance_user.txt               user prompt for separate guidance-LLM
       mode_context_exploit.txt        prepended exploit-regime framing
       mode_context_explore.txt        prepended explore-regime framing

2. **Fragments** — short single-line strings stored as a flat dict in
   ``fragments.json``. Fragments carry one-shot phrases (verdict labels,
   inspiration strategy names, error fall-throughs, etc.) and are rendered
   with ``str.format`` so they can interpolate values like
   ``{threshold}`` / ``{metric_name}`` / ``{value:.2f}``.

Cascading override
------------------
Loading is deliberately cascading: defaults first, then a custom directory
overlays them. The ``prompts/defaults/`` directory ships with the package
and provides language-agnostic baseline templates; ``prompts/veclang/``
overrides those with the VecLang-specific phrasing the actual production
loop uses (selected at runtime via ``PromptConfig.template_dir``). Any
template or fragment present in the custom directory replaces the default;
keys present only in the default survive (so a custom directory can be
sparse and just override a few sections).

Authoritative source of truth: the ``.txt`` files in ``prompts/`` are the
*only* runtime source. The Python constants below (``BASE_SYSTEM_TEMPLATE``
et al.) are placeholder strings retained for backward compatibility with
tests that import ``DEFAULT_TEMPLATES`` and check key membership; they are
never read by :class:`TemplateManager`.
"""

import json
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------
# Legacy Python constants (not used at runtime — .txt files are canonical)
# -----------------------------------------------------------------------
# These constants exist *only* so tests that historically imported them
# (e.g. ``from fhe_evolve.prompt.templates import DEFAULT_TEMPLATES``) keep
# working. The strings themselves are deliberately marker placeholders —
# they describe where the real content lives, not the content itself.
# Editing them has no runtime effect; edit the corresponding .txt file
# under ``fhe_evolve/prompts/defaults/`` (or ``prompts/veclang/``) instead.

BASE_SYSTEM_TEMPLATE = "(loaded from prompts/defaults/system_message.txt)"
BASE_EVALUATOR_SYSTEM_TEMPLATE = "(loaded from prompts/defaults/evaluator_system_message.txt)"
FULL_REWRITE_USER_TEMPLATE = "(loaded from prompts/defaults/full_rewrite_user.txt)"
EVOLUTION_HISTORY_TEMPLATE = "(loaded from prompts/defaults/evolution_history.txt)"
PREVIOUS_ATTEMPT_TEMPLATE = "(loaded from prompts/defaults/previous_attempt.txt)"
TOP_PROGRAM_TEMPLATE = "(loaded from prompts/defaults/top_program.txt)"
INSPIRATIONS_SECTION_TEMPLATE = "(loaded from prompts/defaults/inspirations_section.txt)"
INSPIRATION_PROGRAM_TEMPLATE = "(loaded from prompts/defaults/inspiration_program.txt)"
EVALUATION_TEMPLATE = "(loaded from prompts/defaults/evaluation.txt)"

# Kept for backward compatibility with tests that check key membership.
# The values are placeholders (see above); only the *keys* matter — they
# enumerate the canonical template section names the system supports.
DEFAULT_TEMPLATES = {
    "system_message": BASE_SYSTEM_TEMPLATE,
    "evaluator_system_message": BASE_EVALUATOR_SYSTEM_TEMPLATE,
    "full_rewrite_user": FULL_REWRITE_USER_TEMPLATE,
    "evolution_history": EVOLUTION_HISTORY_TEMPLATE,
    "previous_attempt": PREVIOUS_ATTEMPT_TEMPLATE,
    "top_program": TOP_PROGRAM_TEMPLATE,
    "inspirations_section": INSPIRATIONS_SECTION_TEMPLATE,
    "inspiration_program": INSPIRATION_PROGRAM_TEMPLATE,
    "evaluation": EVALUATION_TEMPLATE,
}


class TemplateManager:
    """File-system-backed registry of prompt templates and fragments.

    Loads ``*.txt`` template files plus a single ``fragments.json`` from
    one or two directories on disk (defaults + optional overrides) and
    exposes them by short name. Used as the lookup layer beneath every
    prompt that :class:`fhe_evolve.prompt.sampler.PromptSampler` builds.

    Attributes:
        default_dir: Path to the package-shipped ``prompts/defaults`` dir.
            Always loaded first so its contents form the baseline.
        custom_dir: Optional override directory (typically
            ``prompts/veclang`` for VecLang runs). Loaded *after* the
            defaults so its keys overwrite matching default keys; keys it
            doesn't define fall through to the default.
        templates: ``Dict[str, str]`` — template name (stem of the .txt
            file) to its raw file contents. Values still contain
            ``{placeholder}`` markers — formatting happens at the
            ``PromptSampler`` layer, not here.
        fragments: ``Dict[str, str]`` — short named strings loaded from
            ``fragments.json``. Each value is itself a ``str.format``
            template; :meth:`get_fragment` does the formatting.

    Called by:
        * :class:`fhe_evolve.prompt.sampler.PromptSampler.__init__` —
          builds the manager off ``PromptConfig.template_dir``.
        * :func:`fhe_evolve.process_parallel._init_worker` — the worker
          subprocess re-instantiates a manager for guidance-LLM rendering
          via ``self._guidance_templates = TemplateManager(...)``.
    """

    def __init__(self, custom_template_dir: Optional[str] = None):
        """Build a manager seeded from ``prompts/defaults`` plus an
        optional override directory.

        The constructor is intentionally side-effecty: it eagerly reads
        every ``*.txt`` and the ``fragments.json`` in each directory so
        subsequent ``get_template`` / ``get_fragment`` calls are pure
        in-memory dict lookups. The defaults directory is always loaded;
        a missing custom directory is logged as a warning but is
        non-fatal (callers can still construct a manager with no custom
        dir at all).

        Args:
            custom_template_dir: Filesystem path to an override directory
                (typically supplied via ``PromptConfig.template_dir``).
                Templates and fragments here override the defaults with
                the same name. ``None`` means "defaults only".

        Called by:
            * :meth:`PromptSampler.__init__`
            * worker init in :mod:`fhe_evolve.process_parallel`

        Calls:
            * :meth:`_load_from_directory` (twice if a custom dir exists)
        """
        # Defaults always live next to the package, two parents up from
        # this file (``fhe_evolve/prompt/templates.py`` →
        # ``fhe_evolve/prompts/defaults``). The plural ``prompts`` is
        # intentional and distinct from the ``prompt`` package this
        # module lives in.
        self.default_dir = Path(__file__).parent.parent / "prompts" / "defaults"
        self.custom_dir = Path(custom_template_dir) if custom_template_dir else None

        # Backing stores. They start empty and are populated by the two
        # cascading loads below; either can be empty if the directories
        # are missing or contain no matching files.
        self.templates = {}
        self.fragments = {}

        # 1. Load defaults
        # Always run first so that anything in the custom directory only
        # has to specify *overrides* — keys it doesn't define fall through.
        self._load_from_directory(self.default_dir)

        # 2. Override with custom templates (if provided)
        # The override step is what swaps the language-agnostic defaults
        # for the VecLang-specific phrasing in production. A non-existent
        # custom_dir is a soft failure (warning, not exception) so that
        # tests that pass arbitrary template_dir values don't crash.
        if self.custom_dir:
            if self.custom_dir.exists():
                self._load_from_directory(self.custom_dir)
            else:
                logger.warning("Custom template directory does not exist, using default prompt.")

    def _load_from_directory(self, directory: Path) -> None:
        """Read every ``*.txt`` and ``fragments.json`` under *directory*
        into ``self.templates`` / ``self.fragments`` respectively.

        This is idempotent and additive: calling it twice with the same
        directory is harmless, and calling it with a second directory
        layers that directory's keys on top of whatever's already loaded
        (which is exactly how the defaults → custom cascade works).

        Args:
            directory: Filesystem directory to scan. A non-existent
                directory is silently ignored — this lets the constructor
                blindly call ``_load_from_directory(self.default_dir)``
                in environments where the package was installed without
                its prompts data (rare, but tests do it).

        Returns:
            ``None``. Mutates ``self.templates`` and ``self.fragments``
            in place.

        Called by:
            * :meth:`__init__` (defaults pass + optional custom-dir pass).

        Calls:
            * :meth:`pathlib.Path.glob` to enumerate ``*.txt`` files.
            * :func:`json.load` for ``fragments.json``.
        """
        # Silent skip lets callers chain optional directories without
        # guarding each one — the constructor relies on this.
        if not directory.exists():
            return

        # Each .txt file becomes one template keyed by its stem
        # (filename without the extension), e.g. ``full_rewrite_user.txt``
        # → ``self.templates["full_rewrite_user"]``. The full file is
        # stored verbatim, including trailing whitespace, so any layout
        # quirks in the .txt round-trip into the rendered prompt.
        for txt_file in directory.glob("*.txt"):
            template_name = txt_file.stem
            with open(txt_file, "r") as f:
                self.templates[template_name] = f.read()

        # Fragments are a single JSON dict, deliberately separate from
        # the per-file templates so short reusable phrases stay together
        # and translation/copy-edits touch one file. ``update`` on top of
        # any prior load gives the override semantics.
        fragments_file = directory / "fragments.json"
        if fragments_file.exists():
            with open(fragments_file, "r") as f:
                loaded_fragments = json.load(f)
                self.fragments.update(loaded_fragments)

    def get_template(self, name: str) -> str:
        """Return the raw template string registered under *name*.

        The returned string still contains ``{placeholder}`` markers; it
        is the caller's responsibility (typically
        :class:`PromptSampler`) to ``.format(**values)`` it. Missing
        templates are a *hard* error because every call site assumes the
        canonical section names are defined — failing loud here surfaces
        misconfigured ``template_dir`` overrides immediately.

        Args:
            name: Template stem (e.g. ``"full_rewrite_user"``,
                ``"top_program"``, ``"break_basin_user"``).

        Returns:
            Unformatted template string straight from disk.

        Raises:
            ValueError: If *name* is not present in ``self.templates``
                after both directory passes. Common cause: a custom
                template directory missing the new section that the
                latest sampler version expects.

        Called by:
            * :meth:`PromptSampler.build_prompt` — for
              ``full_rewrite_user`` (or override) and the system message.
            * :meth:`PromptSampler._format_evolution_history` — for
              ``evolution_history``, ``previous_attempt``, ``top_program``.
            * :meth:`PromptSampler._format_inspirations_section` — for
              ``inspirations_section`` and ``inspiration_program``.
            * :meth:`PromptSampler.build_break_basin_prompt` — for
              ``break_basin_user``.
        """
        if name not in self.templates:
            raise ValueError(f"Template '{name}' not found")
        return self.templates[name]

    def get_fragment(self, name: str, **kwargs) -> str:
        """Return a formatted fragment, falling back to a visible marker.

        Unlike :meth:`get_template`, missing fragments do *not* raise.
        Fragments are tiny optional flourishes (verdict labels, region
        descriptions, etc.) and a missing key usually indicates a stale
        ``fragments.json`` rather than a structural error — surfacing a
        ``[Missing fragment: ...]`` marker in the prompt is more useful
        than aborting the entire iteration.

        Args:
            name: Fragment key into ``fragments.json`` (e.g.
                ``"inspiration_type_pareto_front"``,
                ``"code_too_long"``, ``"attempt_unknown_changes"``).
            **kwargs: Values to interpolate into the fragment via
                ``str.format``. Keys must match the placeholders in the
                fragment; e.g. ``"code_too_long"`` expects
                ``threshold=...``, ``"inspiration_metrics_excellent"``
                expects ``metric_name=...`` and ``value=...``.

        Returns:
            The fragment with placeholders filled. On lookup failure
            returns ``"[Missing fragment: <name>]"``; on a
            placeholder/kwargs mismatch returns
            ``"[Fragment formatting error: <key>]"``. Both markers are
            intentionally human-readable so they stand out in a rendered
            prompt during debugging.

        Called by:
            * :meth:`PromptSampler._identify_improvement_areas` — for
              ``no_feature_coordinates``, ``exploring_region``,
              ``code_too_long``, ``no_specific_guidance``.
            * :meth:`PromptSampler._format_evolution_history` — for
              ``attempt_unknown_changes``, ``attempt_mixed_metrics``,
              ``attempt_all_metrics_improved``,
              ``attempt_all_metrics_regressed``,
              ``diverse_programs_title``,
              ``diverse_program_metrics_prefix``.
            * :meth:`PromptSampler._determine_program_type` — for the
              ``inspiration_type_*`` fragments.
            * :meth:`PromptSampler._extract_unique_features` — for
              ``inspiration_changes_prefix``,
              ``inspiration_metrics_excellent``,
              ``inspiration_metrics_alternative``,
              ``inspiration_code_with_concise_line``,
              ``inspiration_code_with_comprehensive_line``,
              ``inspiration_no_features_postfix``.
            * :meth:`PromptSampler._render_artifacts` — for
              ``artifact_title``.
        """
        # Soft failure path: keep the prompt renderable so the iteration
        # can still produce *some* output even if the fragments file is
        # out of date relative to the sampler's call sites.
        if name not in self.fragments:
            return f"[Missing fragment: {name}]"
        try:
            return self.fragments[name].format(**kwargs)
        except KeyError as e:
            # Same philosophy: bad placeholder → visible marker, not crash.
            return f"[Fragment formatting error: {e}]"

    def add_template(self, template_name: str, template: str) -> None:
        """Inject or replace a template at runtime.

        Mostly used by tests and the worker subprocess to splice in
        synthetic templates that aren't on disk (e.g. evaluator-only
        system messages) without touching the file system.

        Args:
            template_name: Key under which the template is registered.
            template: Raw template content (still pre-format).

        Returns:
            ``None``. Mutates ``self.templates`` in place.

        Called by:
            * Tests under ``tests/test_prompt_sampler*.py`` and
              ``tests/test_artifacts*.py`` to override templates inline.
        """
        self.templates[template_name] = template

    def add_fragment(self, fragment_name: str, fragment: str) -> None:
        """Inject or replace a fragment at runtime.

        Symmetric counterpart to :meth:`add_template`, used for the same
        reasons — tests and ad-hoc overrides.

        Args:
            fragment_name: Key into the fragments dict.
            fragment: Fragment string, may contain ``{placeholder}``
                markers that :meth:`get_fragment` will fill in.

        Returns:
            ``None``. Mutates ``self.fragments`` in place.

        Called by:
            * Tests that need to override a single labelled phrase
              without rewriting all of ``fragments.json``.
        """
        self.fragments[fragment_name] = fragment

    def list_templates(self) -> list:
        """Enumerate every template currently registered (sorted).

        Returns:
            Sorted list of template stem names available via
            :meth:`get_template`. Includes both the ``prompts/defaults``
            baseline and any overrides from ``custom_template_dir``.

        Called by:
            * Diagnostic / introspection tools — useful for verifying
              that a custom ``template_dir`` actually exposes every
              section the sampler expects.
        """
        return sorted(self.templates.keys())

    def list_fragments(self) -> list:
        """Enumerate every fragment currently registered (sorted).

        Returns:
            Sorted list of fragment keys available via
            :meth:`get_fragment`. Same union semantics as
            :meth:`list_templates`.

        Called by:
            * Diagnostic / introspection tools.
        """
        return sorted(self.fragments.keys())

    def has_template(self, name: str) -> bool:
        """Return ``True`` iff a template named *name* is registered."""
        return name in self.templates

    def has_fragment(self, name: str) -> bool:
        """Return ``True`` iff a fragment named *name* is registered."""
        return name in self.fragments
