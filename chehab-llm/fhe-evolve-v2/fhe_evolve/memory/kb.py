"""
Pattern knowledge-base (KB) for FHE-Evolve Phase 3.

Patterns live on disk as self-describing ``.md`` files with a YAML frontmatter
header. The frontmatter holds structured metadata (name, description, detection
signals, applicability conditions) and the markdown body carries free-form
documentation — in particular, the ``## Optimal structure template`` section
whose fenced code block is the VecLang skeleton we try to instantiate.

Example pattern file::

    ---
    pattern_name: 2d_convolution_sum
    description: >-
      2D convolutions on a single input vector collapse to a rotated sum.
    detection:
      keywords: ["<<", "Vec", "+"]
      regex:
        - pattern: "\\\\(<<[^)]+-?\\\\d+\\\\)"
          description: "numeric-shift rotation"
    example_benchmark: box_blur_5
    example_score: 92.78
    applies_when: >-
      Single input convolved with a separable stencil.
    does_not_apply_when: >-
      Multiple independent inputs or non-separable kernels.
    tags: [convolution, rotation_fusion]
    ---
    ## Optimal structure template

    ```veclang
    (VecAddRot {input} {input} {rot})
    ```

    ## Notes

    ...

The directory layout::

    pattern_memory/
    ├── index.json        (auto-maintained summary)
    ├── patterns/         (curated + reviewed)
    └── extractions/      (auto-written, pending manual review)

Curated patterns are loaded on KB init; extractions are kept isolated until a
human promotes them.

What lives in this module:
    - :class:`PatternDetection` — heuristic signals (keyword substrings + regex
      patterns with weights) that the matcher consumes to decide whether a
      pattern is relevant to a given input expression.
    - :class:`Pattern` — the full record (metadata + detection + VecLang
      template + provenance), the unit of storage in the KB.
    - :func:`load_pattern_file` — frontmatter-aware ``.md`` loader, tolerant of
      malformed input (logs and returns ``None`` rather than raising).
    - :class:`PatternKB` — the file-backed library that loads ``patterns/`` on
      construction, exposes lookups, persists fresh extractions to
      ``extractions/``, and rebuilds ``index.json``.
    - Internal YAML fallbacks (:func:`_minimal_yaml_parse` /
      :func:`_minimal_yaml_dump`) so the KB still works in environments without
      PyYAML installed.

When entries are stored:
    - Curated patterns: written by humans (or promoted from extractions) into
      ``patterns/`` and loaded on KB construction.
    - Extractions: written by :class:`fhe_evolve.memory.extractor.PatternExtractor`
      after a successful child program exceeds the MOQD-delta threshold;
      always land in ``extractions/`` and stay isolated until a maintainer
      moves them into ``patterns/``.

Storage mechanism:
    Plain UTF-8 files on disk. No SQLite, no in-memory-only state. The KB
    instance keeps a ``Dict[str, Pattern]`` cache populated at ``load`` time
    so per-pattern lookups are O(1) without re-reading disk.
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


# --- Frontmatter parsing ----------------------------------------------------
#
# We parse YAML frontmatter with PyYAML, but fall back to a minimal hand-rolled
# parser so the KB is usable even in environments where PyYAML is missing
# (CI containers, etc). The minimal parser understands the subset of YAML we
# actually write in seeded patterns — no anchors, no flow-style syntax.
try:
    import yaml  # type: ignore

    # ``_HAVE_YAML`` gates every YAML-touching code path below: the load path
    # falls back to :func:`_minimal_yaml_parse` and the save path falls back
    # to :func:`_minimal_yaml_dump` when PyYAML is not importable.
    _HAVE_YAML = True
except ImportError:  # pragma: no cover - yaml is a hard dep of the project
    _HAVE_YAML = False


# Matches a Markdown file beginning with a YAML frontmatter block delimited
# by ``---`` on its own line. Capture groups:
#   - ``front``: the raw YAML text between the two ``---`` fences.
#   - ``body``:  everything after the closing fence (the markdown body, where
#                the optimal-structure template fence lives).
# ``re.DOTALL`` lets ``.`` span newlines so the lazy ``.*?`` in ``front``
# stops at the FIRST ``\n---``.
_FRONTMATTER_RE = re.compile(
    r"\A---\s*\n(?P<front>.*?)\n---\s*\n?(?P<body>.*)\Z",
    re.DOTALL,
)

# Matches a fenced code block, optionally tagged ``veclang``. Used to extract
# the VecLang skeleton from the markdown body. The capture group ``code`` is
# the inner text (we ``.strip()`` later because fences may be padded with
# blank lines).
_TEMPLATE_FENCE_RE = re.compile(
    r"```(?:veclang)?\s*\n(?P<code>.*?)```",
    re.DOTALL,
)


@dataclass
class PatternDetection:
    """Signals used by :class:`PatternMatcher` to score a pattern against an
    input expression.

    - ``keywords``: case-sensitive substrings to search in the (normalised)
      expression. The fraction of matched keywords becomes one score component.
    - ``regex``: list of ``{"pattern": str, "description": str, "weight": float}``
      dicts. Each compiled regex contributes the ``weight`` (default 1.0) if it
      matches; total divided by ``sum(weights)`` becomes the second component.

    Attributes:
        keywords: Plain substrings (e.g. ``"<<"``, ``"VecAddRot"``, ``"+"``).
            Case-sensitive substring containment is the cheapest possible
            relevance signal; useful for catching obvious operator vocabulary
            shared between the input expression and the pattern.
        regex: A list of compiled-on-the-fly regex entries. Each entry is a
            dict with three keys: ``pattern`` (the regex source), optional
            ``description`` (human-readable explanation, kept for round-trip
            serialisation), and ``weight`` (a float controlling how much the
            regex contributes to the final score; default 1.0).

    Called by:
        - :func:`fhe_evolve.memory.kb.load_pattern_file` (constructs from
          frontmatter via :meth:`from_raw`).
        - :func:`fhe_evolve.memory.extractor._parse_extraction_response`
          (constructs from the LLM-returned YAML).
        - :meth:`Pattern.to_frontmatter_dict` (round-trips through
          :meth:`to_dict` for save).
        - :func:`fhe_evolve.memory.matcher.score_pattern` (reads
          ``keywords`` / ``regex`` to compute the score).
        - ``tests/test_pattern_memory.py``.
    """

    keywords: List[str] = field(default_factory=list)
    regex: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Serialise the detection block back to a plain dict (for YAML dump).

        Returns:
            A dict with ``keywords`` (a fresh list copy) and ``regex`` (a list
            of fresh dict copies of each regex entry). Defensive copies make
            the result safe to mutate without aliasing the dataclass state.

        Called by:
            - :meth:`Pattern.to_frontmatter_dict`.

        Calls:
            - Built-in ``list`` and ``dict`` constructors only.
        """
        return {"keywords": list(self.keywords), "regex": [dict(r) for r in self.regex]}

    @classmethod
    def from_raw(cls, raw: Any) -> "PatternDetection":
        """Coerce a raw mapping (typically parsed YAML) into a
        :class:`PatternDetection`.

        Tolerates several malformed shapes the real wild-data have produced:
        a missing ``detection`` block, a non-dict value, regex entries given
        as bare strings instead of ``{pattern, weight}`` dicts, or numeric
        weights given as strings.

        Args:
            raw: Whatever was found under the ``detection`` key. Accepts
                ``None``, non-dicts (treated as missing), or a dict with
                optional ``keywords`` and ``regex`` lists.

        Returns:
            A :class:`PatternDetection`. Always returns an instance — never
            raises. An empty instance is returned for unparseable inputs.

        Called by:
            - :func:`fhe_evolve.memory.kb.load_pattern_file`.
            - :func:`fhe_evolve.memory.extractor._parse_extraction_response`.
            - ``tests/test_pattern_memory.py::TestPatternDetection``.

        Calls:
            - ``isinstance``, ``str``, ``float`` (input coercion only).
        """
        # Case 1: ``detection:`` was omitted entirely from the YAML.
        if raw is None:
            return cls()
        # Case 2: ``detection:`` was present but wasn't a mapping (e.g. a
        # stray string). Fail soft — treat as "no detection signals".
        if not isinstance(raw, dict):
            return cls()
        # ``or []`` guards against ``keywords:`` being explicitly null.
        keywords = list(raw.get("keywords") or [])
        regex_raw = raw.get("regex") or []
        regex_out: List[Dict[str, Any]] = []
        for entry in regex_raw:
            if isinstance(entry, str):
                # Bare-string regex (no description, default weight 1.0).
                # Permitted shorthand in seeded YAML.
                regex_out.append({"pattern": entry, "weight": 1.0})
            elif isinstance(entry, dict) and "pattern" in entry:
                # Canonical dict shape — coerce all fields to their
                # expected types, since YAML can sometimes return numerics
                # as strings depending on quoting.
                regex_out.append(
                    {
                        "pattern": str(entry["pattern"]),
                        "description": str(entry.get("description", "")),
                        "weight": float(entry.get("weight", 1.0)),
                    }
                )
            # Anything else (list, None, dict missing 'pattern') is silently
            # dropped — we never raise during pattern parsing.
        return cls(keywords=[str(k) for k in keywords], regex=regex_out)


@dataclass
class Pattern:
    """A reusable structural optimisation recorded in the KB.

    The ``source_path`` field is filled by :class:`PatternKB` when loading;
    it is ``None`` for patterns constructed in-memory (e.g. fresh extractions
    that have not yet been saved).

    Attributes:
        pattern_name: Lowercase snake_case identifier; doubles as the unique
            key inside :class:`PatternKB`. Examples: ``"2d_convolution_sum"``,
            ``"horner_polynomial"``, ``"dot_product_irreducible"``.
        description: 1–3 sentence prose summary of the structural insight the
            pattern captures. Surfaced in the LLM mutation prompt and
            truncated to 200 chars in ``index.json``.
        detection: Heuristic signals (keywords + regex) consumed by
            :func:`fhe_evolve.memory.matcher.score_pattern` to rank patterns
            against an input expression.
        optimal_structure_template: VecLang skeleton extracted from the
            ``## Optimal structure template`` fenced code block of the
            markdown body. Free-form: may use ``{placeholders}`` or named
            variables. Empty string when no template fence exists.
        example_benchmark: The benchmark on which the optimisation was first
            observed (e.g. ``"box_blur_5"``, ``"lin_reg_3"``). Provides
            provenance/credibility in the prompt.
        example_score: The MOQD/HV score (or proxy) reached by the original
            program. ``None`` when unknown. Stored as ``float`` for clean
            JSON round-trip.
        applies_when: Prose conditions in which this pattern is a good fit.
            Surfaced to the LLM as a positive guardrail.
        does_not_apply_when: Prose conditions in which the pattern should NOT
            fire. Surfaced to the LLM as a negative guardrail to prevent
            inappropriate template instantiation.
        tags: Free-form tag list (e.g. ``["convolution", "rotation_fusion"]``)
            mirrored verbatim into ``index.json`` for cross-cutting search.
        source_path: Absolute path of the ``.md`` file that produced this
            instance, or ``None`` for patterns constructed purely in memory
            (e.g. just-extracted patterns awaiting :meth:`PatternKB.save_extraction`).

    Called by:
        - :func:`fhe_evolve.memory.kb.load_pattern_file` (constructs from disk).
        - :func:`fhe_evolve.memory.extractor._parse_extraction_response`
          (constructs from LLM YAML).
        - :meth:`PatternKB.load`, :meth:`PatternKB.save_extraction`,
          :meth:`PatternKB.rebuild_index`.
        - :func:`fhe_evolve.memory.matcher.score_pattern` (read-only access).
        - :func:`fhe_evolve.prompt.sampler.format_applicable_patterns`
          (read-only — renders fields into the prompt).
        - ``tests/test_pattern_memory.py``, ``tests/_audit_e2e.py``.
    """

    pattern_name: str
    description: str = ""
    detection: PatternDetection = field(default_factory=PatternDetection)
    optimal_structure_template: str = ""
    example_benchmark: str = ""
    example_score: Optional[float] = None
    applies_when: str = ""
    does_not_apply_when: str = ""
    tags: List[str] = field(default_factory=list)
    source_path: Optional[str] = None

    def to_frontmatter_dict(self) -> Dict[str, Any]:
        """Produce the dict that will be serialised as YAML frontmatter.

        Returns:
            An ordered dict mirroring the YAML key layout of seeded patterns
            (``pattern_name`` first, ``tags`` last). ``example_score`` is
            included only when it is not ``None`` so missing scores stay
            absent from the YAML rather than appearing as ``null``.

        Called by:
            - :meth:`Pattern.to_markdown`.

        Calls:
            - :meth:`PatternDetection.to_dict`.
        """
        d: Dict[str, Any] = {
            "pattern_name": self.pattern_name,
            "description": self.description,
            "detection": self.detection.to_dict(),
            "example_benchmark": self.example_benchmark,
            "applies_when": self.applies_when,
            "does_not_apply_when": self.does_not_apply_when,
            "tags": list(self.tags),
        }
        # Optional field — keep absent rather than serialising ``null``.
        if self.example_score is not None:
            d["example_score"] = float(self.example_score)
        return d

    def to_markdown(self) -> str:
        """Serialise this pattern as its canonical ``.md`` representation.

        Output layout::

            ---
            <YAML frontmatter from to_frontmatter_dict>
            ---

            ## Optimal structure template

            ```veclang
            <optimal_structure_template>
            ```

            ## Description       (only when description is non-empty)

            <description>

        Returns:
            The full file contents as a single ``str`` ending in a newline.
            Round-trip-safe with :func:`load_pattern_file`.

        Called by:
            - :meth:`PatternKB.save_extraction` (writes to ``extractions/``).
            - ``tests/test_pattern_memory.py`` helpers.

        Calls:
            - :meth:`Pattern.to_frontmatter_dict`.
            - ``yaml.safe_dump`` (or :func:`_minimal_yaml_dump` fallback).
        """
        front = self.to_frontmatter_dict()
        if _HAVE_YAML:
            # ``sort_keys=False`` preserves the insertion order from
            # :meth:`to_frontmatter_dict` so seeded files stay diff-friendly.
            front_yaml = yaml.safe_dump(front, sort_keys=False).strip()
        else:  # pragma: no cover
            front_yaml = _minimal_yaml_dump(front).strip()
        # The body ALWAYS contains the optimal-structure fence so the loader
        # can reliably re-extract it. ``.rstrip()`` avoids trailing blank
        # lines inside the fence.
        body_lines = [
            "## Optimal structure template",
            "",
            "```veclang",
            self.optimal_structure_template.rstrip(),
            "```",
        ]
        if self.description:
            # Optional ``## Description`` section — skipped when empty so we
            # don't emit a heading with no content.
            body_lines += ["", "## Description", "", self.description.strip()]
        # Trailing ``\n`` keeps Git happy and matches the seeded files.
        return f"---\n{front_yaml}\n---\n\n" + "\n".join(body_lines) + "\n"


def _minimal_yaml_parse(text: str) -> Dict[str, Any]:  # pragma: no cover
    """Extremely small YAML parser used only when PyYAML is missing. Handles
    flat ``key: value`` lines, nested one-level dicts, and ``- item`` lists.
    Intentionally does NOT support anchors, block-scalars or flow-style.

    Args:
        text: The raw YAML frontmatter text (already stripped of ``---``
            fences).

    Returns:
        A nested dict / list structure mirroring the YAML, or a partially
        populated ``dict`` on parse error. NEVER raises — robustness is the
        whole point of this fallback.

    Called by:
        - :func:`load_pattern_file` (only when ``_HAVE_YAML is False``).

    Calls:
        - Pure built-ins (``str.splitlines``, ``str.lstrip``, ``str.partition``).

    Algorithm:
        Stack-based indent tracker. ``stack[-1]`` is always the container
        that the current line should be appended to / written into. When the
        indent decreases we pop the stack so we re-attach to the correct
        ancestor scope. Block-style dict values (``key:`` with empty value)
        push a new dict; ``- item`` lines append into the current container
        if it is already a list. This is intentionally narrow — we only
        ever round-trip our own seeded YAML through it.
    """
    # ``result`` is always the bottom of the stack, so callers always get
    # the fully-rooted dict back.
    result: Dict[str, Any] = {}
    stack: List[Any] = [result]
    indents: List[int] = [0]
    for raw_line in text.splitlines():
        # Skip blank lines and ``# comment`` lines outright — comments are
        # not part of the data model we serialise.
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        # Count leading spaces (tabs are not supported deliberately).
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        line = raw_line.strip()
        # If indent decreased, unwind the stack until the parent matches the
        # current depth. This is what gives us "nested one-level" support.
        while indents and indent < indents[-1]:
            stack.pop()
            indents.pop()
        parent = stack[-1]
        if line.startswith("- "):
            # List-item line. Strip the ``- `` and append.
            value = line[2:].strip()
            if not isinstance(parent, list):
                # Malformed YAML — the parent isn't a list. Bail out
                # gracefully with whatever we've accumulated so far.
                return result
            parent.append(value)
            continue
        if ":" in line:
            key, _, value = line.partition(":")
            key = key.strip()
            value = value.strip()
            if value == "":
                # ``key:`` with empty value -> a nested mapping starts here.
                # We assume two-space indentation for the child block.
                child: Any = {}
                parent[key] = child
                stack.append(child)
                indents.append(indent + 2)
            elif value == "[]":
                # Explicit empty-list shorthand kept for round-trip parity.
                parent[key] = []
            else:
                # Inline scalar; trim wrapping quotes if any.
                parent[key] = value.strip("'\"")
    return result


def _minimal_yaml_dump(data: Dict[str, Any], indent: int = 0) -> str:  # pragma: no cover
    """Inverse of :func:`_minimal_yaml_parse`. Used only when PyYAML is missing.

    Args:
        data: Nested dict to serialise. May contain ``str``, ``list``, and
            (one-level-deeper) ``dict`` values; lists may contain ``str`` or
            single-key ``dict`` items.
        indent: Recursion-tracked indentation in spaces. Callers normally
            pass ``0``; the function recurses with ``indent + 2``.

    Returns:
        A YAML-flavoured ``str``. Not a general YAML emitter — only the
        subset our seeded patterns use.

    Called by:
        - :meth:`Pattern.to_markdown` (only when ``_HAVE_YAML is False``).

    Calls:
        - Itself (recursion for nested dicts).
    """
    lines: List[str] = []
    pad = " " * indent
    for key, value in data.items():
        if isinstance(value, dict):
            # Header line + recursive body. The recursive call handles
            # padding for the children.
            lines.append(f"{pad}{key}:")
            lines.append(_minimal_yaml_dump(value, indent + 2))
        elif isinstance(value, list):
            if not value:
                # Compact ``key: []`` form for empty lists keeps files small.
                lines.append(f"{pad}{key}: []")
            else:
                lines.append(f"{pad}{key}:")
                for item in value:
                    if isinstance(item, dict):
                        # Render dict items with the FIRST key on the
                        # ``- key: value`` line and subsequent keys
                        # indented under it (YAML block style).
                        first = True
                        for k, v in item.items():
                            if first:
                                lines.append(f"{pad}- {k}: {v}")
                                first = False
                            else:
                                lines.append(f"{pad}  {k}: {v}")
                    else:
                        # Scalar list item.
                        lines.append(f"{pad}- {item}")
        else:
            # Plain scalar (string, number, bool — anything ``str()`` handles).
            lines.append(f"{pad}{key}: {value}")
    return "\n".join(lines)


def load_pattern_file(path: Path) -> Optional[Pattern]:
    """Load a single ``.md`` pattern file. Returns ``None`` on malformed input.

    Malformed files are LOGGED but do NOT crash the KB — this keeps the search
    loop robust even if a stray extraction file has bad YAML.

    Steps:
        1. Read the file as UTF-8. ``OSError`` is logged + returns ``None``.
        2. Match the ``---`` frontmatter fence with :data:`_FRONTMATTER_RE`.
        3. Parse the YAML inside the fence (or use the minimal fallback).
        4. Extract the ``## Optimal structure template`` fenced code block
           from the body, preferring fences placed AFTER that heading.
        5. Coerce ``example_score`` to ``float`` (or ``None`` on TypeError /
           ValueError so non-numeric junk is tolerated).
        6. Return a fully populated :class:`Pattern` with ``source_path`` set.

    Args:
        path: Path to a ``.md`` pattern file. Accepts a ``Path`` or ``str``
            (re-wrapped via ``Path(path)``).

    Returns:
        A :class:`Pattern` on success, or ``None`` when the file is unreadable,
        missing frontmatter, has malformed YAML, or whose YAML root is not a
        mapping.

    Called by:
        - :meth:`PatternKB.load` (loads every ``patterns/*.md`` on init).
        - :mod:`fhe_evolve.memory.__init__` (re-exported as a public symbol).
        - ``tests/test_pattern_memory.py``.

    Calls:
        - :data:`_FRONTMATTER_RE`, :data:`_TEMPLATE_FENCE_RE` regex matchers.
        - ``yaml.safe_load`` or :func:`_minimal_yaml_parse` (fallback).
        - :meth:`PatternDetection.from_raw`.
        - :class:`Pattern` constructor.
    """
    # Step 1: read the file. OS-level failures (permissions, missing file)
    # log a warning and yield ``None`` — the caller filters those out.
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        logger.warning("Pattern file unreadable | path=%s err=%s", path, exc)
        return None

    # Step 2: locate the YAML frontmatter block. Files without one are skipped.
    match = _FRONTMATTER_RE.match(text)
    if not match:
        logger.warning("Pattern file missing frontmatter | path=%s", path)
        return None

    front_text = match.group("front")
    # ``body`` may be empty (``""``) — that's fine, the fence-extraction
    # below simply yields no template.
    body = match.group("body") or ""

    # Step 3: YAML parse. ``or {}`` guards against empty front_text yielding
    # ``None`` from PyYAML.
    if _HAVE_YAML:
        try:
            front = yaml.safe_load(front_text) or {}
        except Exception as exc:
            logger.warning("Pattern frontmatter YAML error | path=%s err=%s", path, exc)
            return None
    else:  # pragma: no cover
        front = _minimal_yaml_parse(front_text)

    # Defensive: PyYAML can return scalars / lists for a frontmatter that
    # isn't a true mapping (e.g. just ``"hello"``). Reject those.
    if not isinstance(front, dict):
        logger.warning("Pattern frontmatter is not a mapping | path=%s", path)
        return None

    pattern_name = str(front.get("pattern_name") or "").strip()
    if not pattern_name:
        # Fall back to file stem so extractions written without a name still
        # load (important for the extraction review workflow).
        pattern_name = Path(path).stem

    # Step 4: hunt for the optimal-structure code fence.
    template = ""
    body_match = None
    for m in _TEMPLATE_FENCE_RE.finditer(body):
        # Prefer the fence inside the "Optimal structure template" section if
        # present; otherwise take the first fence.
        # ``before`` is the body text up to (but not including) the current
        # fence; if the section heading appears before this fence, this fence
        # is "inside" the section.
        before = body[: m.start()]
        if "Optimal structure template" in before or body_match is None:
            body_match = m
    if body_match:
        template = body_match.group("code").strip()

    # Step 5: coerce example_score. Non-numeric strings yield ``None``.
    example_score_raw = front.get("example_score")
    try:
        example_score = float(example_score_raw) if example_score_raw is not None else None
    except (TypeError, ValueError):
        example_score = None

    # Step 6: build the Pattern. Every string field is coerced + stripped to
    # avoid leaking YAML artefacts (trailing newlines from block scalars).
    return Pattern(
        pattern_name=pattern_name,
        description=str(front.get("description") or "").strip(),
        detection=PatternDetection.from_raw(front.get("detection")),
        optimal_structure_template=template,
        example_benchmark=str(front.get("example_benchmark") or "").strip(),
        example_score=example_score,
        applies_when=str(front.get("applies_when") or "").strip(),
        does_not_apply_when=str(front.get("does_not_apply_when") or "").strip(),
        tags=[str(t) for t in (front.get("tags") or [])],
        source_path=str(path),
    )


class PatternKB:
    """File-backed pattern library.

    The KB is rooted at a directory containing:

    - ``patterns/``:    curated patterns (loaded into :attr:`patterns`).
    - ``extractions/``: auto-written patterns pending manual review (NOT loaded).
    - ``index.json``:   auto-maintained summary (name → source path).

    The constructor tolerates a non-existent ``root`` (e.g. first run in a
    fresh checkout): it just reports an empty catalogue. Callers should check
    :meth:`is_empty` if the distinction matters.

    Attributes:
        root: Directory containing ``patterns/``, ``extractions/`` and
            ``index.json``. Need not exist at construction time.
        patterns_dir: ``root / "patterns"`` — curated, loaded on init.
        extractions_dir: ``root / "extractions"`` — auto-written, isolated
            until promoted by a human.
        index_path: ``root / "index.json"`` — compact summary file refreshed
            via :meth:`rebuild_index`.
        _patterns: In-memory cache mapping ``pattern_name -> Pattern`` for
            curated patterns only. Populated by :meth:`load`.

    Called by:
        - :meth:`fhe_evolve.controller.Controller._seed_initial_population_with_patterns`
          (controller.py:549).
        - :meth:`fhe_evolve.process_parallel.ParallelController.__init__`
          (process_parallel.py:960).
        - ``tests/test_pattern_memory.py``, ``tests/_audit_e2e.py``.
    """

    def __init__(self, root: Path) -> None:
        """Initialise the KB and load every curated pattern from disk.

        Args:
            root: Pattern-memory root directory. Does NOT have to exist —
                a missing root yields an empty KB without raising.

        Calls:
            - :meth:`PatternKB.load` (immediately, to populate the cache).
        """
        self.root = Path(root)
        self.patterns_dir = self.root / "patterns"
        self.extractions_dir = self.root / "extractions"
        self.index_path = self.root / "index.json"
        # Insertion-order dict so iteration (and ``rebuild_index``) is stable
        # given the sorted glob below.
        self._patterns: Dict[str, Pattern] = {}
        self.load()

    # ------------------------------------------------------------------

    def load(self) -> None:
        """Reload all curated patterns from disk. Safe to call repeatedly.

        Iteration order is alphabetical via ``sorted(glob)`` so duplicate
        names resolve deterministically (the lexicographically-first file
        wins, subsequent dupes are warned and dropped).

        Returns:
            ``None``. Side effect: rewrites :attr:`_patterns`.

        Called by:
            - :meth:`PatternKB.__init__`.

        Calls:
            - :func:`load_pattern_file`.
        """
        self._patterns.clear()
        if not self.patterns_dir.exists():
            # Fresh-checkout case: report cleanly rather than raising.
            logger.info("Pattern KB has no patterns/ dir | root=%s", self.root)
            return
        for md in sorted(self.patterns_dir.glob("*.md")):
            pattern = load_pattern_file(md)
            if pattern is None:
                # Malformed file — already logged by load_pattern_file.
                continue
            if pattern.pattern_name in self._patterns:
                # Two files claimed the same pattern_name. Keep the first
                # (sorted-glob means it's the lexicographically smaller path)
                # to make the resolution reproducible across runs.
                logger.warning(
                    "Duplicate pattern_name | name=%s existing=%s new=%s (keeping first)",
                    pattern.pattern_name,
                    self._patterns[pattern.pattern_name].source_path,
                    pattern.source_path,
                )
                continue
            self._patterns[pattern.pattern_name] = pattern
        logger.info(
            "Pattern KB loaded | root=%s patterns=%d", self.root, len(self._patterns)
        )

    # ------------------------------------------------------------------

    def is_empty(self) -> bool:
        """``True`` when no curated patterns are loaded.

        Used as a fast-path guard in seeding / matching code: if the KB is
        empty, the entire pattern-memory pipeline can short-circuit.

        Called by:
            - :func:`fhe_evolve.memory.matcher.PatternMatcher.match`.
            - :meth:`fhe_evolve.controller.Controller._seed_initial_population_with_patterns`
              (controller.py:557).
            - ``tests/test_pattern_memory.py``.
        """
        return not self._patterns

    def all_patterns(self) -> List[Pattern]:
        """Return a fresh list of every curated :class:`Pattern`.

        Returns:
            A new list (defensive copy of the internal cache values) so
            callers can sort / filter without mutating KB state.

        Called by:
            - :meth:`fhe_evolve.memory.matcher.PatternMatcher.match`.
            - ``tests/test_pattern_memory.py``.
        """
        return list(self._patterns.values())

    def get(self, pattern_name: str) -> Optional[Pattern]:
        """Look up a single curated pattern by name.

        Args:
            pattern_name: Exact ``pattern_name`` key (case-sensitive).

        Returns:
            The :class:`Pattern` or ``None`` if not present.
        """
        return self._patterns.get(pattern_name)

    def __len__(self) -> int:
        """Number of curated patterns loaded (extractions are not counted)."""
        return len(self._patterns)

    def __contains__(self, name: str) -> bool:
        """``name in kb`` membership test by ``pattern_name`` key."""
        return name in self._patterns

    # ------------------------------------------------------------------

    def save_extraction(self, pattern: Pattern) -> Path:
        """Persist a freshly-extracted pattern to ``extractions/``.

        The file name combines the pattern name with a short UUID suffix so
        multiple extraction attempts on the same pattern do not overwrite
        each other. Returns the path written.

        Critically, the new file lands in ``extractions/`` — NOT
        ``patterns/`` — so it has zero effect on subsequent runs until a
        maintainer reviews and promotes it. ``pattern.source_path`` is also
        updated to reflect the disk location for round-trip consistency.

        Args:
            pattern: A :class:`Pattern` to serialise. Typically returned
                fresh from :func:`fhe_evolve.memory.extractor._parse_extraction_response`.

        Returns:
            The :class:`Path` of the freshly-written ``.md`` file.

        Called by:
            - :class:`fhe_evolve.process_parallel.ParallelController` after
              an extraction succeeds (process_parallel.py:1578).
            - ``tests/test_pattern_memory.py``, ``tests/_audit_e2e.py``.

        Calls:
            - :meth:`Pattern.to_markdown`.
        """
        # Ensure the directory exists. ``parents=True`` matters when the KB
        # root itself is brand-new.
        self.extractions_dir.mkdir(parents=True, exist_ok=True)
        # Sanitise to a filesystem-safe slug. Anything outside
        # [A-Za-z0-9_-] collapses to ``_``. ``or "pattern"`` guards against
        # an entirely-stripped result (e.g. all-Unicode pattern names).
        safe_name = re.sub(r"[^a-zA-Z0-9_\-]+", "_", pattern.pattern_name) or "pattern"
        # 8-char UUID suffix — collision-resistant enough for review queues
        # while keeping filenames human-scannable.
        suffix = uuid.uuid4().hex[:8]
        path = self.extractions_dir / f"{safe_name}__{suffix}.md"
        # Mirror the on-disk location into the in-memory pattern so callers
        # (and downstream tests) see a fully-grounded record.
        pattern.source_path = str(path)
        path.write_text(pattern.to_markdown(), encoding="utf-8")
        logger.info(
            "Pattern extraction saved | path=%s name=%s", path, pattern.pattern_name
        )
        return path

    def rebuild_index(self) -> Path:
        """Write the ``index.json`` summary covering curated patterns.

        The index maps ``pattern_name`` → a compact record with tags,
        example score, and source path. Designed to be cheap to read during
        mutation-time pattern retrieval when a full KB reload is overkill.

        The description is truncated to 200 chars to keep the index small —
        full text is always available by reading the linked ``source_path``.

        Returns:
            The :class:`Path` of ``index.json``.

        Called by:
            - ``tests/test_pattern_memory.py``.
            - Manually invoked by maintainers after promoting an extraction.
        """
        # Make sure the root exists before writing into it.
        self.root.mkdir(parents=True, exist_ok=True)
        index: Dict[str, Any] = {}
        for name, pat in self._patterns.items():
            index[name] = {
                "source_path": pat.source_path,
                "tags": list(pat.tags),
                "example_benchmark": pat.example_benchmark,
                "example_score": pat.example_score,
                # Truncate descriptions in the index to keep it tiny — the
                # full text is one ``read_text`` away if a caller needs it.
                "description": pat.description[:200],
            }
        # ``sort_keys=True`` makes the on-disk index diff-stable across runs.
        self.index_path.write_text(
            json.dumps(index, indent=2, sort_keys=True), encoding="utf-8"
        )
        logger.info("Pattern KB index rebuilt | path=%s size=%d", self.index_path, len(index))
        return self.index_path
