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

    _HAVE_YAML = True
except ImportError:  # pragma: no cover - yaml is a hard dep of the project
    _HAVE_YAML = False


_FRONTMATTER_RE = re.compile(
    r"\A---\s*\n(?P<front>.*?)\n---\s*\n?(?P<body>.*)\Z",
    re.DOTALL,
)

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
    """

    keywords: List[str] = field(default_factory=list)
    regex: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {"keywords": list(self.keywords), "regex": [dict(r) for r in self.regex]}

    @classmethod
    def from_raw(cls, raw: Any) -> "PatternDetection":
        if raw is None:
            return cls()
        if not isinstance(raw, dict):
            return cls()
        keywords = list(raw.get("keywords") or [])
        regex_raw = raw.get("regex") or []
        regex_out: List[Dict[str, Any]] = []
        for entry in regex_raw:
            if isinstance(entry, str):
                regex_out.append({"pattern": entry, "weight": 1.0})
            elif isinstance(entry, dict) and "pattern" in entry:
                regex_out.append(
                    {
                        "pattern": str(entry["pattern"]),
                        "description": str(entry.get("description", "")),
                        "weight": float(entry.get("weight", 1.0)),
                    }
                )
        return cls(keywords=[str(k) for k in keywords], regex=regex_out)


@dataclass
class Pattern:
    """A reusable structural optimisation recorded in the KB.

    The ``source_path`` field is filled by :class:`PatternKB` when loading;
    it is ``None`` for patterns constructed in-memory (e.g. fresh extractions
    that have not yet been saved).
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
        """Produce the dict that will be serialised as YAML frontmatter."""
        d: Dict[str, Any] = {
            "pattern_name": self.pattern_name,
            "description": self.description,
            "detection": self.detection.to_dict(),
            "example_benchmark": self.example_benchmark,
            "applies_when": self.applies_when,
            "does_not_apply_when": self.does_not_apply_when,
            "tags": list(self.tags),
        }
        if self.example_score is not None:
            d["example_score"] = float(self.example_score)
        return d

    def to_markdown(self) -> str:
        """Serialise this pattern as its canonical ``.md`` representation."""
        front = self.to_frontmatter_dict()
        if _HAVE_YAML:
            front_yaml = yaml.safe_dump(front, sort_keys=False).strip()
        else:  # pragma: no cover
            front_yaml = _minimal_yaml_dump(front).strip()
        body_lines = [
            "## Optimal structure template",
            "",
            "```veclang",
            self.optimal_structure_template.rstrip(),
            "```",
        ]
        if self.description:
            body_lines += ["", "## Description", "", self.description.strip()]
        return f"---\n{front_yaml}\n---\n\n" + "\n".join(body_lines) + "\n"


def _minimal_yaml_parse(text: str) -> Dict[str, Any]:  # pragma: no cover
    """Extremely small YAML parser used only when PyYAML is missing. Handles
    flat ``key: value`` lines, nested one-level dicts, and ``- item`` lists.
    Intentionally does NOT support anchors, block-scalars or flow-style.
    """
    result: Dict[str, Any] = {}
    stack: List[Any] = [result]
    indents: List[int] = [0]
    for raw_line in text.splitlines():
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        line = raw_line.strip()
        while indents and indent < indents[-1]:
            stack.pop()
            indents.pop()
        parent = stack[-1]
        if line.startswith("- "):
            value = line[2:].strip()
            if not isinstance(parent, list):
                return result
            parent.append(value)
            continue
        if ":" in line:
            key, _, value = line.partition(":")
            key = key.strip()
            value = value.strip()
            if value == "":
                child: Any = {}
                parent[key] = child
                stack.append(child)
                indents.append(indent + 2)
            elif value == "[]":
                parent[key] = []
            else:
                parent[key] = value.strip("'\"")
    return result


def _minimal_yaml_dump(data: Dict[str, Any], indent: int = 0) -> str:  # pragma: no cover
    lines: List[str] = []
    pad = " " * indent
    for key, value in data.items():
        if isinstance(value, dict):
            lines.append(f"{pad}{key}:")
            lines.append(_minimal_yaml_dump(value, indent + 2))
        elif isinstance(value, list):
            if not value:
                lines.append(f"{pad}{key}: []")
            else:
                lines.append(f"{pad}{key}:")
                for item in value:
                    if isinstance(item, dict):
                        first = True
                        for k, v in item.items():
                            if first:
                                lines.append(f"{pad}- {k}: {v}")
                                first = False
                            else:
                                lines.append(f"{pad}  {k}: {v}")
                    else:
                        lines.append(f"{pad}- {item}")
        else:
            lines.append(f"{pad}{key}: {value}")
    return "\n".join(lines)


def load_pattern_file(path: Path) -> Optional[Pattern]:
    """Load a single ``.md`` pattern file. Returns ``None`` on malformed input.

    Malformed files are LOGGED but do NOT crash the KB — this keeps the search
    loop robust even if a stray extraction file has bad YAML.
    """
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        logger.warning("Pattern file unreadable | path=%s err=%s", path, exc)
        return None

    match = _FRONTMATTER_RE.match(text)
    if not match:
        logger.warning("Pattern file missing frontmatter | path=%s", path)
        return None

    front_text = match.group("front")
    body = match.group("body") or ""

    if _HAVE_YAML:
        try:
            front = yaml.safe_load(front_text) or {}
        except Exception as exc:
            logger.warning("Pattern frontmatter YAML error | path=%s err=%s", path, exc)
            return None
    else:  # pragma: no cover
        front = _minimal_yaml_parse(front_text)

    if not isinstance(front, dict):
        logger.warning("Pattern frontmatter is not a mapping | path=%s", path)
        return None

    pattern_name = str(front.get("pattern_name") or "").strip()
    if not pattern_name:
        # Fall back to file stem so extractions written without a name still
        # load (important for the extraction review workflow).
        pattern_name = Path(path).stem

    template = ""
    body_match = None
    for m in _TEMPLATE_FENCE_RE.finditer(body):
        # Prefer the fence inside the "Optimal structure template" section if
        # present; otherwise take the first fence.
        before = body[: m.start()]
        if "Optimal structure template" in before or body_match is None:
            body_match = m
    if body_match:
        template = body_match.group("code").strip()

    example_score_raw = front.get("example_score")
    try:
        example_score = float(example_score_raw) if example_score_raw is not None else None
    except (TypeError, ValueError):
        example_score = None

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
    """

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.patterns_dir = self.root / "patterns"
        self.extractions_dir = self.root / "extractions"
        self.index_path = self.root / "index.json"
        self._patterns: Dict[str, Pattern] = {}
        self.load()

    # ------------------------------------------------------------------

    def load(self) -> None:
        """Reload all curated patterns from disk. Safe to call repeatedly."""
        self._patterns.clear()
        if not self.patterns_dir.exists():
            logger.info("Pattern KB has no patterns/ dir | root=%s", self.root)
            return
        for md in sorted(self.patterns_dir.glob("*.md")):
            pattern = load_pattern_file(md)
            if pattern is None:
                continue
            if pattern.pattern_name in self._patterns:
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
        return not self._patterns

    def all_patterns(self) -> List[Pattern]:
        return list(self._patterns.values())

    def get(self, pattern_name: str) -> Optional[Pattern]:
        return self._patterns.get(pattern_name)

    def __len__(self) -> int:
        return len(self._patterns)

    def __contains__(self, name: str) -> bool:
        return name in self._patterns

    # ------------------------------------------------------------------

    def save_extraction(self, pattern: Pattern) -> Path:
        """Persist a freshly-extracted pattern to ``extractions/``.

        The file name combines the pattern name with a short UUID suffix so
        multiple extraction attempts on the same pattern do not overwrite
        each other. Returns the path written.
        """
        self.extractions_dir.mkdir(parents=True, exist_ok=True)
        safe_name = re.sub(r"[^a-zA-Z0-9_\-]+", "_", pattern.pattern_name) or "pattern"
        suffix = uuid.uuid4().hex[:8]
        path = self.extractions_dir / f"{safe_name}__{suffix}.md"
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
        """
        self.root.mkdir(parents=True, exist_ok=True)
        index: Dict[str, Any] = {}
        for name, pat in self._patterns.items():
            index[name] = {
                "source_path": pat.source_path,
                "tags": list(pat.tags),
                "example_benchmark": pat.example_benchmark,
                "example_score": pat.example_score,
                "description": pat.description[:200],
            }
        self.index_path.write_text(
            json.dumps(index, indent=2, sort_keys=True), encoding="utf-8"
        )
        logger.info("Pattern KB index rebuilt | path=%s size=%d", self.index_path, len(index))
        return self.index_path
