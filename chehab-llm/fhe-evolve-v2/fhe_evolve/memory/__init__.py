"""Pattern memory / agentic KB for FHE-Evolve (Phase 3).

Cross-benchmark knowledge transfer via a file-based pattern library. A ``Pattern``
captures one reusable structural optimisation (e.g. "2D convolution expressed as
rotated-sum"), including detection heuristics so we can decide which patterns
apply to a given input expression.

Four entry points into the search loop:

1. Pre-search analysis  — ``PatternMatcher`` scores patterns against the
   initial expression; high-scoring templates seed generation-0 programs.
2. Pattern-seeded initial population — templates injected as island members.
3. Mutation-time retrieval — matched patterns included in mutation prompts.
4. Success-triggered extraction — ``PatternExtractor`` proposes new patterns
   from high-scoring programs; they land in ``extractions/`` pending review.

All of this is gated by ``MemoryConfig.enabled`` (default OFF in v2).

Where it fits in the algorithm:
    Optional augmentation layer. When enabled, the controller queries the
    ``PatternKB`` at three points: (a) initial-population seeding, (b)
    every mutation prompt build, (c) post-improvement to harvest new
    patterns. When disabled, the controller skips this entire sub-package
    and behaves as a pure MAP-Elites + LLM loop.

Talks to:
    - ``fhe_evolve.memory.kb``: ``Pattern`` dataclass, ``PatternKB``
      file-backed library, ``load_pattern_file`` JSON loader.
    - ``fhe_evolve.memory.matcher``: scores how well a pattern applies to
      a given input expression.
    - ``fhe_evolve.memory.extractor``: post-hoc "what made this child
      good?" pattern proposer.

Called by:
    - ``fhe_evolve.controller``: orchestrates load / match / extract.
    - ``fhe_evolve.process_parallel``: worker-side pattern access.
    - ``tests/test_pattern_memory.py``: unit / smoke coverage.
"""

# Pattern extraction — runs after a successful child improves the front,
# proposes a JSON pattern entry summarising the structural change, and
# files it under ``extractions/`` for human review (never auto-imported).
from fhe_evolve.memory.extractor import (
    PatternExtractor,
    PatternExtractorConfig,
)
# Pattern KB — the on-disk pattern store. ``Pattern`` is the dataclass,
# ``PatternDetection`` carries detection heuristics, ``PatternKB`` loads /
# queries / saves the pattern collection, and ``load_pattern_file`` is the
# raw JSON loader for a single pattern file.
from fhe_evolve.memory.kb import (
    Pattern,
    PatternDetection,
    PatternKB,
    load_pattern_file,
)
# Pattern matching — given a candidate expression, score each pattern
# in the KB and surface high-scoring ones for prompt injection.
from fhe_evolve.memory.matcher import (
    PatternMatch,
    PatternMatcher,
    score_pattern,
)

# Public surface of ``fhe_evolve.memory``. Sub-module internals (e.g.
# helper regexes, scoring constants) are not exported.
__all__ = [
    "Pattern",
    "PatternDetection",
    "PatternExtractor",
    "PatternExtractorConfig",
    "PatternKB",
    "PatternMatch",
    "PatternMatcher",
    "load_pattern_file",
    "score_pattern",
]
