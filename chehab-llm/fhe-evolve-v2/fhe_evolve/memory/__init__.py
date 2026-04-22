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
"""

from fhe_evolve.memory.extractor import (
    PatternExtractor,
    PatternExtractorConfig,
)
from fhe_evolve.memory.kb import (
    Pattern,
    PatternDetection,
    PatternKB,
    load_pattern_file,
)
from fhe_evolve.memory.matcher import (
    PatternMatch,
    PatternMatcher,
    score_pattern,
)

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
