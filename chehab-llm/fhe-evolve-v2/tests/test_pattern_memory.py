"""
Tests for Phase 3 pattern memory / agentic KB.

Covers:
- Pattern / PatternDetection dataclass plumbing.
- PatternKB load/save/rebuild-index + tolerant loader behaviour.
- PatternMatcher scoring semantics + deterministic top-K ordering.
- PatternExtractor response parser + rate-limit gating.
- Seeded catalogue sanity check (all 4 bundled patterns load + have
  non-placeholder metadata fields present).
- format_applicable_patterns prompt-section rendering.
"""

from __future__ import annotations

import textwrap
import unittest
from pathlib import Path
from typing import List

from fhe_evolve.memory import (
    Pattern,
    PatternDetection,
    PatternExtractor,
    PatternExtractorConfig,
    PatternKB,
    PatternMatch,
    PatternMatcher,
    load_pattern_file,
    score_pattern,
)
from fhe_evolve.memory.extractor import _parse_extraction_response
from fhe_evolve.prompt.sampler import format_applicable_patterns

_REPO = Path(__file__).resolve().parent.parent
_SEED_KB_ROOT = _REPO / "pattern_memory"


def _write_pattern(tmpdir: Path, name: str, content: str) -> Path:
    path = tmpdir / "patterns" / f"{name}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(content), encoding="utf-8")
    return path


class TestPatternDetection(unittest.TestCase):
    def test_from_raw_accepts_string_and_dict_regex(self):
        det = PatternDetection.from_raw(
            {
                "keywords": ["<<", "Vec"],
                "regex": [
                    "plain_pattern",
                    {"pattern": "dict_pattern", "weight": 2.0, "description": "d"},
                ],
            }
        )
        self.assertEqual(det.keywords, ["<<", "Vec"])
        self.assertEqual(len(det.regex), 2)
        self.assertEqual(det.regex[0]["pattern"], "plain_pattern")
        self.assertEqual(det.regex[0]["weight"], 1.0)
        self.assertEqual(det.regex[1]["weight"], 2.0)

    def test_from_raw_handles_none_and_non_dict(self):
        self.assertEqual(PatternDetection.from_raw(None).keywords, [])
        self.assertEqual(PatternDetection.from_raw("not_a_dict").keywords, [])


class TestPatternKBLoadSave(unittest.TestCase):
    def test_empty_kb_under_nonexistent_root(self):
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            kb = PatternKB(Path(td) / "does_not_exist")
            self.assertTrue(kb.is_empty())
            self.assertEqual(kb.all_patterns(), [])

    def test_kb_loads_valid_pattern(self):
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_pattern(
                root,
                "sample",
                """\
                ---
                pattern_name: sample_pattern
                description: a simple sample
                detection:
                  keywords: ["<<", "Vec"]
                  regex:
                    - pattern: "\\\\(VecMul"
                      weight: 1.0
                example_benchmark: box_blur_5
                example_score: 92.5
                applies_when: whenever
                does_not_apply_when: never
                tags: [test]
                ---

                ## Optimal structure template

                ```veclang
                (VecAddRot a b 1)
                ```
                """,
            )
            kb = PatternKB(root)
            self.assertEqual(len(kb), 1)
            pat = kb.get("sample_pattern")
            self.assertIsNotNone(pat)
            self.assertEqual(pat.detection.keywords, ["<<", "Vec"])
            self.assertEqual(pat.example_score, 92.5)
            self.assertIn("VecAddRot", pat.optimal_structure_template)

    def test_kb_skips_malformed_file_without_crashing(self):
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "patterns").mkdir()
            (root / "patterns" / "broken.md").write_text(
                "no frontmatter here", encoding="utf-8"
            )
            # Also a valid one to ensure the KB still lists SOMETHING.
            _write_pattern(
                root,
                "ok",
                """\
                ---
                pattern_name: ok
                detection:
                  keywords: ["+"]
                ---

                ```veclang
                (+ a b)
                ```
                """,
            )
            kb = PatternKB(root)
            self.assertEqual(len(kb), 1)
            self.assertIn("ok", kb)

    def test_save_extraction_uses_extractions_dir(self):
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            kb = PatternKB(root)
            pattern = Pattern(
                pattern_name="fresh_extract",
                description="d",
                detection=PatternDetection(keywords=["+"]),
                optimal_structure_template="(+ x y)",
                example_benchmark="b",
                example_score=90.0,
                applies_when="aw",
                does_not_apply_when="dnaw",
                tags=["t"],
            )
            path = kb.save_extraction(pattern)
            self.assertTrue(path.exists())
            self.assertIn("extractions", str(path))
            # Not visible in the curated KB until a human moves it.
            self.assertNotIn("fresh_extract", kb)

    def test_rebuild_index_emits_json_summary(self):
        import json
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_pattern(
                root,
                "ix",
                """\
                ---
                pattern_name: ix
                description: indexable pattern
                tags: [t1, t2]
                detection:
                  keywords: ["+"]
                ---
                ```veclang
                (+ a b)
                ```
                """,
            )
            kb = PatternKB(root)
            kb.rebuild_index()
            data = json.loads((root / "index.json").read_text(encoding="utf-8"))
            self.assertIn("ix", data)
            self.assertEqual(data["ix"]["tags"], ["t1", "t2"])


class TestPatternMatcher(unittest.TestCase):
    def _kb_with_patterns(self, tmpdir: Path, *patterns: Pattern) -> PatternKB:
        pdir = tmpdir / "patterns"
        pdir.mkdir(parents=True, exist_ok=True)
        for p in patterns:
            (pdir / f"{p.pattern_name}.md").write_text(p.to_markdown(), encoding="utf-8")
        return PatternKB(tmpdir)

    def test_empty_detection_yields_zero_score(self):
        pat = Pattern(pattern_name="silent")  # no keywords, no regex
        self.assertEqual(score_pattern("(Vec x)", pat).score, 0.0)

    def test_keyword_only_pattern_can_reach_score_1(self):
        pat = Pattern(
            pattern_name="kw_only",
            detection=PatternDetection(keywords=["Vec", "+"]),
        )
        match = score_pattern("(+ (Vec a) (Vec b))", pat)
        self.assertAlmostEqual(match.score, 1.0, places=6)
        self.assertEqual(match.keyword_hits, 2)

    def test_regex_only_pattern_scores_expected_fraction(self):
        pat = Pattern(
            pattern_name="rx_only",
            detection=PatternDetection(
                regex=[
                    {"pattern": r"\(VecMul", "weight": 1.0},
                    {"pattern": r"\(<<", "weight": 1.0},
                ]
            ),
        )
        # One regex matches, one doesn't -> 0.5 regex rate, full weight.
        match = score_pattern("(VecMul a b)", pat)
        self.assertAlmostEqual(match.score, 0.5, places=6)

    def test_matcher_returns_sorted_top_k_above_threshold(self):
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p1 = Pattern(
                pattern_name="alpha",
                detection=PatternDetection(keywords=["Vec", "+"]),
                optimal_structure_template="(+ a b)",
            )
            p2 = Pattern(
                pattern_name="beta",
                detection=PatternDetection(keywords=["Vec", "<<"]),
                optimal_structure_template="(<< a 1)",
            )
            p3 = Pattern(
                pattern_name="gamma",
                detection=PatternDetection(keywords=["nonexistent_token"]),
                optimal_structure_template="x",
            )
            kb = self._kb_with_patterns(root, p1, p2, p3)
            matcher = PatternMatcher(kb, top_k=2, threshold=0.4)
            matches = matcher.match("(+ (Vec a) (Vec b))")
            names = [m.pattern.pattern_name for m in matches]
            # alpha has 2/2 keywords = 1.0; beta has 1/2 = 0.5; gamma has 0/1 = 0.
            self.assertEqual(names[0], "alpha")
            self.assertIn("beta", names)
            # gamma filtered out by threshold
            self.assertNotIn("gamma", names)

    def test_malformed_regex_is_quiet_not_fatal(self):
        pat = Pattern(
            pattern_name="broken_rx",
            detection=PatternDetection(
                regex=[
                    {"pattern": "[", "weight": 1.0},  # invalid regex
                    {"pattern": r"\(Vec", "weight": 1.0},
                ]
            ),
        )
        match = score_pattern("(Vec a)", pat)
        # Second regex matches; first is skipped.
        self.assertGreater(match.score, 0.0)

    def test_empty_expression_returns_empty_list(self):
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pat = Pattern(
                pattern_name="p",
                detection=PatternDetection(keywords=["x"]),
            )
            kb = self._kb_with_patterns(root, pat)
            self.assertEqual(PatternMatcher(kb).match(""), [])


class TestPatternExtractorParser(unittest.TestCase):
    def test_parse_clean_yaml_response(self):
        resp = textwrap.dedent(
            """\
            pattern_name: horner_polynomial
            description: |
              Polynomial evaluation in Horner form to minimise depth.
            detection:
              keywords:
                - "*"
                - "+"
              regex:
                - pattern: "\\\\(\\\\*\\\\s+\\\\(\\\\*"
                  weight: 1.0
            example_benchmark: lin_reg_3
            example_score: 96.5
            applies_when: polynomials
            does_not_apply_when: multivariate
            tags:
              - polynomial
            """
        )
        pat = _parse_extraction_response(resp, fallback_benchmark="fb")
        self.assertIsNotNone(pat)
        self.assertEqual(pat.pattern_name, "horner_polynomial")
        self.assertEqual(pat.example_score, 96.5)
        self.assertIn("*", pat.detection.keywords)

    def test_parse_wrapped_fences_are_stripped(self):
        resp = textwrap.dedent(
            """\
            ```yaml
            pattern_name: wrapped
            description: d
            detection:
              keywords: ["+"]
            example_benchmark: b
            ```
            """
        )
        pat = _parse_extraction_response(resp, fallback_benchmark="fb")
        self.assertIsNotNone(pat)
        self.assertEqual(pat.pattern_name, "wrapped")

    def test_parse_respects_declined_pattern(self):
        resp = textwrap.dedent(
            """\
            pattern_name: none
            description: n/a
            """
        )
        self.assertIsNone(_parse_extraction_response(resp, "fb"))

    def test_parse_returns_none_for_empty(self):
        self.assertIsNone(_parse_extraction_response("", "fb"))
        self.assertIsNone(_parse_extraction_response("   \n  ", "fb"))

    def test_parse_fallback_benchmark_used_when_missing(self):
        resp = textwrap.dedent(
            """\
            pattern_name: uses_fallback
            description: d
            detection:
              keywords: ["+"]
            """
        )
        pat = _parse_extraction_response(resp, fallback_benchmark="fallback_bench")
        self.assertEqual(pat.example_benchmark, "fallback_bench")


class TestPatternExtractorGating(unittest.TestCase):
    def test_disabled_extractor_never_fires_llm(self):
        class _Nope:
            async def generate_with_context(self, **kwargs):  # pragma: no cover
                raise AssertionError("LLM must not be called when disabled")

        extractor = PatternExtractor(_Nope(), PatternExtractorConfig(enabled=False))
        self.assertFalse(extractor.should_extract(100.0))
        self.assertIsNone(extractor.extract_sync("(+ a b)", {}, "bench"))

    def test_should_extract_respects_threshold(self):
        class _Nope:
            async def generate_with_context(self, **kwargs):  # pragma: no cover
                raise AssertionError()

        # 5% relative MOQD-delta threshold: a 4% gain is below, 5% and above pass.
        cfg = PatternExtractorConfig(
            enabled=True, min_moqd_delta_for_extraction=0.05, max_extractions_per_window=2
        )
        extractor = PatternExtractor(_Nope(), cfg)
        self.assertFalse(extractor.should_extract(0.04))
        self.assertTrue(extractor.should_extract(0.05))
        self.assertTrue(extractor.should_extract(0.20))

    def test_rate_limit_blocks_after_max_extractions(self):
        class _Nope:
            async def generate_with_context(self, **kwargs):  # pragma: no cover
                raise AssertionError()

        cfg = PatternExtractorConfig(
            enabled=True, min_moqd_delta_for_extraction=0.05, max_extractions_per_window=2
        )
        extractor = PatternExtractor(_Nope(), cfg)
        extractor._extractions_in_window = 2
        self.assertFalse(extractor.should_extract(0.30))
        # Reset brings it back.
        extractor.reset_window(iteration=100)
        self.assertTrue(extractor.should_extract(0.30))


class TestSeededKBCatalogue(unittest.TestCase):
    """Sanity check the 4 bundled patterns: they load, have non-trivial
    detection, and expose a non-placeholder optimal_structure_template."""

    def setUp(self):
        if not _SEED_KB_ROOT.exists():
            self.skipTest("seed pattern_memory/ dir not present in this checkout")
        self.kb = PatternKB(_SEED_KB_ROOT)

    def test_expected_patterns_are_loaded(self):
        names = {p.pattern_name for p in self.kb.all_patterns()}
        for expected in {
            "2d_convolution_sum",
            "horner_polynomial",
            "dot_product_irreducible",
            "matrix_multiply_partial_vec",
        }:
            self.assertIn(expected, names)

    def test_every_seed_has_detection_signals(self):
        for pat in self.kb.all_patterns():
            self.assertTrue(
                pat.detection.keywords or pat.detection.regex,
                f"Pattern {pat.pattern_name} has no detection signals",
            )

    def test_every_seed_has_nonempty_template(self):
        for pat in self.kb.all_patterns():
            self.assertTrue(
                pat.optimal_structure_template.strip(),
                f"Pattern {pat.pattern_name} has no optimal_structure_template",
            )


class TestFormatApplicablePatterns(unittest.TestCase):
    def test_empty_matches_returns_empty_string(self):
        self.assertEqual(format_applicable_patterns([]), "")

    def test_renders_all_components(self):
        pat = Pattern(
            pattern_name="demo",
            description="a demo pattern",
            detection=PatternDetection(keywords=["+"]),
            optimal_structure_template="(+ x y)",
            example_benchmark="demo_bench",
            example_score=90.5,
            applies_when="any",
            does_not_apply_when="nothing special",
            tags=["t"],
        )
        match = PatternMatch(pattern=pat, score=0.87, keyword_hits=1, regex_hits=0)
        out = format_applicable_patterns([match])
        self.assertIn("Applicable patterns", out)
        self.assertIn("demo", out)
        self.assertIn("relevance=0.87", out)
        self.assertIn("(+ x y)", out)
        self.assertIn("demo_bench", out)
        self.assertIn("90.50", out)


if __name__ == "__main__":
    unittest.main()
