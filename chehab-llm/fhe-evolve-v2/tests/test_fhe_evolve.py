"""
Tests for FHE-Evolve core components.

Verifies:
1. Full-expression-only evolution (no diff)
2. No embedding/novelty dependencies
3. Expression validation
4. Hash-based deduplication
"""

import hashlib
import os
import sys
import tempfile
import uuid

import pytest

# Add fhe_evolve to path
sys.path.insert(
    0,
    os.path.join(os.path.dirname(__file__), ".."),
)


# =============================================================================
# Test code_utils (expression utilities)
# =============================================================================
class TestExpressionUtils:
    """Test expression parsing and utility functions."""

    def test_parse_full_expression_from_code_block(self):
        from fhe_evolve.utils.code_utils import parse_full_expression

        response = """Here is the optimized expression:

```veclang
add(mul(x, y), rotate(z, 1))
```
"""
        result = parse_full_expression(response, "veclang")
        assert result is not None
        assert "add(mul(x, y), rotate(z, 1))" in result

    def test_parse_full_expression_raw(self):
        from fhe_evolve.utils.code_utils import parse_full_expression

        response = "add(mul(x, y), rotate(z, 1))"
        result = parse_full_expression(response, "veclang")
        assert result is not None

    def test_parse_full_expression_no_code(self):
        from fhe_evolve.utils.code_utils import parse_full_expression

        response = "I cannot generate any expression."
        result = parse_full_expression(response, "veclang")
        # Should return the raw response or None depending on implementation
        # At minimum, it should not crash
        assert isinstance(result, (str, type(None)))

    def test_parse_full_expression_recovers_raw_veclang_from_prose(self):
        from fhe_evolve.utils.code_utils import parse_full_expression

        response = """1. Analyze the current expression.
2. Reduce rotations.

(Vec (+ in_0_0 in_0_1) (+ in_1_0 in_1_1))
"""
        result = parse_full_expression(response, "veclang")
        assert result == "(Vec (+ in_0_0 in_0_1) (+ in_1_0 in_1_1))"

    def test_parse_full_expression_recovers_veclang_from_code_block_with_extra_text(self):
        from fhe_evolve.utils.code_utils import parse_full_expression

        response = """Here is the rewrite:

```veclang
1. Analyze the current expression.
(Vec (+ in_0_0 in_0_1) (+ in_1_0 in_1_1))
```
"""
        result = parse_full_expression(response, "veclang")
        assert result == "(Vec (+ in_0_0 in_0_1) (+ in_1_0 in_1_1))"

    def test_normalize_expression(self):
        from fhe_evolve.utils.code_utils import normalize_expression

        expr = "  ADD( x,  y )  "
        normalized = normalize_expression(expr)
        assert "add" in normalized
        assert "  " not in normalized  # No double spaces

    def test_expression_hash_deterministic(self):
        from fhe_evolve.utils.code_utils import expression_hash

        expr = "add(mul(x, y), z)"
        h1 = expression_hash(expr)
        h2 = expression_hash(expr)
        assert h1 == h2

    def test_expression_hash_different_for_different_expressions(self):
        from fhe_evolve.utils.code_utils import expression_hash

        h1 = expression_hash("add(x, y)")
        h2 = expression_hash("mul(x, y)")
        assert h1 != h2

    def test_expression_hash_normalizes(self):
        from fhe_evolve.utils.code_utils import expression_hash

        # Same expression with different whitespace should hash the same
        h1 = expression_hash("add( x, y )")
        h2 = expression_hash("add(x,y)")
        # After normalization these should be the same
        assert h1 == h2

    def test_calculate_edit_distance(self):
        from fhe_evolve.utils.code_utils import calculate_edit_distance

        d = calculate_edit_distance("abc", "abc")
        assert d == 0
        d = calculate_edit_distance("abc", "abd")
        assert d == 1
        d = calculate_edit_distance("", "abc")
        assert d == 3


# =============================================================================
# Test expression validator
# =============================================================================
class TestExpressionValidator:
    """Test expression validation logic."""

    def test_default_validator_valid(self):
        from fhe_evolve.expression_validator import default_validate_expression

        ok, msg = default_validate_expression("add(mul(x, y), z)")
        assert ok
        assert msg == ""

    def test_default_validator_empty(self):
        from fhe_evolve.expression_validator import default_validate_expression

        ok, msg = default_validate_expression("")
        assert not ok
        assert "empty" in msg.lower()

    def test_default_validator_unbalanced(self):
        from fhe_evolve.expression_validator import default_validate_expression

        ok, msg = default_validate_expression("add(x, y")
        assert not ok
        assert "balanced" in msg.lower() or "paren" in msg.lower() or "delimiter" in msg.lower()

    def test_load_custom_validator(self):
        from fhe_evolve.expression_validator import load_expression_validator

        # None should return default
        validator = load_expression_validator(None)
        assert callable(validator)
        ok, _ = validator("hello world")
        assert ok  # Default validator is lenient


# =============================================================================
# Test config (no diff, no embedding)
# =============================================================================
class TestConfig:
    """Test that config has no diff or embedding fields."""

    def test_config_no_diff_fields(self):
        from fhe_evolve.config import Config

        config = Config()
        # ``diff_based_evolution`` is reinstated to support
        # large-codebase flows that drive compact change descriptions
        # (see test_changes_description). It defaults to False so the
        # legacy behaviour (full-rewrite prompts) is unchanged. The
        # legacy ``diff_pattern`` field is still gone.
        assert hasattr(config, "diff_based_evolution")
        assert config.diff_based_evolution is False
        assert not hasattr(config, "diff_pattern")

    def test_config_no_embedding_fields(self):
        from fhe_evolve.config import DatabaseConfig

        db_config = DatabaseConfig()
        assert not hasattr(db_config, "embedding_model")
        assert not hasattr(db_config, "similarity_threshold")
        assert not hasattr(db_config, "novelty_llm")

    def test_config_has_fhe_fields(self):
        from fhe_evolve.config import Config

        config = Config()
        assert hasattr(config, "max_expression_length")
        assert hasattr(config, "expression_validator_module")

    def test_config_defaults(self):
        from fhe_evolve.config import Config

        config = Config()
        assert config.language == "veclang"
        assert config.file_suffix == ".vec"

    def test_database_config_has_dedup(self):
        from fhe_evolve.config import DatabaseConfig

        db_config = DatabaseConfig()
        assert hasattr(db_config, "dedup_enabled")
        assert db_config.dedup_enabled is True


# =============================================================================
# Test database (hash-based dedup)
# =============================================================================
class TestDatabase:
    """Test database with hash-based deduplication."""

    def _make_db(self):
        from fhe_evolve.config import DatabaseConfig
        from fhe_evolve.database import ProgramDatabase

        config = DatabaseConfig(
            population_size=100,
            archive_size=20,
            num_islands=2,
            feature_dimensions=["score"],
            dedup_enabled=True,
        )
        return ProgramDatabase(config)

    def _make_program(self, code="add(x, y)", metrics=None):
        from fhe_evolve.database import Program

        return Program(
            id=str(uuid.uuid4()),
            code=code,
            language="veclang",
            metrics=metrics or {"correctness": 1.0, "score": 0.5},
        )

    def test_add_program(self):
        db = self._make_db()
        p = self._make_program()
        pid = db.add(p)
        assert pid == p.id
        assert p.id in db.programs

    def test_dedup_rejects_duplicate(self):
        db = self._make_db()
        p1 = self._make_program(code="add(x, y)")
        p2 = self._make_program(code="add(x, y)")  # Same expression

        db.add(p1)
        db.add(p2)

        # Both should be in programs dict (add always stores),
        # but p2 should not be in an island if it's a duplicate
        # The dedup happens at the island level
        island_size = sum(len(island) for island in db.islands)
        assert island_size == 1  # Only one in any island

    def test_different_expressions_both_added(self):
        db = self._make_db()
        p1 = self._make_program(code="add(x, y)")
        p2 = self._make_program(code="mul(x, y)")

        db.add(p1)
        db.add(p2)

        island_size = sum(len(island) for island in db.islands)
        assert island_size == 2

    def test_dedup_disabled(self):
        from fhe_evolve.config import DatabaseConfig
        from fhe_evolve.database import ProgramDatabase

        config = DatabaseConfig(
            population_size=100,
            archive_size=20,
            num_islands=2,
            feature_dimensions=["score"],
            dedup_enabled=False,
        )
        db = ProgramDatabase(config)

        p1 = self._make_program(code="add(x, y)")
        p2 = self._make_program(code="add(x, y)")

        db.add(p1)
        db.add(p2)

        island_size = sum(len(island) for island in db.islands)
        assert island_size == 2  # Both added since dedup is off

    def test_sample_returns_program(self):
        db = self._make_db()
        p = self._make_program()
        db.add(p)

        parent, inspirations = db.sample()
        assert parent is not None
        assert parent.id == p.id

    def test_get_best_program(self):
        db = self._make_db()
        p1 = self._make_program(code="add(x, y)", metrics={"correctness": 1.0, "score": 0.3})
        p2 = self._make_program(code="mul(x, y)", metrics={"correctness": 1.0, "score": 0.9})

        db.add(p1)
        db.add(p2)

        best = db.get_best_program()
        assert best is not None
        assert best.metrics["score"] == 0.9

    def test_save_and_load(self):
        from fhe_evolve.config import DatabaseConfig
        from fhe_evolve.database import ProgramDatabase

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_db")
            config = DatabaseConfig(
                population_size=100,
                archive_size=20,
                num_islands=2,
                feature_dimensions=["score"],
                dedup_enabled=True,
                db_path=db_path,
            )
            db = ProgramDatabase(config)
            p = self._make_program(code="add(x, y)", metrics={"correctness": 1.0, "score": 0.8})
            db.add(p)
            db.save(db_path)

            # Load into new db
            db2 = ProgramDatabase(config)
            db2.load(db_path)
            assert len(db2.programs) == 1
            loaded = list(db2.programs.values())[0]
            assert loaded.code == "add(x, y)"


# =============================================================================
# Test no embedding/novelty imports
# =============================================================================
class TestNoEmbeddingDependency:
    """Verify no embedding or novelty_judge modules are imported."""

    def test_no_embedding_module(self):
        import importlib

        try:
            importlib.import_module("fhe_evolve.embedding")
            # If file doesn't exist, this will raise
            assert False, "fhe_evolve.embedding should not exist"
        except (ImportError, ModuleNotFoundError):
            pass  # Expected

    def test_no_novelty_judge_module(self):
        import importlib

        try:
            importlib.import_module("fhe_evolve.novelty_judge")
            assert False, "fhe_evolve.novelty_judge should not exist"
        except (ImportError, ModuleNotFoundError):
            pass  # Expected

    def test_database_has_no_embedding_field(self):
        from fhe_evolve.database import Program

        p = Program(id="test", code="x")
        assert not hasattr(p, "embedding")


# =============================================================================
# Test prompt (no diff template)
# =============================================================================
class TestPromptNoDiff:
    """Test that prompt system has no diff templates."""

    def test_default_templates_no_diff(self):
        from fhe_evolve.prompt.templates import DEFAULT_TEMPLATES

        assert "diff_user" not in DEFAULT_TEMPLATES

    def test_default_templates_has_full_rewrite(self):
        from fhe_evolve.prompt.templates import DEFAULT_TEMPLATES

        assert "full_rewrite_user" in DEFAULT_TEMPLATES

    def test_sampler_no_diff_param(self):
        """build_prompt should not accept diff_based_evolution parameter."""
        import inspect
        from fhe_evolve.prompt.sampler import PromptSampler

        sig = inspect.signature(PromptSampler.build_prompt)
        assert "diff_based_evolution" not in sig.parameters


# =============================================================================
# Test __init__ exports
# =============================================================================
class TestExports:
    def test_main_exports(self):
        from fhe_evolve import FHEEvolve, Config, __version__

        assert FHEEvolve is not None
        assert Config is not None
        assert __version__ == "0.1.0"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
