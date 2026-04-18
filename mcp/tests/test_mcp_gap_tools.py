"""Tests for the three MCP gap-closing tools.

- ``chehab.veclang_parse_check`` — parse-only VecLang syntax lint.
- ``chehab.list_optimization_options`` — enumerate the config space.
- ``chehab.get_benchmark_source`` — read raw benchmark sources.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from adapter.chehab_runner_impl.runner import ChehabRunner
from config import ServerConfig
from errors import ValidationError
from schema_models import (
    CompileBenchmarkArgs,
    EgraphOptimizeArgs,
    RunVeclangExpressionArgs,
    RunVeclangExpressionRepeatedArgs,
)


# ---------- veclang_parse_check ---------- #


@pytest.fixture()
def runner(fake_workspace: Path) -> ChehabRunner:
    return ChehabRunner(ServerConfig.create(workspace_root=fake_workspace))


@pytest.mark.parametrize(
    "expr",
    [
        "(+ a b)",
        "(VecAdd (Vec a b) (Vec c d))",
        "(VecMul (Vec a b) (VecNeg (Vec c d)))",
        "(<< a 1)",
        "(+ -1 2)",
    ],
)
def test_parse_check_accepts_valid(runner: ChehabRunner, expr: str) -> None:
    result = runner.veclang_parse_check(expr)
    assert result["ok"], result
    assert result["error"] is None
    assert result["head"] is not None
    assert result["top_arity"] is not None


@pytest.mark.parametrize(
    "expr,needle",
    [
        ("", "Empty"),
        ("(+ a)", "Arity"),
        ("(Vec)", "Arity"),
        ("(Foo a b)", "Unknown"),
        ("(+ a b))", "Unexpected"),
        ("(+ a b", "Missing"),
    ],
)
def test_parse_check_rejects_invalid(runner: ChehabRunner, expr: str, needle: str) -> None:
    result = runner.veclang_parse_check(expr)
    assert result["ok"] is False
    assert needle in (result["error"] or "")
    assert result["head"] is None


def test_parse_check_bare_literal_returns_none_head(runner: ChehabRunner) -> None:
    # A bare symbol is technically well-formed at the parser level.
    result = runner.veclang_parse_check("a")
    assert result["ok"]
    assert result["head"] is None  # not a compound form
    assert result["top_arity"] == 0


# ---------- list_optimization_options ---------- #


def _range_field(model_cls, field_name: str) -> dict[str, object]:
    """Read ge/le/default from a Pydantic Field definition."""
    field = model_cls.model_fields[field_name]
    bounds: dict[str, object] = {"default": field.default}
    for meta in field.metadata:
        for attr in ("ge", "le"):
            val = getattr(meta, attr, None)
            if val is not None:
                bounds[attr] = val
    return bounds


def test_options_matches_schema_bounds(runner: ChehabRunner) -> None:
    """Drift guard: the tool's response MUST match the Pydantic validators.

    If this test fails after a schema change, update the runner's
    ``list_optimization_options`` constants (or the schema) so they agree.
    """
    opts = runner.list_optimization_options()

    rs = _range_field(EgraphOptimizeArgs, "initial_ruleset")
    assert opts["rulesets"]["min"] == rs["ge"]
    assert opts["rulesets"]["max"] == rs["le"]
    assert opts["rulesets"]["default"] == rs["default"]

    vw = _range_field(EgraphOptimizeArgs, "vector_width")
    assert opts["vector_widths"]["min"] == vw["ge"]
    assert opts["vector_widths"]["max"] == vw["le"]
    # EgraphOptimizeArgs.vector_width has no default (required); check
    # RunVeclangExpressionArgs.vector_width instead for the default.
    vw_default = _range_field(RunVeclangExpressionArgs, "vector_width")
    assert opts["vector_widths"]["default"] == vw_default["default"]

    sc = _range_field(RunVeclangExpressionRepeatedArgs, "input_slot_count")
    assert opts["slot_counts"]["min"] == sc["ge"]
    assert opts["slot_counts"]["max"] == sc["le"]

    win = _range_field(CompileBenchmarkArgs, "window")
    assert opts["windows"]["min"] == win["ge"]
    assert opts["windows"]["max"] == win["le"]
    assert opts["windows"]["default"] == win["default"]


def test_options_toggle_flags_cover_compile_args(runner: ChehabRunner) -> None:
    opts = runner.list_optimization_options()
    # Every toggle the runner reports must exist on CompileBenchmarkArgs as a bool field.
    for flag in opts["toggle_flags"]:
        assert flag in CompileBenchmarkArgs.model_fields, flag


def test_options_method_values_match_literal(runner: ChehabRunner) -> None:
    # CompileBenchmarkArgs declares optimization_method as Literal[0, 1].
    opts = runner.list_optimization_options()
    assert set(opts["optimization_methods"]) == {0, 1}


# ---------- get_benchmark_source ---------- #


def test_get_benchmark_source_reads_files(fake_workspace: Path) -> None:
    bench_dir = fake_workspace / "benchmarks" / "box_blur"
    (bench_dir / "box_blur.cpp").write_text(
        '#include "fheco/fheco.hpp"\nint main() { return 0; }\n', encoding="utf-8"
    )
    (bench_dir / "box_blur.hpp").write_text("#pragma once\n", encoding="utf-8")
    (bench_dir / "generate_box_blur.py").write_text("print('hi')\n", encoding="utf-8")

    runner = ChehabRunner(ServerConfig.create(workspace_root=fake_workspace))
    result = runner.get_benchmark_source("box_blur")

    names = {f["relative_path"]: f for f in result["files"]}
    assert "box_blur.cpp" in names
    assert "box_blur.hpp" in names
    assert "generate_box_blur.py" in names
    assert "CMakeLists.txt" not in names  # not a source suffix and not a generator
    assert "#include" in names["box_blur.cpp"]["content"]
    assert names["box_blur.cpp"]["size_bytes"] > 0
    assert result["benchmark"] == "box_blur"


def test_get_benchmark_source_can_skip_generator(fake_workspace: Path) -> None:
    bench_dir = fake_workspace / "benchmarks" / "box_blur"
    (bench_dir / "box_blur.cpp").write_text("int main() {}\n", encoding="utf-8")
    (bench_dir / "generate_box_blur.py").write_text("print('hi')\n", encoding="utf-8")

    runner = ChehabRunner(ServerConfig.create(workspace_root=fake_workspace))
    result = runner.get_benchmark_source("box_blur", include_generator=False)
    names = {f["relative_path"] for f in result["files"]}
    assert "box_blur.cpp" in names
    assert "generate_box_blur.py" not in names


def test_get_benchmark_source_rejects_unknown_benchmark(fake_workspace: Path) -> None:
    runner = ChehabRunner(ServerConfig.create(workspace_root=fake_workspace))
    with pytest.raises(ValidationError):
        runner.get_benchmark_source("does_not_exist")


def test_get_benchmark_source_rejects_bad_name(fake_workspace: Path) -> None:
    runner = ChehabRunner(ServerConfig.create(workspace_root=fake_workspace))
    with pytest.raises(ValidationError):
        runner.get_benchmark_source("../escape")


# ---------- read_repo_file ---------- #


def test_read_repo_file_reads_bounded(fake_workspace: Path) -> None:
    (fake_workspace / "README.md").write_text("hello world\n", encoding="utf-8")
    runner = ChehabRunner(ServerConfig.create(workspace_root=fake_workspace))
    result = runner.read_repo_file("README.md", max_bytes=4096)
    assert result["relative_path"] == "README.md"
    assert result["content"].startswith("hello world")
    assert result["size_bytes"] >= len("hello world\n")  # Windows newline may add a byte
    assert result["truncated"] is False


def test_read_repo_file_truncates_when_over_cap(fake_workspace: Path) -> None:
    payload = "a" * 200
    (fake_workspace / "big.txt").write_text(payload, encoding="utf-8")
    runner = ChehabRunner(ServerConfig.create(workspace_root=fake_workspace))
    result = runner.read_repo_file("big.txt", max_bytes=64)
    assert result["truncated"] is True
    assert len(result["content"]) <= 64


def test_read_repo_file_rejects_traversal(fake_workspace: Path) -> None:
    runner = ChehabRunner(ServerConfig.create(workspace_root=fake_workspace))
    with pytest.raises(ValidationError):
        runner.read_repo_file("../etc/passwd", max_bytes=1024)


def test_read_repo_file_rejects_missing(fake_workspace: Path) -> None:
    runner = ChehabRunner(ServerConfig.create(workspace_root=fake_workspace))
    with pytest.raises(ValidationError):
        runner.read_repo_file("not-a-real-file.txt", max_bytes=1024)


# ---------- grep ---------- #


def test_grep_finds_matches_under_scope(fake_workspace: Path) -> None:
    (fake_workspace / "src").mkdir(exist_ok=True)
    (fake_workspace / "src" / "a.cpp").write_text(
        "int foo_bar = 1;\nint baz = 2;\n", encoding="utf-8"
    )
    (fake_workspace / "src" / "b.cpp").write_text("int foo_bar = 3;\n", encoding="utf-8")
    runner = ChehabRunner(ServerConfig.create(workspace_root=fake_workspace))
    result = runner.grep(
        pattern=r"foo_bar",
        path="src",
        case_sensitive=True,
        limit=10,
        context_lines=0,
        include_glob=None,
    )
    assert len(result["matches"]) == 2
    assert all(m["line"].strip().startswith("int foo_bar") for m in result["matches"])


def test_grep_respects_include_glob(fake_workspace: Path) -> None:
    (fake_workspace / "src").mkdir(exist_ok=True)
    (fake_workspace / "src" / "a.cpp").write_text("foo\n", encoding="utf-8")
    (fake_workspace / "src" / "b.py").write_text("foo\n", encoding="utf-8")
    runner = ChehabRunner(ServerConfig.create(workspace_root=fake_workspace))
    result = runner.grep(
        pattern=r"foo",
        path="src",
        case_sensitive=True,
        limit=10,
        context_lines=0,
        include_glob="*.py",
    )
    names = {m["path"] for m in result["matches"]}
    assert any(p.endswith("b.py") for p in names)
    assert not any(p.endswith("a.cpp") for p in names)


def test_grep_honors_limit_and_has_more(fake_workspace: Path) -> None:
    (fake_workspace / "src").mkdir(exist_ok=True)
    (fake_workspace / "src" / "big.cpp").write_text("foo\n" * 100, encoding="utf-8")
    runner = ChehabRunner(ServerConfig.create(workspace_root=fake_workspace))
    result = runner.grep(
        pattern=r"foo",
        path="src",
        case_sensitive=True,
        limit=3,
        context_lines=0,
        include_glob=None,
    )
    assert len(result["matches"]) == 3
    assert result["has_more"] is True


def test_grep_includes_context_lines(fake_workspace: Path) -> None:
    (fake_workspace / "src").mkdir(exist_ok=True)
    (fake_workspace / "src" / "x.cpp").write_text(
        "line1\nline2\nMATCH\nline4\nline5\n", encoding="utf-8"
    )
    runner = ChehabRunner(ServerConfig.create(workspace_root=fake_workspace))
    result = runner.grep(
        pattern=r"MATCH",
        path="src",
        case_sensitive=True,
        limit=10,
        context_lines=1,
        include_glob=None,
    )
    assert len(result["matches"]) == 1
    m = result["matches"][0]
    assert m["before"] == ["line2"]
    assert m["after"] == ["line4"]


def test_grep_rejects_path_traversal(fake_workspace: Path) -> None:
    runner = ChehabRunner(ServerConfig.create(workspace_root=fake_workspace))
    with pytest.raises(ValidationError):
        runner.grep(
            pattern="foo",
            path="../escape",
            case_sensitive=True,
            limit=10,
            context_lines=0,
            include_glob=None,
        )


def test_grep_rejects_bad_regex(fake_workspace: Path) -> None:
    runner = ChehabRunner(ServerConfig.create(workspace_root=fake_workspace))
    with pytest.raises(ValidationError):
        runner.grep(
            pattern="(",  # unclosed group
            path=None,
            case_sensitive=True,
            limit=10,
            context_lines=0,
            include_glob=None,
        )
