"""Read-only project introspection helpers for CHEHAB runner."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from errors import ValidationError

from .veclang_parser import VecLangParseError, parse_check

# Keep in sync with the ``Field(ge=..., le=..., default=...)`` declarations in
# ``schema_models/args.py``. Breaks intentionally (e.g. via MCP tests) if the
# validation bounds drift; the agent consumes this to enumerate the config space.
_OPTIMIZATION_METHODS: list[int] = [0, 1]
_RULESET_RANGE = {"min": 0, "max": 256, "default": 2}
_VECTOR_WIDTH_RANGE = {"min": 1, "max": 2048, "default": 4}
_WINDOW_RANGE = {"min": 0, "max": 4096, "default": 0}
# Matches ``RunVeclangExpressionRepeatedArgs.input_slot_count`` — the primary
# slot-count field the agent uses for candidate evaluation. Benchmark-level
# slot counts (``GenerateIOArgs.slot_count``) allow a wider range but are
# used only for static benchmark pipelines, not the agent's hot path.
_SLOT_COUNT_RANGE = {"min": 1, "max": 8192, "default": 1}
_TOGGLE_FLAGS: list[str] = ["vectorize_code", "cse", "const_folding", "call_quantifier"]
_RL_TOKENIZERS: list[str] = ["dynamic", "bpe"]

_BENCHMARK_SOURCE_SUFFIXES = {".cpp", ".cc", ".cxx", ".c", ".hpp", ".hh", ".hxx", ".h"}
_MAX_BENCHMARK_FILE_BYTES = 512 * 1024


class RunnerIntrospectionMixin:
    """Read-only introspection APIs used by MCP tools."""

    def project_details(self) -> dict[str, Any]:
        benchmarks = self.list_benchmarks()
        files = self._collect_source_files()

        cpp_suffixes = {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx"}
        python_suffixes = {".py"}
        rust_suffixes = {".rs"}

        file_summary = {
            "cpp_files": 0,
            "python_files": 0,
            "rust_files": 0,
            "cmake_files": 0,
        }
        for path in files:
            suffix = path.suffix.lower()
            if path.name == "CMakeLists.txt" or suffix == ".cmake":
                file_summary["cmake_files"] += 1
            if suffix in cpp_suffixes:
                file_summary["cpp_files"] += 1
            if suffix in python_suffixes:
                file_summary["python_files"] += 1
            if suffix in rust_suffixes:
                file_summary["rust_files"] += 1

        configured_benchmarks = 0
        compiled_benchmarks = 0
        he_ready_benchmarks = 0
        for bench in benchmarks:
            bench_build_dir = self._benchmark_build_dir(bench)
            if bench_build_dir.exists():
                configured_benchmarks += 1
            if (bench_build_dir / bench).exists():
                compiled_benchmarks += 1
            if (bench_build_dir / "he" / "build" / "main").exists():
                he_ready_benchmarks += 1

        return {
            "workspace_root": str(self.config.workspace_root),
            "build_dir": str(self.config.build_dir),
            "egraphs_dir": str(self.config.egraphs_dir),
            "benchmarks": benchmarks,
            "benchmark_count": len(benchmarks),
            "file_summary": file_summary,
            "build_readiness": {
                "build_dir_exists": self.config.build_dir.exists(),
                "egraphs_dir_exists": self.config.egraphs_dir.exists(),
                "configured_benchmarks": configured_benchmarks,
                "compiled_benchmarks": compiled_benchmarks,
                "he_ready_benchmarks": he_ready_benchmarks,
            },
        }

    def collect_diagnostics(self, benchmark: str | None = None) -> dict[str, Any]:
        diagnostics: list[dict[str, Any]] = []

        top_cmake = self.config.workspace_root / "CMakeLists.txt"
        if not top_cmake.exists():
            diagnostics.append(
                {
                    "severity": "error",
                    "code": "missing_top_cmake",
                    "message": "Workspace root is missing CMakeLists.txt",
                    "path": str(top_cmake),
                    "suggestion": "Create CMakeLists.txt or point workspace_root to the project root.",
                }
            )

        if not self.config.egraphs_dir.exists():
            diagnostics.append(
                {
                    "severity": "warning",
                    "code": "missing_egraphs_dir",
                    "message": "Configured egraphs directory does not exist.",
                    "path": str(self.config.egraphs_dir),
                    "suggestion": "Set --egraphs-dir to a valid path before running egraph tools.",
                }
            )

        if benchmark is not None:
            bench_names = [self._validated_benchmark(benchmark)]
        else:
            bench_names = self.list_benchmarks()

        if not bench_names:
            diagnostics.append(
                {
                    "severity": "warning",
                    "code": "no_benchmarks",
                    "message": "No benchmarks were discovered in the workspace.",
                    "suggestion": "Add benchmark folders under benchmarks/ or update CMakeLists.txt.",
                }
            )

        for bench in bench_names:
            bench_source_dir = self.config.workspace_root / "benchmarks" / bench
            if not bench_source_dir.exists():
                diagnostics.append(
                    {
                        "severity": "error",
                        "code": "missing_benchmark_source",
                        "message": "Benchmark source directory does not exist.",
                        "benchmark": bench,
                        "path": str(bench_source_dir),
                    }
                )
                continue

            bench_build_dir = self._benchmark_build_dir(bench)
            if not bench_build_dir.exists():
                diagnostics.append(
                    {
                        "severity": "warning",
                        "code": "missing_benchmark_build_dir",
                        "message": "Benchmark build directory is missing.",
                        "benchmark": bench,
                        "path": str(bench_build_dir),
                        "suggestion": "Run chehab.configure_build then chehab.build.",
                    }
                )
            else:
                executable = bench_build_dir / bench
                if not executable.exists():
                    diagnostics.append(
                        {
                            "severity": "warning",
                            "code": "missing_benchmark_executable",
                            "message": "Benchmark executable is missing.",
                            "benchmark": bench,
                            "path": str(executable),
                            "suggestion": "Run chehab.build to compile benchmark binaries.",
                        }
                    )

            he_main = self._benchmark_he_dir(bench) / "build" / "main"
            if not he_main.exists():
                diagnostics.append(
                    {
                        "severity": "info",
                        "code": "missing_he_executable",
                        "message": "HE executable has not been built yet.",
                        "benchmark": bench,
                        "path": str(he_main),
                        "suggestion": "Run chehab.build_he for this benchmark before chehab.run_he.",
                    }
                )

            with self._state_lock:
                state = self._benchmark_state.get(bench)
            if state is None or state.last_compile is None:
                diagnostics.append(
                    {
                        "severity": "info",
                        "code": "no_compile_run_recorded",
                        "message": "No successful compile_benchmark run has been recorded in this server session.",
                        "benchmark": bench,
                    }
                )
            elif state.last_compile_metrics is not None and state.last_compile_metrics.get("depth") is None:
                diagnostics.append(
                    {
                        "severity": "warning",
                        "code": "missing_compile_depth_metric",
                        "message": "Compile output did not include depth metrics.",
                        "benchmark": bench,
                        "suggestion": "Inspect compile logs and parser assumptions for metric extraction.",
                    }
                )

        return {"diagnostics": diagnostics}

    def veclang_parse_check(self, expression: str) -> dict[str, Any]:
        """Cheap syntax-only check for a VecLang expression.

        Returns ``{ok: True, head, top_arity}`` on success, or
        ``{ok: False, error}`` on any parse/arity error. Never raises.
        """
        try:
            outcome = parse_check(expression)
        except VecLangParseError as exc:
            return {"ok": False, "error": str(exc), "head": None, "top_arity": None}
        return {
            "ok": True,
            "error": None,
            "head": outcome.head,
            "top_arity": outcome.top_arity,
        }

    def list_optimization_options(self) -> dict[str, Any]:
        """Return the canonical Chehab optimization config space.

        Kept in sync manually with ``schema_models/args.py``; the MCP test
        suite asserts the reported bounds match the argument validators so
        drift is caught at CI time.
        """
        return {
            "optimization_methods": list(_OPTIMIZATION_METHODS),
            "rulesets": dict(_RULESET_RANGE),
            "vector_widths": dict(_VECTOR_WIDTH_RANGE),
            "windows": dict(_WINDOW_RANGE),
            "slot_counts": dict(_SLOT_COUNT_RANGE),
            "toggle_flags": list(_TOGGLE_FLAGS),
            "rl_tokenizers": list(_RL_TOKENIZERS),
        }

    def get_benchmark_source(
        self,
        benchmark: str,
        include_generator: bool = True,
    ) -> dict[str, Any]:
        """Read all C/C++ source files (and optional generator) for a benchmark."""
        bench = self._validated_benchmark(benchmark)
        source_root = self.config.workspace_root / "benchmarks" / bench
        if not source_root.is_dir():
            raise ValidationError(f"Benchmark source directory not found: {source_root}")

        files: list[dict[str, Any]] = []
        for path in sorted(source_root.iterdir()):
            if not path.is_file():
                continue
            suffix = path.suffix.lower()
            if suffix in _BENCHMARK_SOURCE_SUFFIXES:
                include = True
            elif include_generator and suffix == ".py":
                include = True
            else:
                include = False
            if not include:
                continue
            try:
                size = path.stat().st_size
            except OSError:
                continue
            if size > _MAX_BENCHMARK_FILE_BYTES:
                # Truncate rather than skip so the caller still sees the filename.
                content = path.read_text(encoding="utf-8", errors="replace")[: _MAX_BENCHMARK_FILE_BYTES]
            else:
                try:
                    content = path.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
            files.append(
                {
                    "relative_path": path.name,
                    "content": content,
                    "size_bytes": size,
                }
            )
        return {
            "benchmark": bench,
            "source_root": str(source_root),
            "files": files,
        }

    def symbol_lookup(self, symbol: str, limit: int) -> dict[str, Any]:
        token = symbol.strip()
        if not token:
            raise ValidationError("symbol must not be empty")

        pattern = re.compile(rf"\b{re.escape(token)}\b")
        matches: list[dict[str, Any]] = []
        has_more = False

        for path in self._collect_source_files():
            try:
                lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue

            for line_number, line in enumerate(lines, start=1):
                match = pattern.search(line)
                if match is None:
                    continue

                if len(matches) >= limit:
                    has_more = True
                    break

                try:
                    display_path = str(path.relative_to(self.config.workspace_root))
                except ValueError:
                    display_path = str(path)

                matches.append(
                    {
                        "path": display_path,
                        "line": line_number,
                        "column": match.start() + 1,
                        "context": line.strip(),
                    }
                )

            if has_more:
                break

        return {
            "symbol": token,
            "limit": limit,
            "has_more": has_more,
            "matches": matches,
        }

    def _collect_source_files(self) -> list[Path]:
        suffixes = {
            ".c",
            ".cc",
            ".cpp",
            ".cxx",
            ".h",
            ".hh",
            ".hpp",
            ".hxx",
            ".py",
            ".rs",
            ".txt",
            ".cmake",
        }
        roots = [
            self.config.workspace_root / "src",
            self.config.workspace_root / "benchmarks",
            self.config.workspace_root / "egraphs",
            self.config.workspace_root / "mcp" / "src",
        ]

        files: list[Path] = []
        seen: set[str] = set()
        for root in roots:
            if not root.exists():
                continue
            for path in root.rglob("*"):
                if not path.is_file():
                    continue
                include = path.name == "CMakeLists.txt" or path.suffix.lower() in suffixes
                if not include:
                    continue
                resolved = str(path.resolve())
                if resolved in seen:
                    continue
                seen.add(resolved)
                files.append(path)

        files.sort(key=lambda item: str(item))
        return files


__all__ = ["RunnerIntrospectionMixin"]
