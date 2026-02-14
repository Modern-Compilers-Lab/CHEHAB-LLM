"""CHEHAB command adapter layer used by MCP tools."""

from __future__ import annotations

import json
import re
import shutil
import sys
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

from config import ServerConfig
from constants import ALLOWED_ARTIFACTS
from errors import CommandExecutionError, ValidationError
from security import resolve_workspace_path, validate_benchmark_name
from .process import CommandResult, ProcessRunner

_DEPTH_RE = re.compile(r"max:\s*\((\d+),\s*(\d+)\)")
_MS_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*ms")
_EXEC_MS_RE = re.compile(r"execution_time_\(ms\):\s*([0-9]+(?:\.[0-9]+)?)")
_NOISE_RE = re.compile(r"Remaining_noise_budget:\s*(-?[0-9]+)")
_CIPHERTEXT_NOISE_LINE_RE = re.compile(r"^[^:\s]+:\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*$", re.MULTILINE)
_EGRAPH_META_RE = re.compile(r"^\s*(-?\d+)\s+(-?\d+)\s+(-?\d+)\s+(-?\d+)\s*$")

_VECLANG_RESERVED_SYMBOLS = {
    "Vec",
    "VecAdd",
    "VecMul",
    "VecMinus",
    "VecNeg",
    "VecAddRot",
    "VecMulRot",
    "VecMinusRot",
    "Rot",
    "SumVec",
}


@dataclass
class BenchmarkState:
    last_generate_io: CommandResult | None = None
    last_compile: CommandResult | None = None
    last_compile_metrics: dict[str, Any] | None = None
    last_he_build: list[CommandResult] = field(default_factory=list)
    last_he_run: CommandResult | None = None
    last_he_run_metrics: dict[str, Any] | None = None


class ChehabRunner:
    """High-level runner that maps MCP tools to CHEHAB commands."""

    def __init__(self, config: ServerConfig, process_runner: ProcessRunner | None = None) -> None:
        self.config = config
        self._process_runner = process_runner or ProcessRunner(max_output_bytes=config.max_output_bytes)
        self._state_lock = threading.Lock()
        self._benchmark_state: dict[str, BenchmarkState] = {}
        self._global_logs: dict[str, CommandResult] = {}

    def list_benchmarks(self) -> list[str]:
        top_cmake = self.config.workspace_root / "CMakeLists.txt"
        discovered: list[str] = []

        if top_cmake.exists():
            for line in top_cmake.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if stripped.startswith("#"):
                    continue
                match = re.search(r"add_subdirectory\(benchmarks/([A-Za-z0-9_]+)\)", stripped)
                if match:
                    candidate = match.group(1)
                    bench_dir = self.config.workspace_root / "benchmarks" / candidate
                    if bench_dir.exists():
                        discovered.append(candidate)

        if discovered:
            return discovered

        benchmarks_root = self.config.workspace_root / "benchmarks"
        if not benchmarks_root.exists():
            return []
        return sorted(path.name for path in benchmarks_root.iterdir() if path.is_dir())

    def configure_build(
        self,
        cmake_args: list[str],
        build_dir: str | None,
        timeout_seconds: float,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        actual_build_dir = self._resolve_build_dir(build_dir)
        command = ["cmake", "-S", str(self.config.workspace_root), "-B", str(actual_build_dir), *cmake_args]
        result = self._run(command, self.config.workspace_root, timeout_seconds, cancel_event)
        with self._state_lock:
            self._global_logs["configure_build"] = result
        return {
            "build_dir": str(actual_build_dir),
            "result": result.to_dict(),
        }

    def build(
        self,
        target: str | None,
        jobs: int | None,
        build_dir: str | None,
        timeout_seconds: float,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        actual_build_dir = self._resolve_build_dir(build_dir)
        command = ["cmake", "--build", str(actual_build_dir)]
        if target:
            command.extend(["--target", target])
        if jobs is not None:
            command.extend(["-j", str(jobs)])

        result = self._run(command, self.config.workspace_root, timeout_seconds, cancel_event)
        with self._state_lock:
            self._global_logs["build"] = result

        return {
            "build_dir": str(actual_build_dir),
            "target": target,
            "result": result.to_dict(),
        }

    def generate_io(
        self,
        benchmark: str,
        slot_count: int,
        timeout_seconds: float,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        bench = self._validated_benchmark(benchmark)
        benchmark_build_dir = self._benchmark_build_dir(bench)
        script = benchmark_build_dir / f"generate_{bench}.py"
        if not script.exists():
            fallback = self.config.workspace_root / "benchmarks" / bench / f"generate_{bench}.py"
            if fallback.exists():
                script = fallback
            else:
                raise ValidationError(f"Generator script not found for benchmark {bench}")

        command = [sys.executable, str(script), "--slot_count", str(slot_count)]
        result = self._run(command, benchmark_build_dir, timeout_seconds, cancel_event)

        state = self._state_for(bench)
        with self._state_lock:
            state.last_generate_io = result

        return {
            "benchmark": bench,
            "slot_count": slot_count,
            "script": str(script),
            "result": result.to_dict(),
        }

    def compile_benchmark(
        self,
        benchmark: str,
        vectorize_code: bool,
        slot_count: int,
        optimization_method: int,
        window: int,
        call_quantifier: bool,
        cse: bool,
        const_folding: bool,
        timeout_seconds: float,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        bench = self._validated_benchmark(benchmark)
        benchmark_build_dir = self._benchmark_build_dir(bench)
        executable = benchmark_build_dir / bench
        if not executable.exists():
            raise ValidationError(
                f"Benchmark executable not found: {executable}. Build the project first with configure/build."
            )

        command = [
            str(executable),
            _bool_to_int(vectorize_code),
            str(slot_count),
            str(optimization_method),
            str(window),
            _bool_to_int(call_quantifier),
            _bool_to_int(cse),
            _bool_to_int(const_folding),
        ]
        result = self._run(command, benchmark_build_dir, timeout_seconds, cancel_event)
        metrics = _parse_compile_metrics(result.stdout)

        state = self._state_for(bench)
        with self._state_lock:
            state.last_compile = result
            state.last_compile_metrics = metrics

        return {
            "benchmark": bench,
            "result": result.to_dict(),
            "metrics": metrics,
        }

    def build_he(
        self,
        benchmark: str,
        timeout_seconds: float,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        bench = self._validated_benchmark(benchmark)
        he_dir = self._benchmark_he_dir(bench)
        if not he_dir.exists():
            raise ValidationError(f"HE directory not found for benchmark {bench}: {he_dir}")

        configure_result = self._run(["cmake", "-S", ".", "-B", "build"], he_dir, timeout_seconds, cancel_event)
        build_result = self._run(["cmake", "--build", "build"], he_dir, timeout_seconds, cancel_event)

        state = self._state_for(bench)
        with self._state_lock:
            state.last_he_build = [configure_result, build_result]

        return {
            "benchmark": bench,
            "results": [configure_result.to_dict(), build_result.to_dict()],
        }

    def run_he(
        self,
        benchmark: str,
        timeout_seconds: float,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        bench = self._validated_benchmark(benchmark)
        executable = self._benchmark_he_dir(bench) / "build" / "main"
        if not executable.exists():
            raise ValidationError(f"HE executable not found: {executable}. Run chehab.build_he first.")

        result = self._run([str(executable)], executable.parent, timeout_seconds, cancel_event)
        metrics = _parse_he_metrics(f"{result.stdout}\n{result.stderr}")

        state = self._state_for(bench)
        with self._state_lock:
            state.last_he_run = result
            state.last_he_run_metrics = metrics

        return {
            "benchmark": bench,
            "result": result.to_dict(),
            "metrics": metrics,
        }

    def egraph_optimize(
        self,
        vector_width: int,
        initial_ruleset: int,
        input_file: str | None,
        expression: str | None,
        timeout_seconds: float,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        egraphs_dir = self.config.egraphs_dir
        if not egraphs_dir.exists():
            raise ValidationError(f"Egraphs directory does not exist: {egraphs_dir}")

        temp_path: Path | None = None
        try:
            if input_file is not None:
                input_path = resolve_workspace_path(self.config.workspace_root, input_file, must_exist=True)
            else:
                temp_path = self._create_temp_expression_file(expression or "")
                input_path = temp_path

            command = [
                "cargo",
                "run",
                "--bin",
                "egraphs-vectorization",
                "--",
                str(input_path),
                str(vector_width),
                str(initial_ruleset),
            ]
            result = self._run(command, egraphs_dir, timeout_seconds, cancel_event)
            with self._state_lock:
                self._global_logs["egraph_optimize"] = result

            return {
                "input": str(input_path),
                "vector_width": vector_width,
                "initial_ruleset": initial_ruleset,
                "result": result.to_dict(),
            }
        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink(missing_ok=True)

    def run_veclang_expression(
        self,
        expression: str,
        vector_width: int,
        initial_ruleset: int,
        input_slot_count: int,
        default_input_value: int,
        input_values: dict[str, int | list[int]],
        timeout_seconds: float,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        expression_stripped = expression.strip()
        if not expression_stripped:
            raise ValidationError("Expression must not be empty")

        egraphs_dir = self.config.egraphs_dir
        if not egraphs_dir.exists():
            raise ValidationError(f"Egraphs directory does not exist: {egraphs_dir}")

        run_id = str(uuid4())
        run_root = self.config.build_dir / "veclang_runs" / run_id
        bench_dir = run_root / "bench"
        he_dir = bench_dir / "he"
        run_root.mkdir(parents=True, exist_ok=True)
        bench_dir.mkdir(parents=True, exist_ok=True)
        he_dir.mkdir(parents=True, exist_ok=True)

        temp_path: Path | None = None
        try:
            temp_path = self._create_temp_expression_file(expression_stripped)
            egraph_command = [
                "cargo",
                "run",
                "--release",
                "--bin",
                "egraphs-vectorization",
                "--",
                str(temp_path),
                str(vector_width),
                str(initial_ruleset),
            ]
            egraph_result = self._run(egraph_command, egraphs_dir, timeout_seconds, cancel_event)
            vectorized_expression, metadata_line, metadata = _extract_egraph_stdout_payload(egraph_result.stdout)
            if metadata["slot_count"] <= 0:
                metadata["slot_count"] = max(1, vector_width)
            if metadata["vector_size"] <= 0:
                metadata["vector_size"] = metadata["slot_count"]
            metadata_line = (
                f"{metadata['slot_count']} {metadata['vector_size']} "
                f"{metadata['stop_reached']} {metadata['egraph_iteration']}"
            )

            (run_root / "vectorized_code.txt").write_text(
                f"{vectorized_expression}\n{metadata_line}\n",
                encoding="utf-8",
            )

            symbols = _extract_expression_symbols(vectorized_expression)
            self._write_inputs_file(run_root / "inputs.txt", symbols)
            self._write_seed_io_file(
                io_file=bench_dir / "fhe_io_example.txt",
                symbols=symbols,
                input_slot_count=input_slot_count,
                default_input_value=default_input_value,
                input_values=input_values,
            )
            self._copy_he_template_files(he_dir)

            runtime_exe = self.config.build_dir / "benchmarks" / "veclang_runtime" / "veclang_runtime"
            if not runtime_exe.exists():
                raise ValidationError(
                    f"veclang_runtime executable not found at {runtime_exe}. "
                    "Run chehab.configure_build and chehab.build first."
                )

            codegen_result = self._run([str(runtime_exe)], bench_dir, timeout_seconds, cancel_event)
            he_configure_result = self._run(
                ["cmake", "-S", ".", "-B", "build"],
                he_dir,
                timeout_seconds,
                cancel_event,
            )
            he_build_result = self._run(["cmake", "--build", "build"], he_dir, timeout_seconds, cancel_event)

            he_main = he_dir / "build" / "main"
            if not he_main.exists():
                raise ValidationError(f"HE executable not produced: {he_main}")

            he_run_result = self._run([str(he_main)], he_main.parent, timeout_seconds, cancel_event)
            he_metrics = _parse_he_metrics(f"{he_run_result.stdout}\n{he_run_result.stderr}")

            with self._state_lock:
                self._global_logs["run_veclang_expression"] = he_run_result

            return {
                "mode": "veclang_seal_execution",
                "run_id": run_id,
                "run_root": str(run_root),
                "bench_dir": str(bench_dir),
                "vectorized_expression": vectorized_expression,
                "egraph_metadata": metadata,
                "inputs": symbols,
                "egraph_result": egraph_result.to_dict(),
                "codegen_result": codegen_result.to_dict(),
                "he_build_results": [he_configure_result.to_dict(), he_build_result.to_dict()],
                "he_run_result": he_run_result.to_dict(),
                "he_metrics": he_metrics,
            }
        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink(missing_ok=True)

    def get_benchmark_artifact(self, benchmark: str, artifact: str) -> dict[str, Any] | str:
        bench = self._validated_benchmark(benchmark)
        if artifact not in ALLOWED_ARTIFACTS:
            raise ValidationError(f"Unsupported artifact: {artifact}")

        state = self._state_for(bench)
        if artifact == "generate-io-log":
            return _require_result(state.last_generate_io, artifact).to_dict()
        if artifact == "compile-log":
            return _require_result(state.last_compile, artifact).to_dict()
        if artifact == "compile-metrics":
            if state.last_compile_metrics is None:
                raise ValidationError("Compile metrics not available")
            return state.last_compile_metrics
        if artifact == "he-build-log":
            if not state.last_he_build:
                raise ValidationError("HE build logs not available")
            return {"steps": [item.to_dict() for item in state.last_he_build]}
        if artifact == "he-run-log":
            return _require_result(state.last_he_run, artifact).to_dict()
        if artifact == "he-run-metrics":
            if state.last_he_run_metrics is None:
                raise ValidationError("HE run metrics not available")
            return state.last_he_run_metrics
        if artifact == "generated-he-cpp":
            return self._read_generated_he_file(bench, suffix="cpp")
        if artifact == "generated-he-hpp":
            return self._read_generated_he_file(bench, suffix="hpp")

        raise ValidationError(f"Unhandled artifact: {artifact}")

    def global_status(self) -> dict[str, Any]:
        with self._state_lock:
            global_logs = {name: result.to_dict() for name, result in self._global_logs.items()}
        return {
            "workspace_root": str(self.config.workspace_root),
            "build_dir": str(self.config.build_dir),
            "egraphs_dir": str(self.config.egraphs_dir),
            "benchmarks": self.list_benchmarks(),
            "global_logs": global_logs,
        }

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

    def _read_generated_he_file(self, benchmark: str, suffix: str) -> str:
        path = self._benchmark_he_dir(benchmark) / f"_gen_he_fhe.{suffix}"
        if not path.exists():
            raise ValidationError(f"Generated HE file not found: {path}")
        return path.read_text(encoding="utf-8")

    def _state_for(self, benchmark: str) -> BenchmarkState:
        with self._state_lock:
            if benchmark not in self._benchmark_state:
                self._benchmark_state[benchmark] = BenchmarkState()
            return self._benchmark_state[benchmark]

    def _validated_benchmark(self, benchmark: str) -> str:
        bench = validate_benchmark_name(benchmark)
        if bench not in self.list_benchmarks():
            raise ValidationError(f"Unknown benchmark: {bench}")
        return bench

    def _resolve_build_dir(self, build_dir: str | None) -> Path:
        if not build_dir:
            return self.config.build_dir
        return resolve_workspace_path(self.config.workspace_root, build_dir, must_exist=False)

    def _benchmark_build_dir(self, benchmark: str) -> Path:
        return self.config.build_dir / "benchmarks" / benchmark

    def _benchmark_he_dir(self, benchmark: str) -> Path:
        return self._benchmark_build_dir(benchmark) / "he"

    def _run(
        self,
        command: list[str],
        cwd: Path,
        timeout_seconds: float,
        cancel_event: threading.Event | None,
    ) -> CommandResult:
        try:
            return self._process_runner.run(
                command=command,
                cwd=cwd,
                timeout_seconds=timeout_seconds,
                cancel_event=cancel_event,
                check=True,
            )
        except CommandExecutionError as exc:
            raise ValidationError(
                "Command failed: "
                + json.dumps(
                    {
                        "command": command,
                        "cwd": str(cwd),
                        "details": exc.result,
                    }
                )
            ) from exc

    def _create_temp_expression_file(self, expression: str) -> Path:
        temp_dir = self.config.workspace_root / ".mcp_tmp"
        temp_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", dir=temp_dir, suffix=".expr", delete=False, encoding="utf-8") as handle:
            handle.write(expression)
            handle.write("\n")
            return Path(handle.name)

    @staticmethod
    def _write_inputs_file(path: Path, symbols: list[str]) -> None:
        names_line = " ".join(symbols)
        types_line = " ".join("1" for _ in symbols)
        path.write_text(f"{names_line}\n{types_line}\n", encoding="utf-8")

    @staticmethod
    def _write_seed_io_file(
        io_file: Path,
        symbols: list[str],
        input_slot_count: int,
        default_input_value: int,
        input_values: dict[str, int | list[int]],
    ) -> None:
        lines = [f"{input_slot_count} {len(symbols)} 1"]

        for symbol in symbols:
            value = input_values.get(symbol, default_input_value)
            if isinstance(value, int):
                values = [value] * input_slot_count
            else:
                if len(value) != input_slot_count:
                    raise ValidationError(
                        f"input_values[{symbol!r}] must have length {input_slot_count}, got {len(value)}"
                    )
                values = value

            joined_values = " ".join(str(entry) for entry in values)
            lines.append(f"{symbol} 1 0 {joined_values}")

        output_values = " ".join("0" for _ in range(input_slot_count))
        lines.append(f"output 1 {output_values}")
        io_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _copy_he_template_files(self, he_dir: Path) -> None:
        template_dir = self.config.workspace_root / "benchmarks" / "veclang_runtime" / "he_template"
        template_files = ("CMakeLists.txt", "main.cpp", "utils.cpp", "utils.hpp")

        missing = [name for name in template_files if not (template_dir / name).exists()]
        if missing:
            missing_files = ", ".join(missing)
            raise ValidationError(f"Missing HE template files in {template_dir}: {missing_files}")

        for filename in template_files:
            shutil.copy2(template_dir / filename, he_dir / filename)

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


def _parse_compile_metrics(stdout: str) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        "compile_time_ms": None,
        "depth": None,
        "multiplicative_depth": None,
    }

    ms_matches = _MS_RE.findall(stdout)
    if ms_matches:
        metrics["compile_time_ms"] = float(ms_matches[0])

    depth_match = _DEPTH_RE.search(stdout)
    if depth_match:
        metrics["depth"] = int(depth_match.group(1))
        metrics["multiplicative_depth"] = int(depth_match.group(2))

    return metrics


def _parse_he_metrics(output: str) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        "execution_time_ms": None,
        "remaining_noise_budget": None,
    }

    exec_match = _EXEC_MS_RE.search(output)
    if not exec_match:
        exec_match = _MS_RE.search(output)
    if exec_match:
        metrics["execution_time_ms"] = float(exec_match.group(1))

    noise_match = _NOISE_RE.search(output)
    if noise_match:
        metrics["remaining_noise_budget"] = int(noise_match.group(1))
        return metrics

    ciphertext_noise_matches = _CIPHERTEXT_NOISE_LINE_RE.findall(output)
    if ciphertext_noise_matches:
        # Use the minimum remaining budget across ciphertext outputs as the run-level noise metric.
        budgets = [int(match[1]) for match in ciphertext_noise_matches]
        metrics["remaining_noise_budget"] = min(budgets)

    return metrics


def _bool_to_int(value: bool) -> str:
    return "1" if value else "0"


def _require_result(result: CommandResult | None, artifact_name: str) -> CommandResult:
    if result is None:
        raise ValidationError(f"Artifact not available: {artifact_name}")
    return result


def _extract_egraph_stdout_payload(stdout: str) -> tuple[str, str, dict[str, Any]]:
    lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    if len(lines) < 2:
        raise ValidationError("Egraph optimizer stdout did not include expression and metadata lines")

    metadata_line = lines[-1]
    expression_line = lines[-2]
    match = _EGRAPH_META_RE.match(metadata_line)
    if match is None:
        raise ValidationError(f"Invalid egraph metadata line: {metadata_line!r}")

    metadata = {
        "slot_count": int(match.group(1)),
        "vector_size": int(match.group(2)),
        "stop_reached": int(match.group(3)),
        "egraph_iteration": int(match.group(4)),
    }
    return expression_line, metadata_line, metadata


def _extract_expression_symbols(expression: str) -> list[str]:
    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", expression)
    result: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        if token in _VECLANG_RESERVED_SYMBOLS:
            continue
        if token in seen:
            continue
        seen.add(token)
        result.append(token)
    return result
