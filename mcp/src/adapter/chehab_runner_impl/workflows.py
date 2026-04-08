"""Execution workflows for CHEHAB runner (build/compile/egraph/runtime)."""

from __future__ import annotations

import json as _json
import os
import re
import sys
import threading
import time as _time
from datetime import datetime as _datetime, timezone as _timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from constants import ALLOWED_ARTIFACTS
from errors import ValidationError
from security import resolve_workspace_path
from adapter.process import CommandResult
from .parsing import (
    extract_egraph_stdout_payload,
    extract_expression_symbols,
    parse_compile_metrics,
    parse_he_metrics,
)


def _append_mcp_trace(entry: dict[str, Any]) -> None:
    """Append a structured trace line for agentic graph generation."""
    trace_dir = os.environ.get("AGENTIC_TRACE_DIR", "results")
    path = Path(trace_dir) / "agentic_mcp_trace.jsonl"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(_json.dumps(entry, ensure_ascii=False, default=str) + "\n")
    except Exception:
        pass


def _bool_to_int(value: bool) -> str:
    return "1" if value else "0"


def _require_result(result: CommandResult | None, artifact_name: str) -> CommandResult:
    if result is None:
        raise ValidationError(f"Artifact not available: {artifact_name}")
    return result


class RunnerWorkflowMixin:
    """Tool-facing workflows implemented by ChehabRunner."""

    def _run_egraph_vectorizer(
        self,
        input_path: Path,
        vector_width: int,
        initial_ruleset: int,
        timeout_seconds: float,
        cancel_event: threading.Event | None = None,
    ) -> tuple[CommandResult, str, str, dict[str, Any]]:
        egraphs_dir = self.config.egraphs_dir
        if not egraphs_dir.exists():
            raise ValidationError(f"Egraphs directory does not exist: {egraphs_dir}")

        command = [
            "cargo",
            "run",
            "--release",
            "--bin",
            "egraphs-vectorization",
            "--",
            str(input_path),
            str(vector_width),
            str(initial_ruleset),
        ]
        result = self._run(command, egraphs_dir, timeout_seconds, cancel_event)
        vectorized_expression, metadata_line, metadata = extract_egraph_stdout_payload(result.stdout)
        return result, vectorized_expression, metadata_line, metadata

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
        metrics = parse_compile_metrics(result.stdout)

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
        metrics = parse_he_metrics(f"{result.stdout}\n{result.stderr}")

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
        temp_path: Path | None = None
        try:
            if input_file is not None:
                input_path = resolve_workspace_path(self.config.workspace_root, input_file, must_exist=True)
            else:
                temp_path = self._create_temp_expression_file(expression or "")
                input_path = temp_path

            result, _, _, _ = self._run_egraph_vectorizer(
                input_path=input_path,
                vector_width=vector_width,
                initial_ruleset=initial_ruleset,
                timeout_seconds=timeout_seconds,
                cancel_event=cancel_event,
            )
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

    def rl_optimize(
        self,
        input_file: str | None,
        expression: str | None,
        tokenizer_type: str,
        timeout_seconds: float,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        rl_dir = self.config.workspace_root / "RL"
        if not rl_dir.exists():
            raise ValidationError(f"RL directory does not exist: {rl_dir}")

        venv_python = self.config.workspace_root / ".venv_rl" / "bin" / "python"
        python_exe = str(venv_python) if venv_python.exists() else sys.executable
        py_path_entries = [str(rl_dir), str(rl_dir / "pytrs")]
        existing_py_path = os.environ.get("PYTHONPATH")
        if existing_py_path:
            py_path_entries.append(existing_py_path)
        py_path_value = ":".join(py_path_entries)

        temp_input_path: Path | None = None
        temp_output_path: Path | None = None
        try:
            if input_file is not None:
                input_path = resolve_workspace_path(self.config.workspace_root, input_file, must_exist=True)
            else:
                temp_input_path = self._create_temp_expression_file(expression or "")
                input_path = temp_input_path

            temp_dir = self.config.workspace_root / ".mcp_tmp"
            temp_dir.mkdir(parents=True, exist_ok=True)
            temp_output_path = temp_dir / f"rl_vectorized_{uuid4().hex}.txt"

            command = [
                "env",
                f"PYTHONPATH={py_path_value}",
                "MPLCONFIGDIR=/tmp/matplotlib-chehab",
                python_exe,
                "-m",
                "fhe_rl",
                "--tokenizer_type",
                tokenizer_type,
                "run",
                str(input_path),
                str(temp_output_path),
            ]
            result = self._run(command, rl_dir, timeout_seconds, cancel_event)

            if not temp_output_path.exists():
                raise ValidationError(f"RL optimizer did not produce output file: {temp_output_path}")

            output_lines = [line.strip() for line in temp_output_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            if not output_lines:
                raise ValidationError(f"RL optimizer output file is empty: {temp_output_path}")

            optimized_expression = output_lines[0]
            vector_sizes: list[int] = []
            if len(output_lines) >= 2:
                raw_sizes = output_lines[1].split()
                try:
                    vector_sizes = [int(token) for token in raw_sizes]
                except ValueError as exc:
                    raise ValidationError(
                        f"Invalid RL optimizer vector sizes line: {output_lines[1]!r}"
                    ) from exc

            with self._state_lock:
                self._global_logs["rl_optimize"] = result

            return {
                "input": str(input_path),
                "output": str(temp_output_path),
                "tokenizer_type": tokenizer_type,
                "optimized_expression": optimized_expression,
                "vector_sizes": vector_sizes,
                "result": result.to_dict(),
            }
        finally:
            if temp_input_path is not None and temp_input_path.exists():
                temp_input_path.unlink(missing_ok=True)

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

        run_id = str(uuid4())
        run_root = self.config.build_dir / "veclang_runs" / run_id
        bench_dir = run_root / "bench"
        he_dir = bench_dir / "he"
        expression_file = run_root / "expression.txt"
        vectorized_code_file = run_root / "vectorized_code.txt"
        run_root.mkdir(parents=True, exist_ok=True)
        bench_dir.mkdir(parents=True, exist_ok=True)
        he_dir.mkdir(parents=True, exist_ok=True)
        expression_file.write_text(f"{expression_stripped}\n", encoding="utf-8")

        egraph_result, vectorized_expression, metadata_line, egraph_metadata = self._run_egraph_vectorizer(
            input_path=expression_file,
            vector_width=vector_width,
            initial_ruleset=initial_ruleset,
            timeout_seconds=timeout_seconds,
            cancel_event=cancel_event,
        )
        vectorized_code_file.write_text(
            f"{vectorized_expression}\n{metadata_line}\n",
            encoding="utf-8",
        )

        symbols = extract_expression_symbols(vectorized_expression)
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
        he_metrics = parse_he_metrics(f"{he_run_result.stdout}\n{he_run_result.stderr}")

        with self._state_lock:
            self._global_logs["run_veclang_expression"] = he_run_result

        result = {
            "mode": "veclang_seal_execution",
            "run_id": run_id,
            "run_root": str(run_root),
            "bench_dir": str(bench_dir),
            "vectorized_expression": vectorized_expression,
            "egraph_result": egraph_result.to_dict(),
            "egraph_metadata": egraph_metadata,
            "inputs": symbols,
            "codegen_result": codegen_result.to_dict(),
            "he_build_results": [he_configure_result.to_dict(), he_build_result.to_dict()],
            "he_run_result": he_run_result.to_dict(),
            "he_metrics": he_metrics,
        }

        # Trace for agentic graph generation (#46, #48, #51)
        _append_mcp_trace({
            "ts": _datetime.now(_timezone.utc).isoformat(),
            "tool": "run_veclang_expression",
            "run_id": run_id,
            "expression": expression_stripped[:2000],
            "vector_width": vector_width,
            "input_slot_count": input_slot_count,
            "he_metrics": he_metrics,
            "benchmark": os.environ.get("AGENTIC_BENCHMARK_NAME", ""),
        })

        return result

    def run_veclang_expression_repeated(
        self,
        expression: str,
        vector_width: int,
        initial_ruleset: int,
        input_slot_count: int,
        default_input_value: int,
        input_values: dict[str, int | list[int]],
        execution_runs: int,
        timeout_seconds: float,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        if execution_runs < 2:
            raise ValidationError("execution_runs must be at least 2")

        single_run = self.run_veclang_expression(
            expression=expression,
            vector_width=vector_width,
            initial_ruleset=initial_ruleset,
            input_slot_count=input_slot_count,
            default_input_value=default_input_value,
            input_values=input_values,
            timeout_seconds=timeout_seconds,
            cancel_event=cancel_event,
        )

        run_root = Path(single_run["run_root"])
        he_main = run_root / "bench" / "he" / "build" / "main"
        if not he_main.exists():
            raise ValidationError(f"HE executable not found after initial run: {he_main}")

        he_run_results: list[dict[str, Any]] = [single_run["he_run_result"]]
        he_metrics_runs: list[dict[str, Any]] = [single_run["he_metrics"]]
        latest_repeated_result: CommandResult | None = None

        for _ in range(execution_runs - 1):
            he_run_result = self._run([str(he_main)], he_main.parent, timeout_seconds, cancel_event)
            he_metrics = parse_he_metrics(f"{he_run_result.stdout}\n{he_run_result.stderr}")
            he_run_results.append(he_run_result.to_dict())
            he_metrics_runs.append(he_metrics)
            latest_repeated_result = he_run_result

        execution_values = [
            float(metrics["execution_time_ms"])
            for metrics in he_metrics_runs
            if metrics.get("execution_time_ms") is not None
        ]
        noise_values = [
            float(metrics["remaining_noise_budget"])
            for metrics in he_metrics_runs
            if metrics.get("remaining_noise_budget") is not None
        ]

        mean_metrics = {
            "execution_time_ms": (
                sum(execution_values) / len(execution_values) if execution_values else None
            ),
            "remaining_noise_budget": (
                sum(noise_values) / len(noise_values) if noise_values else None
            ),
        }

        if latest_repeated_result is not None:
            with self._state_lock:
                self._global_logs["run_veclang_expression_repeated"] = latest_repeated_result

        return {
            "mode": "veclang_seal_execution_repeated",
            "run_id": single_run["run_id"],
            "run_root": single_run["run_root"],
            "bench_dir": single_run["bench_dir"],
            "vectorized_expression": single_run["vectorized_expression"],
            "egraph_result": single_run["egraph_result"],
            "egraph_metadata": single_run["egraph_metadata"],
            "inputs": single_run["inputs"],
            "codegen_result": single_run["codegen_result"],
            "he_build_results": single_run["he_build_results"],
            "execution_runs": execution_runs,
            "he_run_results": he_run_results,
            "he_metrics_runs": he_metrics_runs,
            "he_metrics_mean": mean_metrics,
        }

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


__all__ = ["RunnerWorkflowMixin"]
