"""Base mixin containing shared CHEHAB runner state and filesystem helpers."""

from __future__ import annotations

import json
import shutil
import tempfile
import threading
from pathlib import Path

from config import ServerConfig
from constants import (
    HE_TEMPLATE_FILES,
    HE_TEMPLATE_SUBDIR,
    TEMP_SUBDIR_NAME,
    VECLANG_RUNTIME_SUBPATH,
)
from errors import CommandExecutionError, ToolExecutionError, ValidationError
from security import resolve_workspace_path, validate_benchmark_name
from adapter.process import CommandResult, ProcessRunner
from .types import BenchmarkState


class RunnerBaseMixin:
    """Shared state and helper operations for CHEHAB runner mixins."""

    def __init__(self, config: ServerConfig, process_runner: ProcessRunner | None = None) -> None:
        self.config = config
        self._process_runner = process_runner or ProcessRunner(max_output_bytes=config.max_output_bytes)
        self._state_lock = threading.Lock()
        self._benchmark_state: dict[str, BenchmarkState] = {}
        self._global_logs: dict[str, CommandResult] = {}

    def global_status(self) -> dict[str, object]:
        with self._state_lock:
            global_logs = {name: result.to_dict() for name, result in self._global_logs.items()}
        return {
            "workspace_root": str(self.config.workspace_root),
            "build_dir": str(self.config.build_dir),
            "egraphs_dir": str(self.config.egraphs_dir),
            "benchmarks": self.list_benchmarks(),
            "global_logs": global_logs,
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
            raise ToolExecutionError(
                "Command failed: "
                + json.dumps(
                    {
                        "command": command,
                        "cwd": str(cwd),
                        "details": exc.result,
                    }
                ),
                payload=exc.result,
            ) from exc

    def _create_temp_expression_file(self, expression: str) -> Path:
        temp_dir = self.config.workspace_root / TEMP_SUBDIR_NAME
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
        template_dir = self.config.workspace_root.joinpath(*VECLANG_RUNTIME_SUBPATH, HE_TEMPLATE_SUBDIR)

        missing = [name for name in HE_TEMPLATE_FILES if not (template_dir / name).exists()]
        if missing:
            missing_files = ", ".join(missing)
            raise ValidationError(f"Missing HE template files in {template_dir}: {missing_files}")

        for filename in HE_TEMPLATE_FILES:
            shutil.copy2(template_dir / filename, he_dir / filename)


__all__ = ["RunnerBaseMixin"]
