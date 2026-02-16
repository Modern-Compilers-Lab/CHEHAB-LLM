#!/usr/bin/env python3
"""Run Codex CLI on all VecLang benchmarks and aggregate results into CSV."""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_BENCHMARKS_FILE = Path("RL/fhe_rl/datasets/benchmarks.txt")
DEFAULT_SKILL_FILE = Path("agentic-approach/.codex/skills/fhe-optimizer/SKILL.md")
DEFAULT_PROMPT_TEMPLATE = Path("scripts/codex_fhe_optimizer_prompt.txt")
DEFAULT_SCHEMA_FILE = Path("scripts/codex_fhe_optimizer_schema.schema")
DEFAULT_OUTPUT_CSV = Path("results/codex_fhe_optimizer_results.csv")
DEFAULT_RAW_DIR = Path("results/codex_fhe_optimizer_raw")
DEFAULT_WORKDIR = Path(".")


CSV_COLUMNS = [
    "run_utc",
    "benchmark_name",
    "source_line",
    "codex_exit_code",
    "attempts",
    "elapsed_seconds",
    "status",
    "equivalent",
    "evaluation_mode",
    "baseline_multiplicative_depth",
    "optimized_multiplicative_depth",
    "delta_multiplicative_depth",
    "baseline_expression_depth",
    "optimized_expression_depth",
    "delta_expression_depth",
    "baseline_total_operations",
    "optimized_total_operations",
    "delta_total_operations",
    "actual_execution_time_ms",
    "actual_remaining_noise_budget",
    "baseline_operation_counts_json",
    "optimized_operation_counts_json",
    "transformation_steps",
    "equivalence_method",
    "equivalence_reason",
    "error",
    "raw_prompt_path",
    "raw_stdout_path",
    "raw_stderr_path",
    "raw_message_path",
    "raw_json_path",
]


@dataclass(frozen=True)
class BenchmarkCase:
    line_no: int
    name: str
    expression: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Codex FHE optimizer for each benchmark expression and write CSV results.",
    )
    parser.add_argument(
        "--benchmarks-file",
        type=Path,
        default=DEFAULT_BENCHMARKS_FILE,
        help=f"Path to benchmark list file (default: {DEFAULT_BENCHMARKS_FILE})",
    )
    parser.add_argument(
        "--skill-file",
        type=Path,
        default=DEFAULT_SKILL_FILE,
        help=f"Skill spec path injected into prompt (default: {DEFAULT_SKILL_FILE})",
    )
    parser.add_argument(
        "--prompt-template",
        type=Path,
        default=DEFAULT_PROMPT_TEMPLATE,
        help=f"Prompt template file with placeholders (default: {DEFAULT_PROMPT_TEMPLATE})",
    )
    parser.add_argument(
        "--schema-file",
        type=Path,
        default=DEFAULT_SCHEMA_FILE,
        help=f"JSON schema used by codex --output-schema (default: {DEFAULT_SCHEMA_FILE})",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=DEFAULT_OUTPUT_CSV,
        help=f"CSV output path (default: {DEFAULT_OUTPUT_CSV})",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help=f"Directory for per-benchmark raw logs (default: {DEFAULT_RAW_DIR})",
    )
    parser.add_argument(
        "--workdir",
        type=Path,
        default=DEFAULT_WORKDIR,
        help="Codex working directory passed to --cd",
    )
    parser.add_argument(
        "--codex-bin",
        default="codex",
        help="Codex CLI executable (default: codex)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional model passed to codex -m",
    )
    parser.add_argument(
        "--evaluation-mode",
        choices=["estimated", "actual", "hybrid"],
        default="estimated",
        help="Evaluation mode injected in prompt (default: estimated)",
    )
    parser.add_argument(
        "--chehab-mcp-mode",
        choices=["auto", "on", "off"],
        default="auto",
        help=(
            "Control chehab MCP usage for codex exec. "
            "'auto' disables it for estimated mode and keeps it otherwise."
        ),
    )
    parser.add_argument(
        "--start-line",
        type=int,
        default=1,
        help="1-based source line to start from (default: 1)",
    )
    parser.add_argument(
        "--max-benchmarks",
        type=int,
        default=None,
        help="Maximum number of benchmarks to run",
    )
    parser.add_argument(
        "--only-benchmark",
        action="append",
        default=[],
        help="Run only matching benchmark name(s); repeatable",
    )
    parser.add_argument(
        "--name-regex",
        default=None,
        help="Run only benchmark names matching this regex",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=int,
        default=1800,
        help="Per-benchmark codex timeout (default: 1800)",
    )
    parser.add_argument(
        "--chehab-mcp-startup-timeout-seconds",
        type=int,
        default=120,
        help="Codex MCP startup timeout for chehab server (default: 120)",
    )
    parser.add_argument(
        "--chehab-mcp-tool-timeout-seconds",
        type=int,
        default=7200,
        help="Codex MCP tool timeout for chehab server (default: 7200)",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=2,
        help="Retry count for transient codex failures (default: 2)",
    )
    parser.add_argument(
        "--retry-backoff-seconds",
        type=float,
        default=3.0,
        help="Base backoff in seconds between retries (default: 3.0)",
    )
    parser.add_argument(
        "--sleep-seconds",
        type=float,
        default=0.0,
        help="Delay between benchmarks (default: 0)",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip benchmarks already present in output CSV",
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Stop at first benchmark error",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show selected benchmarks and exit without running Codex",
    )
    parser.add_argument(
        "--skip-git-repo-check",
        action="store_true",
        help="Pass --skip-git-repo-check to codex exec",
    )
    full_auto_group = parser.add_mutually_exclusive_group()
    full_auto_group.add_argument(
        "--full-auto",
        dest="full_auto",
        action="store_true",
        default=True,
        help="Pass --full-auto to codex exec (default)",
    )
    full_auto_group.add_argument(
        "--no-full-auto",
        dest="full_auto",
        action="store_false",
        help="Do not pass --full-auto",
    )
    parser.add_argument(
        "--extra-arg",
        action="append",
        default=[],
        help="Extra argument token to append to codex exec command; repeatable",
    )
    return parser.parse_args()


def load_benchmarks(path: Path) -> list[BenchmarkCase]:
    cases: list[BenchmarkCase] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("#"):
                continue
            if ":" not in line:
                raise ValueError(
                    f"Invalid benchmark line {line_no}: missing ':benchmark_name' suffix."
                )
            expression, name = line.rsplit(":", 1)
            expression = expression.strip()
            name = name.strip()
            if not expression or not name:
                raise ValueError(
                    f"Invalid benchmark line {line_no}: empty expression or benchmark name."
                )
            cases.append(BenchmarkCase(line_no=line_no, name=name, expression=expression))
    return cases


def read_existing_benchmark_names(csv_path: Path) -> set[str]:
    names: set[str] = set()
    if not csv_path.exists():
        return names
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = (row.get("benchmark_name") or "").strip()
            if name:
                names.add(name)
    return names


def sanitize_filename(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._")
    return cleaned or "benchmark"


def extract_json_payload(text: str) -> tuple[dict[str, Any] | None, str | None]:
    stripped = text.strip()
    if not stripped:
        return None, "empty_message"
    if stripped.startswith("```"):
        stripped = re.sub(r"^```[a-zA-Z0-9_-]*\n?", "", stripped)
        stripped = re.sub(r"\n?```$", "", stripped).strip()
    try:
        data = json.loads(stripped)
        if isinstance(data, dict):
            return data, None
        return None, "message_is_not_json_object"
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        for idx, char in enumerate(stripped):
            if char != "{":
                continue
            try:
                data, _end = decoder.raw_decode(stripped[idx:])
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict):
                return data, None
        return None, "json_parse_failed"


def nested_dict_value(obj: dict[str, Any] | None, *keys: str) -> Any:
    current: Any = obj
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def as_compact_json(value: Any) -> str:
    if value is None:
        return ""
    try:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    except TypeError:
        return str(value)


def select_cases(args: argparse.Namespace, all_cases: list[BenchmarkCase]) -> list[BenchmarkCase]:
    selected = [case for case in all_cases if case.line_no >= args.start_line]

    if args.only_benchmark:
        wanted = set(args.only_benchmark)
        selected = [case for case in selected if case.name in wanted]

    if args.name_regex:
        regex = re.compile(args.name_regex)
        selected = [case for case in selected if regex.search(case.name)]

    if args.skip_existing:
        existing_names = read_existing_benchmark_names(args.output_csv)
        selected = [case for case in selected if case.name not in existing_names]

    if args.max_benchmarks is not None:
        selected = selected[: args.max_benchmarks]

    return selected


def build_prompt(
    template: str,
    skill_file: Path,
    benchmark_name: str,
    expression: str,
    evaluation_mode: str,
) -> str:
    return template.format(
        skill_file=skill_file.as_posix(),
        benchmark_name=benchmark_name,
        expression=expression,
        evaluation_mode=evaluation_mode,
    )


def build_codex_command(
    args: argparse.Namespace,
    schema_file: Path,
    message_file: Path,
) -> list[str]:
    cmd = [args.codex_bin, "exec", "--cd", str(args.workdir)]
    use_chehab_mcp = True
    if args.chehab_mcp_mode == "off":
        use_chehab_mcp = False
    elif args.chehab_mcp_mode == "auto" and args.evaluation_mode == "estimated":
        use_chehab_mcp = False
    if not use_chehab_mcp:
        cmd.extend(["-c", "mcp_servers.chehab.enabled=false"])
    else:
        cmd.extend(
            [
                "-c",
                f"mcp_servers.chehab.startup_timeout_sec={args.chehab_mcp_startup_timeout_seconds}",
                "-c",
                f"mcp_servers.chehab.tool_timeout_sec={args.chehab_mcp_tool_timeout_seconds}",
            ]
        )
    if args.full_auto:
        cmd.append("--full-auto")
    if args.skip_git_repo_check:
        cmd.append("--skip-git-repo-check")
    if args.model:
        cmd.extend(["-m", args.model])
    cmd.extend(["--output-schema", str(schema_file)])
    cmd.extend(["-o", str(message_file)])
    cmd.extend(args.extra_arg)
    cmd.append("-")
    return cmd


def classify_stderr(stderr: str) -> str:
    text = stderr.lower()
    if "invalid_json_schema" in text:
        return "invalid_output_schema"
    if "stream disconnected before completion" in text:
        return "stream_disconnected"
    if "error sending request for url" in text:
        return "network_request_failed"
    if "mcp startup: failed: chehab" in text:
        return "chehab_mcp_start_failed"
    if "no last agent message" in text:
        return "no_last_message"
    return ""


def should_retry(exit_code: int | None, run_error: str | None, stderr_text: str) -> bool:
    if run_error and run_error.startswith("timeout_after_"):
        return True
    if exit_code in (None, 0):
        return False
    text = stderr_text.lower()
    retry_markers = [
        "stream disconnected before completion",
        "error sending request for url",
        "temporarily unavailable",
        "connection reset",
        "timed out",
        "retrying sampling request",
    ]
    return any(marker in text for marker in retry_markers)


def main() -> int:
    args = parse_args()

    if shutil.which(args.codex_bin) is None:
        print(f"ERROR: '{args.codex_bin}' is not in PATH.", file=sys.stderr)
        return 2

    for required in (args.benchmarks_file, args.skill_file, args.prompt_template, args.schema_file):
        if not required.exists():
            print(f"ERROR: Missing required file: {required}", file=sys.stderr)
            return 2

    args.workdir = args.workdir.resolve()
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    args.raw_dir.mkdir(parents=True, exist_ok=True)

    try:
        all_cases = load_benchmarks(args.benchmarks_file)
    except Exception as exc:
        print(f"ERROR: Failed to parse benchmark file: {exc}", file=sys.stderr)
        return 2

    selected_cases = select_cases(args, all_cases)
    print(f"Loaded {len(all_cases)} benchmarks, selected {len(selected_cases)} to run.")

    if not selected_cases:
        print("Nothing to run.")
        return 0

    if args.dry_run:
        for idx, case in enumerate(selected_cases, start=1):
            print(f"{idx:03d}. line {case.line_no}: {case.name}")
        return 0

    template = args.prompt_template.read_text(encoding="utf-8")

    csv_exists = args.output_csv.exists()
    with args.output_csv.open("a", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_COLUMNS)
        if not csv_exists:
            writer.writeheader()
            csv_file.flush()

        for run_idx, case in enumerate(selected_cases, start=1):
            safe_name = sanitize_filename(case.name)
            prefix = args.raw_dir / f"{run_idx:03d}_{case.line_no:04d}_{safe_name}"
            prompt_path = prefix.with_suffix(".prompt.txt")
            stdout_path = prefix.with_suffix(".stdout.log")
            stderr_path = prefix.with_suffix(".stderr.log")
            message_path = prefix.with_suffix(".message.txt")
            json_path = prefix.with_suffix(".json")

            prompt = build_prompt(
                template=template,
                skill_file=args.skill_file,
                benchmark_name=case.name,
                expression=case.expression,
                evaluation_mode=args.evaluation_mode,
            )
            prompt_path.write_text(prompt, encoding="utf-8")

            cmd = build_codex_command(args=args, schema_file=args.schema_file, message_file=message_path)
            print(
                f"[{run_idx:03d}/{len(selected_cases):03d}] "
                f"{case.name} (line {case.line_no})"
            )

            started = time.time()
            exit_code: int | None = None
            timed_out = False
            run_error: str | None = None
            parsed_payload: dict[str, Any] | None = None
            parse_error: str | None = None
            attempts_run = 0
            last_stdout = ""
            last_stderr = ""

            max_attempts = max(1, args.retries + 1)
            for attempt in range(1, max_attempts + 1):
                attempts_run = attempt
                attempt_suffix = "" if attempt == max_attempts else f".attempt{attempt}"
                attempt_stdout_path = Path(f"{stdout_path}{attempt_suffix}")
                attempt_stderr_path = Path(f"{stderr_path}{attempt_suffix}")

                timed_out = False
                run_error = None
                exit_code = None
                try:
                    proc = subprocess.run(
                        cmd,
                        input=prompt,
                        text=True,
                        capture_output=True,
                        timeout=args.timeout_seconds,
                        cwd=str(args.workdir),
                    )
                    exit_code = proc.returncode
                    last_stdout = proc.stdout or ""
                    last_stderr = proc.stderr or ""
                except subprocess.TimeoutExpired as exc:
                    timed_out = True
                    exit_code = None
                    run_error = f"timeout_after_{args.timeout_seconds}s"
                    last_stdout = (exc.stdout or "")
                    last_stderr = (exc.stderr or "")
                except Exception as exc:
                    run_error = f"subprocess_error:{type(exc).__name__}:{exc}"
                    last_stdout = ""
                    last_stderr = str(exc)

                attempt_stdout_path.write_text(last_stdout, encoding="utf-8")
                attempt_stderr_path.write_text(last_stderr, encoding="utf-8")

                if not should_retry(exit_code=exit_code, run_error=run_error, stderr_text=last_stderr):
                    break
                if attempt < max_attempts:
                    delay = args.retry_backoff_seconds * attempt
                    print(f"    transient failure, retrying in {delay:.1f}s (attempt {attempt}/{max_attempts})")
                    time.sleep(delay)

            stdout_path.write_text(last_stdout, encoding="utf-8")
            stderr_path.write_text(last_stderr, encoding="utf-8")

            elapsed = time.time() - started

            message_text = ""
            if message_path.exists():
                message_text = message_path.read_text(encoding="utf-8", errors="replace")

            if message_text:
                parsed_payload, parse_error = extract_json_payload(message_text)
            else:
                parse_error = "missing_or_empty_message_file"

            if parsed_payload is not None:
                json_path.write_text(
                    json.dumps(parsed_payload, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )

            status = nested_dict_value(parsed_payload, "status")
            if not isinstance(status, str):
                status = ""
            if not status:
                if timed_out:
                    status = "codex_timeout"
                elif run_error:
                    status = "codex_error"
                elif parse_error:
                    status = "invalid_json_response"
                elif exit_code and exit_code != 0:
                    status = "codex_nonzero_exit"
                else:
                    status = "unknown"

            equivalent = nested_dict_value(parsed_payload, "equivalence_report", "equivalent")
            evaluation_mode = nested_dict_value(parsed_payload, "evaluation_mode")
            if not isinstance(evaluation_mode, str):
                evaluation_mode = ""

            baseline_counts = nested_dict_value(parsed_payload, "baseline_metrics", "operation_counts")
            optimized_counts = nested_dict_value(parsed_payload, "optimized_metrics", "operation_counts")
            trace = nested_dict_value(parsed_payload, "transformation_trace")

            error_parts: list[str] = []
            if run_error:
                error_parts.append(run_error)
            if exit_code not in (None, 0):
                error_parts.append(f"codex_exit_code_{exit_code}")
            stderr_class = classify_stderr(last_stderr)
            if stderr_class:
                error_parts.append(stderr_class)
            if parse_error:
                error_parts.append(parse_error)
            error_text = ";".join(error_parts)

            row = {
                "run_utc": datetime.now(timezone.utc).isoformat(),
                "benchmark_name": case.name,
                "source_line": case.line_no,
                "codex_exit_code": "" if exit_code is None else exit_code,
                "attempts": attempts_run,
                "elapsed_seconds": f"{elapsed:.3f}",
                "status": status,
                "equivalent": equivalent,
                "evaluation_mode": evaluation_mode,
                "baseline_multiplicative_depth": nested_dict_value(
                    parsed_payload, "baseline_metrics", "multiplicative_depth"
                ),
                "optimized_multiplicative_depth": nested_dict_value(
                    parsed_payload, "optimized_metrics", "multiplicative_depth"
                ),
                "delta_multiplicative_depth": nested_dict_value(
                    parsed_payload, "delta", "multiplicative_depth"
                ),
                "baseline_expression_depth": nested_dict_value(
                    parsed_payload, "baseline_metrics", "expression_depth"
                ),
                "optimized_expression_depth": nested_dict_value(
                    parsed_payload, "optimized_metrics", "expression_depth"
                ),
                "delta_expression_depth": nested_dict_value(
                    parsed_payload, "delta", "expression_depth"
                ),
                "baseline_total_operations": nested_dict_value(
                    parsed_payload, "baseline_metrics", "total_operations"
                ),
                "optimized_total_operations": nested_dict_value(
                    parsed_payload, "optimized_metrics", "total_operations"
                ),
                "delta_total_operations": nested_dict_value(
                    parsed_payload, "delta", "total_operations"
                ),
                "actual_execution_time_ms": nested_dict_value(
                    parsed_payload, "actual_metrics", "execution_time_ms"
                ),
                "actual_remaining_noise_budget": nested_dict_value(
                    parsed_payload, "actual_metrics", "remaining_noise_budget"
                ),
                "baseline_operation_counts_json": as_compact_json(baseline_counts),
                "optimized_operation_counts_json": as_compact_json(optimized_counts),
                "transformation_steps": len(trace) if isinstance(trace, list) else "",
                "equivalence_method": nested_dict_value(
                    parsed_payload, "equivalence_report", "method"
                ),
                "equivalence_reason": nested_dict_value(
                    parsed_payload, "equivalence_report", "reason"
                ),
                "error": error_text,
                "raw_prompt_path": prompt_path.as_posix(),
                "raw_stdout_path": stdout_path.as_posix(),
                "raw_stderr_path": stderr_path.as_posix(),
                "raw_message_path": message_path.as_posix(),
                "raw_json_path": json_path.as_posix() if json_path.exists() else "",
            }

            writer.writerow(row)
            csv_file.flush()

            short_result = status
            if error_text:
                short_result += f" ({error_text})"
            print(f"    -> {short_result}")

            if args.stop_on_error and row["error"]:
                print("Stopping on error as requested.")
                return 1

            if args.sleep_seconds > 0:
                time.sleep(args.sleep_seconds)

    print(f"Finished. CSV written to: {args.output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
