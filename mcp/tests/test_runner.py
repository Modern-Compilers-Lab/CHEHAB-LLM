from __future__ import annotations

from pathlib import Path

from adapter.chehab_runner_impl import ChehabRunner, _parse_he_metrics
from adapter.process import CommandResult
from config import ServerConfig


def _make_runner(root: Path) -> ChehabRunner:
    # Tests assert on artifacts inside build/veclang_runs/<uuid>/, so disable
    # post-run cleanup for the runner-level tests.
    config = ServerConfig.create(
        workspace_root=root,
        cleanup_veclang_runs=False,
        cleanup_tmp_files=False,
    )
    return ChehabRunner(config)


def test_list_benchmarks(fake_workspace: Path) -> None:
    runner = _make_runner(fake_workspace)
    assert runner.list_benchmarks() == ["box_blur"]


def test_compile_benchmark_parses_metrics(fake_workspace: Path) -> None:
    runner = _make_runner(fake_workspace)

    result = runner.compile_benchmark(
        benchmark="box_blur",
        vectorize_code=True,
        slot_count=4,
        optimization_method=0,
        window=0,
        call_quantifier=True,
        cse=True,
        const_folding=True,
        timeout_seconds=10,
    )

    assert result["metrics"]["compile_time_ms"] == 150.5
    assert result["metrics"]["depth"] == 8
    assert result["metrics"]["multiplicative_depth"] == 3


def test_run_he_parses_metrics(fake_workspace: Path) -> None:
    runner = _make_runner(fake_workspace)

    result = runner.run_he(
        benchmark="box_blur",
        timeout_seconds=10,
    )

    assert result["metrics"]["execution_time_ms"] == 52.7
    assert result["metrics"]["remaining_noise_budget"] == 34


def test_parse_he_metrics_from_ciphertext_info_table() -> None:
    output = """
execution_time_(ms): 12.5
output ciphertexts info (L=7)
id: level, remaining_noise_budget, actual_noise_upper_bound
c1: 7, 91, 12
c2: 7, 88, 15
""".strip()

    metrics = _parse_he_metrics(output)
    assert metrics["execution_time_ms"] == 12.5
    assert metrics["remaining_noise_budget"] == 88


def test_get_generated_artifact(fake_workspace: Path) -> None:
    runner = _make_runner(fake_workspace)

    content = runner.get_benchmark_artifact("box_blur", "generated-he-cpp")
    assert "int main" in content


def test_rl_optimize_from_expression(fake_workspace: Path) -> None:
    runner = _make_runner(fake_workspace)
    (fake_workspace / "RL" / "fhe_rl").mkdir(parents=True, exist_ok=True)

    observed: dict[str, object] = {}

    def fake_run(command, cwd, timeout_seconds, cancel_event):  # noqa: ANN001
        observed["command"] = list(command)
        observed["cwd"] = cwd
        observed["timeout_seconds"] = timeout_seconds
        output_path = Path(command[-1])
        output_path.write_text("(VecAdd (Vec x1 x3) (Vec x2 x4))\n4 4\n", encoding="utf-8")
        return CommandResult(
            command=list(command),
            cwd=str(cwd),
            exit_code=0,
            stdout="ok\n",
            stderr="",
            duration_seconds=0.01,
            timed_out=False,
            cancelled=False,
        )

    runner._run = fake_run  # type: ignore[method-assign]

    result = runner.rl_optimize(
        input_file=None,
        expression="(Vec (+ x1 x2) (+ x3 x4))",
        tokenizer_type="dynamic",
        timeout_seconds=10,
    )

    command = observed["command"]
    assert isinstance(command, list)
    assert command[0] == "env"
    assert "PYTHONPATH=" in command[1]
    assert command[4:9] == ["-m", "fhe_rl", "--tokenizer_type", "dynamic", "run"]
    assert observed["cwd"] == fake_workspace / "RL"
    assert result["optimized_expression"] == "(VecAdd (Vec x1 x3) (Vec x2 x4))"
    assert result["vector_sizes"] == [4, 4]
    assert result["tokenizer_type"] == "dynamic"


def test_run_veclang_expression_runs_egraph_before_codegen(fake_workspace: Path) -> None:
    runner = _make_runner(fake_workspace)

    runtime_exe = fake_workspace / "build" / "benchmarks" / "veclang_runtime" / "veclang_runtime"
    runtime_exe.parent.mkdir(parents=True, exist_ok=True)
    runtime_exe.write_text(
        """
#!/usr/bin/env bash
set -euo pipefail
echo "veclang_codegen_success"
""".strip()
        + "\n",
        encoding="utf-8",
    )
    runtime_exe.chmod(0o755)

    template_dir = fake_workspace / "benchmarks" / "veclang_runtime" / "he_template"
    template_dir.mkdir(parents=True, exist_ok=True)
    for filename in ("CMakeLists.txt", "main.cpp", "utils.cpp", "utils.hpp"):
        (template_dir / filename).write_text("// test template\n", encoding="utf-8")

    seen_commands: list[list[str]] = []

    def fake_run(command, cwd, timeout_seconds, cancel_event):  # noqa: ANN001
        seen_commands.append(list(command))
        if command[:5] == ["cargo", "run", "--release", "--bin", "egraphs-vectorization"]:
            return CommandResult(
                command=list(command),
                cwd=str(cwd),
                exit_code=0,
                stdout="(VecAdd (Vec a c) (Vec b d))\n4 4 1 7\n",
                stderr="egg ok\n",
                duration_seconds=0.01,
                timed_out=False,
                cancelled=False,
            )
        if command[:2] == ["cmake", "--build"]:
            he_main = cwd / "build" / "main"
            he_main.parent.mkdir(parents=True, exist_ok=True)
            he_main.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
            he_main.chmod(0o755)
        if command and command[0].endswith("/main"):
            return CommandResult(
                command=list(command),
                cwd=str(cwd),
                exit_code=0,
                stdout="execution_time_(ms): 1.23\n",
                stderr=(
                    "output ciphertexts info (L=7)\n"
                    "id: level, remaining_noise_budget, actual_noise_upper_bound\n"
                    "c1: 7, 42, 10\n"
                ),
                duration_seconds=0.01,
                timed_out=False,
                cancelled=False,
            )
        return CommandResult(
            command=list(command),
            cwd=str(cwd),
            exit_code=0,
            stdout="ok\n",
            stderr="",
            duration_seconds=0.01,
            timed_out=False,
            cancelled=False,
        )

    runner._run = fake_run  # type: ignore[method-assign]

    result = runner.run_veclang_expression(
        expression="(Vec (+ a b))",
        vector_width=4,
        initial_ruleset=2,
        input_slot_count=1,
        default_input_value=1,
        input_values={},
        timeout_seconds=10,
    )

    assert seen_commands[0][:5] == ["cargo", "run", "--release", "--bin", "egraphs-vectorization"]
    assert result["egraph_result"]["command"][:5] == ["cargo", "run", "--release", "--bin", "egraphs-vectorization"]
    assert result["egraph_metadata"] == {
        "slot_count": 4,
        "vector_size": 4,
        "stop_reached": 1,
        "egraph_iteration": 7,
    }
    assert result["vectorized_expression"] == "(VecAdd (Vec a c) (Vec b d))"
    assert result["he_metrics"]["execution_time_ms"] == 1.23
    assert result["he_metrics"]["remaining_noise_budget"] == 42

    run_root = Path(result["run_root"])
    assert (run_root / "expression.txt").read_text(encoding="utf-8") == "(Vec (+ a b))\n"
    vectorized_lines = (run_root / "vectorized_code.txt").read_text(encoding="utf-8").splitlines()
    assert vectorized_lines == ["(VecAdd (Vec a c) (Vec b d))", "4 4 1 7"]

    io_header = (Path(result["bench_dir"]) / "fhe_io_example.txt").read_text(encoding="utf-8").splitlines()[0]
    assert io_header.startswith("1 ")


def test_run_veclang_expression_repeated_computes_mean(fake_workspace: Path) -> None:
    runner = _make_runner(fake_workspace)

    runtime_exe = fake_workspace / "build" / "benchmarks" / "veclang_runtime" / "veclang_runtime"
    runtime_exe.parent.mkdir(parents=True, exist_ok=True)
    runtime_exe.write_text("#!/usr/bin/env bash\nset -euo pipefail\necho \"veclang_codegen_success\"\n", encoding="utf-8")
    runtime_exe.chmod(0o755)

    template_dir = fake_workspace / "benchmarks" / "veclang_runtime" / "he_template"
    template_dir.mkdir(parents=True, exist_ok=True)
    for filename in ("CMakeLists.txt", "main.cpp", "utils.cpp", "utils.hpp"):
        (template_dir / filename).write_text("// test template\n", encoding="utf-8")

    run_index = {"value": 0}

    def fake_run(command, cwd, timeout_seconds, cancel_event):  # noqa: ANN001
        if command[:5] == ["cargo", "run", "--release", "--bin", "egraphs-vectorization"]:
            return CommandResult(
                command=list(command),
                cwd=str(cwd),
                exit_code=0,
                stdout="(VecAdd (Vec a c) (Vec b d))\n4 4 1 7\n",
                stderr="egg ok\n",
                duration_seconds=0.01,
                timed_out=False,
                cancelled=False,
            )
        if command[:2] == ["cmake", "--build"]:
            he_main = cwd / "build" / "main"
            he_main.parent.mkdir(parents=True, exist_ok=True)
            he_main.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
            he_main.chmod(0o755)

        if command and command[0].endswith("/main"):
            run_index["value"] += 1
            idx = run_index["value"]
            return CommandResult(
                command=list(command),
                cwd=str(cwd),
                exit_code=0,
                stdout=f"execution_time_(ms): {float(idx):.2f}\n",
                stderr=(
                    "output ciphertexts info (L=7)\n"
                    "id: level, remaining_noise_budget, actual_noise_upper_bound\n"
                    f"c1: 7, {40 - idx}, 10\n"
                ),
                duration_seconds=0.01,
                timed_out=False,
                cancelled=False,
            )

        return CommandResult(
            command=list(command),
            cwd=str(cwd),
            exit_code=0,
            stdout="ok\n",
            stderr="",
            duration_seconds=0.01,
            timed_out=False,
            cancelled=False,
        )

    runner._run = fake_run  # type: ignore[method-assign]

    result = runner.run_veclang_expression_repeated(
        expression="(Vec (+ a b))",
        vector_width=4,
        initial_ruleset=2,
        input_slot_count=1,
        default_input_value=1,
        input_values={},
        execution_runs=3,
        timeout_seconds=10,
    )

    assert result["mode"] == "veclang_seal_execution_repeated"
    assert result["execution_runs"] == 3
    assert len(result["he_run_results"]) == 3
    assert len(result["he_metrics_runs"]) == 3
    assert result["he_metrics_mean"]["execution_time_ms"] == 2.0
    assert result["he_metrics_mean"]["remaining_noise_budget"] == 38.0
    assert result["egraph_metadata"]["egraph_iteration"] == 7
    assert result["egraph_result"]["command"][:5] == ["cargo", "run", "--release", "--bin", "egraphs-vectorization"]
