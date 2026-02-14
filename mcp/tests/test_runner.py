from __future__ import annotations

from pathlib import Path

from adapter.chehab_runner_impl import ChehabRunner, _parse_he_metrics
from config import ServerConfig


def _make_runner(root: Path) -> ChehabRunner:
    config = ServerConfig.create(workspace_root=root)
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
