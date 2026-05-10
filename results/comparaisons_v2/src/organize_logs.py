"""Reorganize fhe-agentic raw artifacts into a comparaisons_v2-style by_variant tree.

Source: results/fhe-agentic/<family>/<run>/<raw_dir>/ — flat files named
    NNN_BBBB_<benchmark>(_runMM)?(.json|.prompt.txt|.message.txt|.stdout.log|.stderr.log|.stdout.log.attempt1|.stderr.log.attempt1)
    NNN_BBBB_<benchmark>(_runMM)?_traces/tool_trace.jsonl

Destination: results/comparaisons_v2/<date>/raw_inputs/by_variant_logs/<variant>/benchmarks/<benchmark>/
    Primary run: agent.json, prompt.txt, stdout.log, stderr.log, message.txt, tool_trace.jsonl
                 plus stdout.log.attempt1 / stderr.log.attempt1 if the agent had an internal retry.
    Older runs:  runs/run01/{...}, runs/run02/{...} — each in the same per-file layout.

Primary run = highest _runNN suffix found (base name with no suffix counts as run01).
"""
from __future__ import annotations

import re
import shutil
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

REPO = Path("/home/khaled/dev/chehab")
SRC_ROOT = REPO / "results" / "fhe-agentic"
DST_ROOT = REPO / "results" / "comparaisons_v2" / "2026-05-04" / "raw_inputs" / "by_variant_logs"

# Each variant maps to a list of source dirs. Multiple sources are interpreted as
# successive runs of the same benchmarks (run01, run02, ...). Older runs go under
# runs/runNN/ and the latest becomes the benchmark's primary.
VARIANTS: dict[str, list[Path]] = {
    "claude_sonnet__without_execution": [
        SRC_ROOT / "fhe-agentic-claude" / "fhe-agentic-claude-without-execution" / "agentic_fhe_optimizer_raw",
    ],
    # claude_sonnet__real_execution has the bulk of benchmarks under a nested
    # subdir (same name, one level deep) plus a smaller flat layer of later
    # rerun artifacts. Nested = older, flat = newer rerun pass.
    "claude_sonnet__real_execution": [
        SRC_ROOT / "fhe-agentic-claude" / "fhe-agentic-claude-real-execution" / "agentic_fhe_optimizer_tools_only_raw" / "agentic_fhe_optimizer_tools_only_raw",
        SRC_ROOT / "fhe-agentic-claude" / "fhe-agentic-claude-real-execution" / "agentic_fhe_optimizer_tools_only_raw",
    ],
    # haiku has the main batch under raw_haiku/ plus a small rerun batch under
    # raw/ from ~10 days later. raw/ is newer.
    "haiku": [
        SRC_ROOT / "fhe-agentic-haiku" / "agentic_fhe_optimizer_raw_haiku",
        SRC_ROOT / "fhe-agentic-haiku" / "agentic_fhe_optimizer_raw",
    ],
    # opencode_kimi: two sequential runs over the same benchmark set
    # (originally labelled seed_a / seed_b but they're just successive runs,
    # not different seeds). seed_a was written ~1s before seed_b.
    "opencode_kimi": [
        SRC_ROOT / "fhe-agentic-opencode" / "opencode_fhe_optimizer_tools_only_raw__openrouter_moonshotai_kimi-k2-thinking_seed_a",
        SRC_ROOT / "fhe-agentic-opencode" / "opencode_fhe_optimizer_tools_only_raw__openrouter_moonshotai_kimi-k2-thinking_seed_b",
    ],
    # codex: four sequential passes (v1 → v2 → v3 → v3-final). v1 and v2
    # nest the actual files one level deeper; v3 keeps them flat. The largest
    # batch (65 benches) lives in a separate sibling tree under
    # results/fhe-agentic-codex/codex_fhe_optimizer_raw_final/. The newest
    # pass for each benchmark wins as the primary entry.
    "codex": [
        SRC_ROOT / "fhe-agentic-codex" / "codex_fhe_optimizer_raw" / "codex_fhe_optimizer_raw",
        SRC_ROOT / "fhe-agentic-codex" / "codex_fhe_optimizer_raw_v2" / "codex_fhe_optimizer_raw_v2",
        SRC_ROOT / "fhe-agentic-codex" / "codex_fhe_optimizer_raw_v3",
        REPO / "results" / "fhe-agentic-codex" / "codex_fhe_optimizer_raw_final" / "codex_fhe_optimizer_raw_v3",
    ],
    # codex without execution: symbolic-only run (no HE binary, no chehab MCP).
    # Single pass over all 71 benchmarks, with failed cases re-run inline.
    "codex__without_execution": [
        REPO / "results" / "codex_fhe_optimizer_symbolic_raw",
    ],
}

# Map source filename suffix -> destination filename inside a run dir.
SUFFIX_MAP = {
    ".json":                "agent.json",
    ".prompt.txt":          "prompt.txt",
    ".message.txt":         "message.txt",
    ".stdout.log":          "stdout.log",
    ".stderr.log":          "stderr.log",
    ".stdout.log.attempt1": "stdout.log.attempt1",
    ".stderr.log.attempt1": "stderr.log.attempt1",
    ".stdout.log.attempt2": "stdout.log.attempt2",
    ".stderr.log.attempt2": "stderr.log.attempt2",
}

# NNN_BBBB_<benchmark>[_runMM][<suffix>]
STEM_RE = re.compile(r"^(?P<order>\d{3})_(?P<bid>\d{4})_(?P<bench>.+?)(?:_run(?P<run>\d{2}))?$")


@dataclass
class Artifact:
    bench: str
    run_idx: int  # 1 = base (no _runNN), 2 = _run02, etc.
    dest_name: str
    src: Path


def split_suffix(name: str) -> tuple[str, str] | None:
    # Match the longest suffix first so .stdout.log.attempt1 wins over .stdout.log.
    for suf in sorted(SUFFIX_MAP, key=len, reverse=True):
        if name.endswith(suf):
            return name[: -len(suf)], suf
    return None


def parse_stem(stem: str) -> tuple[str, int] | None:
    m = STEM_RE.match(stem)
    if not m:
        return None
    bench = m.group("bench")
    run = int(m.group("run")) if m.group("run") else 1
    return bench, run


def collect(src_dir: Path) -> dict[str, dict[int, list[Artifact]]]:
    """Return {benchmark: {run_idx: [Artifact, ...]}}."""
    out: dict[str, dict[int, list[Artifact]]] = defaultdict(lambda: defaultdict(list))

    for entry in sorted(src_dir.iterdir()):
        name = entry.name
        if entry.is_dir():
            if not name.endswith("_traces"):
                continue
            stem = name[: -len("_traces")]
            parsed = parse_stem(stem)
            if not parsed:
                continue
            bench, run_idx = parsed
            trace = entry / "tool_trace.jsonl"
            if trace.exists():
                out[bench][run_idx].append(Artifact(bench, run_idx, "tool_trace.jsonl", trace))
            continue

        split = split_suffix(name)
        if not split:
            continue
        stem, suf = split
        parsed = parse_stem(stem)
        if not parsed:
            continue
        bench, run_idx = parsed
        out[bench][run_idx].append(Artifact(bench, run_idx, SUFFIX_MAP[suf], entry))

    return out


def write_variant(variant: str, src_dirs: list[Path]) -> tuple[int, int]:
    """Returns (n_benchmarks, n_files_copied)."""
    missing = [d for d in src_dirs if not d.is_dir()]
    if missing:
        for d in missing:
            print(f"[skip] {variant}: source missing — {d}")
        return (0, 0)

    # Merge collections from each source, offsetting run indices so that
    # source[0]'s runs come before source[1]'s, etc. Within a source, internal
    # _runNN suffixes still rank correctly relative to each other.
    merged: dict[str, dict[int, list[Artifact]]] = defaultdict(lambda: defaultdict(list))
    base = 0
    for src_dir in src_dirs:
        bench_runs = collect(src_dir)
        max_run_in_src = max((max(r) for r in bench_runs.values()), default=0)
        for bench, runs in bench_runs.items():
            for run_idx, arts in runs.items():
                merged[bench][base + run_idx].extend(arts)
        base += max_run_in_src

    out_root = DST_ROOT / variant / "benchmarks"
    if out_root.exists():
        shutil.rmtree(out_root)
    n_files = 0

    for bench, runs in merged.items():
        bench_dir = out_root / bench
        bench_dir.mkdir(parents=True, exist_ok=True)

        # Per-artifact promotion: for each filename (agent.json, prompt.txt, ...),
        # the bench root gets the copy from the latest run that produced it.
        # Earlier runs missing in newer attempts can still surface via older runs.
        latest_per_file: dict[str, Artifact] = {}
        for run_idx in sorted(runs):
            for art in runs[run_idx]:
                latest_per_file[art.dest_name] = art  # later run overwrites

        for dest_name, art in latest_per_file.items():
            shutil.copy2(art.src, bench_dir / dest_name)
            n_files += 1

        # Always preserve full per-run state when there are multiple attempts.
        if len(runs) > 1:
            for run_idx, arts in sorted(runs.items()):
                run_dir = bench_dir / "runs" / f"run{run_idx:02d}"
                run_dir.mkdir(parents=True, exist_ok=True)
                for art in arts:
                    shutil.copy2(art.src, run_dir / art.dest_name)
                    n_files += 1

    return (len(merged), n_files)


def main() -> None:
    DST_ROOT.mkdir(parents=True, exist_ok=True)
    summary: list[str] = []
    for variant, src_dirs in VARIANTS.items():
        n_b, n_f = write_variant(variant, src_dirs)
        srcs = ", ".join(str(d.relative_to(REPO)) for d in src_dirs)
        line = f"{variant:38s} benchmarks={n_b:3d}  files={n_f:5d}  src={srcs}"
        print(line)
        summary.append(line)

    manifest = DST_ROOT / "MANIFEST.txt"
    manifest.write_text(
        "by_variant_logs/ — per-benchmark agent logs and tool calls, organized to mirror\n"
        "the comparaisons_v2 by_variant/ layout.\n\n"
        "Layout: <variant>/benchmarks/<benchmark>/{agent.json, prompt.txt, stdout.log,\n"
        "stderr.log, message.txt (codex), tool_trace.jsonl, runs/runNN/...}\n\n"
        "Primary files in each benchmark dir come from the most recent run; older attempts\n"
        "are preserved under runs/runNN/. Generated by src/organize_logs.py.\n\n"
        + "\n".join(summary) + "\n"
    )


if __name__ == "__main__":
    main()
