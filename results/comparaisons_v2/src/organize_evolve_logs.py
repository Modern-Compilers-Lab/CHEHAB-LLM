"""Mirror fhe-evolve raw run artifacts into the by_variant_logs/ tree.

Companion to organize_logs.py (which handles LLM-agentic variants). The
evolve runs have a different on-disk layout, so they need their own
mapping. Layout produced here:

    by_variant_logs/<variant>/benchmarks/<bench>[__<source_tag>]/...

Each per-benchmark dir contains the full evolve artefacts:
    best/, checkpoints/, logs/, evolution_summary.json,
    evolution_trace.jsonl, reference.vec, resolved_config.yaml,
    run.log, stdout.log, stderr.log

Source provenance follows results/comparaisons_v2/registry.yaml:

    fhe_evolve_v1            best-of merge of optimizer_raw + seed_a/b/rc3
                             (_hard_* and _long_timeout excluded on purpose)
    fhe_evolve_v2__c3        v1_validation_2axis/c3 (primary; no suffix)
                             + v1_validation/c3            (__4ax)
                             + v1_validation_2axis/c3hvfix (__hvfix)
                             + mutation_crossover_reflection (__mxr)
    fhe_evolve_v2__c{4,5,45,6}  v1_validation_2axis/c<n> (primary)
                                + phase7/c<n>          (__phase7, if present)
    fhe_evolve_v2__c7        phase7/c7 only (no 2axis cell exists)

Run from anywhere; pass the repo root via $CHEHAB_REPO or rely on the
script's parent walk to find a `results/` sibling.
"""
from __future__ import annotations

import os
import re
import shutil
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------------------
# Repo root resolution: env override, else walk up from this file until we
# see a `results/comparaisons_v2/` sibling.
# ---------------------------------------------------------------------------
def find_repo() -> Path:
    env = os.environ.get("CHEHAB_REPO")
    if env:
        return Path(env).resolve()
    here = Path(__file__).resolve()
    for candidate in [here, *here.parents]:
        if (candidate / "results" / "comparaisons_v2").is_dir():
            return candidate
    raise RuntimeError("Could not locate chehab repo root")


REPO = find_repo()
DATE = "2026-05-10"
DST_ROOT = REPO / "results" / "comparaisons_v2" / DATE / "raw_inputs" / "by_variant_logs"

V1_RAW = REPO / "results" / "fhe-evolve"
V2_RAW = REPO / "chehab-llm" / "fhe-evolve-v2" / "results"

# NNN_<benchmark> prefix used by v1 raw dirs
V1_PREFIX_RE = re.compile(r"^\d{3}_(?P<bench>.+)$")


@dataclass
class Source:
    """One contributing source dir for a variant.

    tag = suffix on the bench dir name (empty = primary, no suffix).
    naming = 'numbered' (strip NNN_ prefix) or 'plain' (use dir name as-is).
    """
    path: Path
    tag: str
    naming: str  # 'numbered' or 'plain'


# Suffix conventions (empty string = primary, no suffix)
VARIANTS: dict[str, list[Source]] = {
    "fhe_evolve_v1": [
        Source(V1_RAW / "fhe_evolve_optimizer_raw",          "",            "numbered"),
        Source(V1_RAW / "fhe_evolve_optimizer_raw_seed_a",   "__seed_a",    "numbered"),
        Source(V1_RAW / "fhe_evolve_optimizer_raw_seed_b",   "__seed_b",    "numbered"),
        Source(V1_RAW / "fhe_evolve_optimizer_raw_seed_rc3", "__seed_rc3",  "numbered"),
    ],
    "fhe_evolve_v2__c3": [
        Source(V2_RAW / "v1_validation_2axis" / "c3",        "",         "plain"),
        Source(V2_RAW / "v1_validation"       / "c3",        "__4ax",    "plain"),
        Source(V2_RAW / "v1_validation_2axis" / "c3hvfix",   "__hvfix",  "plain"),
        Source(V2_RAW / "mutation_crossover_reflection",     "__mxr",    "plain"),
    ],
    "fhe_evolve_v2__c4": [
        Source(V2_RAW / "v1_validation_2axis" / "c4",        "",         "plain"),
    ],
    "fhe_evolve_v2__c5": [
        Source(V2_RAW / "v1_validation_2axis" / "c5",        "",         "plain"),
    ],
    "fhe_evolve_v2__c45": [
        Source(V2_RAW / "v1_validation_2axis" / "c45",       "",         "plain"),
        Source(V2_RAW / "phase7" / "c45",                    "__phase7", "plain"),
    ],
    "fhe_evolve_v2__c6": [
        Source(V2_RAW / "v1_validation_2axis" / "c6",        "",         "plain"),
    ],
    "fhe_evolve_v2__c7": [
        Source(V2_RAW / "phase7" / "c7",                     "",         "plain"),
    ],
}


def bench_name(entry: Path, naming: str) -> str | None:
    if naming == "plain":
        return entry.name
    m = V1_PREFIX_RE.match(entry.name)
    return m.group("bench") if m else None


def copy_bench(src: Path, dst: Path) -> int:
    """Mirror src/ into dst/ entirely. Returns file count copied."""
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, symlinks=False)
    return sum(1 for _ in dst.rglob("*") if _.is_file())


def write_variant(variant: str, sources: list[Source]) -> tuple[int, int, list[str]]:
    """Returns (n_bench_dirs, n_files, notes)."""
    notes: list[str] = []
    out_root = DST_ROOT / variant / "benchmarks"
    if out_root.exists():
        shutil.rmtree(out_root)

    n_dirs = 0
    n_files = 0
    seen: dict[str, list[str]] = defaultdict(list)  # dest_name -> [src paths]

    for src in sources:
        if not src.path.is_dir():
            notes.append(f"missing source: {src.path.relative_to(REPO) if src.path.is_relative_to(REPO) else src.path}")
            continue
        for entry in sorted(src.path.iterdir()):
            if not entry.is_dir():
                continue
            bench = bench_name(entry, src.naming)
            if bench is None:
                continue
            dest_name = f"{bench}{src.tag}"
            if dest_name in seen:
                notes.append(f"collision: {dest_name} already came from {seen[dest_name][0]}; skipping {entry}")
                continue
            seen[dest_name].append(str(entry))
            dst = out_root / dest_name
            n_files += copy_bench(entry, dst)
            n_dirs += 1

    return n_dirs, n_files, notes


def main() -> None:
    DST_ROOT.mkdir(parents=True, exist_ok=True)
    summary_lines: list[str] = []
    for variant, sources in VARIANTS.items():
        n_b, n_f, notes = write_variant(variant, sources)
        src_summary = "; ".join(
            f"{(s.path.relative_to(REPO) if s.path.is_relative_to(REPO) else s.path)}{('->' + s.tag) if s.tag else ''}"
            for s in sources
        )
        line = f"{variant:30s} benchmark_dirs={n_b:3d}  files={n_f:6d}  src={src_summary}"
        print(line)
        for n in notes:
            print(f"  note: {n}")
        summary_lines.append(line)

    # Append to the existing MANIFEST without clobbering the LLM-agentic section.
    manifest = DST_ROOT / "MANIFEST.txt"
    existing = manifest.read_text(encoding="utf-8") if manifest.exists() else ""
    section_marker = "\n# fhe-evolve variants (organize_evolve_logs.py)\n"
    if section_marker.strip() in existing:
        # Replace from marker to end so reruns refresh the evolve block.
        cut = existing.index(section_marker)
        existing = existing[:cut]
    new = (
        existing.rstrip()
        + "\n"
        + section_marker
        + "Layout: <variant>/benchmarks/<bench>[__<source_tag>]/{best/, checkpoints/,\n"
        + "logs/, evolution_summary.json, evolution_trace.jsonl, reference.vec,\n"
        + "resolved_config.yaml, run.log, stdout.log, stderr.log}\n\n"
        + "Primary cell (no suffix) follows registry.yaml provenance. Additional\n"
        + "sources from the same variant get suffixes (__seed_a, __4ax, __hvfix,\n"
        + "__mxr, __phase7). Generated by src/organize_evolve_logs.py.\n\n"
        + "\n".join(summary_lines)
        + "\n"
    )
    manifest.write_text(new, encoding="utf-8")


if __name__ == "__main__":
    main()
