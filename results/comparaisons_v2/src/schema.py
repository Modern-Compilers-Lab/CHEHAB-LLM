"""Canonical column schema for comparaisons_v2/all_methods.csv.

This is the single point that defines what a row looks like. Adapters in merge.py
emit dicts that match `COLUMNS`. Anything outside this list is dropped; anything
missing is filled with `N/A`.
"""

# Column order is the CSV column order.
COLUMNS = [
    # Identity
    "benchmark",
    "variant",
    "bench_name",
    "slot_count",

    # Symbolic / op counts (after optimization)
    "add",
    "sub",
    "multiply_plain",
    "rotate_rows",
    "negate",
    "multiply",
    "Depth",
    "Multplicative Depth",  # legacy spelling preserved for downstream compatibility

    # Codegen / execution metrics
    "compile_time (s)",
    "execution_time (s)",
    "Remaining_noise_budget",
    "compile_samples",
    "execution_samples",
    "noise_samples",
    "timed_out",

    # Status (NEW in v2 — splits the legacy `error` column)
    "agent_status",
    "codegen_status",
    "error",

    # Provenance (NEW in v2)
    "source_path",
    "source_sha256",
]

NA = "N/A"

# Statuses that do NOT count as failures.
NON_FAILURE_AGENT_STATUSES = {
    "completed",
    "no_more_actions",
    "success",
    "ok",
    "analyzed",
}

# Statuses we normalize to canonical names when emitting rows.
AGENT_STATUS_ALIASES = {
    "success": "completed",
    "ok": "completed",
    "analyzed": "completed",
}

CODEGEN_OK = "ok"
CODEGEN_FAILURE_PREFIXES = (
    "runtime_codegen_failed",
    "runtime_codegen_timeout",
    "no_expression_available",
)


def empty_row() -> dict:
    """Row with all fields set to N/A."""
    return {col: NA for col in COLUMNS}
