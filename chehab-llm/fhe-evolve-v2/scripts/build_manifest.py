"""Scan results/ for evolution_summary.json files and emit a manifest.

Columns: regime, benchmark, archive (2ax / 4ax), threshold
(high / low / n_a), status (done / in_flight), exit_code, wall_seconds,
started_at, finished_at.

The single ablation axis that varies inside the meta-LLM regimes
(c4/c5/c45) is ``reflection_min_delta``:
  * ``high`` — 0.5 (the original default; rarely fires)
  * ``low``  — 0.2 (lowered in c4/c5/c45 yamls on 2026-05-03 along with
                    the breakthrough-guidance asyncio fix and the
                    cost-plateau stagnation trigger)
For c3 and c6 the threshold knob is meaningless (c3 keeps the high
default by design, c6 doesn't enable reflection in the same way), so
those rows are tagged ``n_a``.

Classification keys off the run's *start* time, read from the first log
line in ``run.log`` (parsed as Europe/Paris local time, where this
machine's WSL writes its logs). A run that started before
``FIX_CUTOFF_EPOCH`` is on the old code (high threshold + buggy guidance
+ MOQD-based trigger); a run that started after is on the new code
(low threshold + fixed guidance + cost-plateau trigger). Edit
``FIX_CUTOFF_EPOCH`` whenever new fixes land.
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys
import time
from datetime import datetime, timezone

try:
    from zoneinfo import ZoneInfo  # py3.9+
    _LOG_TZ = ZoneInfo("Europe/Paris")  # WSL on this machine writes logs in CEST/CET
except Exception:  # pragma: no cover
    _LOG_TZ = timezone.utc

ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), os.pardir, "results")
)

# Unix epoch of the most recent fix landing — anything started after this
# uses the cost-plateau stagnation trigger + asyncio-fixed breakthrough
# guidance + reflection_min_delta=0.2 (in c4/c5/c45 configs).
FIX_CUTOFF_EPOCH = 1777834000  # ~2026-05-03 19:46 UTC

OUT = os.path.join(ROOT, "_manifest.tsv")


def _scan() -> list[dict]:
    rows: list[dict] = []
    for axis_label, sub in (("4ax", "v1_validation"), ("2ax", "v1_validation_2axis")):
        root = os.path.join(ROOT, sub)
        if not os.path.isdir(root):
            continue
        for regime in sorted(os.listdir(root)):
            if not regime.startswith("c"):
                continue
            rp = os.path.join(root, regime)
            if not os.path.isdir(rp):
                continue
            for bench in sorted(os.listdir(rp)):
                bp = os.path.join(rp, bench)
                if not os.path.isdir(bp):
                    continue
                summary = os.path.join(bp, "evolution_summary.json")
                run_log = os.path.join(bp, "run.log")
                if not (os.path.exists(summary) or os.path.exists(run_log)):
                    continue
                mtime = (
                    os.path.getmtime(summary)
                    if os.path.exists(summary)
                    else os.path.getmtime(run_log)
                )
                rows.append(
                    {
                        "regime": regime,
                        "benchmark": bench,
                        "archive": axis_label,
                        "has_summary": os.path.exists(summary),
                        "mtime": mtime,
                        "rel_path": os.path.relpath(bp, ROOT).replace(os.sep, "/"),
                    }
                )
    return rows


def _runlog_index() -> dict:
    """Build {(regime, benchmark): runlog_row} merging both runlogs.

    The runlog stores the most recent (re)run wins, which matches the
    on-disk evolution_summary.json (a rerun overwrites the cell).
    """
    out: dict = {}
    for sub in ("v1_validation_2axis", "v1_validation"):
        path = os.path.join(ROOT, sub, "_runlog.tsv")
        if not os.path.exists(path):
            continue
        with open(path) as f:
            for row in csv.DictReader(f, delimiter="\t"):
                key = (row["config"], row["benchmark"])
                out[key] = row
    return out


_FIRST_LOG_TS_RE = re.compile(
    r"(\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:\.\d+)?)"
)


def _start_epoch_from_log(log_path: str) -> float | None:
    """Return the epoch of the first timestamp in run.log, or None."""
    if not os.path.exists(log_path):
        return None
    try:
        with open(log_path, encoding="utf-8", errors="ignore") as f:
            head = f.read(2048)
    except OSError:
        return None
    m = _FIRST_LOG_TS_RE.search(head)
    if not m:
        return None
    s = m.group(1).replace("T", " ")
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
        try:
            dt = datetime.strptime(s, fmt)
            # WSL logs are in Europe/Paris local time (CEST/CET). Treat
            # them as such so the resulting epoch lines up with the file
            # mtime (which is timezone-independent).
            return dt.replace(tzinfo=_LOG_TZ).timestamp()
        except ValueError:
            continue
    return None


def _threshold(regime: str, start_epoch: float | None) -> str:
    """Map a (regime, start_time) pair to its reflection-threshold tag.

    The threshold knob only varies in c4/c5/c45 — the only configs that
    actually pick up ``reflection_min_delta`` from the ablation overlay.
    c3 and c6 always run on whatever default the merged config supplies,
    so they're labelled ``n_a`` to avoid suggesting a sweep we haven't
    actually performed.
    """
    if regime not in {"c4", "c5", "c45"}:
        return "n_a"
    if start_epoch is None:
        return "unknown"
    return "low" if start_epoch >= FIX_CUTOFF_EPOCH else "high"


def _is_in_flight(log_path: str, has_summary: bool) -> bool:
    """A cell is in-flight if it has a run.log being written *now* and
    no evolution_summary.json (which is the very last artifact written).

    Cells that were manually killed should drop a ``_KILLED.txt`` next
    to ``run.log`` so the manifest classifies them as ``done`` regardless
    of how recently the log was touched (writes from the dying workers
    can otherwise keep the heuristic fooled for several minutes after
    SIGKILL).
    """
    if has_summary:
        return False
    cell_dir = os.path.dirname(log_path)
    if os.path.exists(os.path.join(cell_dir, "_KILLED.txt")):
        return False
    if not os.path.exists(log_path):
        return False
    age_s = time.time() - os.path.getmtime(log_path)
    return age_s < 600  # log touched within last 10 minutes


def _bestcost(cell_path: str) -> str:
    p = os.path.join(ROOT, cell_path, "evolution_summary.json")
    if not os.path.exists(p):
        return ""
    try:
        with open(p) as f:
            d = json.load(f)
        bm = d.get("best_metrics", {}) or {}
        c = bm.get("raw_weighted_cost")
        bi = d.get("best_iteration")
        return f"cost={c} best_iter={bi}"
    except Exception:
        return ""


def main() -> int:
    rows = _scan()
    runlog = _runlog_index()

    fields = [
        "regime", "benchmark", "archive", "threshold", "status",
        "exit_code", "wall_seconds", "started_at", "finished_at",
        "best", "rel_path",
    ]
    out_rows = []
    for r in rows:
        rl = runlog.get((r["regime"], r["benchmark"]))
        log_path = os.path.join(ROOT, r["rel_path"], "run.log")
        start_epoch = _start_epoch_from_log(log_path)
        in_flight = _is_in_flight(log_path, r["has_summary"])
        out_rows.append({
            "regime": r["regime"],
            "benchmark": r["benchmark"],
            "archive": r["archive"],
            "threshold": _threshold(r["regime"], start_epoch),
            "status": "in_flight" if in_flight else "done",
            "exit_code": rl["exit_code"] if rl else "",
            "wall_seconds": rl["wall_seconds"] if rl else "",
            "started_at": (
                datetime.fromtimestamp(start_epoch, tz=timezone.utc).isoformat()
                if start_epoch is not None else ""
            ),
            "finished_at": (
                datetime.fromtimestamp(r["mtime"], tz=timezone.utc).isoformat()
                if r["mtime"] is not None else ""
            ),
            "best": _bestcost(r["rel_path"]),
            "rel_path": r["rel_path"],
        })

    # Sort: regime, archive, benchmark
    out_rows.sort(key=lambda d: (d["regime"], d["archive"], d["benchmark"]))

    os.makedirs(ROOT, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, delimiter="\t")
        w.writeheader()
        w.writerows(out_rows)

    print(f"Wrote {len(out_rows)} rows to {OUT}")
    # Quick summary
    from collections import Counter
    by_regime = Counter(
        (r["regime"], r["archive"], r["threshold"], r["status"])
        for r in out_rows
    )
    for k in sorted(by_regime):
        print(f"  {k[0]:6} {k[1]:4} thr={k[2]:5} {k[3]:10} {by_regime[k]:3} cells")
    return 0


if __name__ == "__main__":
    sys.exit(main())
