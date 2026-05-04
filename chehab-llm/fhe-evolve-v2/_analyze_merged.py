"""Pull conclusions out of the merged manifest."""
from __future__ import annotations

import csv
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).parent / "results" / "mutation_crossover_reflection"


def load():
    rows = list(csv.DictReader((ROOT / "_manifest.csv").open(encoding="utf-8")))
    for r in rows:
        for k in (
            "raw_weighted_cost", "best_iteration", "total_programs",
            "archive_size", "max_iterations", "raw_mul_depth",
            "raw_rotation_count", "raw_total_ops", "vectorization_ratio",
            "rotation_share", "execution_time_ms", "reference_time_ms",
            "remaining_noise_budget", "correctness",
        ):
            v = r.get(k, "")
            r[k] = float(v) if v not in ("", None) else None
    return rows


def fmt(x, n=1):
    if x is None:
        return "—"
    return f"{x:,.{n}f}" if isinstance(x, float) else str(x)


def main():
    rows = load()
    payload = json.loads((ROOT / "_manifest.json").read_text(encoding="utf-8"))

    print("=" * 78)
    print("MERGED RUN  ::  mutation + crossover + reflection (c3 baseline + c3hvfix)")
    print("=" * 78)
    print(f"Cells       : {len(rows)}")
    print(f"Benchmarks  : {payload['n_unique_benchmarks_covered']} / "
          f"{payload['n_full_benchmark_set']} (full coverage)")
    print(f"Duplicates  : {len(payload['duplicates'])}")
    for b, srcs in payload["duplicates"].items():
        print(f"   - {b:<25s} {srcs}")
    if payload["missing_benchmarks"]:
        print("Missing     :", payload["missing_benchmarks"])
    else:
        print("Missing     : (none)")

    # status breakdown
    print()
    print("Status breakdown:")
    status_counts: dict[str, int] = {}
    for r in rows:
        status_counts[r["status"]] = status_counts.get(r["status"], 0) + 1
    for s, n in sorted(status_counts.items()):
        print(f"   {s:<15s} {n}")

    # Correctness
    correct = [r for r in rows if r["correctness"] == 1.0]
    bad = [r for r in rows if r["correctness"] not in (1.0, None)]
    no_summary = [r for r in rows if r["correctness"] is None]
    print(f"Correctness=1.0 : {len(correct)}/{len(rows)}   bad: {len(bad)}   no-summary: {len(no_summary)}")
    if bad:
        for r in bad:
            print(f"   ! {r['benchmark']}/{r['seed']}: correctness={r['correctness']}")
    if no_summary:
        for r in no_summary:
            print(f"   ? {r['benchmark']}/{r['seed']}: no evolution_summary.json (status={r['status']})")

    # Speedup vs reference (HE execution time)
    print()
    print("HE execution time vs reference:")
    speedups = []
    for r in rows:
        if r["execution_time_ms"] and r["reference_time_ms"]:
            speedups.append((r["benchmark"], r["seed"],
                             r["reference_time_ms"] / r["execution_time_ms"],
                             r["raw_weighted_cost"]))
    faster = [s for s in speedups if s[2] > 1.0]
    same = [s for s in speedups if 0.95 <= s[2] <= 1.05]
    slower = [s for s in speedups if s[2] < 0.95]
    print(f"  measurable: {len(speedups)}")
    print(f"  faster than reference (>1.0x) : {len(faster)}")
    print(f"  ~same (0.95–1.05x)            : {len(same)}")
    print(f"  slower (<0.95x)               : {len(slower)}")
    if speedups:
        speedups.sort(key=lambda x: -x[2])
        print("  top 5 speedups:")
        for b, s, sp, c in speedups[:5]:
            print(f"     {b:<25s} {s:<8s} {sp:5.2f}x  cost={fmt(c, 0)}")
        print("  worst 5 (slowdowns / regressions):")
        for b, s, sp, c in speedups[-5:]:
            print(f"     {b:<25s} {s:<8s} {sp:5.2f}x  cost={fmt(c, 0)}")

    # Best iteration distribution (does evolution find improvements late?)
    print()
    iters = [r["best_iteration"] for r in rows if r["best_iteration"] is not None]
    if iters:
        print("Best-iteration distribution (when in 0..150 budget the best appears):")
        print(f"   median {int(st.median(iters))}   mean {st.mean(iters):.1f}   "
              f"min {min(iters)}   max {max(iters)}")
        zero = sum(1 for i in iters if i == 0)
        late = sum(1 for i in iters if i >= 100)
        print(f"   best_iter==0 (initial seed wins): {zero}/{len(iters)} = "
              f"{100*zero/len(iters):.0f}%")
        print(f"   best_iter>=100 (late breakthrough): {late}/{len(iters)} = "
              f"{100*late/len(iters):.0f}%")

    # Compare seed_a vs seed_b on the 4 duplicates
    print()
    print("Seed_a vs seed_b on the 4 duplicated benchmarks (cost lower = better):")
    by_bench: dict[str, dict[str, dict]] = {}
    for r in rows:
        if r["benchmark"] in payload["duplicates"]:
            by_bench.setdefault(r["benchmark"], {})[r["seed"]] = r
    for b, seeds in sorted(by_bench.items()):
        a = seeds.get("seed_a", {})
        bb = seeds.get("seed_b", {})
        print(f"  {b:<22s} "
              f"a[{a.get('archive')}] cost={fmt(a.get('raw_weighted_cost'), 0):>12s} iter={fmt(a.get('best_iteration'),0):>4s}   "
              f"b[{bb.get('archive')}] cost={fmt(bb.get('raw_weighted_cost'), 0):>12s} iter={fmt(bb.get('best_iteration'),0):>4s}")

    # Per-family rollup (how does each benchmark family fare?)
    print()
    print("Per-family rollup:")
    fams: dict[str, list[dict]] = {}
    for r in rows:
        # take stem before last underscore-digit or by hyphen for tree
        b = r["benchmark"]
        if b.startswith("tree_"):
            fam = "tree"
        else:
            fam = "_".join(b.split("_")[:-1])
        fams.setdefault(fam, []).append(r)
    print(f"  {'family':<14s} {'n':>3s} {'best=0':>7s} {'corr=1':>7s} {'med_iter':>9s}")
    for fam, frs in sorted(fams.items()):
        n = len(frs)
        zero = sum(1 for r in frs if r["best_iteration"] == 0)
        corr = sum(1 for r in frs if r["correctness"] == 1.0)
        ii = [r["best_iteration"] for r in frs if r["best_iteration"] is not None]
        med = int(st.median(ii)) if ii else None
        print(f"  {fam:<14s} {n:>3d} {zero:>7d} {corr:>7d} {fmt(med, 0):>9s}")


if __name__ == "__main__":
    main()
