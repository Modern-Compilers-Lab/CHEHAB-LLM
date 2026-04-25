"""
Analyze multiplicative-depth reduction across all FHE optimization methods.

Baseline = scalar_code_results.csv (unoptimized scalar program).
For each benchmark whose baseline mult-depth > 0, compare per-method mult-depth.
"""
import csv
import io
import re
from collections import defaultdict
from pathlib import Path
from statistics import correlation, mean, stdev

ROOT = Path("d:/chehab")
SCALAR = ROOT / "generate_statistics_graphs" / "scalar_code_results.csv"

COMPARISON_CSVS = [
    ROOT / "results/comparaisons/fhe_evolve-claude_agentic-opencode_kimi_thinking_agentic-codex_agentic-rl-egraph/all_with_opencode_kimi2_and_codex_vs_egraph_rl_benchmarks.csv",
    ROOT / "results/fhe-agentic/fhe-agentic-codex/codex_v3_vs_egraph_rl_benchmarks.csv",
    ROOT / "results/grpo/v1-nocod/he_exec/grpo_all_vs_egraph.csv",
    ROOT / "results/grpo/v1-cod-stable/he_exec/grpo_cod_constrained_vs_egraph.csv",
    ROOT / "results/grpo/v2-cod-structural/he_exec/grpo_cod_constrained_vs_egraph.csv",
    ROOT / "results/comparaisons/fhe_evolve-claude_sonnet_haiku_agentic-opencode_kimi_thinking_agentic_codex_agentic-rl-egraph/all_vs_egraph_rl_benchmarks_haiku.csv",
]


def norm_bench(b: str) -> str:
    b = b.strip()
    m = re.match(r"^(box_blur)_(\d+)x\d+$", b)
    if m:
        return f"{m.group(1)}_{m.group(2)}"
    return b


def load_scalar():
    """Load scalar baseline: bench -> dict(multiply, multiply_plain, depth, mult_depth, exec_time)"""
    out = {}
    with open(SCALAR, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = norm_bench(row["benchmark"])
            try:
                out[name] = {
                    "multiply": float(row["multiply"]),
                    "multiply_plain": float(row["multiply_plain"]),
                    "depth": float(row["Depth"]),
                    "mult_depth": float(row["Multplicative Depth"]),
                    "exec_time": float(row["execution_time (s)"]),
                }
            except (ValueError, KeyError):
                pass
    for k in list(out.keys()):
        if k.startswith("tree_") and not k.endswith("_poly"):
            out[k + "_poly"] = out[k]
    return out


def parse_num(v):
    if v is None:
        return None
    v = str(v).strip()
    if v in ("", "N/A", "nan", "None", "NaN"):
        return None
    try:
        return float(v)
    except ValueError:
        return None


def robust_csv_rows(path):
    with open(path, "r", errors="replace") as f:
        raw = f.read()
    reader = csv.reader(io.StringIO(raw))
    header = None
    for row in reader:
        if header is None:
            if "variant" in row and "benchmark" in row and "Multplicative Depth" in row:
                header = row
            continue
        if len(row) != len(header):
            continue
        if row[0] == "benchmark":
            continue
        yield dict(zip(header, row))


def main():
    scalar = load_scalar()

    # (method, bench) -> best row (min mult_depth preferred; otherwise min exec_time)
    best = {}

    for csv_path in COMPARISON_CSVS:
        if not csv_path.exists():
            continue
        for row in robust_csv_rows(csv_path):
            variant = row.get("variant", "").strip()
            if variant in ("", "variant"):
                continue
            bench = norm_bench(row["benchmark"])
            if bench not in scalar:
                continue
            multiply = parse_num(row.get("multiply"))
            mult_plain = parse_num(row.get("multiply_plain"))
            mult_depth = parse_num(row.get("Multplicative Depth"))
            exec_time = parse_num(row.get("execution_time (s)"))
            noise_budget = parse_num(row.get("Remaining_noise_budget"))
            # Infer depth=0 when ct-ct multiplications removed and original had some.
            inferred = False
            if mult_depth is None and multiply is not None and multiply == 0:
                if scalar[bench]["multiply"] > 0:
                    mult_depth = 0.0
                    inferred = True
            key = (variant, bench)
            cand = {
                "multiply": multiply,
                "multiply_plain": mult_plain,
                "mult_depth": mult_depth,
                "exec_time": exec_time,
                "noise_budget": noise_budget,
                "inferred_depth": inferred,
            }
            cur = best.get(key)
            if cur is None:
                best[key] = cand
                continue
            # Prefer the entry with the lower mult_depth (if both have it)
            if cand["mult_depth"] is not None and cur["mult_depth"] is not None:
                if cand["mult_depth"] < cur["mult_depth"]:
                    best[key] = cand
                elif cand["mult_depth"] == cur["mult_depth"]:
                    if (cand["exec_time"] is not None and cur["exec_time"] is not None
                            and cand["exec_time"] < cur["exec_time"]):
                        best[key] = cand
            elif cand["mult_depth"] is not None:
                best[key] = cand

    # Collect methods + benchmarks
    methods = sorted({m for (m, _) in best})
    bench_set = sorted({b for (_, b) in best})
    in_scope = sorted([b for b in bench_set if scalar[b]["mult_depth"] > 0])

    print("=" * 100)
    print("MULTIPLICATIVE-DEPTH REDUCTION ANALYSIS")
    print(f"  Baseline = scalar (unoptimized) program.   {len(in_scope)} benchmarks have baseline mult-depth > 0.")
    print(f"  '*' after a depth = inferred (row had multiply==0 but no depth column value).")
    print("=" * 100)

    # Per-method summary
    print("\n-- Per-method depth-reduction tally (denominator = benchmarks the method attempted, in-scope) --")
    hdr = (f"{'method':<32}{'attempted':>10}{'depth_known':>12}"
           f"{'reduced':>9}{'same':>6}{'worse':>7}"
           f"{'%reduced_of_known':>20}")
    print(hdr)
    print("-" * len(hdr))
    for m in methods:
        att = [b for b in in_scope if (m, b) in best]
        known = reduced = same = worse = 0
        for b in att:
            r = best[(m, b)]
            d = r["mult_depth"]
            if d is None:
                continue
            known += 1
            base = scalar[b]["mult_depth"]
            if d < base:
                reduced += 1
            elif d == base:
                same += 1
            else:
                worse += 1
        pct = (reduced / known * 100) if known else float("nan")
        print(f"{m:<32}{len(att):>10}{known:>12}{reduced:>9}{same:>6}{worse:>7}{pct:>19.1f}%")

    # Per-benchmark table
    print("\n-- Per-benchmark mult-depth by method (-- not attempted / NA no depth value) --")
    colw = 10
    hdr = f"{'benchmark':<24}{'base':>5}  " + "".join(f"{m[:9]:>{colw}}" for m in methods)
    print(hdr)
    print("-" * len(hdr))
    for b in in_scope:
        row = f"{b:<24}{int(scalar[b]['mult_depth']):>5}  "
        for m in methods:
            if (m, b) not in best:
                cell = "--"
            else:
                r = best[(m, b)]
                d = r["mult_depth"]
                if d is None:
                    cell = "NA"
                else:
                    cell = f"{int(d)}" + ("*" if r["inferred_depth"] else "")
            row += f"{cell:>{colw}}"
        print(row)

    # Reductions detail
    print("\n-- Reductions (baseline_depth -> achieved_depth) --")
    for m in methods:
        wins = []
        for b in in_scope:
            if (m, b) not in best:
                continue
            d = best[(m, b)]["mult_depth"]
            if d is None:
                continue
            base = scalar[b]["mult_depth"]
            if d < base:
                tag = "*" if best[(m, b)]["inferred_depth"] else ""
                wins.append((b, int(base), int(d), tag))
        print(f"\n{m}  ({len(wins)} benchmarks):")
        for b, base, d, tag in wins:
            print(f"  {b:<24} {base} -> {d}{tag}  (-{base-d})")

    # Cross-method agreement per benchmark
    print("\n" + "=" * 100)
    print("DID METHODS DISAGREE ON DEPTH FOR THE SAME BENCHMARK?")
    print("=" * 100)
    varied = 0
    for b in in_scope:
        depths = []
        for m in methods:
            if (m, b) in best:
                d = best[(m, b)]["mult_depth"]
                if d is not None:
                    depths.append((m, int(d)))
        unique = {d for _, d in depths}
        if len(unique) > 1:
            varied += 1
            print(f"  {b} (base={int(scalar[b]['mult_depth'])}): "
                  + ", ".join(f"{m}={d}" for m, d in depths))
    print(f"\n{varied}/{len(in_scope)} benchmarks have method-dependent mult-depth.")

    # Is mult depth correlated with execution time, in general?
    print("\n" + "=" * 100)
    print("IS MULTIPLICATIVE DEPTH AN INFLUENTIAL PARAMETER?")
    print("=" * 100)

    # (a) At the baseline-benchmark level: does mult_depth predict exec_time?
    # Pool across all scalar benchmarks.
    xs, ys = [], []
    for b, info in scalar.items():
        if info["mult_depth"] > 0 and info["exec_time"] > 0:
            xs.append(info["mult_depth"])
            ys.append(info["exec_time"])
    print(f"\n(a) Across {len(xs)} scalar benchmarks (baseline run):")
    if len(xs) >= 3:
        c = correlation(xs, ys)
        print(f"      Pearson corr(mult_depth, exec_time) = {c:+.3f}")
        print(f"      (Cautious: exec_time also depends on #ops and SIMD slot count.)")

    # (b) Within-benchmark: across methods, does depth predict exec_time?
    # Include baseline scalar as one sample too.
    print("\n(b) Within each benchmark, depth vs exec_time across methods (+ scalar baseline):")
    print(f"{'benchmark':<24}{'base_d':>8}{'d_range':>10}{'exec_range (s)':>20}"
          f"{'corr(d,exec)':>15}")
    corr_list_exec = []
    corr_list_noise = []
    for b in in_scope:
        samples = [(scalar[b]["mult_depth"], scalar[b]["exec_time"], None, "scalar")]
        for m in methods:
            if (m, b) not in best:
                continue
            r = best[(m, b)]
            if r["mult_depth"] is not None and r["exec_time"] is not None:
                samples.append((r["mult_depth"], r["exec_time"], r["noise_budget"], m))
        if len(samples) < 3:
            continue
        ds = [s[0] for s in samples]
        if len(set(ds)) < 2:
            continue
        es = [s[1] for s in samples]
        try:
            ce = correlation(ds, es)
            corr_list_exec.append(ce)
        except Exception:
            ce = float("nan")
        # noise corr if enough samples have noise
        noise_pairs = [(s[0], s[2]) for s in samples if s[2] is not None]
        if len(noise_pairs) >= 3 and len({x for x, _ in noise_pairs}) > 1:
            try:
                cn = correlation([x for x, _ in noise_pairs],
                                 [y for _, y in noise_pairs])
                corr_list_noise.append(cn)
            except Exception:
                pass
        print(f"{b:<24}{int(scalar[b]['mult_depth']):>8}"
              f"  {int(min(ds))}..{int(max(ds))}"
              f"  {min(es):.3f}..{max(es):.3f}  "
              f"{ce:>+14.3f}")

    if corr_list_exec:
        print(f"\n  Mean within-benchmark Pearson(depth, exec_time) = "
              f"{mean(corr_list_exec):+.3f}  (n={len(corr_list_exec)} benchmarks where depth varied)")
    if corr_list_noise:
        print(f"  Mean within-benchmark Pearson(depth, noise_budget) = "
              f"{mean(corr_list_noise):+.3f}  (n={len(corr_list_noise)})")

    # (c) Quantify: when a method DID reduce mult_depth, did it also improve exec_time / noise?
    print("\n(c) When a method reduced depth, what happened to exec_time / noise_budget?")
    for m in methods:
        wins_et = []
        wins_nb = []
        for b in in_scope:
            if (m, b) not in best:
                continue
            r = best[(m, b)]
            d = r["mult_depth"]
            if d is None or d >= scalar[b]["mult_depth"]:
                continue
            if r["exec_time"] is not None and scalar[b]["exec_time"] > 0:
                speedup = scalar[b]["exec_time"] / r["exec_time"]
                wins_et.append((b, speedup, r["noise_budget"]))
        if not wins_et:
            continue
        sps = [x[1] for x in wins_et]
        print(f"\n  {m} ({len(wins_et)} depth-reducing runs):")
        print(f"    mean speedup vs scalar = {mean(sps):.2f}x  "
              f"(range {min(sps):.2f}x .. {max(sps):.2f}x)")
        for b, sp, nb in wins_et:
            nb_s = f"{nb:.0f}" if nb is not None else "?"
            print(f"      {b:<24}  speedup {sp:>6.2f}x   noise_budget={nb_s}")


if __name__ == "__main__":
    main()
