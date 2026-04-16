#!/usr/bin/env python3
"""Per-benchmark deep analysis: what specifically happened in each run."""
import json
import re
from pathlib import Path

RESULTS = Path("d:/chehab/results/fhe-evolve/fhe_evolve_optimizer_results.json")
rows = json.loads(RESULTS.read_text(encoding="utf-8"))


def short_expr(s, max_len=180):
    """Truncate long expressions for display."""
    s = re.sub(r"\s+", " ", s).strip()
    if len(s) <= max_len:
        return s
    return s[:max_len // 2] + " ... " + s[-max_len // 2:]


def parse_family(name):
    tree_m = re.match(r"^tree_(\d+)-(\d+)-(\d+)_poly$", name)
    if tree_m:
        return "tree", int(tree_m.group(1))
    m = re.match(r"^(.+?)_(\d+)$", name)
    if m:
        return m.group(1), int(m.group(2))
    return name, 0


# Build data
data = []
for r in rows:
    name = r.get("benchmark_name", "")
    fem = r.get("fhe_evolve_metrics") or {}
    ts = r.get("trace_summary") or {}
    es = r.get("evolution_summary") or {}
    score = fem.get("combined_score")
    if score is None:
        continue
    fam, slot = parse_family(name)
    data.append({
        "name": name, "family": fam, "slot": slot,
        "score": score, "status": r.get("status", ""),
        "expr_in": (r.get("expressions") or {}).get("actual_expression", ""),
        "expr_out": (r.get("expressions") or {}).get("optimized_expression", ""),
        "fem": fem,
        "ts": ts,
        "es": es,
    })


# Group by family
families = {}
for d in data:
    families.setdefault(d["family"], []).append(d)

# Sort families by avg score
fam_order = sorted(families.keys(), key=lambda f: -sum(d["score"] for d in families[f]) / len(families[f]))

for fam in fam_order:
    items = sorted(families[fam], key=lambda d: d["slot"])

    print("\n" + "#" * 130)
    print(f"  FAMILY: {fam.upper()}")
    print("#" * 130)

    # Show input expression form (just the smallest one to understand structure)
    smallest = items[0]
    print(f"\n  INPUT expression form (from {smallest['name']}):")
    print(f"    {short_expr(smallest['expr_in'], 200)}")

    # Per-benchmark narrative
    for d in items:
        fem = d["fem"]
        ts = d["ts"]
        es = d["es"]
        cc = ts.get("convergence_curve") or []
        ops = fem.get("operation_counts") or {}
        score = d["score"]
        sr = ts.get("success_rate")
        succ_muts = ts.get("successful_mutations") or 0
        total_iter = ts.get("total_trace_entries") or 0
        best_iter = ts.get("first_hit_best_iteration")
        best_wall = ts.get("first_hit_best_wall_clock_s")
        mul_depth = fem.get("raw_mul_depth")
        weighted_cost = fem.get("raw_weighted_cost")
        total_ops = fem.get("raw_total_ops")
        noise = fem.get("remaining_noise_budget")
        vec_ratio = fem.get("vectorization_ratio")
        exec_t = fem.get("execution_time_ms") or 0
        ref_t = fem.get("reference_execution_time_ms") or 0
        speedup = ref_t / exec_t if exec_t > 0 else 0
        in_len = len(d["expr_in"])
        out_len = len(d["expr_out"])
        same_expr = d["expr_in"] == d["expr_out"]

        # Verdict
        if score >= 90:
            verdict = "EXCELLENT"
        elif score >= 80:
            verdict = "STRONG"
        elif score >= 65:
            verdict = "MODERATE"
        elif score >= 55:
            verdict = "WEAK"
        else:
            verdict = "BASELINE/STUCK"

        print("\n" + "-" * 130)
        print(f"  {d['name']}  ->  score={score:.2f}  [{verdict}]  status={d['status']}")
        print("-" * 130)

        # The numbers
        print(f"    Metrics:    mul_depth={mul_depth}  ops={total_ops}  weighted_cost={weighted_cost}  noise_budget={noise}/359  vec_ratio={vec_ratio}")
        print(f"    Runtime:    optimized={exec_t:.1f}ms  reference={ref_t:.1f}ms  speedup={speedup:.2f}x")
        print(f"    Operations: {dict(sorted(ops.items(), key=lambda x: -x[1]))}")
        print(f"    Expression: input={in_len:,} chars  output={out_len:,} chars  ratio={out_len/in_len:.2f}x  {'(IDENTICAL)' if same_expr else ''}")
        print(f"    Evolution:  {succ_muts}/{total_iter} successful mutations ({sr*100 if sr else 0:.1f}%)  best at iter {best_iter}  ({best_wall/60 if best_wall else 0:.1f} min)")

        # Convergence path
        if cc:
            traj = " -> ".join(f"it{p['iteration']}={p['best_score']:.1f}" for p in cc)
            print(f"    Trajectory: {traj}")
            # Detect phase transition
            jumps = []
            for i in range(1, len(cc)):
                delta = cc[i]["best_score"] - cc[i-1]["best_score"]
                if delta >= 10:
                    jumps.append((cc[i-1]["iteration"], cc[i]["iteration"], delta))
            if jumps:
                jstr = ", ".join(f"it{a}->it{b}: +{d:.1f}" for a, b, d in jumps)
                print(f"    PHASE JUMPS: {jstr}  (the LLM discovered the vectorized form)")
        else:
            print(f"    Trajectory: no convergence — 0 mutations succeeded")
            if same_expr:
                print(f"    >> The output is BIT-IDENTICAL to the input. The LLM never produced a valid alternative.")

        # Show output expression
        if not same_expr:
            print(f"    Output: {short_expr(d['expr_out'], 220)}")

        # Specific insight
        insight = []
        if same_expr:
            insight.append("Returned input unchanged — failed to optimize at all")
            if in_len > 20000:
                insight.append(f"Input is {in_len:,} chars — likely beyond LLM context capacity")
        elif vec_ratio and vec_ratio > 0.3:
            insight.append(f"Discovered vectorized form ({vec_ratio*100:.0f}% Vec ops) -> key reason for high score")
        elif vec_ratio == 0 and total_ops and total_ops > 50:
            insight.append("Pure scalar form — never discovered vectorization, hence stuck at baseline")
        if mul_depth == 0:
            insight.append("Zero multiplicative depth -> noise budget preserved (359/359)")
        elif mul_depth and mul_depth >= 3:
            insight.append(f"High mul_depth={mul_depth} -> noise budget heavily consumed ({noise}/359)")
        if best_iter is not None and total_iter and best_iter < total_iter * 0.3:
            insight.append("Found best early — search converged quickly (likely a clean algebraic answer)")
        elif best_iter is not None and total_iter and best_iter > total_iter * 0.8:
            insight.append("Found best late — search was still climbing when stopped")

        if insight:
            print(f"    INSIGHT: " + " | ".join(insight))

print("\n" + "#" * 130)
