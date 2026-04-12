#!/usr/bin/env python3
"""Deep analysis of FHE-Evolve benchmark results."""
import json
import re
import statistics
from pathlib import Path

RESULTS = Path("d:/chehab/results/fhe_evolve_optimizer_results.json")
rows = json.loads(RESULTS.read_text(encoding="utf-8"))

# ============================================================
# Parse all rows
# ============================================================
data = []
for r in rows:
    name = r.get("benchmark_name", "")
    fem = r.get("fhe_evolve_metrics") or {}
    ts = r.get("trace_summary") or {}
    es = r.get("evolution_summary") or {}
    score = fem.get("combined_score")
    if score is None:
        continue

    tree_m = re.match(r"^tree_(\d+)-(\d+)-(\d+)_poly$", name)
    if tree_m:
        family = "tree"
        slot_count = f"{tree_m.group(1)}-{tree_m.group(2)}-{tree_m.group(3)}"
        slot_num = int(tree_m.group(1))
    else:
        m = re.match(r"^(.+?)_(\d+)$", name)
        family = m.group(1) if m else name
        slot_count = m.group(2) if m else "?"
        slot_num = int(m.group(2)) if m else 0

    expr_in = (r.get("expressions") or {}).get("actual_expression", "")
    expr_out = (r.get("expressions") or {}).get("optimized_expression", "")

    data.append({
        "name": name, "family": family, "slot_count": slot_count, "slot_num": slot_num,
        "score": score, "status": r.get("status", ""),
        "correctness": fem.get("correctness"),
        "mul_depth": fem.get("raw_mul_depth"),
        "total_ops": fem.get("raw_total_ops"),
        "weighted_cost": fem.get("raw_weighted_cost"),
        "rotation_count": fem.get("raw_rotation_count"),
        "expression_depth": fem.get("raw_expression_depth"),
        "exec_time_ms": fem.get("execution_time_ms"),
        "ref_exec_time_ms": fem.get("reference_execution_time_ms"),
        "noise_budget": fem.get("remaining_noise_budget"),
        "vectorization_ratio": fem.get("vectorization_ratio"),
        "runtime_component": fem.get("runtime_component"),
        "op_counts": fem.get("operation_counts") or {},
        "input_len": len(expr_in),
        "output_len": len(expr_out),
        "success_rate": ts.get("success_rate"),
        "successful_mutations": ts.get("successful_mutations"),
        "total_trace": ts.get("total_trace_entries"),
        "model_usage": ts.get("model_usage_counts") or {},
        "mutation_types": ts.get("mutation_type_counts") or {},
        "mean_iter_time": ts.get("mean_iteration_time_s"),
        "mean_llm_time": ts.get("mean_llm_generation_time_s"),
        "mean_eval_time": ts.get("mean_evaluation_time_s"),
        "first_hit_best_iter": ts.get("first_hit_best_iteration"),
        "first_hit_best_wall_s": ts.get("first_hit_best_wall_clock_s"),
        "convergence_curve": ts.get("convergence_curve") or [],
        "best_iteration": es.get("best_iteration"),
        "total_programs": es.get("total_programs"),
        "num_islands": es.get("num_islands"),
        "island_sizes": es.get("island_sizes") or [],
    })

families = {}
for d in data:
    fam = d["family"]
    if fam not in families:
        families[fam] = []
    families[fam].append(d)


def safe_div(a, b):
    if b and b > 0:
        return a / b
    return 0


# ============================================================
# PER-FAMILY DEEP DIVE
# ============================================================
for fam in sorted(families.keys(), key=lambda f: -statistics.mean([d["score"] for d in families[f]])):
    items = sorted(families[fam], key=lambda d: d["slot_num"])
    scores = [d["score"] for d in items]

    print("=" * 130)
    print(f"FAMILY: {fam.upper()} ({len(items)} benchmarks)")
    print(f"  Score range: {min(scores):.2f} - {max(scores):.2f}  |  Avg: {statistics.mean(scores):.2f}  |  StdDev: {statistics.stdev(scores) if len(scores) > 1 else 0:.2f}")
    print("=" * 130)

    # --- Per-benchmark metrics table ---
    hdr = f"  {'Name':25s} {'Score':>7s} {'St':>7s} {'MulDp':>6s} {'Ops':>8s} {'WCost':>12s} {'Noise':>6s} {'ExecMs':>9s} {'RefMs':>9s} {'Speed':>7s} {'VecR':>6s} {'InLen':>7s} {'OutLen':>8s}"
    print(hdr)
    print("  " + "-" * 125)
    for d in items:
        speedup = safe_div(d["ref_exec_time_ms"], d["exec_time_ms"])
        st = "TMOUT" if "timeout" in d["status"] else "OK"
        noise = d["noise_budget"] if d["noise_budget"] is not None else 0
        print(f"  {d['name']:25s} {d['score']:7.2f} {st:>7s} {d['mul_depth']:6.0f} {d['total_ops']:8.0f} {d['weighted_cost']:12.0f} {noise:6d} {d['exec_time_ms']:9.1f} {d['ref_exec_time_ms']:9.1f} {speedup:6.2f}x {d['vectorization_ratio']:6.4f} {d['input_len']:7d} {d['output_len']:8d}")

    # --- Operation types ---
    print(f"\n  Operation types in optimized expressions:")
    for d in items:
        ops_str = ", ".join(f"{k}:{v}" for k, v in sorted(d["op_counts"].items(), key=lambda x: -x[1]))
        print(f"    {d['name']:25s}  {ops_str or 'N/A'}")

    # --- Evolution dynamics ---
    print(f"\n  Evolution dynamics:")
    hdr2 = f"  {'Name':25s} {'SucRate':>8s} {'SucMut':>7s} {'TotIt':>6s} {'BestAt':>7s} {'BestWall':>9s} {'AvgItT':>8s} {'LLMt':>7s} {'Evalt':>7s} {'Isles':>6s} {'CvPts':>6s}"
    print(hdr2)
    print("  " + "-" * 105)
    for d in items:
        sr = f"{d['success_rate']*100:6.1f}%" if d["success_rate"] is not None else "    N/A"
        sm = f"{d['successful_mutations']:7d}" if d["successful_mutations"] is not None else "    N/A"
        tt = f"{d['total_trace']:6d}" if d["total_trace"] is not None else "   N/A"
        bi = f"{d['first_hit_best_iter']:7d}" if d["first_hit_best_iter"] is not None else "    N/A"
        bw = f"{d['first_hit_best_wall_s']/60:7.1f}m" if d["first_hit_best_wall_s"] is not None else "     N/A"
        mt = f"{d['mean_iter_time']:6.1f}s" if d["mean_iter_time"] is not None else "   N/A"
        ml = f"{d['mean_llm_time']:5.1f}s" if d["mean_llm_time"] is not None else "  N/A"
        me = f"{d['mean_eval_time']:5.1f}s" if d["mean_eval_time"] is not None else "  N/A"
        isl = f"{d['num_islands']:6d}" if d["num_islands"] is not None else "   N/A"
        cv = f"{len(d['convergence_curve']):6d}"
        print(f"  {d['name']:25s} {sr:>8s} {sm:>7s} {tt:>6s} {bi:>7s} {bw:>9s} {mt:>8s} {ml:>7s} {me:>7s} {isl:>6s} {cv:>6s}")

    # --- Model usage ---
    print(f"\n  Model usage per benchmark:")
    for d in items:
        mu = d["model_usage"]
        total = sum(mu.values()) or 1
        parts = []
        for model, count in sorted(mu.items(), key=lambda x: -x[1]):
            short = model.split("/")[-1] if "/" in model else model
            parts.append(f"{short}:{count}({count/total*100:.0f}%)")
        print(f"    {d['name']:25s}  {', '.join(parts) if parts else 'no trace data'}")

    # --- Convergence ---
    print(f"\n  Convergence trajectory (iteration -> best_score):")
    for d in items:
        cc = d["convergence_curve"]
        if cc:
            pts = " -> ".join(f"it{p['iteration']}:{p['best_score']:.1f}" for p in cc)
            print(f"    {d['name']:25s}  {pts}")
        else:
            print(f"    {d['name']:25s}  (no convergence data)")

    # --- Expression size ---
    print(f"\n  Expression size change:")
    for d in items:
        ratio = safe_div(d["output_len"], d["input_len"])
        if ratio < 0.5:
            direction = "MAJOR SHRINK"
        elif ratio < 0.8:
            direction = "SHRUNK"
        elif ratio > 2.0:
            direction = "MAJOR GROWTH"
        elif ratio > 1.2:
            direction = "GREW"
        else:
            direction = "SIMILAR"
        print(f"    {d['name']:25s}  in={d['input_len']:>8d}  out={d['output_len']:>8d}  ratio={ratio:5.2f}x  {direction}")

    print()

# ============================================================
# CROSS-FAMILY PATTERN ANALYSIS
# ============================================================
print("\n" + "=" * 130)
print("CROSS-FAMILY PATTERN ANALYSIS")
print("=" * 130)

# --- Pattern 1: What makes a family optimizable? ---
print("\n--- PATTERN 1: What makes a family optimizable? ---")
print(f"  {'Family':18s} {'AvgScore':>9s} {'AvgMulDp':>9s} {'AvgOps':>8s} {'CostRange':>20s} {'CostGrowth':>11s} {'AvgNoise':>9s} {'AvgVecR':>8s} {'InputGrowth':>12s}")
print("  " + "-" * 110)
for fam in sorted(families.keys(), key=lambda f: -statistics.mean([d["score"] for d in families[f]])):
    items = sorted(families[fam], key=lambda d: d["slot_num"])
    scores = [d["score"] for d in items]
    depths = [d["mul_depth"] for d in items if d["mul_depth"] is not None]
    ops = [d["total_ops"] for d in items if d["total_ops"] is not None]
    costs = [d["weighted_cost"] for d in items if d["weighted_cost"] is not None]
    noises = [d["noise_budget"] for d in items if d["noise_budget"] is not None]
    vecs = [d["vectorization_ratio"] for d in items if d["vectorization_ratio"] is not None]
    in_lens = [d["input_len"] for d in items]

    cost_growth = safe_div(costs[-1], costs[0]) if len(costs) >= 2 and costs[0] > 0 else 1
    input_growth = safe_div(in_lens[-1], in_lens[0]) if len(in_lens) >= 2 and in_lens[0] > 0 else 1
    cost_range = f"{min(costs):.0f}-{max(costs):.0f}" if costs else "N/A"

    print(f"  {fam:18s} {statistics.mean(scores):9.2f} {statistics.mean(depths):9.1f} {statistics.mean(ops):8.0f} {cost_range:>20s} {cost_growth:10.0f}x {statistics.mean(noises):9.0f} {statistics.mean(vecs):8.4f} {input_growth:11.0f}x")

# --- Pattern 2: Score vs input expression length ---
print("\n--- PATTERN 2: Score vs input expression length ---")
print("  (Binned by input length)")
bins = [(0, 500, "tiny <500"), (500, 2000, "small 500-2K"), (2000, 10000, "medium 2K-10K"),
        (10000, 100000, "large 10K-100K"), (100000, 10000000, "huge >100K")]
for lo, hi, label in bins:
    in_bin = [d for d in data if lo <= d["input_len"] < hi]
    if in_bin:
        sc = [d["score"] for d in in_bin]
        sr = [d["success_rate"] for d in in_bin if d["success_rate"] is not None]
        print(f"  {label:20s}  n={len(in_bin):3d}  avg_score={statistics.mean(sc):6.2f}  min={min(sc):6.2f}  max={max(sc):6.2f}  avg_success_rate={statistics.mean(sr)*100 if sr else 0:5.1f}%")

# --- Pattern 3: Mul depth impact ---
print("\n--- PATTERN 3: Multiplicative depth vs score ---")
depth_groups = {}
for d in data:
    md = d["mul_depth"]
    if md is not None:
        k = int(md)
        if k not in depth_groups:
            depth_groups[k] = []
        depth_groups[k].append(d)
for k in sorted(depth_groups.keys()):
    items = depth_groups[k]
    sc = [d["score"] for d in items]
    noises = [d["noise_budget"] for d in items if d["noise_budget"] is not None]
    print(f"  mul_depth={k}:  n={len(items):3d}  avg_score={statistics.mean(sc):6.2f}  min={min(sc):6.2f}  max={max(sc):6.2f}  avg_noise={statistics.mean(noises):6.0f}")

# --- Pattern 4: Operations that signal success ---
print("\n--- PATTERN 4: Which operations appear in high-scoring vs low-scoring expressions? ---")
good_ops = {}
bad_ops = {}
for d in data:
    bucket = good_ops if d["score"] >= 80 else bad_ops if d["score"] < 50 else None
    if bucket is not None:
        for op, count in d["op_counts"].items():
            if op not in bucket:
                bucket[op] = {"count": 0, "benchmarks": 0}
            bucket[op]["count"] += count
            bucket[op]["benchmarks"] += 1

print("  Operations in GOOD (>=80) expressions:")
for op, info in sorted(good_ops.items(), key=lambda x: -x[1]["count"]):
    print(f"    {op:15s}  total_uses={info['count']:8d}  in_benchmarks={info['benchmarks']:3d}")
print("  Operations in WEAK (<50) expressions:")
for op, info in sorted(bad_ops.items(), key=lambda x: -x[1]["count"]):
    print(f"    {op:15s}  total_uses={info['count']:8d}  in_benchmarks={info['benchmarks']:3d}")

# --- Pattern 5: Vectorization ratio ---
print("\n--- PATTERN 5: Vectorization ratio vs score ---")
print("  (Do Vec/VecAdd operations correlate with better scores?)")
vec_data = [(d["name"], d["score"], d["vectorization_ratio"], d["family"]) for d in data if d["vectorization_ratio"] is not None]
vec_data.sort(key=lambda x: -x[2])
print(f"  {'Name':30s} {'Score':>7s} {'VecRatio':>9s} {'Family':>15s}")
for name, score, vr, fam in vec_data[:15]:
    print(f"  {name:30s} {score:7.2f} {vr:9.4f} {fam:>15s}")
print("  ...")
for name, score, vr, fam in vec_data[-5:]:
    print(f"  {name:30s} {score:7.2f} {vr:9.4f} {fam:>15s}")

# Correlation
vr_scores = [x[1] for x in vec_data]
vr_ratios = [x[2] for x in vec_data]
n = len(vr_scores)
if n > 2:
    ms = sum(vr_scores)/n
    mr = sum(vr_ratios)/n
    cov = sum((s-ms)*(r-mr) for s,r in zip(vr_scores, vr_ratios))/n
    ss = (sum((s-ms)**2 for s in vr_scores)/n)**0.5
    sr = (sum((r-mr)**2 for r in vr_ratios)/n)**0.5
    corr = cov/(ss*sr) if ss*sr > 0 else 0
    print(f"\n  Pearson correlation (score vs vectorization_ratio): {corr:.3f}")

# --- Pattern 6: LLM time vs eval time breakdown ---
print("\n--- PATTERN 6: Where is time spent? (LLM generation vs evaluation) ---")
for fam in sorted(families.keys(), key=lambda f: -statistics.mean([d["score"] for d in families[f]])):
    items = families[fam]
    llm_times = [d["mean_llm_time"] for d in items if d["mean_llm_time"] is not None]
    eval_times = [d["mean_eval_time"] for d in items if d["mean_eval_time"] is not None]
    if llm_times and eval_times:
        avg_llm = statistics.mean(llm_times)
        avg_eval = statistics.mean(eval_times)
        total = avg_llm + avg_eval
        llm_pct = avg_llm / total * 100 if total > 0 else 0
        print(f"  {fam:18s}  llm={avg_llm:6.1f}s ({llm_pct:4.0f}%)  eval={avg_eval:6.1f}s ({100-llm_pct:4.0f}%)  total={total:6.1f}s")

# --- Pattern 7: Noise budget consumption ---
print("\n--- PATTERN 7: Noise budget consumption (higher = better, 359 = fresh) ---")
for fam in sorted(families.keys(), key=lambda f: -statistics.mean([d["score"] for d in families[f]])):
    items = sorted(families[fam], key=lambda d: d["slot_num"])
    noises = [(d["name"], d["noise_budget"], d["mul_depth"]) for d in items if d["noise_budget"] is not None]
    if noises:
        vals = [n[1] for n in noises]
        consumed = [359 - n for n in vals]
        print(f"  {fam:18s}  noise=[{', '.join(str(n[1]) for n in noises)}]  consumed=[{', '.join(str(c) for c in consumed)}]  mul_depths=[{', '.join(str(int(n[2])) for n in noises)}]")

# --- Pattern 8: Crossover vs full_rewrite effectiveness ---
print("\n--- PATTERN 8: Crossover vs full_rewrite by family ---")
for fam in sorted(families.keys(), key=lambda f: -statistics.mean([d["score"] for d in families[f]])):
    items = families[fam]
    total_fw = sum(d["mutation_types"].get("full_rewrite", 0) for d in items)
    total_cx = sum(d["mutation_types"].get("crossover", 0) for d in items)
    total = total_fw + total_cx
    if total > 0:
        print(f"  {fam:18s}  full_rewrite={total_fw:5d} ({total_fw/total*100:4.0f}%)  crossover={total_cx:5d} ({total_cx/total*100:4.0f}%)  avg_score={statistics.mean([d['score'] for d in items]):6.2f}")

# --- Pattern 9: How many convergence improvement steps? ---
print("\n--- PATTERN 9: Number of improvement steps vs final score ---")
print("  (More convergence curve points = more distinct improvements found)")
cv_data = [(d["name"], d["score"], len(d["convergence_curve"]), d["family"]) for d in data]
cv_data.sort(key=lambda x: -x[2])
print(f"  {'Name':30s} {'Score':>7s} {'ImpSteps':>9s} {'Family':>15s}")
for name, score, steps, fam in cv_data[:15]:
    print(f"  {name:30s} {score:7.2f} {steps:9d} {fam:>15s}")

# Correlation
cv_scores = [x[1] for x in cv_data if x[2] > 0]
cv_steps = [x[2] for x in cv_data if x[2] > 0]
n = len(cv_scores)
if n > 2:
    ms = sum(cv_scores)/n
    mr = sum(cv_steps)/n
    cov = sum((s-ms)*(r-mr) for s,r in zip(cv_scores, cv_steps))/n
    ss = (sum((s-ms)**2 for s in cv_scores)/n)**0.5
    sr = (sum((r-mr)**2 for r in cv_steps)/n)**0.5
    corr = cov/(ss*sr) if ss*sr > 0 else 0
    print(f"\n  Pearson correlation (score vs improvement_steps): {corr:.3f}")

print("\n" + "=" * 130)
print("END OF ANALYSIS")
print("=" * 130)
