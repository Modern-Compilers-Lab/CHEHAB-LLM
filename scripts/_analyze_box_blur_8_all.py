import json

orig_rows = json.load(open('d:/chehab/results/fhe-evolve/fhe_evolve_optimizer_results.json'))
orig = next(x for x in orig_rows if x['benchmark_name'] == 'box_blur_8')
lt = json.load(open('d:/chehab/results/fhe-evolve/fhe_evolve_optimizer_results_long_timeout.json'))[0]
a = json.load(open('d:/chehab/results/fhe-evolve/fhe_evolve_optimizer_results_seed_a.json'))[0]
b = json.load(open('d:/chehab/results/fhe-evolve/fhe_evolve_optimizer_results_seed_b.json'))[0]


def extract(r):
    fem = r.get('fhe_evolve_metrics') or {}
    ts = r.get('trace_summary') or {}
    es = r.get('evolution_summary') or {}
    return {
        'score': fem.get('combined_score'),
        'status': r.get('status'),
        'elapsed_min': r.get('elapsed_seconds', 0) / 60,
        'iters': ts.get('total_trace_entries'),
        'success_rate': (ts.get('success_rate') or 0) * 100,
        'successful_muts': ts.get('successful_mutations'),
        'best_at_iter': ts.get('first_hit_best_iteration'),
        'best_at_wall_min': (ts.get('first_hit_best_wall_clock_s') or 0) / 60,
        'mul_depth': fem.get('raw_mul_depth'),
        'vec_ratio': fem.get('vectorization_ratio'),
        'total_ops': fem.get('raw_total_ops'),
        'weighted_cost': fem.get('raw_weighted_cost'),
        'noise': fem.get('remaining_noise_budget'),
        'exec_ms': fem.get('execution_time_ms'),
        'ref_ms': fem.get('reference_execution_time_ms'),
        'op_counts': fem.get('operation_counts'),
        'model_usage': ts.get('model_usage_counts') or {},
        'mean_iter_s': ts.get('mean_iteration_time_s'),
        'mean_llm_s': ts.get('mean_llm_generation_time_s'),
        'convergence': ts.get('convergence_curve') or [],
    }


runs = {
    'ORIGINAL    ': extract(orig),
    'LONG-TIMEOUT': extract(lt),
    'SEED_A      ': extract(a),
    'SEED_B      ': extract(b),
}

print('=' * 110)
print('BOX_BLUR_8 — FOUR RUNS SUMMARY')
print('=' * 110)
print(f'{"Run":14s} {"Score":>7s} {"Time":>8s} {"Iters":>6s} {"SR%":>6s} {"Muts":>5s} {"BestI":>6s} {"BestMin":>8s} {"MulDp":>6s} {"VecR":>8s} {"Ops":>5s}')
print('-' * 110)
for name, r in runs.items():
    sr = f'{r["success_rate"]:5.1f}'
    bi = str(r["best_at_iter"]) if r["best_at_iter"] else "N/A"
    bm = f'{r["best_at_wall_min"]:7.1f}' if r["best_at_wall_min"] else "  N/A"
    md = f'{r["mul_depth"]:.0f}' if r["mul_depth"] is not None else "?"
    vr = f'{r["vec_ratio"]:.4f}' if r["vec_ratio"] is not None else "?"
    print(f'{name:14s} {r["score"]:7.2f} {r["elapsed_min"]:7.1f}m {r["iters"] or 0:>6} {sr:>5}% {r["successful_muts"] or 0:>5} {bi:>6} {bm:>8} {md:>6} {vr:>8} {r["total_ops"] or 0:>5}')

print()
print('--- Convergence trajectories ---')
for name, r in runs.items():
    cc = r['convergence']
    traj = " -> ".join(f"it{p['iteration']}:{p['best_score']:.2f}" for p in cc) if cc else "(none)"
    print(f'  {name}: {traj}')

print()
print('--- Operation counts (what the LLM actually produced) ---')
for name, r in runs.items():
    print(f'  {name}: {r["op_counts"]}')

print()
print('--- Model usage (how often each LLM was called) ---')
for name, r in runs.items():
    mu = r['model_usage']
    total = sum(mu.values()) or 1
    parts = []
    for model, cnt in sorted(mu.items(), key=lambda x: -x[1]):
        short = model.split('/')[-1] if '/' in model else model
        parts.append(f'{short}:{cnt}({cnt/total*100:.0f}%)')
    print(f'  {name}: {", ".join(parts) if parts else "no trace"}')

print()
print('--- Time breakdown (mean per iteration) ---')
for name, r in runs.items():
    mi = r['mean_iter_s']
    ml = r['mean_llm_s']
    print(f'  {name}: iter={mi:.1f}s  llm={ml:.1f}s' if mi else f'  {name}: N/A')

print()
print('--- Runtime speedup of best solution ---')
for name, r in runs.items():
    if r['exec_ms'] and r['ref_ms'] and r['exec_ms'] > 0:
        sp = r['ref_ms'] / r['exec_ms']
        print(f'  {name}: opt={r["exec_ms"]:.1f}ms  ref={r["ref_ms"]:.1f}ms  speedup={sp:.2f}x')

# Aggregate stats across 4 runs
print()
print('=' * 110)
print('STATISTICAL ANALYSIS — 4 INDEPENDENT SEEDS')
print('=' * 110)
scores = [r['score'] for r in runs.values()]
import statistics
print(f'Score mean:   {statistics.mean(scores):.2f}')
print(f'Score stdev:  {statistics.stdev(scores):.2f}')
print(f'Score range:  {min(scores):.2f} - {max(scores):.2f}')
print(f'Score spread: {max(scores) - min(scores):.2f}')
