import json

r = json.load(open('d:/chehab/results/fhe-evolve/fhe_evolve_optimizer_results_seed_a.json'))[0]
fem = r.get('fhe_evolve_metrics') or {}
ts = r.get('trace_summary') or {}
es = r.get('evolution_summary') or {}

print('=== box_blur_8 seed_a (multi-seed run 2) ===')
print(f'status:              {r.get("status")}')
print(f'score:               {fem.get("combined_score")}')
print(f'correctness:         {fem.get("correctness")}')
elapsed = r.get('elapsed_seconds', 0)
print(f'elapsed_seconds:     {elapsed:.1f}s  = {elapsed/60:.1f} min  = {elapsed/3600:.2f} h')
print()
print('--- Metrics ---')
print(f'raw_weighted_cost:   {fem.get("raw_weighted_cost")}')
print(f'raw_total_ops:       {fem.get("raw_total_ops")}')
print(f'raw_mul_depth:       {fem.get("raw_mul_depth")}')
print(f'vectorization_ratio: {fem.get("vectorization_ratio")}')
print(f'execution_time_ms:   {fem.get("execution_time_ms")}')
print(f'reference_exec_ms:   {fem.get("reference_execution_time_ms")}')
print(f'noise_budget:        {fem.get("remaining_noise_budget")}')
print(f'operation_counts:    {fem.get("operation_counts")}')
print()
print('--- Trace ---')
print(f'total_iterations:    {ts.get("total_trace_entries")}')
print(f'successful_muts:     {ts.get("successful_mutations")}')
print(f'success_rate:        {ts.get("success_rate")}')
print(f'first_hit_best_iter: {ts.get("first_hit_best_iteration")}')
bw = ts.get('first_hit_best_wall_clock_s') or 0
print(f'best_at_wall_clock:  {bw/60:.1f} min')
print(f'model_usage:         {ts.get("model_usage_counts")}')
print(f'mean_iter_time_s:    {ts.get("mean_iteration_time_s")}')
cc = ts.get('convergence_curve') or []
traj = " -> ".join(f"it{p['iteration']}:{p['best_score']:.2f}" for p in cc)
print(f'convergence:         {traj}')
print()
print('--- Evolution Summary ---')
print(f'best_iteration:      {es.get("best_iteration")}')
print(f'total_programs:      {es.get("total_programs")}')
print(f'num_islands:         {es.get("num_islands")}')
print()
print('--- Compare all 3 data points for box_blur_8 ---')
orig = json.load(open('d:/chehab/results/fhe-evolve/fhe_evolve_optimizer_results.json'))
o = next(x for x in orig if x['benchmark_name']=='box_blur_8')
lt = json.load(open('d:/chehab/results/fhe-evolve/fhe_evolve_optimizer_results_long_timeout.json'))[0]

print(f'{"Run":20s} {"Score":>8s} {"Elapsed":>10s} {"Iters":>7s} {"SuccRate":>9s} {"MulDp":>6s} {"VecR":>7s} {"Ops":>8s}')
print('-' * 100)
for label, x in [('ORIGINAL (3h)', o), ('LONG-TIMEOUT (12h)', lt), ('SEED_A (6h)', r)]:
    xf = x.get('fhe_evolve_metrics') or {}
    xt = x.get('trace_summary') or {}
    elap = x.get('elapsed_seconds', 0) / 60
    sr = (xt.get('success_rate') or 0) * 100
    print(f'{label:20s} {xf.get("combined_score", 0):8.2f} {elap:8.1f}min {str(xt.get("total_trace_entries") or "N/A"):>7s} {sr:8.1f}% {str(xf.get("raw_mul_depth")):>6s} {xf.get("vectorization_ratio", 0):7.4f} {str(xf.get("raw_total_ops")):>8s}')

# Also print the convergence for each
print()
print('--- Convergence trajectories ---')
for label, x in [('ORIGINAL', o), ('LONG-TIMEOUT', lt), ('SEED_A', r)]:
    xt = x.get('trace_summary') or {}
    cc = xt.get('convergence_curve') or []
    traj = " -> ".join(f"it{p['iteration']}:{p['best_score']:.2f}" for p in cc) if cc else "(none)"
    print(f'  {label:15s}: {traj}')
