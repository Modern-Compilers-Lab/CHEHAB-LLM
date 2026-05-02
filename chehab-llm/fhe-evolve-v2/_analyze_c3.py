import json, glob, os, sys

rows = []
for d in [
    'd:/chehab/chehab-llm/fhe-evolve-v2/results/v1_validation/c3',
    'd:/chehab/chehab-llm/fhe-evolve-v2/results/v1_validation_2axis/c3',
]:
    for path in glob.glob(d + '/*/evolution_summary.json'):
        try:
            with open(path) as f:
                s = json.load(f)
            bench = os.path.basename(os.path.dirname(path))
            bm = s.get('best_metrics', {}) or {}
            ref_t = bm.get('reference_execution_time_ms') or 0.0
            best_t = bm.get('execution_time_ms') or 0.0
            speedup = (ref_t / best_t) if best_t > 0 else 0.0
            best_iter = s.get('best_iteration', 0) or 0
            max_iter = s.get('max_iterations', 150) or 150
            stagnant = max_iter - best_iter
            folder = '4ax' if '/v1_validation/' in path.replace('\\', '/') else '2ax'
            rows.append({
                'bench': bench,
                'folder': folder,
                'best_iter': best_iter,
                'stagnant_iters': stagnant,
                'speedup': speedup,
                'cost': bm.get('raw_weighted_cost', 0) or 0,
                'mul_depth': bm.get('raw_mul_depth', 0) or 0,
                'archive': s.get('archive_size', 0) or 0,
                'total': s.get('total_programs', 0) or 0,
                'rot_count': bm.get('raw_rotation_count', 0) or 0,
            })
        except Exception as e:
            print('skip', path, e, file=sys.stderr)

print(f'Loaded {len(rows)} cells')
print()
hdr = f'{"bench":<28} {"f":<3} {"sp":>5} {"b_it":>5} {"stag":>5} {"arch":>4} {"prog":>5} {"cost":>7} {"depth":>5} {"rot":>4}'
print(hdr)
print('-' * len(hdr))
for r in sorted(rows, key=lambda r: -r['stagnant_iters']):
    print(f'{r["bench"]:<28} {r["folder"]:<3} {r["speedup"]:>5.2f} {r["best_iter"]:>5} {r["stagnant_iters"]:>5} {r["archive"]:>4} {r["total"]:>5} {r["cost"]:>7.0f} {r["mul_depth"]:>5.1f} {r["rot_count"]:>4.0f}')
