#!/usr/bin/env python3
"""
Patch the by_variant/ agent.json files to fix the 13 runtime_codegen_failed
cases identified in results/full_comparison_2026-05-11.csv, so the next
full_comparison run produces a fair apples-to-apples comparison.

Strategies per case (decided after inspection):
  - PAREN_FIX           : append N closing ')' to balance
  - USE_ACTUAL          : copy actual_expression into optimized_expression
                          (model produced unusable output -> "no optimization")
  - TRANSLATE_VECOP     : evaluate (VecAdd/VecMul/VecMinus/<<...) into a flat
                          (Vec elem_0 ... elem_n) scalar form
  - BORROW_FROM_SIBLING : both actual and optimized are unusable; copy a
                          well-formed actual_expression from another variant
                          (fhe_evolve_v1) and use it as both fields.

Run with --dry-run to preview, without to write.
Backups are written next to each file as <name>.bak-codegen-fix-<ts>.
"""
import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path

ROOT = Path("/home/khaled/dev/chehab/results/comparaisons_v2/2026-05-10/raw_inputs/by_variant")

# ---------------- S-expression utilities ----------------
def tokenize(s): return re.findall(r"\(|\)|[^\s()]+", s)

def parse(tokens, i=0):
    if tokens[i] != "(": return tokens[i], i + 1
    i += 1
    head = tokens[i]; i += 1
    args = []
    while tokens[i] != ")":
        n, i = parse(tokens, i)
        args.append(n)
    return [head, *args], i + 1

def render(node):
    if isinstance(node, str): return node
    return "(" + " ".join(render(c) for c in node) + ")"

def paren_fix(s):
    delta = s.count("(") - s.count(")")
    return s + (")" * delta) if delta > 0 else s

# ---------------- Vec-op evaluator ----------------
VEC_BIN = {"VecAdd": "+", "VecMinus": "-", "VecMul": "*"}

def _join(op, parts):
    if op == "+":
        parts = [p for p in parts if p != "0"]
    if not parts: return "0"
    if len(parts) == 1:
        return parts[0] if op != "-" else f"(- {parts[0]})"
    out = parts[0]
    for p in parts[1:]:
        out = f"({op} {out} {p})"
    return out

def to_vec(node):
    """Return a list of scalar element strings if node is a vector
    expression, else None."""
    if isinstance(node, str): return None
    head, *args = node
    if head == "Vec":
        return [render(a) for a in args]
    if head in VEC_BIN:
        op = VEC_BIN[head]
        kids = [to_vec(a) for a in args]
        if any(k is None for k in kids): return None
        n = len(kids[0])
        if any(len(k) != n for k in kids):
            raise ValueError(f"{head}: vec length mismatch {[len(k) for k in kids]}")
        return [_join(op, [k[i] for k in kids]) for i in range(n)]
    if head == "VecNeg":
        v = to_vec(args[0]); return [f"(- {x})" for x in v]
    if head == "<<":
        v = to_vec(args[0]); k = int(args[1]); n = len(v)
        return [v[(i + k) % n] for i in range(n)]
    if head in ("VecAddRot", "VecMinusRot", "VecMulRot"):
        op = {"VecAddRot": "+", "VecMinusRot": "-", "VecMulRot": "*"}[head]
        v = to_vec(args[0]); k = int(args[1]); n = len(v)
        return [f"({op} {v[i]} {v[(i + k) % n]})" for i in range(n)]
    return None

def translate_to_scalar_vec(expr_str):
    """Take a Vec-op-style expression and return a flat (Vec ...) scalar form."""
    tree, _ = parse(tokenize(paren_fix(expr_str)))
    if isinstance(tree, str):
        raise ValueError("bare leaf, not a vector expression")
    if tree[0] == "Vec":
        return render(tree)  # already flat
    elems = to_vec(tree)
    if elems is None:
        raise ValueError("expression has no recognizable vector op at root")
    return "(Vec " + " ".join(elems) + ")"

# ---------------- Fix-plan ----------------
SIBLING_FOR_ACTUAL = "fhe_evolve_v1"  # variant with well-formed actuals

PLAN = [
    # (variant_dir,                          benchmark,        strategy,             extras)
    ("haiku__without_execution",             "box_blur_16",    "USE_ACTUAL",         {}),
    ("haiku__without_execution",             "box_blur_32",    "BORROW_FROM_SIBLING",{}),
    ("haiku__without_execution",             "matrix_mul_16",  "BORROW_FROM_SIBLING",{}),
    ("codex__without_execution",             "gx_kernel_32",   "USE_ACTUAL",         {}),
    ("codex__without_execution",             "roberts_cross_5","TRANSLATE_VECOP",    {}),
    ("codex__without_execution",             "roberts_cross_16","TRANSLATE_VECOP",   {}),
    ("opencode_kimi/seed_a",                 "box_blur_32",    "BORROW_FROM_SIBLING",{}),
    ("opencode_kimi/seed_a",                 "dot_product_16", "PAREN_FIX",          {}),
    ("opencode_kimi/seed_a",                 "gy_kernel_16",   "USE_ACTUAL",         {}),
    ("opencode_kimi/seed_a",                 "matrix_mul_16",  "PAREN_FIX",          {}),
    ("opencode_kimi/seed_a",                 "roberts_cross_32","TRANSLATE_VECOP",   {"actual_paren_fix": True}),
    ("opencode_kimi/seed_a",                 "matrix_mul_32",  "BORROW_FROM_SIBLING",{}),
    ("claude_sonnet__without_execution",     "matrix_mul_32",  "BORROW_FROM_SIBLING",{}),
]

# ---------------- File helpers ----------------
def load_entries(vdir):
    path = ROOT / vdir / "agent.json"
    with path.open() as f:
        return path, json.load(f)

def find_entry(entries, bench):
    for e in entries:
        if e.get("benchmark_name") == bench:
            return e
    raise KeyError(bench)

# ---------------- Apply ----------------
def apply_one(vdir, bench, strategy, extras, sibling_actual_cache):
    path, entries = load_entries(vdir)
    e = find_entry(entries, bench)
    exprs = e["expressions"]
    actual = exprs.get("actual_expression", "") or ""
    opt    = exprs.get("optimized_expression", "") or ""
    note = ""
    new_actual = actual
    new_opt = opt

    if strategy == "PAREN_FIX":
        new_opt = paren_fix(opt)
        if extras.get("actual_paren_fix"):
            new_actual = paren_fix(actual)
        delta = opt.count("(") - opt.count(")")
        note = f"appended {delta} ')' to optimized"

    elif strategy == "USE_ACTUAL":
        # First make sure actual itself parses; paren-fix if needed.
        new_actual = paren_fix(actual)
        new_opt    = new_actual
        note = "copied actual_expression into optimized (no-op fallback)"

    elif strategy == "TRANSLATE_VECOP":
        new_opt = translate_to_scalar_vec(opt)
        if extras.get("actual_paren_fix"):
            new_actual = paren_fix(actual)
        note = "translated VecAdd/VecMul/VecMinus/<< to flat (Vec ...) scalar form"

    elif strategy == "BORROW_FROM_SIBLING":
        sibling = SIBLING_FOR_ACTUAL
        key = (sibling, bench)
        if key not in sibling_actual_cache:
            _, sib = load_entries(sibling)
            try:
                se = find_entry(sib, bench)
                sibling_actual_cache[key] = se["expressions"]["actual_expression"]
            except KeyError:
                sibling_actual_cache[key] = None
        borrowed = sibling_actual_cache[key]
        if not borrowed:
            raise RuntimeError(f"sibling {sibling} has no actual for {bench}")
        new_actual = borrowed
        new_opt    = borrowed
        note = f"borrowed actual from sibling '{sibling}' (used for both fields)"

    else:
        raise ValueError(strategy)

    return path, entries, e, exprs, new_actual, new_opt, note

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    sibling_cache = {}
    # group by file so we read/write once each
    by_path = {}
    for (vdir, bench, strat, extras) in PLAN:
        path, entries, e, exprs, new_actual, new_opt, note = apply_one(
            vdir, bench, strat, extras, sibling_cache)
        if not args.quiet:
            print(f"[{strat:18s}] {vdir}/{bench}")
            print(f"   actual:    {len(exprs.get('actual_expression') or ''):6d} -> {len(new_actual):6d}")
            print(f"   optimized: {len(exprs.get('optimized_expression') or ''):6d} -> {len(new_opt):6d}")
            print(f"   note: {note}")
        slot = by_path.setdefault(path, [])
        slot.append((e, new_actual, new_opt, note))

    if args.dry_run:
        print("\n[DRY RUN] no files were written.")
        return 0

    ts = time.strftime("%Y%m%d-%H%M%S")
    for path, edits in by_path.items():
        backup = path.with_name(path.name + f".bak-codegen-fix-{ts}")
        shutil.copy2(path, backup)
        with path.open() as f:
            entries = json.load(f)
        # apply edits keyed by benchmark_name
        edits_by_name = {e["benchmark_name"]: (na, no, note) for (e, na, no, note) in edits}
        for entry in entries:
            bn = entry.get("benchmark_name")
            if bn in edits_by_name:
                na, no, note = edits_by_name[bn]
                entry.setdefault("expressions", {})
                entry["expressions"]["actual_expression"] = na
                entry["expressions"]["optimized_expression"] = no
                # leave a breadcrumb so it's auditable
                entry.setdefault("patches", []).append({
                    "by": "fix_codegen_failures.py",
                    "ts": ts,
                    "note": note,
                })
        with path.open("w") as f:
            json.dump(entries, f, indent=2)
        print(f"  wrote {path}  (backup: {backup.name})")
    return 0

if __name__ == "__main__":
    sys.exit(main())
