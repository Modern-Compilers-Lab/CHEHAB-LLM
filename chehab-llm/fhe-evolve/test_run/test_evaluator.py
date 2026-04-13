#!/usr/bin/env python3
"""
Test the veclang evaluator directly (no LLM required).

Usage:
    cd chehab-llm/fhe-evolve
    python test_run/test_evaluator.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# Ensure fhe-evolve root is on path
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
os.environ["REFERENCE_EXPRESSION_PATH"] = str(_ROOT / "reference.vec")

# Import the evaluator
from evaluate_veclang import evaluate, evaluate_stage1

SEPARATOR = "=" * 60


def run_test(name: str, vec_path: str) -> dict:
    print(f"\n{SEPARATOR}")
    print(f"TEST: {name}")
    print(f"  File: {vec_path}")
    print(SEPARATOR)
    result = evaluate(vec_path)
    print(json.dumps(result, indent=2))
    return result


def main():
    test_dir = Path(__file__).resolve().parent

    # -----------------------------------------------------------
    # Test 1: Identical expression → expect perfect score
    # -----------------------------------------------------------
    r = run_test("Identical expression", str(test_dir / "candidate_same.vec"))
    assert r["correctness"] == 1.0, f"Expected correctness 1.0, got {r['correctness']}"
    assert r["syntax_valid"] == 1.0, f"Expected syntax_valid 1.0, got {r['syntax_valid']}"
    assert r["combined_score"] > 0.5, f"Expected combined_score > 0.5, got {r['combined_score']}"
    print("  ✓ PASSED")

    # -----------------------------------------------------------
    # Test 2: Optimized (fewer ops, same semantics) → should still be correct
    # -----------------------------------------------------------
    r = run_test("Optimized expression (no +0)", str(test_dir / "candidate_optimized.vec"))
    assert r["correctness"] == 1.0, f"Expected correctness 1.0, got {r['correctness']}"
    assert r["syntax_valid"] == 1.0, f"Expected syntax_valid 1.0, got {r['syntax_valid']}"
    # Optimized should score at least as well (fewer ops)
    assert r["combined_score"] > 0.5, f"Expected combined_score > 0.5, got {r['combined_score']}"
    print("  ✓ PASSED")

    # -----------------------------------------------------------
    # Test 3: Wrong expression (different semantics) → correctness 0.0
    # -----------------------------------------------------------
    r = run_test("Wrong expression (different semantics)", str(test_dir / "candidate_wrong.vec"))
    assert r["correctness"] == 0.0, f"Expected correctness 0.0, got {r['correctness']}"
    assert r["syntax_valid"] == 1.0, f"Expected syntax_valid 1.0, got {r['syntax_valid']}"
    assert r["combined_score"] < 0.1, f"Expected low combined_score, got {r['combined_score']}"
    print("  ✓ PASSED")

    # -----------------------------------------------------------
    # Test 4: Invalid syntax → syntax_valid 0.0
    # -----------------------------------------------------------
    r = run_test("Invalid syntax", str(test_dir / "candidate_invalid.vec"))
    assert r["syntax_valid"] == 0.0, f"Expected syntax_valid 0.0, got {r['syntax_valid']}"
    assert r["correctness"] == 0.0, f"Expected correctness 0.0, got {r['correctness']}"
    assert r["combined_score"] == 0.0, f"Expected combined_score 0.0, got {r['combined_score']}"
    print("  ✓ PASSED")

    # -----------------------------------------------------------
    # Test 5: Empty file → error
    # -----------------------------------------------------------
    empty_path = test_dir / "candidate_empty.vec"
    empty_path.write_text("")
    r = run_test("Empty file", str(empty_path))
    assert r["combined_score"] == 0.0, f"Expected combined_score 0.0, got {r['combined_score']}"
    empty_path.unlink()
    print("  ✓ PASSED")

    # -----------------------------------------------------------
    # Test 6: Stage 1 (syntax-only) check
    # -----------------------------------------------------------
    print(f"\n{SEPARATOR}")
    print("TEST: Stage 1 cascade check")
    print(SEPARATOR)
    r1 = evaluate_stage1(str(test_dir / "candidate_same.vec"))
    print(f"  Valid expr stage1: {json.dumps(r1)}")
    assert r1["stage1_passed"] == 1.0

    r1_bad = evaluate_stage1(str(test_dir / "candidate_invalid.vec"))
    print(f"  Invalid expr stage1: {json.dumps(r1_bad)}")
    assert r1_bad["stage1_passed"] == 0.0
    print("  ✓ PASSED")

    # -----------------------------------------------------------
    # Test 7: Reference expression against itself
    # -----------------------------------------------------------
    r = run_test("Reference self-evaluation", str(_ROOT / "reference.vec"))
    assert r["correctness"] == 1.0
    assert r["syntax_valid"] == 1.0
    print("  ✓ PASSED")

    print(f"\n{SEPARATOR}")
    print("ALL TESTS PASSED ✓")
    print(SEPARATOR)


if __name__ == "__main__":
    main()
