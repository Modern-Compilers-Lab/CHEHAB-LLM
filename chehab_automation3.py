#!/usr/bin/env python3
"""
CHEHAB Benchmark Automation Script
Collects structured dataset for synergy graph analysis
"""

import subprocess
import json
import re
import os
import sys
import shutil
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import time

class CHEHABBenchmarkRunner:
    def __init__(self, base_path: str = "~/CHEHAB/build/benchmarks"):
        self.base_path = Path(base_path).expanduser()
        self.dataset = []
        
        self.benchmarks = [
            "box_blur", "discrete_cosin_transform", "dot_product",
            "gx_kernel", "gy_kernel", "hamming_dist", "l2_distance", "lin_reg",
            "matrix_mul", "max", "poly_derivative", "poly_reg",
            "roberts_cross", "sobel", "sort"
            # "cryptonets", "polynomials_coyote" - handled separately
        ]
        
        # Special benchmarks requiring specific setup
        self.special_benchmarks = {
            "cryptonets": self.setup_cryptonets,
            "polynomials_coyote": self.setup_polynomials_coyote
        }
        
        self.slot_counts = [4, 8, 16]
        self.vectorize_options = [0, 1]
        self.cse_options = [0, 1]
        self.const_folding_options = [0, 1]
        
        # Track error patterns
        self.error_stats = {
            "encrypt_badop": 0,
            "invalid_argument": 0,
            "timeout": 0,
            "generator_failed": 0,
            "missing_executable": 0,
            "missing_input_file": 0,
            "other": 0
        }
        
    def setup_cryptonets(self, slot_count: int) -> bool:
        """Setup cryptonets benchmark - check for executable and input files"""
        bench_path = self.base_path / "cryptonets"
        executable = bench_path / "cryptonets"
        
        if not executable.exists():
            print(f"  ⚠ cryptonets executable not found - skipping")
            return False
        
        # Check for input files (b1, b2, etc.)
        input_files = list(bench_path.glob("b*"))
        if not input_files:
            print(f"  ⚠ cryptonets input files (b1, b2, ...) not found")
            return False
        
        print(f"  ✓ cryptonets ready with {len(input_files)} input files")
        return True
    
    def setup_polynomials_coyote(self, slot_count: int) -> bool:
        """Setup polynomials_coyote - find and copy appropriate tree file"""
        bench_path = self.base_path / "polynomials_coyote"
        trees_path = bench_path / "polynomial_trees"
        
        if not trees_path.exists():
            print(f"  ⚠ polynomial_trees directory not found")
            return False
        
        # Look for tree file matching slot_count
        # Pattern: tree_X_Y_<slot_count>.txt
        tree_pattern = f"tree_*_{slot_count}.txt"
        tree_files = list(trees_path.glob(tree_pattern))
        
        if not tree_files:
            # Try any tree file as fallback
            tree_files = list(trees_path.glob("tree_*.txt"))
            if not tree_files:
                print(f"  ⚠ No tree files found in polynomial_trees/")
                return False
        
        # Use the first matching tree file
        source_tree = tree_files[0]
        target_tree = trees_path / f"tree_0_0_{slot_count}.txt"
        
        # Copy if doesn't exist or update it
        try:
            shutil.copy(source_tree, target_tree)
            print(f"  ✓ Using tree file: {source_tree.name} → tree_0_0_{slot_count}.txt")
            return True
        except Exception as e:
            print(f"  ⚠ Failed to copy tree file: {e}")
            return False
    
    def generate_inputs(self, benchmark: str, slot_count: int) -> bool:
        """Step 1: Generate benchmark inputs for slot_count"""
        
        # Handle special benchmarks
        if benchmark in self.special_benchmarks:
            return self.special_benchmarks[benchmark](slot_count)
        
        # Standard benchmarks with generators
        bench_path = self.base_path / benchmark
        generator_script = bench_path / f"generate_{benchmark}.py"
        
        if not generator_script.exists():
            print(f"  ⚠ Generator script not found: {generator_script}")
            self.error_stats["generator_failed"] += 1
            return False
        
        try:
            cmd = ["python3", str(generator_script), "--slot_count", str(slot_count)]
            result = subprocess.run(
                cmd,
                cwd=str(bench_path),
                capture_output=True,
                text=True,
                timeout=30
            )
            
            if result.returncode != 0:
                print(f"  ⚠ Generator failed: {result.stderr[:200]}")
                self.error_stats["generator_failed"] += 1
                return False
                
            print(f"  ✓ Generated inputs for slot_count={slot_count}")
            return True
            
        except Exception as e:
            print(f"  ✗ Error generating inputs: {e}")
            self.error_stats["generator_failed"] += 1
            return False
    
    def run_benchmark(self, benchmark: str, vectorize: int, slot_count: int,
                     cse: int, const_folding: int) -> Tuple[Optional[str], Optional[str]]:
        """
        Step 2: Run benchmark with e-graph, CSE, const_folding, vectorize options
        Returns: (stdout, error_type)
        """
        bench_path = self.base_path / benchmark
        executable = bench_path / benchmark
        
        if not executable.exists():
            print(f"  ⚠ Executable not found: {executable}")
            self.error_stats["missing_executable"] += 1
            return None, "missing_executable"
        
        # Fixed parameters
        optimization_method = 0  # Always e-graph
        window = 0
        call_quantifier = 1
        
        try:
            cmd = [
                str(executable),
                str(vectorize),
                str(slot_count),
                str(optimization_method),
                str(window),
                str(call_quantifier),
                str(cse),
                str(const_folding)
            ]
            
            result = subprocess.run(
                cmd,
                cwd=str(bench_path),
                capture_output=True,
                text=True,
                timeout=600  # 10 minutes timeout
            )
            
            # Check for specific error patterns
            combined_output = result.stdout + result.stderr
            
            # Check for missing input file errors
            if "Unable to open file" in combined_output:
                error_type = "missing_input_file"
                self.error_stats["missing_input_file"] += 1
                print(f"  ⚠ Missing input file error")
                return None, error_type
            
            # Check for encrypt BadOp error (common with certain vectorization configs)
            if "BadOp(FromOpError { op: \"encrypt\"" in combined_output:
                error_type = "encrypt_badop"
                self.error_stats["encrypt_badop"] += 1
                print(f"  ⚠ Known issue: encrypt BadOp error (vectorize incompatibility)")
                return None, error_type
            
            # Check for ciphertext key not found
            if "std::invalid_argument" in combined_output and "Not found in ciphertexts" in combined_output:
                error_type = "invalid_argument"
                self.error_stats["invalid_argument"] += 1
                print(f"  ⚠ Known issue: ciphertext key not found")
                return None, error_type
            
            # Check for other errors (e.g., just asterisks with no output)
            if result.returncode != 0 or (len(result.stdout.strip()) < 100 and "***" in result.stdout):
                print(f"  ⚠ Benchmark failed or produced minimal output")
                self.error_stats["other"] += 1
                # Still return output in case there's some parseable data
                if result.stdout.strip():
                    return result.stdout, "partial_output"
                return None, "other_error"
            
            return result.stdout, None
            
        except subprocess.TimeoutExpired:
            print(f"  ⚠ Benchmark timed out")
            self.error_stats["timeout"] += 1
            return None, "timeout"
        except Exception as e:
            print(f"  ✗ Error running benchmark: {e}")
            self.error_stats["other"] += 1
            return None, "other_error"
    
    def parse_vectorized_code(self, output: str) -> Optional[str]:
        """Step 3a: Parse vectorized code (pre-egraph)"""
        if not output:
            return None
            
        pattern = r"=== VECTORIZED CODE \(pre-egraph\) ===\s*\n(.*?)\n=== END VECTORIZED CODE ==="
        match = re.search(pattern, output, re.DOTALL)
        
        if match:
            return match.group(1).strip()
        return None
    
    def parse_rules_applied(self, output: str) -> Dict[str, Any]:
        """
        Step 3b: Parse rules applied per ruleset
        IMPROVED REGEX - handles both vectorized and non-vectorized cases
        """
        if not output:
            return {}
            
        rules_data = {}
        
        # Pattern to find RULES ACTUALLY APPLIED sections
        # This pattern is more flexible and captures the entire section
        section_pattern = (
            r"={80}\s*"
            r"RULES ACTUALLY APPLIED - Ruleset (\d+) \((.*?)\)\s*"
            r"={80}\s*"
            r"Total iterations: (\d+)\s*"
            r"Rules Applied \(by frequency\):\s*"
            r"Rule Name.*?\n"  # Header line
            r"-{50,}\n"  # Separator line
            r"(.*?)"  # Rules table content
            r"(?=Iteration Breakdown:|={80})"  # Stop at next section
        )
        
        for match in re.finditer(section_pattern, output, re.DOTALL):
            ruleset_num = match.group(1)
            ruleset_name = match.group(2)
            total_iters = match.group(3)
            rules_block = match.group(4)
            
            # Clean ruleset name for key
            clean_name = ruleset_name.strip().lower().replace(' ', '_').replace('rules', '').strip('_')
            ruleset_key = f"ruleset_{ruleset_num}_{clean_name}"
            
            rules_data[ruleset_key] = {
                "total_iterations": int(total_iters),
                "rules": {}
            }
            
            # Parse individual rule rows
            # Format: rule_name | count | cost_per_rule | total_cost
            rule_pattern = r"^([\w\-\+\*]+)\s+\|\s+(\d+)\s+\|\s+([\d.]+)\s+\|\s+([\d.]+)"
            
            for line in rules_block.split('\n'):
                rule_match = re.match(rule_pattern, line.strip())
                if rule_match:
                    rule_name = rule_match.group(1)
                    count = int(rule_match.group(2))
                    cost_per_rule = float(rule_match.group(3))
                    total_cost = float(rule_match.group(4))
                    
                    rules_data[ruleset_key]["rules"][rule_name] = {
                        "count": count,
                        "cost_per_rule": cost_per_rule,
                        "total_cost": total_cost
                    }
        
        return rules_data
    
    def parse_final_cost(self, output: str) -> Optional[float]:
        """Step 3c: Parse final cost"""
        if not output:
            return None
        match = re.search(r"===> Final_Cost:\s*([\d.]+)", output)
        return float(match.group(1)) if match else None
    
    def parse_execution_time(self, output: str) -> Optional[float]:
        """Parse execution time in ms"""
        if not output:
            return None
        match = re.search(r"([\d.]+)\s+ms", output)
        return float(match.group(1)) if match else None
    
    def parse_depth_metrics(self, output: str) -> Dict[str, Any]:
        """Step 3d: Parse depth metrics"""
        if not output:
            return {}
            
        metrics = {}
        
        patterns = {
            "max": r"max:\s*\((\d+),\s*(\d+)\)",
            "avg": r"avg:\s*\(([\d.]+),\s*([\d.]+)\)",
            "min": r"min:\s*\((\d+),\s*(\d+)\)"
        }
        
        for key, pattern in patterns.items():
            match = re.search(pattern, output)
            if match:
                metrics[key] = {
                    "depth": float(match.group(1)),
                    "xdepth": float(match.group(2))
                }
        
        return metrics
    
    def parse_terms_classes_metrics(self, output: str) -> Dict[str, Any]:
        """Step 3e: Parse terms_classes_metrics"""
        if not output:
            return {}
            
        metrics = {}
        
        patterns = {
            "terms": r"\|terms\|:\s*(\d+)",
            "captured_terms": r"captured_terms:\s*(\d+)\s*\((\d+)%\)",
            "ctxt_inputs": r"\|ctxt_inputs\|:\s*(\d+)",
            "ptxt_leaves": r"\|ptxt_leaves\|:\s*(\d+)",
            "constants": r"\|constants\|:\s*(\d+)",
            "ptxt_ptxt_ops": r"\|ptxt_ptxt_ops\|:\s*(\d+)",
            "constants_ops": r"\|constants_ops\|:\s*(\d+)",
            "operations_static_cost": r"operations_static_cost:\s*([\d.]+)"
        }
        
        for key, pattern in patterns.items():
            match = re.search(pattern, output)
            if match:
                if key == "captured_terms":
                    metrics[key] = {
                        "count": int(match.group(1)),
                        "percentage": int(match.group(2))
                    }
                else:
                    value = match.group(1)
                    metrics[key] = float(value) if '.' in value else int(value)
        
        return metrics
    
    def parse_operation_metrics(self, output: str) -> Dict[str, Any]:
        """Step 3f: Parse operation counts"""
        if not output:
            return {}
            
        metrics = {}
        
        # Parse he_add with breakdown
        he_add_pattern = r"\|he_add\|.*?\n(.*?)\ntotal:\s*(\d+)"
        match = re.search(he_add_pattern, output, re.DOTALL)
        if match:
            metrics["he_add"] = {
                "total": int(match.group(2)),
                "breakdown": []
            }
            
            for entry in re.finditer(r"\(L-(\d+),\s*(\d+)\):\s*(\d+)", match.group(1)):
                metrics["he_add"]["breakdown"].append({
                    "level": int(entry.group(1)),
                    "max_args_size": int(entry.group(2)),
                    "count": int(entry.group(3))
                })
        
        # Parse other operations
        op_patterns = {
            "mul": r"\|mul\|.*?total:\s*(\d+)",
            "square": r"\|square\|.*?total:\s*(\d+)",
            "encrypt": r"\|encrypt\|:\s*(\d+)",
            "relin": r"\|relin\|.*?total:\s*(\d+)",
            "rotate": r"\|rotate\|.*?total:\s*(\d+)",
            "mul_plain": r"\|mul_plain\|.*?total:\s*(\d+)",
            "mul_scalar": r"\|mul_scalar\|.*?total:\s*(\d+)",
            "mul_non_scalar": r"\|mul_non_scalar\|.*?total:\s*(\d+)",
            "mod_switch": r"\|mod_switch\|.*?total:\s*(\d+)"
        }
        
        for op, pattern in op_patterns.items():
            match = re.search(pattern, output, re.DOTALL)
            if match:
                metrics[op] = {"total": int(match.group(1))}
        
        # Parse keys
        key_patterns = {
            "rotation_keys": r"\|rotation_keys\|:\s*(\d+)",
            "relin_keys": r"\|relin_keys\|:\s*(\d+)"
        }
        
        for key, pattern in key_patterns.items():
            match = re.search(pattern, output)
            if match:
                metrics[key] = int(match.group(1))
        
        return metrics
    
    def parse_global_metrics(self, output: str) -> Optional[Dict[str, Any]]:
        """Parse global_metrics if available"""
        if not output or "global_metrics not computed" in output:
            return None
        return None
    
    def collect_benchmark_data(self, benchmark: str, slot_count: int,
                               vectorize: int, cse: int, const_folding: int) -> Optional[Dict[str, Any]]:
        """Collect all data for one benchmark configuration"""
        
        config_str = f"vec={vectorize}, CSE={cse}, CF={const_folding}"
        print(f"  Running {benchmark} [slots={slot_count}, {config_str}]", end=" ")
        
        # Run benchmark
        output, error_type = self.run_benchmark(benchmark, vectorize, slot_count, cse, const_folding)
        
        # Create data entry
        data = {
            "benchmark": benchmark,
            "slot_count": slot_count,
            "vectorize": vectorize,
            "cse": cse,
            "const_folding": const_folding,
            "optimization_method": 0,
            "timestamp": time.time(),
            "success": output is not None and error_type not in ["missing_executable", "missing_input_file", "other_error", "timeout"],
            "error_type": error_type
        }
        
        if not output:
            print(f"✗ Failed: {error_type}")
            return data
        
        # Parse all available data
        data["vectorized_code"] = self.parse_vectorized_code(output)
        data["rules_applied"] = self.parse_rules_applied(output)
        data["execution_time_ms"] = self.parse_execution_time(output)
        
        data["metrics"] = {
            "final_cost": self.parse_final_cost(output),
            "depth_metrics": self.parse_depth_metrics(output),
            "terms_classes_metrics": self.parse_terms_classes_metrics(output),
            "operation_metrics": self.parse_operation_metrics(output),
            "global_metrics": self.parse_global_metrics(output)
        }
        
        # Show what we got
        has_rules = bool(data["rules_applied"])
        has_vec = data["vectorized_code"] is not None
        print(f"✓ [rules:{has_rules}, vec_code:{has_vec}]")
        
        return data
    
    def run_all_benchmarks(self):
        """Run all benchmarks with all configurations"""
        
        # Add special benchmarks if available
        all_benchmarks = self.benchmarks.copy()
        for special in ["cryptonets", "polynomials_coyote"]:
            bench_path = self.base_path / special
            if bench_path.exists():
                all_benchmarks.append(special)
        
        total_configs = (len(all_benchmarks) * len(self.slot_counts) * 
                        len(self.vectorize_options) * len(self.cse_options) * 
                        len(self.const_folding_options))
        
        print(f"CHEHAB Benchmark Collection")
        print(f"Total configurations: {total_configs}")
        print("=" * 80)
        
        config_count = 0
        
        for benchmark in all_benchmarks:
            print(f"\n{'='*80}")
            print(f"Benchmark: {benchmark}")
            print(f"{'='*80}")
            
            for slot_count in self.slot_counts:
                print(f"\n[Slot count: {slot_count}]")
                
                # Generate/setup inputs
                if not self.generate_inputs(benchmark, slot_count):
                    print(f"  → Skipping {benchmark} (slot_count={slot_count})")
                    continue
                
                for vectorize in self.vectorize_options:
                    for cse in self.cse_options:
                        for const_folding in self.const_folding_options:
                            config_count += 1
                            print(f"[{config_count}/{total_configs}]", end=" ")
                            
                            data = self.collect_benchmark_data(
                                benchmark, slot_count, vectorize, cse, const_folding
                            )
                            
                            if data:
                                self.dataset.append(data)
        
        print(f"\n{'='*80}")
        print(f"Collection Complete!")
        print(f"{'='*80}")
        
        successful = sum(1 for d in self.dataset if d.get("success", False))
        print(f"Total entries: {len(self.dataset)}/{total_configs}")
        print(f"Successful: {successful}")
        print(f"Failed: {len(self.dataset) - successful}")
        
        if self.error_stats:
            print(f"\nError Statistics:")
            for error_type, count in sorted(self.error_stats.items(), key=lambda x: -x[1]):
                if count > 0:
                    print(f"  {error_type}: {count}")
    
    def save_dataset(self, output_file: str = "chehab_dataset.json"):
        """Save the dataset"""
        print(f"\nSaving dataset to {output_file}...")
        
        with open(output_file, 'w') as f:
            json.dump(self.dataset, f, indent=2)
        
        successful = [d for d in self.dataset if d.get("success", False)]
        with_rules = sum(1 for d in successful if d.get("rules_applied"))
        with_vec = sum(1 for d in successful if d.get("vectorized_code"))
        
        print(f"\n✓ Dataset saved: {len(self.dataset)} entries")
        print(f"  Successful: {len(successful)}")
        print(f"  With rules: {with_rules}")
        print(f"  With vectorized_code: {with_vec}")
    
    def export_to_csv(self, output_file: str = "chehab_dataset.csv"):
        """Export to CSV"""
        import csv
        
        if not self.dataset:
            return
        
        print(f"\nExporting to CSV: {output_file}...")
        
        flattened = []
        for entry in self.dataset:
            row = {
                "benchmark": entry["benchmark"],
                "slot_count": entry["slot_count"],
                "vectorize": entry["vectorize"],
                "cse": entry["cse"],
                "const_folding": entry["const_folding"],
                "success": entry.get("success", False),
                "error_type": entry.get("error_type", ""),
                "has_rules": bool(entry.get("rules_applied")),
                "has_vectorized_code": entry.get("vectorized_code") is not None,
            }
            
            if "metrics" in entry:
                row["final_cost"] = entry["metrics"].get("final_cost")
                
                if "terms_classes_metrics" in entry["metrics"]:
                    tcm = entry["metrics"]["terms_classes_metrics"]
                    row["terms"] = tcm.get("terms")
                
                if "operation_metrics" in entry["metrics"]:
                    om = entry["metrics"]["operation_metrics"]
                    if "he_add" in om:
                        row["he_add_total"] = om["he_add"].get("total")
            
            # Add rule counts
            if entry.get("rules_applied"):
                for ruleset, data in entry["rules_applied"].items():
                    for rule, rdata in data.get("rules", {}).items():
                        row[f"rule_{rule}"] = rdata.get("count", 0)
            
            flattened.append(row)
        
        if flattened:
            all_keys = set()
            for row in flattened:
                all_keys.update(row.keys())
            
            with open(output_file, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=sorted(all_keys))
                writer.writeheader()
                writer.writerows(flattened)
            
            print(f"✓ CSV exported: {len(flattened)} rows")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="CHEHAB Benchmark Automation")
    parser.add_argument("--base-path", default="~/CHEHAB/build/benchmarks")
    parser.add_argument("--output", default="chehab_dataset.json")
    parser.add_argument("--csv", action="store_true")
    parser.add_argument("--benchmarks", nargs="+")
    parser.add_argument("--slot-counts", type=int, nargs="+", default=[4, 8, 16])
    
    args = parser.parse_args()
    
    runner = CHEHABBenchmarkRunner(base_path=args.base_path)
    
    if args.benchmarks:
        runner.benchmarks = args.benchmarks
    
    runner.slot_counts = args.slot_counts
    runner.run_all_benchmarks()
    runner.save_dataset(output_file=args.output)
    
    if args.csv:
        runner.export_to_csv(args.output.replace('.json', '.csv'))


if __name__ == "__main__":
    main()