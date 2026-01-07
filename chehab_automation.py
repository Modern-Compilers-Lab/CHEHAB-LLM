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
from pathlib import Path
from typing import Dict, List, Any, Optional
import time

class CHEHABBenchmarkRunner:
    def __init__(self, base_path: str = "~/CHEHAB/build/benchmarks"):
        self.base_path = Path(base_path).expanduser()
        self.dataset = []
        
        self.benchmarks = [
            "box_blur", "cryptonets", "discrete_cosin_transform", "dot_product",
            "gx_kernel", "gy_kernel", "hamming_dist", "l2_distance", "lin_reg",
            "matrix_mul", "max", "poly_derivative", "poly_reg",
            "polynomials_coyote", "roberts_cross", "sobel", "sort"
        ]
        
        self.slot_counts = [4, 8, 16]
        self.vectorize_options = [0, 1]  # 0=disabled, 1=enabled
        self.cse_options = [0, 1]  # 0=disabled, 1=enabled
        self.const_folding_options = [0, 1]  # 0=disabled, 1=enabled
        
    def generate_inputs(self, benchmark: str, slot_count: int) -> bool:
        """Step 1: Generate benchmark inputs for slot_count"""
        bench_path = self.base_path / benchmark
        generator_script = bench_path / f"generate_{benchmark}.py"
        
        if not generator_script.exists():
            print(f"  ⚠ Generator script not found: {generator_script}")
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
                print(f"  ⚠ Generator failed: {result.stderr}")
                return False
                
            print(f"  ✓ Generated inputs for slot_count={slot_count}")
            return True
            
        except Exception as e:
            print(f"  ✗ Error generating inputs: {e}")
            return False
    
    def run_benchmark(self, benchmark: str, vectorize: int, slot_count: int,
                     cse: int, const_folding: int) -> Optional[str]:
        """Step 2: Run benchmark with e-graph, CSE, const_folding, vectorize options"""
        bench_path = self.base_path / benchmark
        executable = bench_path / benchmark
        
        if not executable.exists():
            print(f"  ⚠ Executable not found: {executable}")
            return None
        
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
            
            if result.returncode != 0:
                print(f"  ⚠ Benchmark failed: {result.stderr}")
                return None
            
            return result.stdout
            
        except subprocess.TimeoutExpired:
            print(f"  ⚠ Benchmark timed out")
            return None
        except Exception as e:
            print(f"  ✗ Error running benchmark: {e}")
            return None
    
    def parse_vectorized_code(self, output: str) -> Optional[str]:
        """Step 3a: Parse vectorized code (pre-egraph)"""
        pattern = r"=== VECTORIZED CODE \(pre-egraph\) ===\n(.*?)\n=== END VECTORIZED CODE ==="
        match = re.search(pattern, output, re.DOTALL)
        
        if match:
            return match.group(1).strip()
        return None
    
    def parse_rules_applied(self, output: str) -> Dict[str, Any]:
        """Step 3b: Parse rules applied per ruleset"""
        rules_data = {}
        
        # Find all RULES ACTUALLY APPLIED sections
        sections = re.findall(
            r"RULES ACTUALLY APPLIED - Ruleset (\d+) \((.*?)\).*?" +
            r"Total iterations: (\d+).*?" +
            r"Rules Applied \(by frequency\):(.*?)" +
            r"Iteration Breakdown:(.*?)" +
            r"={80}",
            output,
            re.DOTALL
        )
        
        for section in sections:
            ruleset_num, ruleset_name, total_iters, rules_block, iter_block = section
            
            ruleset_key = f"ruleset_{ruleset_num}_{ruleset_name.lower().replace(' ', '_')}"
            rules_data[ruleset_key] = {
                "total_iterations": int(total_iters),
                "rules": {}
            }
            
            # Parse individual rules
            rule_pattern = r"([\w\-]+)\s+\|\s+(\d+)\s+\|\s+([\d.]+)\s+\|\s+([\d.]+)"
            for rule_match in re.finditer(rule_pattern, rules_block):
                rule_name, count, cost_per_rule, total_cost = rule_match.groups()
                rules_data[ruleset_key]["rules"][rule_name] = {
                    "count": int(count),
                    "cost_per_rule": float(cost_per_rule),
                    "total_cost": float(total_cost)
                }
        
        return rules_data
    
    def parse_final_cost(self, output: str) -> Optional[float]:
        """Step 3c: Parse final cost"""
        match = re.search(r"===> Final_Cost: ([\d.]+)", output)
        return float(match.group(1)) if match else None
    
    def parse_depth_metrics(self, output: str) -> Dict[str, Any]:
        """Step 3d: Parse depth metrics"""
        metrics = {}
        
        # Parse ctxt_leaves max, avg, min
        patterns = {
            "max": r"max: \((\d+), (\d+)\)",
            "avg": r"avg: \(([\d.]+), ([\d.]+)\)",
            "min": r"min: \((\d+), (\d+)\)"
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
        metrics = {}
        
        patterns = {
            "terms": r"\|terms\|: (\d+)",
            "captured_terms": r"captured_terms: (\d+) \((\d+)%\)",
            "ctxt_inputs": r"\|ctxt_inputs\|: (\d+)",
            "ptxt_leaves": r"\|ptxt_leaves\|: (\d+)",
            "constants": r"\|constants\|: (\d+)",
            "ptxt_ptxt_ops": r"\|ptxt_ptxt_ops\|: (\d+)",
            "constants_ops": r"\|constants_ops\|: (\d+)",
            "operations_static_cost": r"operations_static_cost: ([\d.]+)"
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
        """Step 3f: Parse operation counts (mul, rotate, he_add, etc.)"""
        metrics = {}
        
        # Parse he_add
        he_add_pattern = r"\|he_add\|.*?\n(.*?)\ntotal: (\d+)"
        match = re.search(he_add_pattern, output, re.DOTALL)
        if match:
            metrics["he_add"] = {
                "total": int(match.group(2)),
                "breakdown": []
            }
            
            # Parse individual entries like (L-0, 2): 11
            for entry in re.finditer(r"\(L-(\d+), (\d+)\): (\d+)", match.group(1)):
                metrics["he_add"]["breakdown"].append({
                    "level": int(entry.group(1)),
                    "max_args_size": int(entry.group(2)),
                    "count": int(entry.group(3))
                })
        
        # Parse other operation totals
        op_patterns = {
            "mul": r"\|mul\|.*?total: (\d+)",
            "square": r"\|square\|.*?total: (\d+)",
            "encrypt": r"\|encrypt\|: (\d+)",
            "relin": r"\|relin\|.*?total: (\d+)",
            "rotate": r"\|rotate\|.*?total: (\d+)",
            "mul_plain": r"\|mul_plain\|.*?total: (\d+)",
            "mul_scalar": r"\|mul_scalar\|.*?total: (\d+)",
            "mul_non_scalar": r"\|mul_non_scalar\|.*?total: (\d+)",
            "mod_switch": r"\|mod_switch\|.*?total: (\d+)"
        }
        
        for op, pattern in op_patterns.items():
            match = re.search(pattern, output)
            if match:
                metrics[op] = {"total": int(match.group(1))}
        
        # Parse key counts
        key_patterns = {
            "rotation_keys": r"\|rotation_keys\|: (\d+)",
            "relin_keys": r"\|relin_keys\|: (\d+)"
        }
        
        for key, pattern in key_patterns.items():
            match = re.search(pattern, output)
            if match:
                metrics[key] = int(match.group(1))
        
        return metrics
    
    def run_he_execution(self, benchmark: str) -> Optional[Dict[str, Any]]:
        """Step 4: Optionally run HE execution to collect noise budget and execution time"""
        he_path = self.base_path / benchmark / "he" / "build"
        he_executable = he_path / "main"
        
        if not he_executable.exists():
            return None
        
        try:
            result = subprocess.run(
                [str(he_executable)],
                cwd=str(he_path),
                capture_output=True,
                text=True,
                timeout=300
            )
            
            if result.returncode != 0:
                return None
            
            # Parse HE metrics
            noise_match = re.search(r"Remaining_noise_budget: (\d+)", result.stdout)
            time_match = re.search(r"execution_time_\(ms\): ([\d.]+)", result.stdout)
            
            if noise_match and time_match:
                return {
                    "remaining_noise_budget": int(noise_match.group(1)),
                    "execution_time_ms": float(time_match.group(1))
                }
            
        except Exception as e:
            print(f"  ⚠ HE execution error: {e}")
            return None
        
        return None
    
    def collect_benchmark_data(self, benchmark: str, slot_count: int,
                               vectorize: int, cse: int, const_folding: int) -> Optional[Dict[str, Any]]:
        """Collect all data for one benchmark configuration"""
        
        config_str = f"vectorize={vectorize}, CSE={cse}, const_folding={const_folding}"
        print(f"  Running {benchmark} with slots={slot_count}, {config_str}")
        
        # Step 2: Run benchmark
        output = self.run_benchmark(benchmark, vectorize, slot_count, cse, const_folding)
        
        if not output:
            return None
        
        # Step 3: Parse all results
        data = {
            "benchmark": benchmark,
            "slot_count": slot_count,
            "vectorize": vectorize,
            "cse": cse,
            "const_folding": const_folding,
            "optimization_method": 0,  # Always e-graph
            "timestamp": time.time()
        }
        
        # Parse vectorized code
        data["vectorized_code"] = self.parse_vectorized_code(output)
        
        # Parse rules applied
        data["rules_applied"] = self.parse_rules_applied(output)
        
        # Parse metrics
        data["metrics"] = {
            "final_cost": self.parse_final_cost(output),
            "depth_metrics": self.parse_depth_metrics(output),
            "terms_classes_metrics": self.parse_terms_classes_metrics(output),
            "operation_metrics": self.parse_operation_metrics(output)
        }
        
        # Step 4: Optional HE execution
        he_metrics = self.run_he_execution(benchmark)
        if he_metrics:
            data["he_metrics"] = he_metrics
        
        print(f"  ✓ Collected data successfully")
        return data
    
    def run_all_benchmarks(self, include_he: bool = False):
        """Run all benchmarks with all configurations"""
        
        total_configs = (len(self.benchmarks) * len(self.slot_counts) * 
                        len(self.vectorize_options) * len(self.cse_options) * 
                        len(self.const_folding_options))
        
        print(f"Starting CHEHAB benchmark collection")
        print(f"Total configurations to run: {total_configs}")
        print("=" * 80)
        
        config_count = 0
        
        for benchmark in self.benchmarks:
            print(f"\n{'='*80}")
            print(f"Benchmark: {benchmark}")
            print(f"{'='*80}")
            
            for slot_count in self.slot_counts:
                # Step 1: Generate inputs
                print(f"\nSlot count: {slot_count}")
                if not self.generate_inputs(benchmark, slot_count):
                    print(f"  Skipping {benchmark} with slot_count={slot_count}")
                    continue
                
                for vectorize in self.vectorize_options:
                    for cse in self.cse_options:
                        for const_folding in self.const_folding_options:
                            config_count += 1
                            
                            print(f"\n[{config_count}/{total_configs}]", end=" ")
                            
                            # Step 5: Collect and store data
                            data = self.collect_benchmark_data(
                                benchmark, slot_count, vectorize, cse, const_folding
                            )
                            
                            if data:
                                self.dataset.append(data)
        
        print(f"\n{'='*80}")
        print(f"Collection complete!")
        print(f"Total successful configurations: {len(self.dataset)}/{total_configs}")
        print(f"{'='*80}")
    
    def save_dataset(self, output_file: str = "chehab_dataset.json"):
        """Step 6: Save the full dataset"""
        print(f"\nSaving dataset to {output_file}...")
        
        with open(output_file, 'w') as f:
            json.dump(self.dataset, f, indent=2)
        
        print(f"✓ Dataset saved: {len(self.dataset)} configurations")
        
        # Print summary statistics
        print("\nDataset Summary:")
        print(f"  Total entries: {len(self.dataset)}")
        print(f"  Benchmarks: {len(set(d['benchmark'] for d in self.dataset))}")
        print(f"  Slot counts: {sorted(set(d['slot_count'] for d in self.dataset))}")
    
    def export_to_csv(self, output_file: str = "chehab_dataset.csv"):
        """Step 7: Optional CSV export for ML pipelines"""
        import csv
        
        if not self.dataset:
            print("No data to export")
            return
        
        print(f"\nExporting to CSV: {output_file}...")
        
        # Flatten the dataset
        flattened = []
        for entry in self.dataset:
            row = {
                "benchmark": entry["benchmark"],
                "slot_count": entry["slot_count"],
                "vectorize": entry["vectorize"],
                "cse": entry["cse"],
                "const_folding": entry["const_folding"],
                "optimization_method": entry["optimization_method"],
                "final_cost": entry["metrics"].get("final_cost"),
                "terms": entry["metrics"]["terms_classes_metrics"].get("terms"),
                "captured_terms": entry["metrics"]["terms_classes_metrics"].get("captured_terms", {}).get("count"),
                "he_add_total": entry["metrics"]["operation_metrics"].get("he_add", {}).get("total"),
            }
            
            # Add rule counts
            for ruleset, ruleset_data in entry.get("rules_applied", {}).items():
                for rule_name, rule_data in ruleset_data.get("rules", {}).items():
                    row[f"rule_{rule_name}"] = rule_data["count"]
            
            # Add HE metrics if available
            if "he_metrics" in entry:
                row["noise_budget"] = entry["he_metrics"].get("remaining_noise_budget")
                row["execution_time_ms"] = entry["he_metrics"].get("execution_time_ms")
            
            flattened.append(row)
        
        # Write CSV
        if flattened:
            with open(output_file, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=flattened[0].keys())
                writer.writeheader()
                writer.writerows(flattened)
            
            print(f"✓ CSV exported: {len(flattened)} rows")


def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Automate CHEHAB benchmark collection for synergy graph analysis"
    )
    parser.add_argument(
        "--base-path",
        default="~/CHEHAB/build/benchmarks",
        help="Base path to CHEHAB benchmarks"
    )
    parser.add_argument(
        "--output",
        default="chehab_dataset.json",
        help="Output JSON file"
    )
    parser.add_argument(
        "--csv",
        action="store_true",
        help="Also export to CSV"
    )
    parser.add_argument(
        "--include-he",
        action="store_true",
        help="Include HE execution metrics"
    )
    
    args = parser.parse_args()
    
    # Create runner and execute
    runner = CHEHABBenchmarkRunner(base_path=args.base_path)
    runner.run_all_benchmarks(include_he=args.include_he)
    runner.save_dataset(output_file=args.output)
    
    if args.csv:
        csv_file = args.output.replace('.json', '.csv')
        runner.export_to_csv(output_file=csv_file)


if __name__ == "__main__":
    main()