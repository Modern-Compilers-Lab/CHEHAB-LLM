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
        
        # Benchmarks that don't need generators (have pre-existing input files)
        self.no_generator_benchmarks = ["cryptonets", "polynomials_coyote"]
        
        self.slot_counts = [4, 8, 16]
        self.vectorize_options = [0, 1]  # 0=disabled, 1=enabled
        self.cse_options = [0, 1]  # 0=disabled, 1=enabled
        self.const_folding_options = [0, 1]  # 0=disabled, 1=enabled
        
        # Track error patterns
        self.error_stats = {
            "encrypt_badop": 0,
            "invalid_argument": 0,
            "timeout": 0,
            "generator_failed": 0,
            "other": 0
        }
        
    def generate_inputs(self, benchmark: str, slot_count: int) -> bool:
        """Step 1: Generate benchmark inputs for slot_count"""
        
        # Skip generator for benchmarks with pre-existing inputs
        if benchmark in self.no_generator_benchmarks:
            print(f"  → Using pre-existing inputs (no generator needed)")
            return True
        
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
                     cse: int, const_folding: int) -> tuple[Optional[str], Optional[str]]:
        """
        Step 2: Run benchmark with e-graph, CSE, const_folding, vectorize options
        Returns: (stdout, error_type)
        """
        bench_path = self.base_path / benchmark
        executable = bench_path / benchmark
        
        if not executable.exists():
            print(f"  ⚠ Executable not found: {executable}")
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
            
            if "BadOp(FromOpError { op: \"encrypt\"" in combined_output:
                error_type = "encrypt_badop"
                self.error_stats["encrypt_badop"] += 1
                print(f"  ⚠ Known issue: encrypt BadOp error (vectorize incompatibility)")
                return None, error_type
            
            if "std::invalid_argument" in combined_output and "Not found in ciphertexts" in combined_output:
                error_type = "invalid_argument"
                self.error_stats["invalid_argument"] += 1
                print(f"  ⚠ Known issue: ciphertext key not found")
                return None, error_type
            
            if result.returncode != 0:
                print(f"  ⚠ Benchmark failed: {result.stderr[:200]}")
                self.error_stats["other"] += 1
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
        """Step 3a: Parse vectorized code (pre-egraph) - only present when vectorize=1"""
        if not output:
            return None
            
        pattern = r"=== VECTORIZED CODE \(pre-egraph\) ===\s*\n(.*?)\n=== END VECTORIZED CODE ==="
        match = re.search(pattern, output, re.DOTALL)
        
        if match:
            return match.group(1).strip()
        return None
    
    def parse_rules_applied(self, output: str) -> Dict[str, Any]:
        """Step 3b: Parse rules applied per ruleset (Fixed Regex)"""
        if not output:
            return {}
            
        rules_data = {}
        
        # Find sections starting with "RULES ACTUALLY APPLIED"
        # We use re.DOTALL to match across newlines
        sections = re.findall(
            r"RULES ACTUALLY APPLIED - Ruleset (\d+) \((.*?)\)(?:.*?)" + 
            r"Rules Applied \(by frequency\):(.*?)" + 
            r"(?:Iteration Breakdown:|={80})", 
            output, 
            re.DOTALL
        )
        
        for section in sections:
            ruleset_num, ruleset_name, rules_block = section
            
            # Create a clean key name (e.g., ruleset_2_addition_rules)
            key = f"ruleset_{ruleset_num}_{ruleset_name.strip().lower().replace(' ', '_')}"
            
            rules_data[key] = {
                "rules": {}
            }
            
            # Parse the table rows: Rule Name | Count | Cost | Total
            # This regex looks for: Word/Symbol | Number | Number | Number
            row_pattern = r"([\w\-\+\*]+)\s+\|\s+(\d+)\s+\|\s+([\d.]+)\s+\|\s+([\d.]+)"
            
            for row in re.finditer(row_pattern, rules_block):
                name, count, cost, total = row.groups()
                rules_data[key]["rules"][name] = {
                    "count": int(count),
                    "cost": float(cost),
                    "total_cost": float(total)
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
        
        # Parse ctxt_leaves max, avg, min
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
        """Step 3f: Parse operation counts (mul, rotate, he_add, etc.)"""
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
            
            # Parse individual entries like (L-0, 2): 11
            for entry in re.finditer(r"\(L-(\d+),\s*(\d+)\):\s*(\d+)", match.group(1)):
                metrics["he_add"]["breakdown"].append({
                    "level": int(entry.group(1)),
                    "max_args_size": int(entry.group(2)),
                    "count": int(entry.group(3))
                })
        
        # Parse other operation totals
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
        
        # Parse key counts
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
        
        # Add parsing logic if global_metrics become available
        return None
    
    def run_he_execution(self, benchmark: str) -> Optional[Dict[str, Any]]:
        """Step 4: Build and Run HE execution for noise budget"""
        he_path = self.base_path / benchmark / "he"
        he_build_path = he_path / "build"
        he_executable = he_build_path / "main"

        if not he_path.exists():
            return None

        # Build if executable is missing
        if not he_executable.exists():
            try:
                # Create build dir
                os.makedirs(he_build_path, exist_ok=True)
                # Run cmake and make
                subprocess.run(["cmake", ".."], cwd=str(he_build_path), capture_output=True, check=True)
                subprocess.run(["make"], cwd=str(he_build_path), capture_output=True, check=True)
            except subprocess.CalledProcessError as e:
                print(f"  ⚠ HE Build failed for {benchmark}")
                return None

        # Run the executable
        try:
            result = subprocess.run(
                [str(he_executable)], 
                cwd=str(he_build_path), 
                capture_output=True, 
                text=True, 
                timeout=300
            )
            
            # Parse output
            noise_match = re.search(r"Remaining_noise_budget:\s*(\d+)", result.stdout)
            time_match = re.search(r"execution_time_\(ms\):\s*([\d.]+)", result.stdout)
            
            if noise_match and time_match:
                return {
                    "remaining_noise_budget": int(noise_match.group(1)),
                    "execution_time_ms": float(time_match.group(1))
                }
        except Exception as e:
            print(f"  ⚠ HE Execution failed: {e}")
            
        return None
    
    def collect_benchmark_data(self, benchmark: str, slot_count: int,
                               vectorize: int, cse: int, const_folding: int) -> Optional[Dict[str, Any]]:
        """Collect all data for one benchmark configuration"""
        
        config_str = f"vectorize={vectorize}, CSE={cse}, const_folding={const_folding}"
        print(f"  Running {benchmark} with slots={slot_count}, {config_str}")
        
        # Step 2: Run benchmark
        output, error_type = self.run_benchmark(benchmark, vectorize, slot_count, cse, const_folding)
        
        # Even if benchmark failed, collect what we can
        data = {
            "benchmark": benchmark,
            "slot_count": slot_count,
            "vectorize": vectorize,
            "cse": cse,
            "const_folding": const_folding,
            "optimization_method": 0,  # Always e-graph
            "timestamp": time.time(),
            "success": output is not None,
            "error_type": error_type
        }
        
        if not output:
            print(f"  ✗ No data collected (error: {error_type})")
            return data  # Return partial data with error info
        
        # Step 3: Parse all results
        
        # Parse vectorized code (only exists when vectorize=1)
        data["vectorized_code"] = self.parse_vectorized_code(output)
        
        # Parse rules applied (only exists when vectorize=1 and successful)
        data["rules_applied"] = self.parse_rules_applied(output)
        
        # Parse execution time
        data["execution_time_ms"] = self.parse_execution_time(output)
        
        # Parse metrics (these exist even when vectorize=0)
        data["metrics"] = {
            "final_cost": self.parse_final_cost(output),
            "depth_metrics": self.parse_depth_metrics(output),
            "terms_classes_metrics": self.parse_terms_classes_metrics(output),
            "operation_metrics": self.parse_operation_metrics(output),
            "global_metrics": self.parse_global_metrics(output)
        }
        
        # Step 4: Optional HE execution
        # Check if we should run HE (you can pass this as an argument or hardcode True for testing)
        # Only run HE if the benchmark was successful
        if output and "success" in data and data["success"]:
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
                    # Don't skip - try to run anyway with existing inputs
                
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
        print(f"Total configurations: {len(self.dataset)}/{total_configs}")
        successful = sum(1 for d in self.dataset if d.get("success", False))
        print(f"Successful runs: {successful}")
        print(f"Failed runs: {len(self.dataset) - successful}")
        
        # Print error statistics
        print(f"\nError Statistics:")
        for error_type, count in self.error_stats.items():
            if count > 0:
                print(f"  {error_type}: {count}")
        
        print(f"{'='*80}")
    
    def save_dataset(self, output_file: str = "chehab_dataset.json"):
        """Step 6: Save the full dataset"""
        print(f"\nSaving dataset to {output_file}...")
        
        with open(output_file, 'w') as f:
            json.dump(self.dataset, f, indent=2)
        
        print(f"✓ Dataset saved: {len(self.dataset)} configurations")
        
        # Print summary statistics
        successful = [d for d in self.dataset if d.get("success", False)]
        failed = [d for d in self.dataset if not d.get("success", False)]
        
        print("\nDataset Summary:")
        print(f"  Total entries: {len(self.dataset)}")
        print(f"  Successful: {len(successful)}")
        print(f"  Failed: {len(failed)}")
        print(f"  Benchmarks: {len(set(d['benchmark'] for d in self.dataset))}")
        print(f"  Slot counts: {sorted(set(d['slot_count'] for d in self.dataset))}")
        
        # Count configurations with vectorized code and rules
        with_vec_code = sum(1 for d in successful if d.get("vectorized_code"))
        with_rules = sum(1 for d in successful if d.get("rules_applied"))
        
        print(f"\nData Completeness:")
        print(f"  Entries with vectorized_code: {with_vec_code}")
        print(f"  Entries with rules_applied: {with_rules}")
        
        # Error breakdown
        if failed:
            print(f"\nError Breakdown:")
            error_counts = {}
            for d in failed:
                error_type = d.get("error_type", "unknown")
                error_counts[error_type] = error_counts.get(error_type, 0) + 1
            
            for error_type, count in sorted(error_counts.items(), key=lambda x: -x[1]):
                print(f"  {error_type}: {count}")
    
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
                "success": entry.get("success", False),
                "error_type": entry.get("error_type", ""),
                "execution_time_ms": entry.get("execution_time_ms"),
                "has_vectorized_code": entry.get("vectorized_code") is not None,
                "has_rules": bool(entry.get("rules_applied")),
            }
            
            # Add metrics if available
            if "metrics" in entry:
                row["final_cost"] = entry["metrics"].get("final_cost")
                
                if "terms_classes_metrics" in entry["metrics"]:
                    tcm = entry["metrics"]["terms_classes_metrics"]
                    row["terms"] = tcm.get("terms")
                    if isinstance(tcm.get("captured_terms"), dict):
                        row["captured_terms"] = tcm["captured_terms"].get("count")
                    
                if "operation_metrics" in entry["metrics"]:
                    om = entry["metrics"]["operation_metrics"]
                    if "he_add" in om:
                        row["he_add_total"] = om["he_add"].get("total")
                    row["encrypt_total"] = om.get("encrypt", {}).get("total")
                    row["rotate_total"] = om.get("rotate", {}).get("total")
                    row["mul_total"] = om.get("mul", {}).get("total")
            
            # Add rule counts (sum across all rulesets)
            total_rules_applied = 0
            if entry.get("rules_applied"):
                for ruleset, ruleset_data in entry["rules_applied"].items():
                    for rule_name, rule_data in ruleset_data.get("rules", {}).items():
                        count = rule_data.get("count", 0)
                        total_rules_applied += count
                        row[f"rule_{rule_name}"] = count
            
            row["total_rules_applied"] = total_rules_applied
            
            # Add HE metrics if available
            if "he_metrics" in entry:
                row["noise_budget"] = entry["he_metrics"].get("remaining_noise_budget")
                row["he_execution_time_ms"] = entry["he_metrics"].get("execution_time_ms")
            
            flattened.append(row)
        
        # Write CSV
        if flattened:
            # Get all unique keys
            all_keys = set()
            for row in flattened:
                all_keys.update(row.keys())
            
            fieldnames = sorted(all_keys)
            
            with open(output_file, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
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
        "--skip-he",
        action="store_true",
        help="Skip HE execution metrics (faster)"
    )
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        help="Specific benchmarks to run (default: all)"
    )
    parser.add_argument(
        "--slot-counts",
        type=int,
        nargs="+",
        default=[4, 8, 16],
        help="Slot counts to test"
    )
    
    args = parser.parse_args()
    
    # Create runner and execute
    runner = CHEHABBenchmarkRunner(base_path=args.base_path)
    
    if args.benchmarks:
        runner.benchmarks = args.benchmarks
    
    runner.slot_counts = args.slot_counts
    
    runner.run_all_benchmarks(include_he=not args.skip_he)  # Include HE by default
    runner.save_dataset(output_file=args.output)
    
    # Always export to CSV
    csv_file = args.output.replace('.json', '.csv')
    runner.export_to_csv(output_file=csv_file)


if __name__ == "__main__":
    main()