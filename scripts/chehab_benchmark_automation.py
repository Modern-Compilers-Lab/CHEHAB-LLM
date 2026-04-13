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
    def __init__(self, base_path: str = "~/CHEHAB/build/benchmarks", debug: bool = False):
        self.base_path = Path(base_path).expanduser()
        self.dataset = []
        self.debug = debug
        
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
        
        # Debug output directory
        if self.debug:
            self.debug_dir = Path("debug_outputs")
            self.debug_dir.mkdir(exist_ok=True)
        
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
        
        # Check if source and target are the same
        if source_tree.resolve() == target_tree.resolve():
            print(f"  ✓ Tree file already exists: {source_tree.name}")
            return True
        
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
            # Don't return False - try to run with existing inputs
            print(f"  → Attempting to run with existing inputs")
            return True  # Continue anyway
        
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
                # Don't return False - inputs might exist from previous run
                print(f"  → Attempting to run with existing inputs")
                return True  # Continue anyway
                
            print(f"  ✓ Generated inputs for slot_count={slot_count}")
            return True
            
        except Exception as e:
            print(f"  ✗ Error generating inputs: {e}")
            self.error_stats["generator_failed"] += 1
            print(f"  → Attempting to run with existing inputs")
            return True  # Continue anyway
    
    def run_benchmark(self, benchmark: str) -> Tuple[Optional[str], Optional[str]]:
        """Legacy method for single parameter run"""
        return self.run_benchmark_full(benchmark, 0, 4, 0, 0)
    
    def run_benchmark_full(self, benchmark: str, vectorize: int, slot_count: int,
                           cse: int, const_folding: int) -> Tuple[Optional[str], Optional[str]]:
        """
        Step 2: Run benchmark with e-graph, CSE, const_folding, vectorize options
        Returns: (stdout, error_type)
        NOTE: Egg subprocess outputs rules to stderr!
              Combine stdout and stderr to get all output
        """
        bench_path = self.base_path / benchmark
        executable = bench_path / benchmark
        
        if not executable.exists():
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
            
            # IMPORTANT: Egg subprocess outputs rules to stderr!
            # Combine stdout and stderr to get all output
            combined_output = result.stdout + "\n" + result.stderr
            
            # Check for specific error patterns
            
            # Check for missing input file errors
            if "Unable to open file" in combined_output:
                self.error_stats["missing_input_file"] += 1
                return None, "missing_input_file"
            
            # Check for encrypt BadOp error
            if "BadOp(FromOpError { op: \"encrypt\"" in combined_output:
                self.error_stats["encrypt_badop"] += 1
                return None, "encrypt_badop"
            
            # Check for ciphertext key not found
            if "std::invalid_argument" in combined_output and "Not found in ciphertexts" in combined_output:
                self.error_stats["invalid_argument"] += 1
                return None, "invalid_argument"
            
            # Check for other errors
            if result.returncode != 0 or (len(combined_output.strip()) < 100 and "***" in combined_output):
                self.error_stats["other"] += 1
                if combined_output.strip():
                    return combined_output, "partial_output"
                return None, "other_error"
            
            return combined_output, None
            
        except subprocess.TimeoutExpired:
            self.error_stats["timeout"] += 1
            return None, "timeout"
        except Exception as e:
            self.error_stats["other"] += 1
            return None, "other_error"
    
    def run_benchmark(self, benchmark: str) -> Tuple[Optional[str], Optional[str]]:
        """
        Step 2: Run benchmark with optimization enabled
        The binaries were built with an old main.cpp that only takes one parameter: opt (optimization)
        Returns: (stdout, error_type)
        NOTE: Egg output (with RULES ACTUALLY APPLIED) is written to stdout by the subprocess
        """
        bench_path = self.base_path / benchmark
        executable = bench_path / benchmark
        
        if not executable.exists():
            print(f"  ⚠ Executable not found: {executable}")
            self.error_stats["missing_executable"] += 1
            return None, "missing_executable"
        
        try:
            cmd = [
                str(executable),
                "1",  # argv[1]: opt (optimization enabled - always true to get egg rules)
            ]
            
            if self.debug:
                print(f"\n    [CMD: {' '.join(cmd)}]", end="")
            
            result = subprocess.run(
                cmd,
                cwd=str(bench_path),
                capture_output=True,
                text=True,
                timeout=600  # 10 minutes timeout
            )
            
            # IMPORTANT: Egg subprocess outputs rules to stderr!
            # Combine stdout and stderr to get all output
            combined_output = result.stdout + "\n" + result.stderr
            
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
            if result.returncode != 0 or (len(combined_output.strip()) < 100 and "***" in combined_output):
                print(f"  ⚠ Benchmark failed or produced minimal output")
                self.error_stats["other"] += 1
                # Still return output in case there's some parseable data
                if combined_output.strip():
                    return combined_output, "partial_output"
                return None, "other_error"
            
            return combined_output, None
            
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
        
        # Try multiple patterns
        patterns = [
            r"=== VECTORIZED CODE \(pre-egraph\) ===\s*\n(.*?)\n=== END VECTORIZED CODE ===",
            r"===> Vectorized Expression\s*:\s*(.*?)\n(?:\*{60}|\n)",
        ]
        
        for pattern in patterns:
            match = re.search(pattern, output, re.DOTALL)
            if match:
                code = match.group(1).strip()
                if code and len(code) > 10:  # Must be substantial
                    return code
        
        return None
    
    def parse_rules_applied(self, output: str) -> Dict[str, Any]:
        """
        Step 3b: Parse rules applied per ruleset
        COMPREHENSIVE - handles all CHEHAB output formats
        """
        if not output:
            return {}
        
        # Check if output contains rules sections at all
        if "RULES ACTUALLY APPLIED" not in output:
            return {}
            
        rules_data = {}
        
        # Find all occurrences of RULES ACTUALLY APPLIED headers
        # Pattern handles both:
        #   "RULES ACTUALLY APPLIED - Ruleset N (NAME)"
        #   "RULES ACTUALLY APPLIED - ADDITION RULES"
        header_pattern = r"={60,}\s*\nRULES ACTUALLY APPLIED\s*-\s*(?:Ruleset\s+(\d+)\s+)?\(?([^)(\n]+)\)?[^=]*\n={60,}"
        headers = list(re.finditer(header_pattern, output))
        
        for i, header_match in enumerate(headers):
            ruleset_num = header_match.group(1) or str(i + 1)  # Use index if no number in header
            ruleset_name = header_match.group(2).strip() if header_match.group(2) else f"ruleset_{i+1}"
            
            # Get the section content (from this header to the next header or end)
            section_start = header_match.end()
            if i + 1 < len(headers):
                section_end = headers[i + 1].start()
            else:
                # Last section - go until we see Final_Cost or end of output
                final_cost_match = re.search(r"\*{60}\s*\n.*?Final_Cost", output[section_start:], re.DOTALL)
                if final_cost_match:
                    section_end = section_start + final_cost_match.start()
                else:
                    section_end = len(output)
            
            section_content = output[section_start:section_end]
            
            # Parse total iterations
            total_iters_match = re.search(r"Total iterations:\s*(\d+)", section_content)
            total_iters = int(total_iters_match.group(1)) if total_iters_match else 0
            
            # Clean ruleset name for key
            clean_name = ruleset_name.strip().lower().replace(' ', '_').replace('rules', '').strip('_')
            ruleset_key = f"ruleset_{ruleset_num}_{clean_name}"
            
            rules_data[ruleset_key] = {
                "total_iterations": total_iters,
                "rules": {}
            }
            
            # Find the rules table
            # It starts with "Rules Applied (by frequency):" and ends with "Iteration Breakdown:"
            rules_table_match = re.search(
                r"Rules Applied\s*\(by frequency\):.*?\n.*?\n[-=+\s]*\n(.*?)(?:\nIteration Breakdown:|Best cost at|\Z)",
                section_content,
                re.DOTALL
            )
            
            if rules_table_match:
                rules_block = rules_table_match.group(1)
                
                # Parse each rule line
                # Format: "rule-name | count | cost_per_rule | total_cost"
                # (spaces/pipes may vary due to formatting)
                for line in rules_block.split('\n'):
                    # Skip separator lines and empty lines
                    if not line.strip() or line.strip().startswith('-') or line.strip().startswith('='):
                        continue
                    
                    if '|' in line:
                        # Split by | and clean up
                        parts = [p.strip() for p in line.split('|')]
                        if len(parts) >= 4 and parts[0]:  # Must have rule name and 3 numeric fields
                            rule_name = parts[0].strip()
                            # Skip header rows (contain non-numeric text)
                            if rule_name.lower() in ['rule name', 'name', 'rule']:
                                continue
                            
                            try:
                                count = int(parts[1])
                                cost_per_rule = float(parts[2])
                                total_cost = float(parts[3])
                                
                                rules_data[ruleset_key]["rules"][rule_name] = {
                                    "count": count,
                                    "cost_per_rule": cost_per_rule,
                                    "total_cost": total_cost
                                }
                            except (ValueError, IndexError):
                                # Skip malformed lines
                                continue
        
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
                if self.debug:
                    print(f"\n    [HE build failed for {benchmark}]", end="")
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
            if self.debug:
                print(f"\n    [HE execution failed: {e}]", end="")
            
        return None
    
    def collect_benchmark_data(self, benchmark: str, include_he: bool = False) -> Optional[Dict[str, Any]]:
        """Legacy method for single benchmark run"""
        return self.collect_benchmark_data_full(benchmark, 4, 0, 0, 0, include_he)
    
    def collect_benchmark_data_full(self, benchmark: str, slot_count: int, vectorize: int, 
                                    cse: int, const_folding: int, include_he: bool = False) -> Optional[Dict[str, Any]]:
        """
        Collect all data for one benchmark configuration
        
        # Step 2: Run benchmark with e-graph, CSE, const_folding, vectorize options
        """
        
        # Run benchmark with all parameters
        output, error_type = self.run_benchmark_full(benchmark, vectorize, slot_count, cse, const_folding)
        
        # Save debug output if enabled
        if self.debug and output:
            debug_file = self.debug_dir / f"{benchmark}_s{slot_count}_v{vectorize}_c{cse}_f{const_folding}.txt"
            with open(debug_file, 'w') as f:
                f.write(output)
        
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
        
        # Step 3: Parse vectorized code, rules applied, and metrics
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
        
        # Step 4: Optionally run HE execution
        if include_he and data.get("success"):
            he_metrics = self.run_he_execution(benchmark)
            if he_metrics:
                data["he_metrics"] = he_metrics
        
        # Print status
        has_rules = bool(data["rules_applied"])
        has_vec = data["vectorized_code"] is not None
        has_final_cost = data["metrics"]["final_cost"] is not None
        
        info_parts = []
        if has_rules:
            total_rule_count = sum(
                len(rs.get("rules", {})) 
                for rs in data["rules_applied"].values()
            )
            info_parts.append(f"rules:{total_rule_count}")
        else:
            info_parts.append("no_rules")
        
        if has_vec:
            info_parts.append("vec:Y")
        if has_final_cost:
            info_parts.append(f"cost:{data['metrics']['final_cost']:.0f}")
        
        print(f"✓ [{', '.join(info_parts)}]")
        
        return data
    
    def run_all_benchmarks(self, include_he: bool = True, slot_counts: List[int] = None, 
                          vectorize_options: List[int] = None, cse_options: List[int] = None,
                          const_folding_options: List[int] = None):
        """
        Run all benchmarks with all configurations
        
        # Step 1: Generate benchmark inputs for slot_count
        # Step 2: Run benchmark with e-graph, CSE, const_folding, vectorize options
        # Step 3: Parse vectorized code, rules applied, and metrics
        # Step 4: Optionally run HE execution
        # Step 5: Store all data in JSON format
        """
        
        # Use defaults or provided options
        if slot_counts is None:
            slot_counts = [4, 8, 16]
        if vectorize_options is None:
            vectorize_options = [0, 1]
        if cse_options is None:
            cse_options = [0, 1]
        if const_folding_options is None:
            const_folding_options = [0, 1]
        
        # Add special benchmarks if available
        all_benchmarks = self.benchmarks.copy()
        for special in ["cryptonets", "polynomials_coyote"]:
            bench_path = self.base_path / special
            if bench_path.exists():
                all_benchmarks.append(special)
        
        total_configs = (len(all_benchmarks) * len(slot_counts) * 
                        len(vectorize_options) * len(cse_options) * 
                        len(const_folding_options))
        
        print(f"CHEHAB Benchmark Collection")
        print(f"Total configurations: {total_configs}")
        print("=" * 80)
        
        config_count = 0
        
        for benchmark in all_benchmarks:
            print(f"\n{'='*80}")
            print(f"Benchmark: {benchmark}")
            print(f"{'='*80}")
            
            for slot_count in slot_counts:
                # Step 1: Generate benchmark inputs for slot_count
                print(f"\n[Slot count: {slot_count}]")
                if not self.generate_inputs(benchmark, slot_count):
                    print(f"  → Skipping {benchmark} (slot_count={slot_count})")
                    continue
                
                for vectorize in vectorize_options:
                    for cse in cse_options:
                        for const_folding in const_folding_options:
                            config_count += 1
                            config_str = f"vec={vectorize}, CSE={cse}, CF={const_folding}"
                            print(f"[{config_count}/{total_configs}]  {benchmark} [slots={slot_count}, {config_str}]", end=" ")
                            
                            # Step 2: Run benchmark with e-graph
                            data = self.collect_benchmark_data_full(
                                benchmark, slot_count, vectorize, cse, const_folding, include_he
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
        with_rules = [d for d in successful if d.get("rules_applied")]
        with_vec = [d for d in successful if d.get("vectorized_code")]
        
        print(f"\n✓ Dataset saved: {len(self.dataset)} entries")
        print(f"\nOverall Statistics:")
        print(f"  Total entries: {len(self.dataset)}")
        print(f"  Successful: {len(successful)}")
        print(f"  With rules: {len(with_rules)}")
        print(f"  With vectorized_code: {len(with_vec)}")
        
        if with_rules:
            # Count total rules across all successful runs
            total_rules = sum(
                sum(len(rs.get("rules", {})) for rs in d.get("rules_applied", {}).values())
                for d in with_rules
            )
            print(f"\nRule Application Statistics:")
            print(f"  Total rule instances parsed: {total_rules}")
            print(f"  Average rules per run: {total_rules/len(with_rules):.1f}")
            
            # Find unique rule names
            all_rule_names = set()
            for d in with_rules:
                for ruleset in d.get("rules_applied", {}).values():
                    all_rule_names.update(ruleset.get("rules", {}).keys())
            print(f"  Unique rule types found: {len(all_rule_names)}")
    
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


def test_parsing():
    """Test the rule parsing with sample output"""
    sample_output = """
Running egg with timeout 300s, width: 16
*********************Iterations*******************************
===> Initial e-graph size: 69
================================================================================
RULES ACTUALLY APPLIED - Ruleset 2 (ADDITION RULES)
================================================================================
Total iterations: 5
Rules Applied (by frequency):
Rule Name                                          | Count | Cost/Rule | Total Cost
---------------------------------------------------+-------+-----------+-
add-a-a+0                                          |    11 |     10000 | 110000
add-vectorize-16                                   |     3 |         1 | 3
add-vectorize-32                                   |     1 |         1 | 1
rot-add-vectorize-16                               |     1 |         1 | 1
Iteration Breakdown:
Iter | E-nodes | Total Applied Rules
-----+---------+-
   1 |      70 | 7
   2 |      83 | 4
   3 |      93 | 3
   4 |      96 | 2
   5 |      98 | 0
================================================================================
Best cost at iteration 1: 365052
===> Initial e-graph size: 42
================================================================================
RULES ACTUALLY APPLIED - Ruleset 3 (SUBTRACTION RULES)
================================================================================
Total iterations: 3
Rules Applied (by frequency):
Rule Name                                          | Count | Cost/Rule | Total Cost
---------------------------------------------------+-------+-----------+-
sub-a-a-0                                          |    13 |         0 | 0
Iteration Breakdown:
Iter | E-nodes | Total Applied Rules
-----+---------+-
   1 |      43 | 8
   2 |      53 | 5
   3 |      58 | 0
================================================================================
Best cost at iteration 2: 365052
===> Final_Cost: 365052
"""
    
    runner = CHEHABBenchmarkRunner()
    rules = runner.parse_rules_applied(sample_output)
    
    print("Parsed Rules:")
    print(json.dumps(rules, indent=2))
    
    expected_rules = {
        "ruleset_2_addition": 4,
        "ruleset_3_subtraction": 1
    }
    
    for key, expected_count in expected_rules.items():
        if key in rules:
            actual_count = len(rules[key]["rules"])
            status = "✓" if actual_count == expected_count else "✗"
            print(f"{status} {key}: {actual_count} rules (expected {expected_count})")
        else:
            print(f"✗ {key}: NOT FOUND")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="CHEHAB Benchmark Automation")
    parser.add_argument("--base-path", default="~/CHEHAB/build/benchmarks")
    parser.add_argument("--output", default="chehab_dataset.json")
    parser.add_argument("--benchmarks", nargs="+")
    parser.add_argument("--test-parsing", action="store_true", help="Test rule parsing")
    parser.add_argument("--debug", action="store_true", help="Save raw outputs to debug_outputs/")
    parser.add_argument("--skip-he", action="store_true", help="Skip HE execution metrics (faster)")
    parser.add_argument("--slot-counts", type=int, nargs="+", default=[4, 8, 16], help="Slot counts to test")
    parser.add_argument("--vectorize", type=int, nargs="+", default=[0, 1], help="Vectorization options")
    parser.add_argument("--cse", type=int, nargs="+", default=[0, 1], help="CSE options")
    parser.add_argument("--const-folding", type=int, nargs="+", default=[0, 1], help="Const folding options")
    
    args = parser.parse_args()
    
    if args.test_parsing:
        test_parsing()
        return
    
    runner = CHEHABBenchmarkRunner(base_path=args.base_path, debug=args.debug)
    
    if args.benchmarks:
        runner.benchmarks = args.benchmarks
    
    # Step 6: Save the full dataset
    runner.run_all_benchmarks(
        include_he=not args.skip_he,
        slot_counts=args.slot_counts,
        vectorize_options=args.vectorize,
        cse_options=args.cse,
        const_folding_options=args.const_folding
    )
    runner.save_dataset(output_file=args.output)
    
    # Always export to CSV
    csv_file = args.output.replace('.json', '.csv')
    runner.export_to_csv(csv_file)


if __name__ == "__main__":
    main()