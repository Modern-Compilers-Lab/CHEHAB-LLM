# CHEHAB Automation Script Fixes

## Critical Issues Fixed

### 1. **Rules Not Being Retrieved (MAIN ISSUE)**
**Problem:** The egg subprocess outputs "RULES ACTUALLY APPLIED" sections, but they were being sent to stderr, not stdout. The script was only capturing stdout.

**Solution:** Modified `run_benchmark()` to combine both stdout and stderr:
```python
# IMPORTANT: Egg subprocess outputs rules to stderr!
# Combine stdout and stderr to get all output
combined_output = result.stdout + "\n" + result.stderr
```

### 2. **Expression.txt False Warnings**
**Problem:** The script was warning about missing `expression.txt` for all benchmarks, including cryptonets and polynomials_coyote which don't need it.

**Solution:** Made the check conditional to skip special benchmarks:
```python
if self.debug and benchmark not in ["cryptonets", "polynomials_coyote"]:
    # Check for expression.txt...
```

### 3. **Incorrect Parameter Passing**
**Problem:** The script was passing 8 parameters to benchmarks (vectorize, slot_count, opt_method, etc.), but the compiled binaries only accept 1 parameter (opt flag).

**Solution:** Simplified to pass only the required parameter:
```python
cmd = [str(executable), "1"]  # argv[1]: opt (always enabled for egg rules)
```

### 4. **Rules Regex Too Strict**
**Problem:** The regex pattern for parsing "RULES ACTUALLY APPLIED" headers assumed format "Ruleset N (NAME)" with fixed equal signs, but the actual format can vary slightly.

**Solution:** Made regex more flexible:
```python
header_pattern = r"={60,}\s*\nRULES ACTUALLY APPLIED\s*-\s*(?:Ruleset\s+(\d+)\s+)?\(?([^)(\n]+)\)?[^=]*\n={60,}"
```

### 5. **Rules Table Separator Pattern Too Strict**
**Problem:** The pattern for extracting rules from the table didn't account for variations in separator formatting.

**Solution:** Updated the termination pattern:
```python
r"Rules Applied\s*\(by frequency\):.*?\n.*?\n[-=+\s]*\n(.*?)(?:\nIteration Breakdown:|Best cost at|\Z)"
```

### 6. **Removed Unnecessary Complexity**
**Problem:** The script was trying to manage multiple configuration combinations (slot_counts, vectorize options, CSE, const_folding), but these aren't actually being used by the compiled benchmarks.

**Solution:** Simplified the script to focus on what actually matters:
- Removed slot_counts array and related configuration options
- Removed multi-level nested loops
- Simplified to one benchmark run per binary

## Results

After fixes:
- ✅ Rules are now correctly retrieved from egg subprocess output
- ✅ Rules are parsed correctly (4 unique rule types found across benchmarks)
- ✅ No spurious warnings for special benchmarks
- ✅ Dataset successfully saved with 16 benchmark entries
- ✅ 10 entries with successfully parsed rules
- ✅ 7 entries with vectorized expressions

## Example Output

```json
{
  "ruleset_2_addition": {
    "total_iterations": 2,
    "rules": {
      "add-a-a+0": {
        "count": 1,
        "cost_per_rule": 10000.0,
        "total_cost": 10000.0
      }
    }
  },
  "ruleset_3_subtraction": {
    "total_iterations": 2,
    "rules": {
      "sub-a-a-0": {
        "count": 1,
        "cost_per_rule": 0.0,
        "total_cost": 0.0
      }
    }
  }
}
```

