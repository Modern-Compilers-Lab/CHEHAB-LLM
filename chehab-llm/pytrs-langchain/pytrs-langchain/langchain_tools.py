"""
LangChain Tools for PyTRS - FHE Expression Optimization

This module provides LangChain-compatible tools for the PyTRS library,
enabling integration with ReAct agents and other LangChain workflows.
"""

from typing import Optional, Type, Dict, Any
from langchain_core.tools import BaseTool
from langchain_core.callbacks import CallbackManagerForToolRun
from pydantic import BaseModel, Field
import json

# Import PyTRS components
try:
    from parser import parse_sexpr
    from expr import Expr, Const, Var, Op
    from rules import create_rules, group_rules_from_dict
    from cost import calculate_cost, get_multiplicative_depth, get_normal_depth, rotations_cost, operations_cost
    from util import evaluate_expr, generate_random_assignments, collect_variables
    from serializer import expr_to_str
except ImportError as e:
    print(f"Warning: Could not import PyTRS components: {e}")


class FHEExpressionInput(BaseModel):
    """Input schema for FHE expression tools"""
    expression: str = Field(description="VecLang/FHE expression in S-expression format (NOT AST representation). Must be in VecLang syntax like '(Vec (+ a b) (- c d) (* e f))' or '(+ (* a b) c)'. Do NOT use AST format like 'Op(Vec, [...])'. Only operators +, -, * allowed. Variables like 'in_0_0', 'v1_2', constants as numbers.")


class OptimizationStepInput(BaseModel):
    """Input schema for single optimization step"""
    input: str = Field(description="JSON string with 'expression' (VecLang S-expression format, NOT AST), 'rule_name', and 'match_index' (optional: number, default 0). Use VecLang syntax like '(Vec (+ a b) (+ c d))' not AST format like 'Op(Vec, [...])'. Example: '{\"expression\": \"(Vec (+ a b) (+ c d))\", \"rule_name\": \"add-a-a+0\", \"match_index\": 0}'")


class FHEComparisonInput(BaseModel):
    """Input schema for FHE expression comparison"""
    input: str = Field(description="JSON string with 'expression1' and 'expression2' (both VecLang S-expressions, NOT AST format), and 'comparison_type' (optional: 'cost', 'semantic', 'both'). Use VecLang syntax like '(Vec (+ a b) (+ c d))' not AST format like 'Op(Vec, [...])'. Compares FHE costs like multiplicative depth, rotations, operations. Example: '{\"expression1\": \"(Vec (+ a b) (+ c d))\", \"expression2\": \"(VecAdd (Vec a c) (Vec b d))\", \"comparison_type\": \"cost\"}'")


class VeclangRewriteInput(BaseModel):
    """Input schema for applying single rewrite rule to veclang"""
    input: str = Field(description="JSON string with 'expression' (VecLang S-expression format, NOT AST), 'rule_name' (transformation rule), and 'match_index' (optional: number, default 0). Use VecLang syntax like '(Vec (* a b) (* c d))' not AST format like 'Op(Vec, [...])'. Applies algebraic transformations for FHE optimization. Example: '{\"expression\": \"(Vec (* a b) (* c d))\", \"rule_name\": \"add-a-a+0\", \"match_index\": 0}'")


class PyTRSToolsManager:
    """Manages PyTRS tools instance for LangChain tools"""
    _instance = None
    _tools = None
    
    @classmethod
    def get_tools(cls, rules_file: str = "rules.txt"):
        if cls._instance is None or cls._tools is None:
            try:
                cls._tools = cls._create_tools(rules_file)
                cls._instance = cls
            except Exception as e:
                print(f"Warning: Could not initialize PyTRS tools: {e}")
                cls._tools = None
        return cls._tools
    
    @classmethod
    def _create_tools(cls, rules_file: str):
        """Create PyTRS tools instance"""
        try:
            rules = create_rules(rules_file)
            return {
                'rules': rules,
                'grouped_rules': group_rules_from_dict(rules)
            }
        except Exception as e:
            print(f"Error creating rules from {rules_file}: {e}")
            return {'rules': {}, 'grouped_rules': {}}


class FHEExpressionAnalyzer(BaseTool):
    """Tool for analyzing FHE expressions - parsing, validation, and cost calculation"""
    
    name: str = "fhe_expression_analyzer"
    description: str = """
    Analyze VecLang/FHE expressions for structure and FHE-specific cost metrics.
    Input: VecLang expression in S-expression format (NOT AST representation). Use VecLang syntax like '(Vec (+ a b) (+ c d))' or '(+ (* a b) c)', NOT AST format like 'Op(Vec, [...])' or 'Op(+, [...])'. 
    Returns: Validation status, extracted variables, FHE costs (multiplicative depth for encryption levels, rotations for SIMD operations, total operations count).
    Use this to understand expression structure before optimization and measure FHE computational complexity.
    """
    args_schema: Type[BaseModel] = FHEExpressionInput
    
    def _run(
        self, 
        expression: str, 
        run_manager: Optional[CallbackManagerForToolRun] = None
    ) -> str:
        """Analyze FHE expression"""
        try:
            # Handle both direct string input and JSON input
            if expression.strip().startswith('{'):
                # If input looks like JSON, try to parse it
                try:
                    params = json.loads(expression)
                    clean_expression = params.get("expression", "").strip().strip("'\"")
                except json.JSONDecodeError:
                    clean_expression = expression.strip().strip("'\"")
            else:
                # Direct string input
                clean_expression = expression.strip().strip("'\"")
            
            # Parse expression
            expr = parse_sexpr(clean_expression)
            variables = list(collect_variables(expr))
            is_valid = expr.validate_expression(debug=False)
            
            if not is_valid:
                return json.dumps({
                    "status": "invalid",
                    "expression": expression,
                    "error": "Expression failed validation"
                })
            
            # Calculate costs
            cost_metrics = {
                "total_cost": calculate_cost(expr),
                "multiplicative_depth": get_multiplicative_depth(expr),
                "normal_depth": get_normal_depth(expr),
                "rotations_cost": rotations_cost(expr),
                "operations_cost": operations_cost(expr)
            }
            
            result = {
                "status": "valid",
                "expression": expression,
                "variables": variables,
                "cost_metrics": cost_metrics,
                "ast_representation": repr(expr)
            }
            
            return json.dumps(result, indent=2)
            
        except Exception as e:
            return json.dumps({
                "status": "error",
                "expression": expression,
                "error": str(e)
            })




class RuleMatchFinder(BaseTool):
    """Tool for finding which rules can be applied to an expression"""
    
    name: str = "rule_match_finder"
    description: str = """
    Discover all applicable rewrite rules for VecLang/FHE expression optimization.
    Input: VecLang expression in S-expression format (NOT AST representation). Use VecLang syntax like '(Vec (+ a b) (+ c d))' not AST format like 'Op(Vec, [...])'. 
    Returns: List of applicable rules with descriptions, match counts, and locations.
    Use this to find optimization opportunities for better FHE performance.
    """
    args_schema: Type[BaseModel] = FHEExpressionInput
    
    def _run(
        self, 
        expression: str, 
        run_manager: Optional[CallbackManagerForToolRun] = None
    ) -> str:
        """Find applicable rules for expression"""
        try:
            # Handle both direct string input and JSON input
            if expression.strip().startswith('{'):
                # If input looks like JSON, try to parse it
                try:
                    params = json.loads(expression)
                    clean_expression = params.get("expression", "").strip().strip('\"')
                except json.JSONDecodeError:
                    clean_expression = expression.strip().strip('\"')
            else:
                # Direct string input
                clean_expression = expression.strip().strip('\"')
            
            tools = PyTRSToolsManager.get_tools()
            if not tools or not tools['rules']:
                return json.dumps({
                    "status": "error",
                    "message": "PyTRS rules not available"
                })
            
            expr = parse_sexpr(clean_expression)
            current_cost = calculate_cost(expr)
            
            # Rule descriptions based on rules.txt analysis
            rule_descriptions = {
                # Identity transformations
                "add-0-0+0": "Add zero identity: 0 → (+ 0 0)",
                "mul-0-0x0": "Multiply zero identity: 0 → (* 0 0)",
                "add-0-0-0": "Subtract zero identity: 0 → (- 0 0)",
                "sub-0-0-0": "Subtract zero identity: 0 → (- 0 0)",
                "mul-0-0*0": "Multiply zero identity: 0 → (* 0 0)",
                "neg-0-0+0": "Negate zero identity: 0 → (- 0)",
                
                # Add/multiply with identity elements
                "add-a-a+0": "Add zero right: a → (+ a 0)",
                "mul-a-ax1": "Multiply one right: a → (* a 1)",
                "add-a-a-0": "Subtract zero right: a → (- a 0)",
                "sub-a-a-0": "Subtract zero right: a → (- a 0)",
                "mul-a-a*1": "Multiply one right: a → (* a 1)",
                
                # Decomposition rules
                "mul-deco-0": "Multiply decomposition: (* a b) → (+ 0 (* a b))",
                "add-a*b-0+a*b": "Add multiplication decomposition: (* a b) → (+ 0 (* a b))",
                "add-a-b-0+a-b": "Add subtraction decomposition: (- a b) → (+ 0 (- a b))",
                "add--a-0+-a": "Add negation decomposition: (- a) → (+ 0 (- a))",
                "sub-a*b-0-a*b": "Subtract multiplication decomposition: (* a b) → (- 0 (* a b))",
                "sub-a+b-0-a+b": "Subtract addition decomposition: (+ a b) → (- 0 (+ a b))",
                "sub--a-0--a": "Subtract negation decomposition: (- a) → (- 0 (- a))",
                "mul-a+b-1-a+b": "Multiply addition by one: (+ a b) → (* 1 (+ a b))",
                "mul-a-b-1-a-b": "Multiply subtraction by one: (- a b) → (* 1 (- a b))",
                
                # Vectorization rules
                "add-vectorize": "Vectorize addition: (Vec (+ a0 b0) ...) → (VecAdd (Vec a0 ...) (Vec b0 ...))",
                "mul-vectorize": "Vectorize multiplication: (Vec (* a0 b0) ...) → (VecMul (Vec a0 ...) (Vec b0 ...))",
                "sub-vectorize": "Vectorize subtraction: (Vec (- a0 b0) ...) → (VecMinus (Vec a0 ...) (Vec b0 ...))",
                "neg-vectorize": "Vectorize negation: (Vec (- a0) ...) → (VecNeg (Vec a0 ...))",
                
                # Associativity and balancing rules
                "assoc-balan-add-1": "Balance nested vector additions for better parallelism",
                "assoc-balan-add-2": "Balance nested vector additions for better parallelism",
                "assoc-balan-add-3": "Balance nested vector additions for better parallelism", 
                "assoc-balan-add-4": "Balance nested vector additions for better parallelism",
                "assoc-balan-min-1": "Balance nested vector subtractions for better parallelism",
                "assoc-balan-min-2": "Balance nested vector subtractions for better parallelism",
                "assoc-balan-min-3": "Balance nested vector subtractions for better parallelism",
                "assoc-balan-min-4": "Balance nested vector subtractions for better parallelism",
                "assoc-balan-mul-1": "Balance nested vector multiplications for better parallelism",
                "assoc-balan-mul-2": "Balance nested vector multiplications for better parallelism",
                "assoc-balan-mul-3": "Balance nested vector multiplications for better parallelism",
                "assoc-balan-mul-4": "Balance nested vector multiplications for better parallelism",
                "assoc-balan-mul-5": "Balance nested vector multiplications for better parallelism",
                "assoc-balan-mul-6": "Balance nested vector multiplications for better parallelism",
                "assoc-balan-add-mul-1": "Balance mixed addition-multiplication operations",
                "assoc-balan-add-mul-2": "Balance mixed addition-multiplication operations",
                "assoc-balan-add-mul-3": "Balance mixed addition-multiplication operations",
                "assoc-balan-add-mul-": "Balance addition with multiplication",
                "assoc-balan-add-min-1": "Balance mixed addition-subtraction operations",
                "assoc-balan-add-min-2": "Balance mixed addition-subtraction operations",
                "assoc-balan-add-min-3": "Balance mixed addition-subtraction operations",
                "assoc-balan-min-mul-1": "Balance mixed subtraction-multiplication operations",
                "assoc-balan-min-mul-2": "Balance mixed subtraction-multiplication operations",
                "assoc-balan-min-mul-3": "Balance mixed subtraction-multiplication operations",
                
                # Distribution and factoring
                "distribute-mul-over-add": "Distribute multiplication over addition: a*(b+c) → a*b + a*c",
                "distribute-mul-over-min": "Distribute multiplication over subtraction: a*(b-c) → a*b - a*c",
                "factor-out-mul": "Factor out common multiplication: a*b + a*c → a*(b+c)",
                "factor-out-mul_min": "Factor out common multiplication from subtraction: a*b - a*c → a*(b-c)",
                
                # Negation simplification
                "simplify-sub-negate": "Simplify subtraction of negation: x - (-y) → x + y",
                "simplify-sub-negate-1": "Simplify addition of negation: x + (-y) → x - y",
                "simplify-sub-negate-1-2": "Simplify addition of negation: (-y) + x → x - y",
                "simplify-add-mul-negate-1": "Simplify addition with negated multiplication: x*(-y) + z → z - x*y",
                "simplify-add-mul-negate-2": "Simplify addition with negated multiplication: (-y)*x + z → z - x*y",
                "simplify-add-mul-negate-3": "Simplify addition with negated multiplication: z + x*(-y) → z - x*y",
                "simplify-add-mul-negate-4": "Simplify addition with negated multiplication: z + (-y)*x → z - y*x",
                "simplify-sub-mul-negate-1": "Simplify subtraction with negated multiplication: z - x*(-y) → z + x*y",
                "simplify-sub-mul-negate-2": "Simplify subtraction with negated multiplication: z - (-y)*x → z + x*y",
                "simplify-add-negate-2-1": "Simplify complex negation patterns in addition",
                "simplify-add-negate-2-2": "Simplify complex negation patterns in addition",
                
                # Rotation operations (FHE-specific)
                "rotations-1": "Apply rotation by 1 position: Vec(a0,...,a8) → <<Vec(a1,...,a0) 8",
                "rotations-1-rev": "Reverse rotation by 1 position",
                "rotations-2": "Apply rotation by 2 positions: Vec(a0,...,a8) → <<Vec(a2,...,a1) 7",
                "rotations-2-rev": "Reverse rotation by 2 positions",
                "rotations-3": "Apply rotation by 3 positions: Vec(a0,...,a8) → <<Vec(a3,...,a2) 6",
                "rotations-3-rev": "Reverse rotation by 3 positions",
                "rotations-4": "Apply rotation by 4 positions: Vec(a0,...,a8) → <<Vec(a4,...,a3) 5",
                "rotations-4-rev": "Reverse rotation by 4 positions",
                "rotations-5": "Apply rotation by 5 positions: Vec(a0,...,a8) → <<Vec(a5,...,a4) 4",
                "rotations-5-rev": "Reverse rotation by 5 positions",
                "rotations-6": "Apply rotation by 6 positions: Vec(a0,...,a8) → <<Vec(a6,...,a5) 3",
                "rotations-6-rev": "Reverse rotation by 6 positions",
                "rotations-7": "Apply rotation by 7 positions: Vec(a0,...,a8) → <<Vec(a7,...,a6) 2",
                "rotations-7-rev": "Reverse rotation by 7 positions",
                "rotations-8": "Apply rotation by 8 positions: Vec(a0,...,a8) → <<Vec(a8,...,a7) 1",
                "rotations-8-rev": "Reverse rotation by 8 positions",
                
                # Element splitting rules (for each vector position 0-8)
                "add-split-0": "Split addition at position 0: Vec((+ a01 a02), ...) → VecAdd(...)",
                "mul-split-0": "Split multiplication at position 0: Vec((* a01 a02), ...) → VecMul(...)",
                "sub-split-0": "Split subtraction at position 0: Vec((- a01 a02), ...) → VecMinus(...)",
                "neg-split-0": "Split negation at position 0: Vec((- a0), ...) → VecMinus(...)",
                "add-split-1": "Split addition at position 1",
                "mul-split-1": "Split multiplication at position 1",
                "sub-split-1": "Split subtraction at position 1",
                "neg-split-1": "Split negation at position 1",
                "add-split-2": "Split addition at position 2",
                "mul-split-2": "Split multiplication at position 2",
                "sub-split-2": "Split subtraction at position 2",
                "neg-split-2": "Split negation at position 2",
                "add-split-3": "Split addition at position 3",
                "mul-split-3": "Split multiplication at position 3",
                "sub-split-3": "Split subtraction at position 3",
                "neg-split-3": "Split negation at position 3",
                "add-split-4": "Split addition at position 4",
                "mul-split-4": "Split multiplication at position 4",
                "sub-split-4": "Split subtraction at position 4",
                "neg-split-4": "Split negation at position 4",
                "add-split-5": "Split addition at position 5",
                "mul-split-5": "Split multiplication at position 5",
                "sub-split-5": "Split subtraction at position 5",
                "neg-split-5": "Split negation at position 5",
                "add-split-6": "Split addition at position 6",
                "mul-split-6": "Split multiplication at position 6",
                "sub-split-6": "Split subtraction at position 6",
                "neg-split-6": "Split negation at position 6",
                "add-split-7": "Split addition at position 7",
                "mul-split-7": "Split multiplication at position 7",
                "sub-split-7": "Split subtraction at position 7",
                "neg-split-7": "Split negation at position 7",
                "add-split-8": "Split addition at position 8",
                "mul-split-8": "Split multiplication at position 8",
                "sub-split-8": "Split subtraction at position 8",
                "neg-split-8": "Split negation at position 8",
                
                # Expression splitting rules (reverse of element splitting)
                "exp-split-add-0": "Split vector into addition at position 0",
                "exp-split-mul-0": "Split vector into multiplication at position 0",
                "exp-split-add-1": "Split vector into addition at position 1",
                "exp-split-mul-1": "Split vector into multiplication at position 1",
                "exp-split-add-2": "Split vector into addition at position 2",
                "exp-split-mul-2": "Split vector into multiplication at position 2",
                "exp-split-add-3": "Split vector into addition at position 3",
                "exp-split-mul-3": "Split vector into multiplication at position 3",
                "exp-split-add-4": "Split vector into addition at position 4",
                "exp-split-mul-4": "Split vector into multiplication at position 4",
                "exp-split-add-5": "Split vector into addition at position 5",
                "exp-split-mul-5": "Split vector into multiplication at position 5",
                "exp-split-add-6": "Split vector into addition at position 6",
                "exp-split-mul-6": "Split vector into multiplication at position 6",
                "exp-split-add-7": "Split vector into addition at position 7",
                "exp-split-mul-7": "Split vector into multiplication at position 7",
                "exp-split-add-8": "Split vector into addition at position 8",
                "exp-split-mul-8": "Split vector into multiplication at position 8",
                
                # Expression associativity and commutativity
                "exp-assoc-0": "Commute addition and multiplication at position 0: (+ (* a0 b0) c0) → (+ c0 (* a0 b0))",
                "exp-assoc-2": "Commute addition and multiplication at position 2: (+ (* a2 b2) c2) → (+ c2 (* a2 b2))",
                "exp-assoc-4": "Commute addition and multiplication at position 4: (+ (* a4 b4) c4) → (+ c4 (* a4 b4))",
                "exp-assoc-6": "Commute addition and multiplication at position 6: (+ (* a6 b6) c6) → (+ c6 (* a6 b6))",
                "exp-assoc-8": "Commute addition and multiplication at position 8: (+ (* a8 b8) c8) → (+ c8 (* a8 b8))",
                "exp-comm-mul-add": "Commute multiplication and addition: (+ c0 (* a0 b0)) → (+ (* a0 b0) c0)",
                "associativity": "Multiplication associativity: (* a0 (* b0 c0)) → (* (* b0 c0) a0)",
                "commutativity": "Addition commutativity: (+ a0 (+ b0 c0)) → (+ (+ b0 c0) c0)"
            }
            
            applicable_rules = []
            for rule_name, rule in tools['rules'].items():
                try:
                    matches = rule.find_matching_subexpressions(expr)
                    if matches:
                        applicable_rules.append({
                            "rule_name": rule_name,
                            "num_matches": len(matches),
                            "match_locations": [str(match[0]) for match in matches[:3]],  # Show first 3 matches
                            "description": rule_descriptions.get(rule_name, f"Rule: {rule_name}")
                        })
                except Exception:
                    continue
            
            return json.dumps({
                "status": "success",
                "expression": clean_expression,
                "current_cost": current_cost,
                "applicable_rules": applicable_rules,
                "total_rules_found": len(applicable_rules)
            }, indent=2)
            
        except Exception as e:
            return json.dumps({
                "status": "error",
                "expression": expression,
                "error": str(e)
            })


class OptimizationStep(BaseTool):
    """Tool for applying a single optimization rule and comparing results"""
    
    name: str = "optimization_step"
    description: str = """
    Apply a single rewrite rule to VecLang/FHE expression and evaluate FHE optimization impact.
    Input: JSON with VecLang expression in S-expression format (NOT AST representation), rule name, and optional match index. Use VecLang syntax like '(Vec (+ a b) (+ c d))' not AST format like 'Op(Vec, [...])'. 
    Returns: Original vs optimized expression with detailed FHE cost comparison (multiplicative depth reduction, rotation savings, operation count changes), semantic preservation check, and recommendation.
    Use this for iterative FHE optimization - apply rules that reduce multiplicative depth (critical for FHE performance) or enable SIMD vectorization.
    """
    args_schema: Type[BaseModel] = OptimizationStepInput
    
    def _run(
        self, 
        input: str,
        run_manager: Optional[CallbackManagerForToolRun] = None
    ) -> str:
        """Apply optimization rule and compare results"""
        try:
            # Parse JSON input
            try:
                params = json.loads(input)
                expression = params.get("expression")
                rule_name = params.get("rule_name")
                match_index = params.get("match_index", 0)
            except json.JSONDecodeError:
                return json.dumps({
                    "status": "error",
                    "message": "Invalid JSON input. Expected format: {\"expression\": \"(+ a b)\", \"rule_name\": \"commute-add\", \"match_index\": 0}"
                })
            
            if not expression or not rule_name:
                return json.dumps({
                    "status": "error",
                    "message": "Missing required 'expression' or 'rule_name' field in input"
                })
            
            tools = PyTRSToolsManager.get_tools()
            if not tools or not tools['rules']:
                return json.dumps({
                    "status": "error",
                    "message": "PyTRS rules not available"
                })
            
            if rule_name not in tools['rules']:
                return json.dumps({
                    "status": "error",
                    "message": f"Rule '{rule_name}' not found in available rules"
                })
            
            # Clean expression and parse
            clean_expression = expression.strip().strip("'\"")
            expr = parse_sexpr(clean_expression)
            rule = tools['rules'][rule_name]
            
            # Find matches
            matches = rule.find_matching_subexpressions(expr)
            if not matches:
                return json.dumps({
                    "status": "no_match",
                    "expression": clean_expression,
                    "rule_name": rule_name,
                    "message": f"Rule '{rule_name}' cannot be applied to this expression"
                })
            
            if match_index >= len(matches):
                return json.dumps({
                    "status": "error",
                    "message": f"Match index {match_index} out of range. Found {len(matches)} matches."
                })
            
            # Apply rule
            optimized_expr = rule.apply_rule(expr, path=matches[match_index][0])
            
            # Calculate costs
            original_cost = calculate_cost(expr)
            optimized_cost = calculate_cost(optimized_expr)
            
            # Detailed cost breakdown
            original_metrics = {
                "total_cost": original_cost,
                "multiplicative_depth": get_multiplicative_depth(expr),
                "rotations_cost": rotations_cost(expr),
                "operations_cost": operations_cost(expr)
            }
            
            optimized_metrics = {
                "total_cost": optimized_cost,
                "multiplicative_depth": get_multiplicative_depth(optimized_expr),
                "rotations_cost": rotations_cost(optimized_expr),
                "operations_cost": operations_cost(optimized_expr)
            }
            
            # Check semantic preservation
            try:
                assignments = generate_random_assignments(expr)
                original_result = evaluate_expr(expr, assignments)
                optimized_result = evaluate_expr(optimized_expr, assignments)
                semantics_preserved = original_result == optimized_result
            except Exception:
                semantics_preserved = "unknown"
            
            improvement = original_cost - optimized_cost
            improvement_percentage = (improvement / original_cost * 100) if original_cost > 0 else 0
            
            return json.dumps({
                "status": "success",
                "rule_applied": rule_name,
                "match_index": match_index,
                "total_matches_found": len(matches),
                "original_expression": clean_expression,
                "optimized_expression": repr(optimized_expr),
                "cost_analysis": {
                    "original": original_metrics,
                    "optimized": optimized_metrics,
                    "improvement": improvement,
                    "improvement_percentage": round(improvement_percentage, 2),
                },
                "semantics_preserved": semantics_preserved,
            }, indent=2)
            
        except Exception as e:
            return json.dumps({
                "status": "error",
                "expression": expression,
                "rule_name": rule_name,
                "error": str(e)
            })


class FHEExpressionComparator(BaseTool):
    """Tool for comparing two FHE expressions"""
    
    name: str = "fhe_expression_comparator"
    description: str = """
    Compare two VecLang/FHE expressions for FHE efficiency and semantic equivalence.
    Input: JSON with two VecLang expressions in S-expression format (NOT AST representation) and comparison type ('cost', 'semantic', 'both'). Use VecLang syntax like '(Vec (+ a b) (+ c d))' not AST format like 'Op(Vec, [...])'. 
    Returns: Detailed FHE cost comparison (multiplicative depth - most critical for FHE, rotations for SIMD efficiency, total operations), semantic equivalence verification, and optimization recommendation.
    Use this to evaluate if optimizations actually improve FHE performance or to choose between different implementations.
    """
    args_schema: Type[BaseModel] = FHEComparisonInput
    
    def _run(
        self, 
        input: str,
        run_manager: Optional[CallbackManagerForToolRun] = None
    ) -> str:
        """Compare two FHE expressions"""
        try:
            # Parse JSON input
            try:
                params = json.loads(input)
                expression1 = params.get("expression1")
                expression2 = params.get("expression2")
                comparison_type = params.get("comparison_type", "both")
            except json.JSONDecodeError:
                return json.dumps({
                    "status": "error",
                    "message": "Invalid JSON input. Expected format: {\"expression1\": \"(+ a b)\", \"expression2\": \"(+ b a)\", \"comparison_type\": \"both\"}"
                })
            
            if not expression1 or not expression2:
                return json.dumps({
                    "status": "error",
                    "message": "Missing required 'expression1' or 'expression2' field in input"
                })
            
            # Parse both expressions
            expr1 = parse_sexpr(expression1)
            expr2 = parse_sexpr(expression2)
            
            # Calculate costs
            cost1 = {
                "total_cost": calculate_cost(expr1),
                "multiplicative_depth": get_multiplicative_depth(expr1),
                "rotations_cost": rotations_cost(expr1),
                "operations_cost": operations_cost(expr1)
            }
            
            cost2 = {
                "total_cost": calculate_cost(expr2),
                "multiplicative_depth": get_multiplicative_depth(expr2),
                "rotations_cost": rotations_cost(expr2),
                "operations_cost": operations_cost(expr2)
            }
            
            # Check semantic equivalence
            assignments = generate_random_assignments(expr1)
            # Ensure both expressions use same variable assignments
            vars2 = collect_variables(expr2)
            for var in vars2:
                if var not in assignments:
                    assignments[var] = assignments.get(list(assignments.keys())[0], 0)
            
            result1 = evaluate_expr(expr1, assignments)
            result2 = evaluate_expr(expr2, assignments)
            semantically_equivalent = result1 == result2
            
            # Determine better expression
            better_expr = 1 if cost1["total_cost"] < cost2["total_cost"] else 2
            cost_difference = abs(cost1["total_cost"] - cost2["total_cost"])
            
            result = {
                "expression1": {
                    "expression": expression1,
                    "cost_metrics": cost1
                },
                "expression2": {
                    "expression": expression2,
                    "cost_metrics": cost2
                },
                "comparison": {
                    "semantically_equivalent": semantically_equivalent,
                    "better_expression": better_expr,
                    "cost_difference": cost_difference,
                    "recommendation": f"Expression {better_expr} is more efficient" if cost_difference > 0 else "Both expressions have similar costs"
                }
            }
            
            return json.dumps(result, indent=2)
            
        except Exception as e:
            return json.dumps({
                "status": "error",
                "expressions": [expression1, expression2],
                "error": str(e)
            })


class FHEExpressionValidator(BaseTool):
    """Tool for validating FHE expression syntax and semantics"""
    
    name: str = "fhe_expression_validator"
    description: str = """
    Validate VecLang/FHE expression syntax and structural correctness.
    Input: VecLang expression in S-expression format (NOT AST representation). Use VecLang syntax like '(Vec (+ a b) (+ c d))' or '(+ (* a b) c)', NOT AST format like 'Op(Vec, [...])' or 'Op(+, [...])'. 
    Returns: Validation result with detailed syntax/structure errors if invalid.
    Use this to verify VecLang expressions follow proper format: balanced parentheses, valid operators (+, -, *), proper variable naming (like 'in_0_0', 'v1_2'), no division operators.
    """
    args_schema: Type[BaseModel] = FHEExpressionInput
    
    def _run(
        self, 
        expression: str,
        run_manager: Optional[CallbackManagerForToolRun] = None
    ) -> str:
        """Validate FHE expression"""
        try:
            # Handle both direct string input and JSON input
            if expression.strip().startswith('{'):
                # If input looks like JSON, try to parse it
                try:
                    params = json.loads(expression)
                    clean_expression = params.get("expression", "").strip().strip('\"')
                except json.JSONDecodeError:
                    clean_expression = expression.strip().strip('\"')
            else:
                # Direct string input
                clean_expression = expression.strip().strip('\"')
            # Parse expression
            expr = parse_sexpr(clean_expression)
            is_valid = expr.validate_expression(debug=True)
            
            if is_valid:
                variables = list(collect_variables(expr))
                result = {
                    "status": "valid",
                    "expression": expression,
                    "variables": variables,
                    "ast_representation": repr(expr),
                    "message": "Expression is syntactically and semantically correct"
                }
            else:
                result = {
                    "status": "invalid",
                    "expression": expression,
                    "error": "Expression failed structural validation",
                    "message": "Check S-expression syntax and operator usage"
                }
            
            return json.dumps(result, indent=2)
            
        except Exception as e:
            return json.dumps({
                "status": "error",
                "expression": expression,
                "error": str(e),
                "message": "Failed to parse expression - check S-expression syntax"
            })


class VeclangRewriter(BaseTool):
    """Tool for applying a specific rewrite rule to veclang expressions"""
    
    name: str = "veclang_rewriter"
    description: str = """
    Apply specific algebraic rewrite rule to VecLang expressions for FHE optimization.
    Input: JSON with VecLang expression in S-expression format (NOT AST representation) and rule name. Use VecLang syntax like '(Vec (+ a b) (+ c d))' not AST format like 'Op(Vec, [...])'. 
    Returns: Transformed expression with detailed transformation information and FHE impact analysis.
    Use this to apply targeted optimizations like converting element-wise operations to SIMD vector operations, factoring common terms to reduce multiplicative depth, or rebalancing expressions for better FHE parallelism.
    """
    args_schema: Type[BaseModel] = VeclangRewriteInput
    
    def _run(
        self, 
        input: str,
        run_manager: Optional[CallbackManagerForToolRun] = None
    ) -> str:
        """Apply specific rewrite rule to veclang expression"""
        try:
            # Parse JSON input
            try:
                params = json.loads(input)
                expression = params.get("expression")
                rule_name = params.get("rule_name")
                match_index = params.get("match_index", 0)
            except json.JSONDecodeError:
                return json.dumps({
                    "status": "error",
                    "message": "Invalid JSON input. Expected format: {\"expression\": \"(+ a b)\", \"rule_name\": \"commute-add\", \"match_index\": 0}"
                })
            
            if not expression or not rule_name:
                return json.dumps({
                    "status": "error",
                    "message": "Missing required 'expression' or 'rule_name' field in input"
                })
            
            tools = PyTRSToolsManager.get_tools()
            if not tools or not tools['rules']:
                return json.dumps({
                    "status": "error",
                    "message": "PyTRS rules not available"
                })
            
            if rule_name not in tools['rules']:
                available_rules = list(tools['rules'].keys())[:10]  # Show first 10 rules
                return json.dumps({
                    "status": "error",
                    "message": f"Rule '{rule_name}' not found",
                    "available_rules_sample": available_rules,
                    "total_rules": len(tools['rules'])
                })
            
            # Parse expression
            expr = parse_sexpr(expression)
            rule = tools['rules'][rule_name]
            
            # Find matches for this rule
            matches = rule.find_matching_subexpressions(expr)
            
            if not matches:
                return json.dumps({
                    "status": "no_match",
                    "expression": expression,
                    "rule_name": rule_name,
                    "message": f"Rule '{rule_name}' does not match any subexpressions in the given expression"
                })
            
            if match_index >= len(matches):
                return json.dumps({
                    "status": "invalid_match_index",
                    "expression": expression,
                    "rule_name": rule_name,
                    "available_matches": len(matches),
                    "requested_index": match_index,
                    "message": f"Match index {match_index} is out of range. Available matches: 0-{len(matches)-1}"
                })
            
            # Apply the rule at the specified match
            match_path = matches[match_index][0]
            transformed_expr = rule.apply_rule(expr, path=match_path)
            transformed_str = expr_to_str(transformed_expr)
            
            # Calculate costs before and after
            original_cost = calculate_cost(expr)
            transformed_cost = calculate_cost(transformed_expr)
            
            # Verify semantic preservation
            assignments = generate_random_assignments(expr)
            original_result = evaluate_expr(expr, assignments)
            transformed_result = evaluate_expr(transformed_expr, assignments)
            semantics_preserved = original_result == transformed_result
            
            result = {
                "status": "success",
                "original_expression": expression,
                "transformed_expression": transformed_str,
                "rule_applied": rule_name,
                "match_index_used": match_index,
                "total_matches_found": len(matches),
                "rule_details": {
                    "lhs": str(rule.lhs.expr),
                    "rhs": str(rule.rhs)
                },
                "cost_analysis": {
                    "original_cost": original_cost,
                    "transformed_cost": transformed_cost,
                    "cost_change": transformed_cost - original_cost
                },
                "semantics_preserved": semantics_preserved,
                "variable_assignments_used": assignments
            }
            
            return json.dumps(result, indent=2)
            
        except Exception as e:
            return json.dumps({
                "status": "error",
                "expression": expression,
                "rule_name": rule_name,
                "error": str(e)
            })




# List of all available PyTRS tools
PYTRS_TOOLS = [
    FHEExpressionAnalyzer(),
    RuleMatchFinder(),
    OptimizationStep(),
    FHEExpressionComparator(),
    FHEExpressionValidator(),
    VeclangRewriter()
]


def get_pytrs_tools():
    """Get all PyTRS LangChain tools"""
    return PYTRS_TOOLS


def load_pytrs_tools():
    """Load PyTRS tools for use with LangChain agents"""
    return get_pytrs_tools()
