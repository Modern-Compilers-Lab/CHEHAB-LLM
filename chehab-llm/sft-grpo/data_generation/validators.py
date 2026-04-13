"""
Validators for LLM-generated reasoning.
Provides non-blocking quality assessment with detailed metrics.
"""

import re
from typing import Optional, List, Dict, Any, Tuple
from dataclasses import dataclass, field



@dataclass
class ValidationResult:
    """Comprehensive validation result with quality metrics."""
    
    # Structural checks
    has_valid_format: bool = False
    has_node_identification: bool = False
    has_pattern_matching: bool = False
    has_condition_evaluation: bool = False
    has_rule_application: bool = False
    has_decision_section: bool = False
    reasoning_length: int = 0
    
    # Decision extraction
    extracted_target_id: Optional[int] = None
    extracted_rule: Optional[str] = None
    extracted_direction: Optional[str] = None
    decision_matches_ground_truth: bool = False
    
    # Reference validation
    rule_name_valid: bool = False
    node_ids_valid: bool = True  # Default true, set false if invalid refs found
    
    # Issues list
    issues: List[str] = field(default_factory=list)
    
    def compute_overall_score(self) -> float:
        """
        Compute weighted quality score (0.0 - 1.0).
        
        Weights:
        - Structural completeness: 30%
        - Decision match: 40%
        - Reference validity: 20%
        - Reasoning length: 10%
        """
        # Structural score (30%)
        structural_checks = [
            self.has_valid_format,
            self.has_node_identification,
            self.has_pattern_matching,
            self.has_condition_evaluation,
            self.has_rule_application,
            self.has_decision_section,
        ]
        structural_score = sum(structural_checks) / len(structural_checks)
        
        # Decision match score (40%)
        decision_score = 1.0 if self.decision_matches_ground_truth else 0.0
        
        # Reference validity score (20%)
        reference_checks = [self.rule_name_valid, self.node_ids_valid]
        reference_score = sum(reference_checks) / len(reference_checks)
        
        # Length score (10%) - minimum 200 chars for full score
        length_score = min(1.0, self.reasoning_length / 200)
        
        overall = (
            0.30 * structural_score +
            0.40 * decision_score +
            0.20 * reference_score +
            0.10 * length_score
        )
        
        return round(overall, 3)


class StructuralValidator:
    """Validates the structural completeness of reasoning."""
    
    # Section patterns to detect
    SECTION_PATTERNS = {
        "node_identification": [
            re.compile(r"\bnode\s+identification\b", re.IGNORECASE),
            re.compile(r"\bstructural\s+analysis\b", re.IGNORECASE),
            re.compile(r"\broot\s+node\b", re.IGNORECASE),
            re.compile(r"\bnode\s+type\b", re.IGNORECASE),
            re.compile(r"\bchildren\b", re.IGNORECASE),
            re.compile(r"\btree\s+structure\b", re.IGNORECASE),
            re.compile(r"\btarget\s+node\b", re.IGNORECASE),
        ],
        "pattern_matching": [
            # Strict pattern matching phrases
            re.compile(r"\bpattern\s+match\b", re.IGNORECASE),
            re.compile(r"\brule\s+category\b", re.IGNORECASE),
            re.compile(r"\bmatches?\s+the\s+(pattern|structure)\b", re.IGNORECASE),
            re.compile(r"\bleft\.hand\.side\b", re.IGNORECASE),
            re.compile(r"\bdominant\s+pattern\b", re.IGNORECASE),
            re.compile(r"\bstructural\s+pattern\b", re.IGNORECASE),
            re.compile(r"\boptimization\s+target\b", re.IGNORECASE),
            
            # Flexible pattern detection - common variations
            re.compile(r"\bpattern\s+of\b", re.IGNORECASE),
            re.compile(r"\bpattern\s*:", re.IGNORECASE),
            re.compile(r"\*\*pattern", re.IGNORECASE),
            re.compile(r"\bform\s+of\b", re.IGNORECASE),
            re.compile(r"\bstructure\s+of\b", re.IGNORECASE),
            re.compile(r"\beach\s+\w+\s+(child|operand|element|node)\b", re.IGNORECASE),
            re.compile(r"\btype\s+of\s+(node|expression)\b", re.IGNORECASE),
            
            # Implicit pattern discussion - node type descriptions
            re.compile(r"\b(is\s+a|are)\s+(binary|unary)?\s*(add|mul|minus|vec|symbol|num|composed)\b", re.IGNORECASE),
            re.compile(r"\bnode\s+is\b", re.IGNORECASE),
            re.compile(r"\b(has|have)\s+the\s+form\b", re.IGNORECASE),
            re.compile(r"\brewrite(s)?\s*:", re.IGNORECASE),
        ],
        "condition_evaluation": [
            re.compile(r"\bcondition\s+evaluation\b", re.IGNORECASE),
            re.compile(r"\bcondition\b", re.IGNORECASE),
            re.compile(r"\bprecondition\b", re.IGNORECASE),
            re.compile(r"\bcheck\b", re.IGNORECASE),
            re.compile(r"\b(pass|passes|fail|fails)\b", re.IGNORECASE),
        ],
        "rule_application": [
            re.compile(r"\brule\s+application\b", re.IGNORECASE),
            re.compile(r"\btransform\b", re.IGNORECASE),
            re.compile(r"\bbecomes?\b", re.IGNORECASE),
            re.compile(r"\brewrite\b", re.IGNORECASE),
            re.compile(r"(=\\>|→|->)", re.IGNORECASE),
        ],
    }
    
    DECISION_HEADING_RE = re.compile(r"\bdecision\b", re.IGNORECASE)
    DECISION_FIELD_PATTERNS = [
        re.compile(r"\btarget(?:\s+node)?(?:\s+id)?\s*[:=\-]\s*(?:node\s*)?\d+\b", re.IGNORECASE),
        re.compile(r"\brule\s*[:=\-]\s*[`'\"]?[\w*+\-]+[`'\"]?\b", re.IGNORECASE),
        re.compile(r"\bdirection\s*[:=\-]\s*(forward|backward)\b", re.IGNORECASE),
    ]
    
    @classmethod
    def validate(cls, reasoning: str) -> ValidationResult:
        """Validate structural completeness of reasoning."""
        result = ValidationResult()
        
        content = reasoning or ""
        content_stripped = content.strip()
        
        # Check format validity - reasoning should have minimum content
        result.has_valid_format = len(content_stripped) > 100
        if not result.has_valid_format:
            result.issues.append("Reasoning too short")
        
        result.reasoning_length = len(content_stripped)

        # Check each section
        result.has_node_identification = any(
            pattern.search(content) for pattern in cls.SECTION_PATTERNS["node_identification"]
        )
        if not result.has_node_identification:
            result.issues.append("Missing node identification section")
        
        result.has_pattern_matching = any(
            pattern.search(content) for pattern in cls.SECTION_PATTERNS["pattern_matching"]
        )
        if not result.has_pattern_matching:
            result.issues.append("Missing pattern matching section")
        
        result.has_condition_evaluation = any(
            pattern.search(content) for pattern in cls.SECTION_PATTERNS["condition_evaluation"]
        )
        if not result.has_condition_evaluation:
            result.issues.append("Missing condition evaluation section")
        
        result.has_rule_application = any(
            pattern.search(content) for pattern in cls.SECTION_PATTERNS["rule_application"]
        )
        if not result.has_rule_application:
            result.issues.append("Missing rule application section")
        
        has_decision_heading = bool(cls.DECISION_HEADING_RE.search(content))
        has_decision_fields = all(
            pattern.search(content) for pattern in cls.DECISION_FIELD_PATTERNS
        )
        result.has_decision_section = has_decision_heading or has_decision_fields
        if not result.has_decision_section:
            result.issues.append("Missing decision section")
        
        return result


class DecisionValidator:
    """Extracts and validates the final decision from reasoning."""
    
    # Patterns to extract decision components
    DECISION_HEADER_RE = re.compile(
        r"(?:^|\n)\s*(?:\d+\.\s*)?(?:[-*]\s*)?(?:\*{0,2}\s*)?decision(?:\s*\*{0,2})?\s*[:\-]?",
        re.IGNORECASE
    )
    
    TARGET_PATTERNS = [
        re.compile(r"\btarget(?:\s+node)?(?:\s+id)?\s*[:=\-]\s*(?:node\s*)?(\d+)\b", re.IGNORECASE),
        re.compile(r"\btarget\s+id\s*[:=\-]\s*(\d+)\b", re.IGNORECASE),
        re.compile(r"\btarget\s+node\s+(\d+)\b", re.IGNORECASE),
        re.compile(r"\bnode\s+(\d+)\s+(?:is\s+)?(?:the\s+)?target\b", re.IGNORECASE),
    ]
    
    RULE_PATTERNS = [
        re.compile(r"\brule\s*[:=\-]\s*[`'\"]?([\w*+\-]+)[`'\"]?", re.IGNORECASE),
        re.compile(r"\bapply(?:ing)?\s+(?:the\s+)?[`'\"]?([\w*+\-]+)[`'\"]?\s+rule\b", re.IGNORECASE),
        re.compile(r"\busing\s+(?:the\s+)?[`'\"]?([\w*+\-]+)[`'\"]?\s+rule\b", re.IGNORECASE),
    ]
    
    DIRECTION_PATTERNS = [
        re.compile(r"\bdirection\s*[:=\-]\s*(forward|backward)\b", re.IGNORECASE),
        re.compile(r"\b(forward|backward)\s+(?:direction|rewrite|application)\b", re.IGNORECASE),
    ]
    
    @classmethod
    def _extract_decision_block(cls, reasoning: str) -> str:
        """Extract the last decision block to avoid matching earlier examples."""
        if not reasoning:
            return ""
        matches = list(cls.DECISION_HEADER_RE.finditer(reasoning))
        if matches:
            last_match = matches[-1]
            return reasoning[last_match.start():]
        return reasoning
    
    @classmethod
    def validate(
        cls,
        reasoning: str,
        ground_truth_target: Optional[int],
        ground_truth_rule: str,
        ground_truth_direction: str,
        result: Optional[ValidationResult] = None
    ) -> ValidationResult:
        """Extract decision and compare with ground truth."""
        if result is None:
            result = ValidationResult()
        
        content = cls._extract_decision_block(reasoning or "")
        
        # Extract target ID
        for pattern in cls.TARGET_PATTERNS:
            match = pattern.search(content)
            if match:
                try:
                    result.extracted_target_id = int(match.group(1))
                except ValueError:
                    pass
                break
        
        # Extract rule name
        for pattern in cls.RULE_PATTERNS:
            match = pattern.search(content)
            if match:
                result.extracted_rule = match.group(1).strip()
                break
        
        # Extract direction
        for pattern in cls.DIRECTION_PATTERNS:
            match = pattern.search(content)
            if match:
                result.extracted_direction = match.group(1).lower()
                break
        
        # Compare with ground truth
        expected_rule = (ground_truth_rule or "").strip()
        expected_direction = (ground_truth_direction or "").strip().lower()
        
        target_matches = (
            result.extracted_target_id == ground_truth_target
            if ground_truth_target is not None else True
        )
        rule_matches = (
            result.extracted_rule is not None and expected_rule and
            result.extracted_rule.lower() == expected_rule.lower()
            if expected_rule else True
        )
        direction_matches = (
            result.extracted_direction is not None and expected_direction and
            result.extracted_direction.lower() == expected_direction
            if expected_direction else True
        )
        
        result.decision_matches_ground_truth = (
            target_matches and rule_matches and direction_matches
        )
        
        if ground_truth_target is not None and not target_matches:
            result.issues.append(
                f"Target mismatch: extracted={result.extracted_target_id}, "
                f"expected={ground_truth_target}"
            )
        if expected_rule and not rule_matches:
            result.issues.append(
                f"Rule mismatch: extracted={result.extracted_rule}, "
                f"expected={expected_rule}"
            )
        if expected_direction and not direction_matches:
            result.issues.append(
                f"Direction mismatch: extracted={result.extracted_direction}, "
                f"expected={expected_direction}"
            )
        
        return result


class ReferenceValidator:
    """Validates that references in reasoning are valid."""
    
    RULE_NAME_PATTERNS = [
        # Vectorization
        re.compile(r"^(add|mul|sub|neg)-vectorize-\d+$", re.IGNORECASE),
        re.compile(r"^rot-(add|mul|min)-vectorize-\d+$", re.IGNORECASE),
        
        # Associativity / balancing (broad to cover add-sub/sub-add variants)
        re.compile(r"^assoc-balan-[a-z-]+-\d+$", re.IGNORECASE),
        
        # Distribution
        re.compile(r"^distribute-mul-over-add-\d+$", re.IGNORECASE),
        
        # Simplification
        re.compile(r"^simplify-[a-z-]+(?:-\d+)?$", re.IGNORECASE),
        
        # Commutativity + vector splitting
        re.compile(r"^exp-assoc-\d+$", re.IGNORECASE),
        re.compile(r"^exp-split-(add|mul)-\d+$", re.IGNORECASE),
        
        # Scalar identities and other fixed-name rules (allow +/* in rule token)
        re.compile(r"^(add|sub|mul|neg)-[\w*+\-]+$", re.IGNORECASE),

        # Constant folding
        re.compile(r"^constant-fold$", re.IGNORECASE),
    ]
    
    NODE_ID_EXPR_RE = re.compile(r"[:#](\d+)")
    NODE_ID_REASON_RE = re.compile(r"\b(?:node|id|target|root)\s*[:#=]?\s*(\d+)\b", re.IGNORECASE)
    
    @classmethod
    def _is_valid_rule_name(
        cls,
        rule_name: str,
    ) -> bool:
        if not rule_name:
            return False
        rule_lower = rule_name.strip().lower()
        return any(pattern.match(rule_lower) for pattern in cls.RULE_NAME_PATTERNS)
    
    @classmethod
    def validate(
        cls,
        reasoning: str,
        expression: str,
        ground_truth_rule: str,
        vector_width: Optional[int] = None,
        result: Optional[ValidationResult] = None
    ) -> ValidationResult:
        """Validate references in reasoning against the expression."""
        if result is None:
            result = ValidationResult()
        
        # Validate rule name format (prefer extracted rule; fall back to ground truth)
        rule_to_validate = (result.extracted_rule or ground_truth_rule or "").strip()
        result.rule_name_valid = cls._is_valid_rule_name(rule_to_validate)
        if not result.rule_name_valid:
            result.issues.append(f"Unknown rule format: {rule_to_validate or 'None'}")
        
        # Extract node IDs from expression (format: :id or #id)
        expression_node_ids = set()
        for match in cls.NODE_ID_EXPR_RE.finditer(expression or ""):
            expression_node_ids.add(int(match.group(1)))
        
        # Extract node IDs mentioned in reasoning
        reasoning_node_ids = set()
        for match in cls.NODE_ID_REASON_RE.finditer(reasoning or ""):
            try:
                reasoning_node_ids.add(int(match.group(1)))
            except ValueError:
                pass
        
        # Include extracted target ID if present
        if result.extracted_target_id is not None:
            reasoning_node_ids.add(result.extracted_target_id)
        
        # Check if mentioned IDs exist in expression
        # Only flag as invalid if expression has IDs and reasoning mentions non-existent ones
        if expression_node_ids and reasoning_node_ids:
            invalid_refs = reasoning_node_ids - expression_node_ids
            if invalid_refs:
                result.node_ids_valid = False
                result.issues.append(
                    f"Invalid node ID references: {invalid_refs} "
                    f"not in expression IDs: {expression_node_ids}"
                )
        
        return result


class ReasoningValidator:
    """Main validator that orchestrates all validation checks."""
    
    @classmethod
    def validate(
        cls,
        reasoning: str,
        expression: str,
        ground_truth_target: Optional[int],
        ground_truth_rule: str,
        ground_truth_direction: str,
        vector_width: Optional[int] = None,
    ) -> ValidationResult:
        """
        Run all validators and return comprehensive result.
        
        Args:
            reasoning: The LLM-generated reasoning content
            expression: The input expression being optimized
            ground_truth_target: Expected target node ID
            ground_truth_rule: Expected rule name
            ground_truth_direction: Expected direction (forward/backward)
            vector_width: Optional vector width for rule validation
        
        Returns:
            ValidationResult with all metrics and quality score
        """
        # Run structural validation
        result = StructuralValidator.validate(reasoning)
        
        # Run decision validation
        result = DecisionValidator.validate(
            reasoning,
            ground_truth_target,
            ground_truth_rule,
            ground_truth_direction,
            result
        )
        
        # Run reference validation
        result = ReferenceValidator.validate(
            reasoning,
            expression,
            ground_truth_rule,
            vector_width,
            result
        )
        
        return result


def validate_reasoning(
    reasoning: str,
    expression: str,
    target_id: Optional[int],
    rule: str,
    direction: str,
    vector_width: Optional[int] = None,
) -> Tuple[float, Dict[str, Any]]:
    """
    Convenience function to validate reasoning and get quality metrics.
    
    Returns:
        Tuple of (overall_score, quality_metrics_dict)
    """
    result = ReasoningValidator.validate(
        reasoning=reasoning,
        expression=expression,
        ground_truth_target=target_id,
        ground_truth_rule=rule,
        ground_truth_direction=direction,
        vector_width=vector_width,
    )
    
    overall_score = result.compute_overall_score()
    
    metrics = {
        "overall_score": overall_score,
        "has_valid_format": result.has_valid_format,
        "has_node_identification": result.has_node_identification,
        "has_pattern_matching": result.has_pattern_matching,
        "has_condition_evaluation": result.has_condition_evaluation,
        "has_rule_application": result.has_rule_application,
        "has_decision_section": result.has_decision_section,
        "reasoning_length": result.reasoning_length,
        "extracted_target_id": result.extracted_target_id,
        "extracted_rule": result.extracted_rule,
        "extracted_direction": result.extracted_direction,
        "decision_matches_ground_truth": result.decision_matches_ground_truth,
        "rule_name_valid": result.rule_name_valid,
        "node_ids_valid": result.node_ids_valid,
        "issues": result.issues,
    }
    
    return overall_score, metrics
