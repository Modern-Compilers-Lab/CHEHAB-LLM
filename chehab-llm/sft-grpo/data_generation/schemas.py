from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field


class QualityMetrics(BaseModel):
    """Quality assessment of generated reasoning."""
    overall_score: float = Field(ge=0.0, le=1.0, description="Weighted quality score")
    
    # Structural checks
    has_valid_format: bool = Field(default=False)
    has_node_identification: bool = Field(default=False)
    has_pattern_matching: bool = Field(default=False)
    has_condition_evaluation: bool = Field(default=False)
    has_rule_application: bool = Field(default=False)
    has_decision_section: bool = Field(default=False)
    reasoning_length: int = Field(default=0)
    
    # Decision validation
    extracted_target_id: Optional[int] = None
    extracted_rule: Optional[str] = None
    extracted_direction: Optional[str] = None
    decision_matches_ground_truth: bool = Field(default=False)
    
    # Reference validation
    rule_name_valid: bool = Field(default=False)
    node_ids_valid: bool = Field(default=True)
    
    # Issues list
    issues: List[str] = Field(default_factory=list)


class TraceStep(BaseModel):
    """Schema for a single optimization step."""
    rule: str
    type: str  # forward/backward
    path: List[int]
    target_id: Optional[int] = None
    local_before: Optional[str] = None
    local_after: Optional[str] = None
    whole_before: Optional[str] = None
    whole_before_ids: Optional[str] = None
    whole_after: Optional[str] = None
    whole_after_ids: Optional[str] = None

class OptimizationTrace(BaseModel):
    """Schema for a complete optimization sequence."""
    id: Optional[str] = Field(None, description="Unique identifier for the trace")
    original_expression: str
    expression: str
    vector_width: int
    starting_index: int
    starting_ruleset_id: int
    applied_sequence: List[int]
    trace: List[TraceStep]

class TrainingExampleMetadata(BaseModel):
    """Metadata for a generated training example."""
    vector_width: int
    path: List[int]
    provider: str
    model: str
    rule_type: Optional[str] = None

class TrainingExampleOutput(BaseModel):
    """The target output for training."""
    reasoning: str
    prediction: Dict[str, Any]

class TrainingExample(BaseModel):
    """Complete schema for a dataset entry."""
    input: str
    output: TrainingExampleOutput
    metadata: TrainingExampleMetadata
    quality: Optional[QualityMetrics] = None

class Checkpoint(BaseModel):
    """Schema for tracking progress."""
    processed_trace_ids: List[str] = []
    last_updated: str
