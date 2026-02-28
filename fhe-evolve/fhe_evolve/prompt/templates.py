"""
Prompt templates for FHE-Evolve.

- DIFF_USER_TEMPLATE removed (full expression only).
- Templates oriented toward veclang/FHE expression evolution.
"""

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

logger = logging.getLogger(__name__)

# Base system message template for expression evolution
BASE_SYSTEM_TEMPLATE = """You are an expert in Fully Homomorphic Encryption (FHE) expression optimization.
Your task is to iteratively improve veclang expressions to maximize the FITNESS SCORE
while exploring diverse solutions across feature dimensions.
The system maintains a collection of diverse expressions - both high fitness AND diversity are valuable.
Focus on optimizing ciphertext operations, minimizing noise growth, and maximizing throughput.
"""

BASE_EVALUATOR_SYSTEM_TEMPLATE = """You are an expert FHE expression reviewer.
Your job is to evaluate the provided expression systematically."""

# User message template for full expression rewrite (the only mode)
FULL_REWRITE_USER_TEMPLATE = """# Current Expression Information
- Current performance metrics: {metrics}
- Areas identified for improvement: {improvement_areas}

{artifacts}

# Expression Evolution History
{evolution_history}

# Current Expression
```{language}
{current_program}
```

# Task
Rewrite the expression to improve its performance on the specified metrics.
Provide the complete new expression.

IMPORTANT: The rewritten expression must be semantically equivalent
(same inputs and outputs) but with improved performance characteristics.

```{language}
# Your rewritten expression here
```
"""

# Template for formatting evolution history
EVOLUTION_HISTORY_TEMPLATE = """## Previous Attempts

{previous_attempts}

## Top Performing Expressions

{top_programs}

{inspirations_section}
"""

# Template for formatting a previous attempt
PREVIOUS_ATTEMPT_TEMPLATE = """### Attempt {attempt_number}
- Changes: {changes}
- Performance: {performance}
- Outcome: {outcome}
"""

# Template for formatting a top program
TOP_PROGRAM_TEMPLATE = """### Expression {program_number} (Score: {score})
```{language}
{program_snippet}
```
Key features: {key_features}
"""

# Template for formatting inspirations section
INSPIRATIONS_SECTION_TEMPLATE = """## Inspiration Expressions

These expressions represent diverse approaches that may inspire new ideas:

{inspiration_programs}
"""

# Template for formatting an individual inspiration program
INSPIRATION_PROGRAM_TEMPLATE = """### Inspiration {program_number} (Score: {score}, Type: {program_type})
```{language}
{program_snippet}
```
Unique approach: {unique_features}
"""

# Template for evaluating an expression via an LLM
EVALUATION_TEMPLATE = """Evaluate the following FHE expression on a scale of 0.0 to 1.0 for the following metrics:
1. Efficiency: How efficient is the expression in terms of multiplicative depth and operations?
2. Noise budget: How well does the expression manage noise growth?
3. Correctness: Does the expression maintain semantic equivalence?

For each metric, provide a score between 0.0 and 1.0, where 1.0 is best.

Expression to evaluate:
```{language}
{current_program}
```

Return your evaluation as a JSON object with the following format:
{{
    "efficiency": [score],
    "noise_budget": [score],
    "correctness": [score],
    "reasoning": "[brief explanation of scores]"
}}
"""

# Default templates dictionary (no diff template)
DEFAULT_TEMPLATES = {
    "system_message": BASE_SYSTEM_TEMPLATE,
    "evaluator_system_message": BASE_EVALUATOR_SYSTEM_TEMPLATE,
    "full_rewrite_user": FULL_REWRITE_USER_TEMPLATE,
    "evolution_history": EVOLUTION_HISTORY_TEMPLATE,
    "previous_attempt": PREVIOUS_ATTEMPT_TEMPLATE,
    "top_program": TOP_PROGRAM_TEMPLATE,
    "inspirations_section": INSPIRATIONS_SECTION_TEMPLATE,
    "inspiration_program": INSPIRATION_PROGRAM_TEMPLATE,
    "evaluation": EVALUATION_TEMPLATE,
}


class TemplateManager:
    """Manages templates with cascading override support"""

    def __init__(self, custom_template_dir: Optional[str] = None):
        self.default_dir = Path(__file__).parent.parent / "prompts" / "defaults"
        self.custom_dir = Path(custom_template_dir) if custom_template_dir else None

        self.templates = {}
        self.fragments = {}

        # 1. Load defaults
        self._load_from_directory(self.default_dir)

        # 2. Override with custom templates (if provided)
        if self.custom_dir:
            if self.custom_dir.exists():
                self._load_from_directory(self.custom_dir)
            else:
                logger.warning("Custom template directory does not exist, using default prompt.")

    def _load_from_directory(self, directory: Path) -> None:
        """Load all templates and fragments from a directory"""
        if not directory.exists():
            return

        for txt_file in directory.glob("*.txt"):
            template_name = txt_file.stem
            with open(txt_file, "r") as f:
                self.templates[template_name] = f.read()

        fragments_file = directory / "fragments.json"
        if fragments_file.exists():
            with open(fragments_file, "r") as f:
                loaded_fragments = json.load(f)
                self.fragments.update(loaded_fragments)

    def get_template(self, name: str) -> str:
        """Get a template by name"""
        if name not in self.templates:
            raise ValueError(f"Template '{name}' not found")
        return self.templates[name]

    def get_fragment(self, name: str, **kwargs) -> str:
        """Get and format a fragment"""
        if name not in self.fragments:
            return f"[Missing fragment: {name}]"
        try:
            return self.fragments[name].format(**kwargs)
        except KeyError as e:
            return f"[Fragment formatting error: {e}]"

    def add_template(self, template_name: str, template: str) -> None:
        """Add or update a template"""
        self.templates[template_name] = template

    def add_fragment(self, fragment_name: str, fragment: str) -> None:
        """Add or update a fragment"""
        self.fragments[fragment_name] = fragment
