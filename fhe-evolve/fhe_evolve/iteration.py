"""
Single iteration logic for FHE-Evolve.

Always generates full expressions (no diff-based evolution).
Validates expressions before evaluation using the validation pipeline.
"""

import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from fhe_evolve.config import Config
from fhe_evolve.database import Program, ProgramDatabase
from fhe_evolve.evaluator import Evaluator
from fhe_evolve.expression_validator import ValidateExpressionFn, default_validate_expression
from fhe_evolve.llm.ensemble import LLMEnsemble
from fhe_evolve.prompt.sampler import PromptSampler
from fhe_evolve.utils.code_utils import parse_full_expression

logger = logging.getLogger(__name__)


@dataclass
class Result:
    """Resulting program and metrics from an iteration of FHE-Evolve"""

    child_program: Optional["Program"] = None
    parent: Optional["Program"] = None
    child_metrics: Optional[Dict[str, float]] = None
    iteration_time: float = 0.0
    prompt: Optional[Dict[str, str]] = None
    llm_response: Optional[str] = None
    artifacts: Optional[Dict[str, Any]] = None
    iteration: int = 0


async def run_iteration_with_shared_db(
    iteration: int,
    config: Config,
    database: ProgramDatabase,
    evaluator: Evaluator,
    llm_ensemble: LLMEnsemble,
    prompt_sampler: PromptSampler,
    validate_expression: Optional[ValidateExpressionFn] = None,
):
    """Run a single iteration using shared memory database.

    Always generates a full expression (no diff patches).
    Validates expression before evaluation.
    """
    if validate_expression is None:
        validate_expression = default_validate_expression

    try:
        logger.info(
            "Iteration start | iteration=%d current_island=%d programs=%d",
            iteration,
            database.current_island,
            len(database.programs),
        )
        # Sample parent and inspirations from database
        parent, inspirations = database.sample(
            num_inspirations=config.prompt.num_top_programs
        )
        logger.debug(
            "Iteration sampled parent | iteration=%d parent_id=%s inspirations=%d",
            iteration,
            parent.id,
            len(inspirations),
        )

        # Get artifacts for the parent program if available
        parent_artifacts = database.get_artifacts(parent.id)

        # Get island-specific top programs for prompt context
        parent_island = parent.metadata.get("island", database.current_island)
        island_top_programs = database.get_top_programs(5, island_idx=parent_island)
        island_previous_programs = database.get_top_programs(3, island_idx=parent_island)

        # Build prompt (always full-expression mode)
        prompt = prompt_sampler.build_prompt(
            current_program=parent.code,
            parent_program=parent.code,
            program_metrics=parent.metrics,
            previous_programs=[p.to_dict() for p in island_previous_programs],
            top_programs=[p.to_dict() for p in island_top_programs],
            inspirations=[p.to_dict() for p in inspirations],
            language=config.language,
            evolution_round=iteration,
            program_artifacts=parent_artifacts if parent_artifacts else None,
            feature_dimensions=database.config.feature_dimensions,
        )
        logger.debug(
            "Iteration prompt built | iteration=%d system_chars=%d user_chars=%d",
            iteration,
            len(prompt.get("system", "")),
            len(prompt.get("user", "")),
        )

        result = Result(parent=parent)
        iteration_start = time.time()

        # Generate new expression
        llm_seed = (
            int(config.random_seed) + int(iteration)
            if config.random_seed is not None
            else None
        )
        llm_response = await llm_ensemble.generate_with_context(
            system_message=prompt["system"],
            messages=[{"role": "user", "content": prompt["user"]}],
            seed=llm_seed,
        )
        logger.info(
            "Iteration LLM response received | iteration=%d response_chars=%d",
            iteration,
            len(llm_response) if llm_response else 0,
        )

        # Parse full expression from LLM response
        new_expression = parse_full_expression(llm_response, config.language)

        if not new_expression:
            logger.warning(
                f"Iteration {iteration + 1}: No valid expression found in response"
            )
            return None

        # Validate expression before evaluation
        is_valid, error_msg = validate_expression(new_expression)
        if not is_valid:
            logger.warning(
                f"Iteration {iteration + 1}: Expression validation failed: {error_msg}"
            )
            return None

        # Check expression length
        if len(new_expression) > config.max_expression_length:
            logger.warning(
                f"Iteration {iteration + 1}: Expression exceeds maximum length "
                f"({len(new_expression)} > {config.max_expression_length})"
            )
            return None

        # Evaluate the child expression
        child_id = str(uuid.uuid4())
        result.child_metrics = await evaluator.evaluate_program(new_expression, child_id)
        logger.info(
            "Iteration evaluation complete | iteration=%d child_id=%s metrics_count=%d",
            iteration,
            child_id,
            len(result.child_metrics) if result.child_metrics else 0,
        )

        # Handle artifacts if they exist
        artifacts = evaluator.get_pending_artifacts(child_id)

        # Create child program
        result.child_program = Program(
            id=child_id,
            code=new_expression,
            language=config.language,
            parent_id=parent.id,
            generation=parent.generation + 1,
            metrics=result.child_metrics,
            iteration_found=iteration,
            metadata={
                "changes": "Full expression generation",
                "parent_metrics": parent.metrics,
            },
            prompts=(
                {
                    "full_expression_user": {
                        "system": prompt["system"],
                        "user": prompt["user"],
                        "responses": [llm_response] if llm_response is not None else [],
                    }
                }
                if database.config.log_prompts
                else None
            ),
        )

        result.prompt = prompt
        result.llm_response = llm_response
        result.artifacts = artifacts
        result.iteration_time = time.time() - iteration_start
        result.iteration = iteration
        logger.info(
            "Iteration complete | iteration=%d parent_id=%s child_id=%s elapsed=%.2fs",
            iteration,
            parent.id,
            child_id,
            result.iteration_time,
        )

        return result

    except Exception as e:
        logger.exception(f"Error in iteration {iteration}: {e}")
        return None
