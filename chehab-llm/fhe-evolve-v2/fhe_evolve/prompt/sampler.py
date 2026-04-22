"""
Prompt sampling for FHE-Evolve.

- Always full-expression generation (no diffs).
- Simplified template selection (always full_rewrite_user).
"""

import logging
import random
from typing import Any, Dict, List, Optional, Union

from fhe_evolve.config import PromptConfig
from fhe_evolve.prompt.templates import TemplateManager
from fhe_evolve.utils.code_utils import max_min_structural_selection
from fhe_evolve.utils.metrics_utils import (
    get_fitness_score,
    format_feature_coordinates,
)

logger = logging.getLogger(__name__)


def format_applicable_patterns(matches) -> str:
    """Render a list of :class:`PatternMatch` objects as a prompt section.

    Placed at module scope (not on PromptSampler) so the process-parallel
    worker can call it without instantiating the sampler. Returns an empty
    string when ``matches`` is empty so callers can pass the output to
    ``build_prompt(applicable_patterns=...)`` unconditionally.
    """
    if not matches:
        return ""
    lines = ["## Applicable patterns (from cross-benchmark memory)"]
    for match in matches:
        pat = match.pattern
        header = f"### Pattern: `{pat.pattern_name}` (relevance={match.score:.2f})"
        lines.append("")
        lines.append(header)
        if pat.description:
            lines.append(pat.description.strip())
        if pat.applies_when:
            lines.append(f"- Applies when: {pat.applies_when.strip()}")
        if pat.does_not_apply_when:
            lines.append(f"- Does NOT apply when: {pat.does_not_apply_when.strip()}")
        if pat.optimal_structure_template:
            lines.append("")
            lines.append("Optimal structure template:")
            lines.append("```veclang")
            lines.append(pat.optimal_structure_template.strip())
            lines.append("```")
        if pat.example_benchmark:
            example_line = f"- Reference: {pat.example_benchmark}"
            if pat.example_score is not None:
                example_line += f" (score={pat.example_score:.2f})"
            lines.append(example_line)
    return "\n".join(lines).strip()


class PromptSampler:
    """Generates prompts for expression evolution"""

    def __init__(self, config: PromptConfig):
        self.config = config
        self.template_manager = TemplateManager(custom_template_dir=config.template_dir)
        self.system_template_override = None
        self.user_template_override = None

        if not hasattr(logger, "_prompt_sampler_logged"):
            logger.info("Initialized prompt sampler")
            logger._prompt_sampler_logged = True

    def set_templates(
        self, system_template: Optional[str] = None, user_template: Optional[str] = None
    ) -> None:
        self.system_template_override = system_template
        self.user_template_override = user_template
        logger.info(f"Set custom templates: system={system_template}, user={user_template}")

    def build_prompt(
        self,
        current_program: str = "",
        parent_program: str = "",
        program_metrics: Dict[str, float] = {},
        previous_programs: List[Dict[str, Any]] = [],
        top_programs: List[Dict[str, Any]] = [],
        inspirations: List[Dict[str, Any]] = [],
        language: str = "veclang",
        evolution_round: int = 0,
        template_key: Optional[str] = None,
        program_artifacts: Optional[Dict[str, Union[str, bytes]]] = None,
        feature_dimensions: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> Dict[str, str]:
        """
        Build a prompt for the LLM (always full-expression mode).
        """
        # Template selection (no diff option)
        if template_key:
            user_template_key = template_key
        elif self.user_template_override:
            user_template_key = self.user_template_override
        else:
            user_template_key = "full_rewrite_user"

        user_template = self.template_manager.get_template(user_template_key)

        # System message
        if self.system_template_override:
            system_message = self.template_manager.get_template(self.system_template_override)
        else:
            system_message = self.config.system_message
            if system_message in self.template_manager.templates:
                system_message = self.template_manager.get_template(system_message)

        # Format metrics
        metrics_str = self._format_metrics(program_metrics)

        improvement_areas = self._identify_improvement_areas(
            current_program, parent_program, program_metrics, previous_programs, feature_dimensions
        )

        evolution_history = self._format_evolution_history(
            previous_programs, top_programs, inspirations, language, feature_dimensions
        )

        artifacts_section = ""
        if self.config.include_artifacts and program_artifacts:
            artifacts_section = self._render_artifacts(program_artifacts)

        if self.config.use_template_stochasticity:
            user_template = self._apply_template_variations(user_template)

        feature_dimensions = feature_dimensions or []
        fitness_score = get_fitness_score(program_metrics, feature_dimensions)
        feature_coords = format_feature_coordinates(program_metrics, feature_dimensions)
        mode_context = str(kwargs.pop("mode_context", ""))
        guidance_section = str(kwargs.pop("guidance_section", ""))

        # Adaptive enhancements: evaluation feedback + meta-guidance hints
        evaluation_feedback = str(kwargs.pop("evaluation_feedback", ""))
        meta_hints = str(kwargs.pop("meta_hints", ""))

        # Phase 3: pattern-memory-driven hints. ``applicable_patterns`` is a
        # pre-rendered string produced by the main loop via
        # :func:`format_applicable_patterns` (no-op when memory is disabled or
        # no matches). We attach it to the guidance section so it sits next to
        # other strategy hints rather than in the evolution history.
        applicable_patterns = str(kwargs.pop("applicable_patterns", ""))

        if evaluation_feedback:
            improvement_areas += f"\n- EVALUATION FEEDBACK: {evaluation_feedback}"

        if meta_hints:
            guidance_section = (guidance_section + "\n" + meta_hints).strip() if guidance_section else meta_hints

        if applicable_patterns:
            guidance_section = (
                (guidance_section + "\n\n" + applicable_patterns).strip()
                if guidance_section else applicable_patterns
            )

        user_message = user_template.format(
            metrics=metrics_str,
            mode_context=mode_context,
            fitness_score=f"{fitness_score:.4f}",
            feature_coords=feature_coords,
            feature_dimensions=", ".join(feature_dimensions) if feature_dimensions else "None",
            improvement_areas=improvement_areas,
            evolution_history=evolution_history,
            current_program=current_program,
            language=language,
            artifacts=artifacts_section,
            guidance_section=guidance_section,
            **kwargs,
        )

        return {"system": system_message, "user": user_message}

    def _format_metrics(self, metrics: Dict[str, float]) -> str:
        formatted_parts = []
        for name, value in metrics.items():
            if isinstance(value, (int, float)):
                try:
                    formatted_parts.append(f"- {name}: {value:.4f}")
                except (ValueError, TypeError):
                    formatted_parts.append(f"- {name}: {value}")
            else:
                formatted_parts.append(f"- {name}: {value}")
        return "\n".join(formatted_parts)

    def _identify_improvement_areas(
        self,
        current_program: str,
        parent_program: str,
        metrics: Dict[str, float],
        previous_programs: List[Dict[str, Any]],
        feature_dimensions: Optional[List[str]] = None,
    ) -> str:
        improvement_areas = []
        feature_dimensions = feature_dimensions or []

        current_fitness = get_fitness_score(metrics, feature_dimensions)

        if previous_programs:
            prev_metrics = previous_programs[-1].get("metrics", {})
            prev_fitness = get_fitness_score(prev_metrics, feature_dimensions)

            if current_fitness > prev_fitness:
                msg = self.template_manager.get_fragment(
                    "fitness_improved", prev=prev_fitness, current=current_fitness
                )
                improvement_areas.append(msg)
            elif current_fitness < prev_fitness:
                msg = self.template_manager.get_fragment(
                    "fitness_declined", prev=prev_fitness, current=current_fitness
                )
                improvement_areas.append(msg)
            elif abs(current_fitness - prev_fitness) < 1e-6:
                msg = self.template_manager.get_fragment("fitness_stable", current=current_fitness)
                improvement_areas.append(msg)

        if feature_dimensions:
            feature_coords = format_feature_coordinates(metrics, feature_dimensions)
            if feature_coords == "":
                msg = self.template_manager.get_fragment("no_feature_coordinates")
            else:
                msg = self.template_manager.get_fragment("exploring_region", features=feature_coords)
            improvement_areas.append(msg)

        threshold = self.config.suggest_simplification_after_chars or self.config.code_length_threshold
        if threshold and len(current_program) > threshold:
            msg = self.template_manager.get_fragment("code_too_long", threshold=threshold)
            improvement_areas.append(msg)

        # Warn about large expressions that are hard to rewrite correctly
        if len(current_program) > 5000:
            improvement_areas.append(
                f"LARGE EXPRESSION ({len(current_program)} chars). Do NOT rewrite from scratch. "
                f"Copy the full expression and make ONE small surgical edit to a specific sub-tree. "
                f"The Vec must keep exactly the same number of lanes."
            )

        if not improvement_areas:
            improvement_areas.append(self.template_manager.get_fragment("no_specific_guidance"))

        return "\n".join(f"- {area}" for area in improvement_areas)

    def _format_evolution_history(
        self,
        previous_programs: List[Dict[str, Any]],
        top_programs: List[Dict[str, Any]],
        inspirations: List[Dict[str, Any]],
        language: str,
        feature_dimensions: Optional[List[str]] = None,
    ) -> str:
        history_template = self.template_manager.get_template("evolution_history")
        previous_attempt_template = self.template_manager.get_template("previous_attempt")
        top_program_template = self.template_manager.get_template("top_program")

        # Previous attempts (most recent first)
        previous_attempts_str = ""
        selected_previous = previous_programs[-min(3, len(previous_programs)):]
        for i, program in enumerate(reversed(selected_previous)):
            attempt_number = len(previous_programs) - i
            changes = (
                program.get("changes_description")
                or program.get("metadata", {}).get(
                    "changes", self.template_manager.get_fragment("attempt_unknown_changes")
                )
            )

            performance_parts = []
            for name, value in program.get("metrics", {}).items():
                if isinstance(value, (int, float)):
                    try:
                        performance_parts.append(f"{name}: {value:.4f}")
                    except (ValueError, TypeError):
                        performance_parts.append(f"{name}: {value}")
                else:
                    performance_parts.append(f"{name}: {value}")
            performance_str = ", ".join(performance_parts)

            parent_metrics = program.get("metadata", {}).get("parent_metrics", {})
            outcome = self.template_manager.get_fragment("attempt_mixed_metrics")

            program_metrics = program.get("metrics", {})
            improved_flags = []
            regressed_flags = []
            for m in program_metrics:
                pv = program_metrics.get(m, 0)
                pp = parent_metrics.get(m, 0)
                if isinstance(pv, (int, float)) and isinstance(pp, (int, float)):
                    improved_flags.append(pv > pp)
                    regressed_flags.append(pv < pp)

            if improved_flags and all(improved_flags):
                outcome = self.template_manager.get_fragment("attempt_all_metrics_improved")
            elif regressed_flags and all(regressed_flags):
                outcome = self.template_manager.get_fragment("attempt_all_metrics_regressed")

            previous_attempts_str += (
                previous_attempt_template.format(
                    attempt_number=attempt_number,
                    changes=changes,
                    performance=performance_str,
                    outcome=outcome,
                ) + "\n\n"
            )

        # Top programs (always full expression code, never changes_description)
        top_programs_str = ""
        selected_top = top_programs[:min(self.config.num_top_programs, len(top_programs))]
        for i, program in enumerate(selected_top):
            program_code = program.get("code", "")
            score = get_fitness_score(program.get("metrics", {}), feature_dimensions or [])
            key_features = program.get("key_features", [])
            if not key_features:
                key_features = []
                metrics = program.get("metrics", {})
                # Only show numeric metrics as key features; skip error strings
                for name, value in metrics.items():
                    if not isinstance(value, (int, float)):
                        continue
                    try:
                        key_features.append(f"{name}={value:.4f}")
                    except (ValueError, TypeError):
                        key_features.append(f"{name}={value}")
                # Prepend correctness status if present
                correctness = metrics.get("correctness", None)
                error = metrics.get("error", None)
                if correctness == 1.0:
                    key_features.insert(0, "CORRECT")
                elif error:
                    key_features.insert(0, f"INCORRECT ({error})")
            key_features_str = ", ".join(key_features)

            top_programs_str += (
                top_program_template.format(
                    program_number=i + 1,
                    score=f"{score:.4f}",
                    language=language,
                    program_snippet=program_code,
                    key_features=key_features_str,
                ) + "\n\n"
            )

        # Diverse programs — picked for STRUCTURAL diversity vs the top programs,
        # not randomly. This attacks the prompt-level confirmation bias: with random
        # sampling, if the archive is basin-concentrated, the "diverse" section just
        # shows more basin members and reinforces the LLM's anchor on the current
        # local optimum. Max-min op-count distance forces examples with genuinely
        # different operation distributions into the prompt.
        diverse_programs_str = ""
        if self.config.num_diverse_programs > 0 and len(top_programs) > self.config.num_top_programs:
            remaining_programs = top_programs[self.config.num_top_programs:]
            num_diverse = min(self.config.num_diverse_programs, len(remaining_programs))
            if num_diverse > 0:
                diverse_programs = self._select_diverse_programs(
                    remaining_programs,
                    top_programs[: self.config.num_top_programs],
                    num_diverse,
                )
                diverse_programs_str += "\n\n## " + self.template_manager.get_fragment("diverse_programs_title") + "\n\n"
                for i, program in enumerate(diverse_programs):
                    program_code = program.get("code", "")
                    score = get_fitness_score(program.get("metrics", {}), feature_dimensions or [])
                    key_features = program.get("key_features", [])
                    if not key_features:
                        key_features = [
                            self.template_manager.get_fragment("diverse_program_metrics_prefix") + f" {name}"
                            for name in list(program.get("metrics", {}).keys())[:2]
                        ]
                    key_features_str = ", ".join(key_features)
                    diverse_programs_str += (
                        top_program_template.format(
                            program_number=f"D{i + 1}",
                            score=f"{score:.4f}",
                            language=language,
                            program_snippet=program_code,
                            key_features=key_features_str,
                        ) + "\n\n"
                    )

        combined_programs_str = top_programs_str + diverse_programs_str

        inspirations_section_str = self._format_inspirations_section(
            inspirations, language, feature_dimensions
        )

        return history_template.format(
            previous_attempts=previous_attempts_str.strip(),
            top_programs=combined_programs_str.strip(),
            inspirations_section=inspirations_section_str,
        )

    def _select_diverse_programs(
        self,
        pool: List[Dict[str, Any]],
        anchors: List[Dict[str, Any]],
        n: int,
    ) -> List[Dict[str, Any]]:
        """Pick ``n`` diverse programs from ``pool`` (sub-elite programs) that are
        structurally distant from ``anchors`` (the top programs already shown).

        Falls back to random sampling whenever ``pool`` has no usable
        operation_counts signatures — keeps legacy callers and tests working.

        The selection is controlled by the config flag
        ``DatabaseConfig.inspiration_selection_mode`` if present on the prompt
        sampler's environment, but the prompt sampler does not hold a database
        config directly; we always attempt structural selection here and degrade
        to random on missing data. This is safe because the database-side
        selection already respects the config flag for the primary inspiration
        channel.
        """
        if n <= 0 or not pool:
            return []

        candidates = [
            (idx, prog.get("metrics", {}) if isinstance(prog, dict) else {})
            for idx, prog in enumerate(pool)
        ]

        has_signature = any(
            isinstance(m.get("operation_counts"), dict) and m.get("operation_counts")
            for _, m in candidates
        )

        if not has_signature:
            # Legacy / insufficient-metrics path: random fallback matches v1 behaviour.
            return random.sample(pool, min(n, len(pool)))

        anchor_metrics = [
            a.get("metrics", {}) for a in anchors if isinstance(a, dict) and a.get("metrics")
        ]

        chosen_indices = max_min_structural_selection(
            candidates, n=n, anchors=anchor_metrics
        )
        return [pool[i] for i in chosen_indices]

    def _format_inspirations_section(
        self,
        inspirations: List[Dict[str, Any]],
        language: str,
        feature_dimensions: Optional[List[str]] = None,
    ) -> str:
        if not inspirations:
            return ""

        inspirations_section_template = self.template_manager.get_template("inspirations_section")
        inspiration_program_template = self.template_manager.get_template("inspiration_program")

        inspiration_programs_str = ""
        for i, program in enumerate(inspirations):
            program_code = program.get("code", "")
            score = get_fitness_score(program.get("metrics", {}), feature_dimensions or [])
            program_type = self._determine_program_type(program, feature_dimensions or [])
            unique_features = self._extract_unique_features(program)

            inspiration_programs_str += (
                inspiration_program_template.format(
                    program_number=i + 1,
                    score=f"{score:.4f}",
                    program_type=program_type,
                    language=language,
                    program_snippet=program_code,
                    unique_features=unique_features,
                ) + "\n\n"
            )

        return inspirations_section_template.format(
            inspiration_programs=inspiration_programs_str.strip()
        )

    def _determine_program_type(
        self, program: Dict[str, Any], feature_dimensions: Optional[List[str]] = None
    ) -> str:
        metadata = program.get("metadata", {})
        score = get_fitness_score(program.get("metrics", {}), feature_dimensions or [])

        if metadata.get("diverse", False):
            return self.template_manager.get_fragment("inspiration_type_diverse")
        if metadata.get("migrant", False):
            return self.template_manager.get_fragment("inspiration_type_migrant")
        if metadata.get("random", False):
            return self.template_manager.get_fragment("inspiration_type_random")
        if score >= 0.8:
            return self.template_manager.get_fragment("inspiration_type_score_high_performer")
        elif score >= 0.6:
            return self.template_manager.get_fragment("inspiration_type_score_alternative")
        elif score >= 0.4:
            return self.template_manager.get_fragment("inspiration_type_score_experimental")
        else:
            return self.template_manager.get_fragment("inspiration_type_score_exploratory")

    def _extract_unique_features(self, program: Dict[str, Any]) -> str:
        features = []

        metadata = program.get("metadata", {})
        if "changes" in metadata:
            changes = metadata["changes"]
            if (
                isinstance(changes, str)
                and self.config.include_changes_under_chars
                and len(changes) < self.config.include_changes_under_chars
            ):
                features.append(
                    self.template_manager.get_fragment("inspiration_changes_prefix", changes=changes)
                )

        metrics = program.get("metrics", {})
        for metric_name, value in metrics.items():
            if isinstance(value, (int, float)):
                if value >= 0.9:
                    features.append(
                        self.template_manager.get_fragment(
                            "inspiration_metrics_excellent", metric_name=metric_name, value=value
                        )
                    )
                elif value <= 0.3:
                    features.append(
                        self.template_manager.get_fragment(
                            "inspiration_metrics_alternative", metric_name=metric_name
                        )
                    )

        code = program.get("code", "")
        if code:
            code_lower = code.lower()
            if "rotate" in code_lower:
                features.append("Uses rotation operations")
            if "add" in code_lower and "mul" in code_lower:
                features.append("Mixed arithmetic operations")
            if (
                self.config.concise_implementation_max_lines
                and len(code.split("\n")) <= self.config.concise_implementation_max_lines
            ):
                features.append(self.template_manager.get_fragment("inspiration_code_with_concise_line"))
            elif (
                self.config.comprehensive_implementation_min_lines
                and len(code.split("\n")) >= self.config.comprehensive_implementation_min_lines
            ):
                features.append(self.template_manager.get_fragment("inspiration_code_with_comprehensive_line"))

        if not features:
            program_type = self._determine_program_type(program)
            features.append(
                self.template_manager.get_fragment(
                    "inspiration_no_features_postfix", program_type=program_type
                )
            )

        feature_limit = self.config.num_top_programs
        return ", ".join(features[:feature_limit])

    def build_break_basin_prompt(
        self,
        donor_code: str,
        donor_metrics: Dict[str, float],
        diagnosis: Dict[str, Any],
        stagnation_threshold: int,
        language: str = "veclang",
    ) -> Dict[str, str]:
        """Build a break-basin mutation prompt (Phase 2).

        The break-basin prompt deliberately HIDES the parent expression to
        attack the cognitive anchoring that keeps the LLM producing cousins of
        the current basin. Instead, it shows:

        - A metrics-only ``diagnosis`` produced by the stagnation diagnosis
          engine (``diagnosis`` dict keys: ``diagnosis``, ``target_op_shift``,
          ``forbidden_patterns``, ``suggested_structure``).
        - A ``donor_code`` program taken from a structurally distant region of
          the archive (NOT the parent). It serves as a shape hint, not a
          template to copy.

        The system message is the standard one (so tool-calling and format
        conventions carry over); only the user message is break-basin specific.
        """
        # System message (same as regular mutation; keeps eval/tool conventions)
        if self.system_template_override:
            system_message = self.template_manager.get_template(self.system_template_override)
        else:
            system_message = self.config.system_message
            if system_message in self.template_manager.templates:
                system_message = self.template_manager.get_template(system_message)

        diagnosis = diagnosis or {}
        diagnosis_text = (diagnosis.get("diagnosis") or "").strip()
        if not diagnosis_text:
            diagnosis_text = (
                "(No structural diagnosis available — treat the donor as a "
                "hint toward a genuinely different op-count signature.)"
            )

        op_shift = diagnosis.get("target_op_shift") or {}
        if op_shift:
            shift_lines = [
                f"- {op}: {delta:+d}" for op, delta in op_shift.items()
            ]
            target_op_shift_text = "\n".join(shift_lines)
        else:
            target_op_shift_text = "- (no specific op-count shift prescribed)"

        forbidden = diagnosis.get("forbidden_patterns") or []
        if forbidden:
            forbidden_text = "\n".join(f"- {p}" for p in forbidden)
        else:
            forbidden_text = "- (no forbidden patterns specified)"

        suggested_structure = (diagnosis.get("suggested_structure") or "").strip()
        if not suggested_structure:
            suggested_structure = (
                "(Open — aim for a structurally different class than the current basin.)"
            )

        donor_metrics_str = self._format_metrics(donor_metrics or {})

        template = self.template_manager.get_template("break_basin_user")
        user_message = template.format(
            language=language,
            stagnation_threshold=stagnation_threshold,
            diagnosis_text=diagnosis_text,
            target_op_shift=target_op_shift_text,
            forbidden_patterns=forbidden_text,
            suggested_structure=suggested_structure,
            donor_program=donor_code,
            donor_metrics=donor_metrics_str,
        )

        return {"system": system_message, "user": user_message}

    def build_crossover_prompt(
        self,
        parent1_code: str,
        parent2_code: str,
        parent1_metrics: Dict[str, float],
        parent2_metrics: Dict[str, float],
        language: str = "veclang",
        feature_dimensions: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> Dict[str, str]:
        """
        Build a crossover mutation prompt (ShinkaEvolve-inspired).
        Shows two parents and asks the LLM to combine the best structural ideas.
        """
        # System message (same as regular mutation)
        if self.system_template_override:
            system_message = self.template_manager.get_template(self.system_template_override)
        else:
            system_message = self.config.system_message
            if system_message in self.template_manager.templates:
                system_message = self.template_manager.get_template(system_message)

        feature_dimensions = feature_dimensions or []
        score1 = get_fitness_score(parent1_metrics, feature_dimensions)
        score2 = get_fitness_score(parent2_metrics, feature_dimensions)
        metrics1_str = self._format_metrics(parent1_metrics)
        metrics2_str = self._format_metrics(parent2_metrics)

        eval_feedback = kwargs.pop("evaluation_feedback", "")
        meta_hints = kwargs.pop("meta_hints", "")

        user_message = (
            f"You are performing CROSSOVER mutation: combine the best structural ideas from two parent expressions.\n\n"
            f"## Parent 1 (fitness: {score1:.4f})\n"
            f"Metrics:\n{metrics1_str}\n\n"
            f"```{language}\n{parent1_code}\n```\n\n"
            f"## Parent 2 (fitness: {score2:.4f})\n"
            f"Metrics:\n{metrics2_str}\n\n"
            f"```{language}\n{parent2_code}\n```\n\n"
            f"## Instructions\n"
            f"Create a NEW expression that combines the best structural optimizations from both parents.\n"
            f"Two objectives (both minimised): multiplicative depth and weighted execution cost.\n"
            f"- If Parent 1 has lower mul_depth, keep that structure.\n"
            f"- If Parent 2 has lower weighted cost, incorporate that pattern.\n"
            f"- The result MUST be semantically equivalent to BOTH parents (they compute the same function).\n"
            f"- Do NOT simply copy one parent. Actually merge structural improvements.\n"
        )

        if eval_feedback:
            user_message += f"\n## Evaluation Feedback\n{eval_feedback}\n"

        if meta_hints:
            user_message += f"\n## Strategy Hints\n{meta_hints}\n"

        user_message += (
            f"\nOutput only the rewritten {language} expression.\n"
            f"Do not include explanations or prose.\n"
        )

        return {"system": system_message, "user": user_message}

    def build_retry_prompt(
        self,
        original_prompt: Dict[str, str],
        error_message: str,
        failed_code: str,
        language: str = "veclang",
    ) -> Dict[str, str]:
        """
        Build a retry prompt with error feedback (ShinkaEvolve Idea 3 / Reflexion).
        Used when the LLM's output fails parse or type-check.
        """
        retry_user = (
            f"{original_prompt['user']}\n\n"
            f"---\n"
            f"## CORRECTION NEEDED\n"
            f"Your previous attempt failed with this error:\n"
            f"```\n{error_message}\n```\n\n"
            f"Your previous (broken) output was:\n"
            f"```{language}\n{failed_code}\n```\n\n"
            f"Fix the error and output a corrected {language} expression.\n"
            f"Pay close attention to the error message above.\n"
        )

        return {"system": original_prompt["system"], "user": retry_user}

    def _apply_template_variations(self, template: str) -> str:
        result = template
        for key, variations in self.config.template_variations.items():
            if variations and f"{{{key}}}" in result:
                chosen_variation = random.choice(variations)
                result = result.replace(f"{{{key}}}", chosen_variation)
        return result

    def _render_artifacts(self, artifacts: Dict[str, Union[str, bytes]]) -> str:
        if not artifacts:
            return ""
        sections = []
        for key, value in artifacts.items():
            content = self._safe_decode_artifact(value)
            if len(content) > self.config.max_artifact_bytes:
                content = content[:self.config.max_artifact_bytes] + "\n... (truncated)"
            sections.append(f"### {key}\n```\n{content}\n```")
        if sections:
            return "## " + self.template_manager.get_fragment("artifact_title") + "\n\n" + "\n\n".join(sections)
        return ""

    def _safe_decode_artifact(self, value: Union[str, bytes]) -> str:
        if isinstance(value, str):
            if self.config.artifact_security_filter:
                return self._apply_security_filter(value)
            return value
        elif isinstance(value, bytes):
            try:
                decoded = value.decode("utf-8", errors="replace")
                if self.config.artifact_security_filter:
                    return self._apply_security_filter(decoded)
                return decoded
            except Exception:
                return f"<binary data: {len(value)} bytes>"
        return str(value)

    def _apply_security_filter(self, text: str) -> str:
        import re
        ansi_escape = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")
        filtered = ansi_escape.sub("", text)
        secret_patterns = [
            (r"[A-Za-z0-9]{32,}", "<REDACTED_TOKEN>"),
            (r"sk-[A-Za-z0-9]{48}", "<REDACTED_API_KEY>"),
            (r"password[=:]\s*[^\s]+", "password=<REDACTED>"),
            (r"token[=:]\s*[^\s]+", "token=<REDACTED>"),
        ]
        for pattern, replacement in secret_patterns:
            filtered = re.sub(pattern, replacement, filtered, flags=re.IGNORECASE)
        return filtered
