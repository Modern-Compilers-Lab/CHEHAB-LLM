"""
Program database for FHE-Evolve.

- Hash-based deduplication (normalized expression hash).
- No embedding-based novelty or LLM novelty judge.
- Program.embedding field removed.
"""

import base64
import json
import logging
import os
import random
import shutil
import time
import uuid
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import numpy as np

from fhe_evolve.config import DatabaseConfig
from fhe_evolve.utils.code_utils import (
    calculate_edit_distance,
    expression_hash,
    max_min_structural_selection,
)
from fhe_evolve.utils.metrics_utils import safe_numeric_average, get_fitness_score, get_objective_vector
from fhe_evolve.utils.moqd import (
    update_pareto_front,
    moqd_score as compute_moqd_score,
    global_hypervolume as compute_global_hypervolume,
    hypervolume_2d,
)

logger = logging.getLogger(__name__)


def _safe_sum_metrics(metrics: Dict[str, Any]) -> float:
    numeric_values = [
        v for v in metrics.values() if isinstance(v, (int, float)) and not isinstance(v, bool)
    ]
    return sum(numeric_values) if numeric_values else 0.0


def _safe_avg_metrics(metrics: Dict[str, Any]) -> float:
    numeric_values = [
        v for v in metrics.values() if isinstance(v, (int, float)) and not isinstance(v, bool)
    ]
    return sum(numeric_values) / max(1, len(numeric_values)) if numeric_values else 0.0


@dataclass
class Program:
    """Represents an expression program in the database"""

    id: str
    code: str  # The veclang expression
    changes_description: str = ""
    language: str = "veclang"

    parent_id: Optional[str] = None
    generation: int = 0
    timestamp: float = field(default_factory=time.time)
    iteration_found: int = 0

    metrics: Dict[str, float] = field(default_factory=dict)
    complexity: float = 0.0
    diversity: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    prompts: Optional[Dict[str, Any]] = None

    # Artifact storage
    artifacts_json: Optional[str] = None
    artifact_dir: Optional[str] = None

    # No embedding field — hash-based dedup only

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Program":
        if "changes_description" not in data:
            metadata = data.get("metadata") or {}
            if isinstance(metadata, dict):
                data = {
                    **data,
                    "changes_description": metadata.get("changes_description")
                    or metadata.get("changes")
                    or "empty",
                }
            else:
                data = {**data, "changes_description": "empty"}

        valid_fields = {f.name for f in fields(cls)}
        filtered_data = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered_data)


@dataclass
class AddProgramResult:
    """Result of attempting to add a program to the population."""

    program_id: str
    accepted: bool
    island_idx: int
    reason: str
    expression_hash: Optional[str] = None


class ProgramDatabase:
    """
    Database for storing and sampling programs during evolution.

    Implements MAP-Elites + island-based evolution.
    Novelty checking uses deterministic hash-based deduplication
    (no embeddings, no LLM novelty judge).
    """

    def __init__(self, config: DatabaseConfig):
        self.config = config
        self.programs: Dict[str, Program] = {}

        # --- MOQD: per-cell Pareto fronts ---
        # island_feature_maps[island][cell_key] = list of program IDs (Pareto front)
        self.island_feature_maps: List[Dict[str, List[str]]] = [
            {} for _ in range(config.num_islands)
        ]
        # Parallel storage of objective vectors per cell for fast Pareto operations.
        # island_cell_objectives[island][cell_key] = list of objective vectors
        self.island_cell_objectives: List[Dict[str, List[List[float]]]] = [
            {} for _ in range(config.num_islands)
        ]

        if isinstance(config.feature_bins, int):
            self.feature_bins = max(
                config.feature_bins,
                int(pow(config.archive_size, 1 / len(config.feature_dimensions)) + 0.99),
            )
        else:
            self.feature_bins = 10

        self.islands: List[Set[str]] = [set() for _ in range(config.num_islands)]
        self.current_island: int = 0
        self.island_generations: List[int] = [0] * config.num_islands
        self.last_migration_generation: int = 0
        self.migration_interval: int = getattr(config, "migration_interval", 10)
        self.migration_rate: float = getattr(config, "migration_rate", 0.1)
        self.archive: Set[str] = set()
        self.best_program_id: Optional[str] = None
        self.island_best_programs: List[Optional[str]] = [None] * config.num_islands
        self.last_iteration: int = 0

        if config.db_path and os.path.exists(config.db_path):
            self.load(config.db_path)

        self.prompts_by_program: Dict[str, Dict[str, Dict[str, str]]] = None

        if config.random_seed is not None:
            random.seed(config.random_seed)

        # Hash-based deduplication set (per island)
        self._expression_hashes: List[Set[str]] = [set() for _ in range(config.num_islands)]

        # Diversity caching infrastructure
        self.diversity_cache: Dict[int, Dict[str, Union[float, float]]] = {}
        self.diversity_cache_size: int = 1000
        self.diversity_reference_set: List[str] = []
        self.diversity_reference_size: int = getattr(config, "diversity_reference_size", 20)

        # Feature scaling infrastructure
        self.feature_stats: Dict[str, Dict[str, Union[float, float, List[float]]]] = {}
        self.feature_scaling_method: str = "minmax"

        if hasattr(config, "feature_bins") and isinstance(config.feature_bins, dict):
            self.feature_bins_per_dim = config.feature_bins
        else:
            self.feature_bins_per_dim = {
                dim: self.feature_bins for dim in config.feature_dimensions
            }

        logger.info(f"Initialized program database with {len(self.programs)} programs")

    # ------------------------------------------------------------------
    # Hash-based deduplication (replaces embedding novelty)
    # ------------------------------------------------------------------

    def _get_expression_hash(self, code: str) -> str:
        return expression_hash(code)

    def _is_novel_hash(self, expr_hash: str, island_idx: int) -> bool:
        """Check novelty via normalized expression hash for an island."""
        if not self.config.dedup_enabled:
            return True
        return expr_hash not in self._expression_hashes[island_idx]

    # ------------------------------------------------------------------
    # Core CRUD
    # ------------------------------------------------------------------

    def add_with_status(
        self, program: Program, iteration: int = None, target_island: Optional[int] = None
    ) -> AddProgramResult:
        if iteration is not None:
            program.iteration_found = iteration
            self.last_iteration = max(self.last_iteration, iteration)

        # Determine target island
        if target_island is None and program.parent_id:
            parent = self.programs.get(program.parent_id)
            if parent and "island" in parent.metadata:
                island_idx = parent.metadata["island"]
            else:
                island_idx = self.current_island
        elif target_island is not None:
            island_idx = target_island
        else:
            island_idx = self.current_island

        island_idx = island_idx % len(self.islands)
        program.metadata["island"] = island_idx

        expr_hash = self._get_expression_hash(program.code)

        # Hash-based novelty check
        if not self._is_novel_hash(expr_hash, island_idx):
            logger.debug(
                "Program %s rejected | reason=duplicate_hash island=%d parent=%s hash=%s",
                program.id,
                island_idx,
                program.parent_id,
                expr_hash,
            )
            return AddProgramResult(
                program_id=program.id,
                accepted=False,
                island_idx=island_idx,
                reason="duplicate_hash",
                expression_hash=expr_hash,
            )

        if self.config.dedup_enabled:
            self._expression_hashes[island_idx].add(expr_hash)

        # Two-layer memory design (inspired by AVO):
        #
        # Layer 1 - "Committed lineage" (islands + archive + MAP-Elites):
        #   Only correct programs participate in parent selection and MAP-Elites.
        #   This prevents cascading bad mutations where incorrect programs breed
        #   more incorrect children, contaminating entire islands.
        #
        # Layer 2 - "Diagnostic context" (self.programs dict):
        #   ALL programs are stored in self.programs for prompt context.
        #   The prompt builder shows recent attempts (including failures) so the
        #   LLM can learn what transformations break correctness.
        #
        # This mirrors AVO's architecture: a curated committed lineage (only
        # improving/correct programs) + conversation history (all attempts for
        # in-context learning).  The difference from a hard rejection gate is
        # that failures are STORED for learning but never SELECTED as parents.

        self.programs[program.id] = program

        # Strict correctness gate for the evolutionary pool. Admission
        # REQUIRES an explicit ``correctness >= 1.0`` in the metrics dict.
        # Missing ``correctness`` is treated as "not proven correct" and
        # the program becomes diagnostic-only. The presence of an
        # ``error`` field is an additional disqualifier regardless of any
        # correctness value — evaluator failure paths emit ``error`` and
        # must not enter islands or the archive.
        #
        # Synthetic tests that construct Programs directly (bypassing the
        # evaluator) must opt in by passing ``correctness: 1.0`` in
        # ``metrics``, or by setting ``metadata["synthetic_correct"] = True``
        # for the small set of fixtures that predate this gate and only
        # exercise DB mechanics. The metadata opt-in is explicit so
        # production code paths cannot trip it accidentally.
        metrics = program.metrics or {}
        has_error = "error" in metrics
        correctness = metrics.get("correctness") if metrics else None
        synthetic_opt_in = bool(program.metadata.get("synthetic_correct")) if program.metadata else False

        if has_error:
            is_correct = False
        elif correctness is not None:
            try:
                is_correct = float(correctness) >= 1.0
            except (TypeError, ValueError):
                is_correct = False
        elif synthetic_opt_in:
            is_correct = True
        else:
            is_correct = False

        if is_correct:
            # Layer 1: correct program → full evolutionary participation
            feature_coords = self._calculate_feature_coords(program)
            feature_key = self._feature_coords_to_key(feature_coords)

            # --- MOQD: Pareto-based cell update ---
            obj_vec = get_objective_vector(program.metrics, self.config.objectives)
            island_feature_map = self.island_feature_maps[island_idx]
            island_cell_objs = self.island_cell_objectives[island_idx]

            if feature_key not in island_feature_map:
                # New cell — initialise with this program
                island_feature_map[feature_key] = [program.id]
                island_cell_objs[feature_key] = [list(obj_vec)] if obj_vec else []
                coords_dict = {
                    self.config.feature_dimensions[i]: feature_coords[i]
                    for i in range(len(feature_coords))
                }
                logger.info("New MAP-Elites cell occupied in island %d: %s", island_idx, coords_dict)
            elif obj_vec is not None:
                # Existing cell — try to insert into Pareto front
                front_ids = island_feature_map[feature_key]
                front_objs = island_cell_objs.get(feature_key, [])

                # Clean stale entries (programs deleted elsewhere)
                clean_ids, clean_objs = [], []
                for pid, ov in zip(front_ids, front_objs):
                    if pid in self.programs:
                        clean_ids.append(pid)
                        clean_objs.append(ov)

                new_objs, new_ids, evicted = update_pareto_front(
                    clean_objs, clean_ids,
                    obj_vec, program.id,
                    max_size=self.config.pareto_front_max_size,
                )
                island_feature_map[feature_key] = new_ids
                island_cell_objs[feature_key] = new_objs

                for eid in evicted:
                    self.islands[island_idx].discard(eid)
            else:
                # No objective vector available — fall back to scalar comparison
                front_ids = island_feature_map[feature_key]
                if not front_ids or not any(pid in self.programs for pid in front_ids):
                    island_feature_map[feature_key] = [program.id]
                    island_cell_objs[feature_key] = []
                elif self._is_better(program, self.programs[front_ids[0]]):
                    self.islands[island_idx].discard(front_ids[0])
                    island_feature_map[feature_key] = [program.id]
                    island_cell_objs[feature_key] = []

            self.islands[island_idx].add(program.id)
            self._update_archive(program)
            self._update_best_program(program)
            self._update_island_best_program(program, island_idx)
        else:
            # Layer 2 only: incorrect program stored for diagnostic context
            # but excluded from islands, archive, MAP-Elites, and parent selection.
            logger.debug(
                "Program %s stored as diagnostic only | island=%d correctness=%s error=%s",
                program.id,
                island_idx,
                correctness,
                program.metrics.get("error", "unknown"),
            )

        self._enforce_population_limit(exclude_program_id=program.id)

        if self.config.db_path:
            self._save_program(program)

        logger.debug(f"Added program {program.id} to island {island_idx}")
        # ``accepted`` reflects evolutionary-pool admission, NOT mere storage.
        # Diagnostic-only programs (failed evaluations kept for prompt context)
        # MUST NOT trigger the accepted-child side effects in the controller:
        # evolution-tracing, adaptive-state updates, pattern extraction,
        # target-score checks, and early-stopping signal all predicate on
        # ``add_result.accepted`` and would otherwise see failures as wins.
        return AddProgramResult(
            program_id=program.id,
            accepted=is_correct,
            island_idx=island_idx,
            reason="accepted" if is_correct else "diagnostic_only",
            expression_hash=expr_hash,
        )

    def add(
        self, program: Program, iteration: int = None, target_island: Optional[int] = None
    ) -> str:
        result = self.add_with_status(
            program,
            iteration=iteration,
            target_island=target_island,
        )
        return result.program_id

    def get(self, program_id: str) -> Optional[Program]:
        return self.programs.get(program_id)

    def sample(self, num_inspirations: Optional[int] = None) -> Tuple[Program, List[Program]]:
        parent = self._sample_parent()
        if num_inspirations is None:
            num_inspirations = 5
        inspirations = self._sample_inspirations(parent, n=num_inspirations)
        logger.debug(f"Sampled parent {parent.id} and {len(inspirations)} inspirations")
        return parent, inspirations

    def sample_from_island(
        self, island_id: int, num_inspirations: Optional[int] = None,
        exploration_intensity: Optional[float] = None,
        adaptive_controller: Optional[Any] = None,
    ) -> Tuple[Program, List[Program]]:
        """
        Sample a parent and inspirations from an island.

        When adaptive_controller is provided, uses AdaEvolve-style adaptive
        exploration intensity and ShinkaEvolve-style performance×novelty weighting.
        Otherwise falls back to the static exploration/exploitation ratios.
        """
        island_id = island_id % len(self.islands)
        island_programs = list(self.islands[island_id])

        if not island_programs:
            # Island is genuinely empty — fall back to a global sample.
            # Callers that require strict island-locality should check
            # ``self.islands[island_id]`` themselves before calling.
            return self.sample(num_inspirations)

        # Determine exploration probability: adaptive or static
        if exploration_intensity is not None:
            explore_prob = exploration_intensity
        else:
            explore_prob = self.config.exploration_ratio

        rand_val = random.random()
        if rand_val < explore_prob:
            # Exploration: random parent from island
            parent = self._sample_from_island_random(island_id)
        elif adaptive_controller is not None:
            # Exploitation with ShinkaEvolve-style weighting
            parent = self._sample_adaptive_weighted(island_id, adaptive_controller)
        elif rand_val < self.config.exploration_ratio + self.config.exploitation_ratio:
            parent = self._sample_from_archive_for_island(island_id)
        else:
            parent = self._sample_from_island_weighted(island_id)

        if num_inspirations is None:
            num_inspirations = 5

        # Inspirations: mix of top performers and diverse samples
        other_programs = [pid for pid in island_programs if pid != parent.id]
        if len(other_programs) < num_inspirations:
            inspiration_ids = other_programs
        else:
            inspiration_ids = random.sample(other_programs, num_inspirations)
        inspirations = [self.programs[pid] for pid in inspiration_ids if pid in self.programs]
        return parent, inspirations

    def sample_crossover_parents(
        self, island_id: int, adaptive_controller: Optional[Any] = None,
    ) -> Tuple[Program, Program, List[Program]]:
        """
        Sample two parents from an island for crossover mutation.
        Parent 1: best-weighted. Parent 2: diverse (different region of feature space).
        """
        island_id = island_id % len(self.islands)
        island_programs = [pid for pid in self.islands[island_id] if pid in self.programs]

        if len(island_programs) < 2:
            # Not enough programs for crossover; fall back to single parent
            parent, insps = self.sample_from_island(island_id, num_inspirations=3,
                                                     adaptive_controller=adaptive_controller)
            return parent, parent, insps

        if adaptive_controller is not None:
            parent1 = self._sample_adaptive_weighted(island_id, adaptive_controller)
        else:
            parent1 = self._sample_from_island_weighted(island_id)

        # Parent 2: sample from a different fitness tier for diversity
        remaining = [pid for pid in island_programs if pid != parent1.id]
        if not remaining:
            return parent1, parent1, []

        # Pick parent2 preferring programs with different feature coordinates
        parent2 = self.programs[random.choice(remaining)]

        inspirations = []
        best_id = self.island_best_programs[island_id]
        if best_id and best_id not in (parent1.id, parent2.id) and best_id in self.programs:
            inspirations.append(self.programs[best_id])

        return parent1, parent2, inspirations

    def get_best_program(self, metric: Optional[str] = None) -> Optional[Program]:
        if not self.programs:
            return None
        if metric is None and self.best_program_id:
            if self.best_program_id in self.programs:
                return self.programs[self.best_program_id]
            else:
                self.best_program_id = None

        if metric:
            sorted_programs = sorted(
                [p for p in self.programs.values() if metric in p.metrics],
                key=lambda p: p.metrics[metric],
                reverse=True,
            )
        else:
            sorted_programs = sorted(
                self.programs.values(),
                key=lambda p: get_fitness_score(p.metrics, self.config.feature_dimensions),
                reverse=True,
            )
        if sorted_programs:
            self.best_program_id = sorted_programs[0].id
        return sorted_programs[0] if sorted_programs else None

    def get_top_programs(
        self, n: int = 10, metric: Optional[str] = None, island_idx: Optional[int] = None
    ) -> List[Program]:
        if island_idx is not None and (island_idx < 0 or island_idx >= len(self.islands)):
            raise IndexError(f"Island index {island_idx} out of range")
        if not self.programs:
            return []

        if island_idx is not None:
            candidates = [
                self.programs[pid] for pid in self.islands[island_idx] if pid in self.programs
            ]
        else:
            candidates = list(self.programs.values())

        if not candidates:
            return []

        if metric:
            sorted_programs = sorted(
                [p for p in candidates if metric in p.metrics],
                key=lambda p: p.metrics[metric],
                reverse=True,
            )
        else:
            sorted_programs = sorted(
                candidates,
                key=lambda p: get_fitness_score(p.metrics, self.config.feature_dimensions),
                reverse=True,
            )
        return sorted_programs[:n]

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: Optional[str] = None, iteration: int = 0) -> None:
        save_path = path or self.config.db_path
        if not save_path:
            return
        self._cleanup_old_artifacts(save_path)
        os.makedirs(save_path, exist_ok=True)

        for program in self.programs.values():
            prompts = None
            if self.config.log_prompts and self.prompts_by_program and program.id in self.prompts_by_program:
                prompts = self.prompts_by_program[program.id]
            self._save_program(program, save_path, prompts=prompts)

        metadata = {
            "island_feature_maps": self.island_feature_maps,
            "island_cell_objectives": self.island_cell_objectives,
            "islands": [list(island) for island in self.islands],
            "archive": list(self.archive),
            "best_program_id": self.best_program_id,
            "island_best_programs": self.island_best_programs,
            "last_iteration": iteration or self.last_iteration,
            "current_island": self.current_island,
            "island_generations": self.island_generations,
            "last_migration_generation": self.last_migration_generation,
            "feature_stats": self._serialize_feature_stats(),
        }
        with open(os.path.join(save_path, "metadata.json"), "w") as f:
            json.dump(metadata, f)
        logger.info(f"Saved database with {len(self.programs)} programs to {save_path}")

    def load(self, path: str) -> None:
        if not os.path.exists(path):
            return
        metadata_path = os.path.join(path, "metadata.json")
        saved_islands = []
        if os.path.exists(metadata_path):
            with open(metadata_path, "r") as f:
                metadata = json.load(f)
            raw_maps = metadata.get("island_feature_maps", [{} for _ in range(self.config.num_islands)])
            # Migrate legacy format: Dict[str, str] → Dict[str, List[str]]
            migrated_maps: List[Dict[str, List[str]]] = []
            for im in raw_maps:
                new_map: Dict[str, List[str]] = {}
                for k, v in im.items():
                    if isinstance(v, list):
                        new_map[k] = v
                    else:
                        # Legacy: single program ID string → wrap in list
                        new_map[k] = [v]
                migrated_maps.append(new_map)
            self.island_feature_maps = migrated_maps
            self.island_cell_objectives = metadata.get(
                "island_cell_objectives",
                [{} for _ in range(self.config.num_islands)],
            )
            saved_islands = metadata.get("islands", [])
            self.archive = set(metadata.get("archive", []))
            self.best_program_id = metadata.get("best_program_id")
            self.island_best_programs = metadata.get("island_best_programs", [None] * len(saved_islands))
            self.last_iteration = metadata.get("last_iteration", 0)
            self.current_island = metadata.get("current_island", 0)
            self.island_generations = metadata.get("island_generations", [0] * len(saved_islands))
            self.last_migration_generation = metadata.get("last_migration_generation", 0)
            self.feature_stats = self._deserialize_feature_stats(metadata.get("feature_stats", {}))

        programs_dir = os.path.join(path, "programs")
        if os.path.exists(programs_dir):
            for program_file in os.listdir(programs_dir):
                if program_file.endswith(".json"):
                    try:
                        with open(os.path.join(programs_dir, program_file), "r") as f:
                            program_data = json.load(f)
                        program = Program.from_dict(program_data)
                        self.programs[program.id] = program
                    except Exception as e:
                        logger.warning(f"Error loading program {program_file}: {e}")

        self._reconstruct_islands(saved_islands)
        if len(self.island_generations) != len(self.islands):
            self.island_generations = [0] * len(self.islands)
        if len(self.island_best_programs) != len(self.islands):
            self.island_best_programs = [None] * len(self.islands)

        # Rebuild hash sets from active island members only.
        # This avoids treating stale/unassigned programs as live novelty blockers.
        self._expression_hashes = [set() for _ in range(len(self.islands))]
        for island_idx, island in enumerate(self.islands):
            for program_id in island:
                program = self.programs.get(program_id)
                if program is not None:
                    self._expression_hashes[island_idx].add(self._get_expression_hash(program.code))

        logger.info(f"Loaded database with {len(self.programs)} programs from {path}")
        self.log_island_status()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _reconstruct_islands(self, saved_islands):
        num_islands = max(len(saved_islands), self.config.num_islands)
        self.islands = [set() for _ in range(num_islands)]
        # Ensure MOQD data structures match island count
        while len(self.island_feature_maps) < num_islands:
            self.island_feature_maps.append({})
        while len(self.island_cell_objectives) < num_islands:
            self.island_cell_objectives.append({})
        for island_idx, program_ids in enumerate(saved_islands):
            if island_idx >= len(self.islands):
                continue
            for pid in program_ids:
                if pid in self.programs:
                    self.islands[island_idx].add(pid)
                    self.programs[pid].metadata["island"] = island_idx
        if self.programs and sum(len(i) for i in self.islands) == 0:
            self._distribute_programs_to_islands()

    def _is_evolutionary_candidate(self, program: Program) -> bool:
        """Return True iff *program* is eligible for the evolutionary pool.

        Mirrors the strict admission gate in ``add_with_status``: carries
        no ``error`` field, and either ``correctness >= 1.0`` or the
        explicit ``metadata["synthetic_correct"]`` opt-in. Used by
        checkpoint reload so failed programs persisted as diagnostic-only
        on disk do NOT get revived into islands on a warm restart.
        """
        metrics = program.metrics or {}
        if "error" in metrics:
            return False
        correctness = metrics.get("correctness")
        if correctness is not None:
            try:
                return float(correctness) >= 1.0
            except (TypeError, ValueError):
                return False
        if program.metadata and program.metadata.get("synthetic_correct"):
            return True
        return False

    def _distribute_programs_to_islands(self):
        # Only programs that would pass the strict admission gate are
        # eligible for island population on reload. Diagnostic-only
        # failures stay in ``self.programs`` (for prompt context) but
        # never enter ``self.islands`` — matching live behaviour.
        eligible = [
            pid for pid, p in self.programs.items() if self._is_evolutionary_candidate(p)
        ]
        for i, pid in enumerate(eligible):
            idx = i % len(self.islands)
            self.islands[idx].add(pid)
            self.programs[pid].metadata["island"] = idx

    def _save_program(self, program, base_path=None, prompts=None):
        save_path = base_path or self.config.db_path
        if not save_path:
            return
        programs_dir = os.path.join(save_path, "programs")
        os.makedirs(programs_dir, exist_ok=True)
        program_dict = program.to_dict()
        if prompts:
            program_dict["prompts"] = prompts
        with open(os.path.join(programs_dir, f"{program.id}.json"), "w") as f:
            json.dump(program_dict, f)

    def _calculate_feature_coords(self, program: Program) -> List[int]:
        coords = []
        for dim in self.config.feature_dimensions:
            if dim in program.metrics:
                score = program.metrics[dim]
                self._update_feature_stats(dim, score)
                scaled = self._scale_feature_value(dim, score)
                num_bins = self.feature_bins_per_dim.get(dim, self.feature_bins)
                bin_idx = max(0, min(num_bins - 1, int(scaled * num_bins)))
                coords.append(bin_idx)
            elif dim == "complexity":
                complexity = len(program.code)
                coords.append(self._calculate_complexity_bin(complexity))
            elif dim == "diversity":
                if len(self.programs) < 2:
                    coords.append(0)
                else:
                    diversity = self._get_cached_diversity(program)
                    coords.append(self._calculate_diversity_bin(diversity))
            elif dim == "score":
                if not program.metrics:
                    coords.append(0)
                else:
                    avg = get_fitness_score(program.metrics, self.config.feature_dimensions)
                    self._update_feature_stats("score", avg)
                    scaled = self._scale_feature_value("score", avg)
                    num_bins = self.feature_bins_per_dim.get("score", self.feature_bins)
                    coords.append(max(0, min(num_bins - 1, int(scaled * num_bins))))
            else:
                # Feature dimension not found in metrics or built-ins.
                # Default to bin 0 (e.g. when compiler metrics are unavailable
                # for failed programs).
                logger.warning(
                    "Feature dimension '%s' missing from metrics for program %s; "
                    "defaulting to bin 0.",
                    dim, program.id,
                )
                coords.append(0)
        return coords

    def _calculate_complexity_bin(self, complexity):
        self._update_feature_stats("complexity", float(complexity))
        scaled = self._scale_feature_value("complexity", float(complexity))
        num_bins = self.feature_bins_per_dim.get("complexity", self.feature_bins)
        return max(0, min(num_bins - 1, int(scaled * num_bins)))

    def _calculate_diversity_bin(self, diversity):
        self._update_feature_stats("diversity", diversity)
        scaled = self._scale_feature_value("diversity", diversity)
        num_bins = self.feature_bins_per_dim.get("diversity", self.feature_bins)
        return max(0, min(num_bins - 1, int(scaled * num_bins)))

    def _feature_coords_to_key(self, coords):
        return "-".join(str(c) for c in coords)

    def _is_better(self, p1: Program, p2: Program) -> bool:
        if not p1.metrics and not p2.metrics:
            return p1.timestamp > p2.timestamp
        if p1.metrics and not p2.metrics:
            return True
        if not p1.metrics and p2.metrics:
            return False
        return get_fitness_score(p1.metrics, self.config.feature_dimensions) > get_fitness_score(
            p2.metrics, self.config.feature_dimensions
        )

    def _update_archive(self, program):
        if len(self.archive) < self.config.archive_size:
            self.archive.add(program.id)
            return
        valid = [self.programs[pid] for pid in self.archive if pid in self.programs]
        self.archive = {p.id for p in valid}
        if len(self.archive) < self.config.archive_size:
            self.archive.add(program.id)
            return
        if valid:
            worst = min(valid, key=lambda p: get_fitness_score(p.metrics, self.config.feature_dimensions))
            if self._is_better(program, worst):
                self.archive.discard(worst.id)
                self.archive.add(program.id)

    def _update_best_program(self, program):
        if self.best_program_id is None:
            self.best_program_id = program.id
            return
        if self.best_program_id not in self.programs:
            self.best_program_id = program.id
            return
        if self._is_better(program, self.programs[self.best_program_id]):
            self.best_program_id = program.id

    def _update_island_best_program(self, program, island_idx):
        if island_idx >= len(self.island_best_programs):
            return
        cur = self.island_best_programs[island_idx]
        if cur is None or cur not in self.programs:
            self.island_best_programs[island_idx] = program.id
            return
        if self._is_better(program, self.programs[cur]):
            self.island_best_programs[island_idx] = program.id

    # --- Sampling ---
    def _sample_parent(self):
        rand_val = random.random()
        if rand_val < self.config.exploration_ratio:
            return self._sample_exploration_parent()
        elif rand_val < self.config.exploration_ratio + self.config.exploitation_ratio:
            return self._sample_exploitation_parent()
        else:
            return self._sample_random_parent()

    def _sample_exploration_parent(self):
        current_island_programs = self.islands[self.current_island]
        if not current_island_programs:
            if self.best_program_id and self.best_program_id in self.programs:
                # Use the best known parent directly; do not inject clones into the
                # database, which bypasses novelty checks and amplifies duplicates.
                return self.programs[self.best_program_id]
            return next(iter(self.programs.values()))
        valid = [pid for pid in current_island_programs if pid in self.programs]
        if not valid:
            return next(iter(self.programs.values()))
        return self.programs[random.choice(valid)]

    def _sample_exploitation_parent(self):
        if not self.archive:
            return self._sample_exploration_parent()
        valid = [pid for pid in self.archive if pid in self.programs]
        if not valid:
            return self._sample_exploration_parent()
        in_island = [pid for pid in valid if self.programs[pid].metadata.get("island") == self.current_island]
        return self.programs[random.choice(in_island if in_island else valid)]

    def _sample_random_parent(self):
        if not self.programs:
            raise ValueError("No programs available")

        active_ids = set()
        for island in self.islands:
            active_ids.update(pid for pid in island if pid in self.programs)

        if active_ids:
            return self.programs[random.choice(list(active_ids))]

        return self.programs[random.choice(list(self.programs.keys()))]

    def _sample_adaptive_weighted(self, island_id, adaptive_controller):
        """
        ShinkaEvolve-style weighted sampling: performance sigmoid × offspring penalty.
        Programs above median fitness get higher weight; programs with many offspring
        get penalized to encourage diversity in parent selection.
        """
        island_programs = list(self.islands[island_id % len(self.islands)])
        if not island_programs:
            return self._sample_random_parent()
        objs = [self.programs[pid] for pid in island_programs if pid in self.programs]
        if not objs:
            return self._sample_random_parent()

        fitnesses = [get_fitness_score(p.metrics, self.config.feature_dimensions) for p in objs]
        median_fitness = sorted(fitnesses)[len(fitnesses) // 2] if fitnesses else 0.0

        weights = []
        for p, f in zip(objs, fitnesses):
            w = adaptive_controller.compute_parent_weight(f, p.id, median_fitness)
            weights.append(max(w, 0.001))  # floor to avoid zero weights

        total = sum(weights)
        weights = [w / total for w in weights] if total > 0 else [1 / len(objs)] * len(objs)
        return random.choices(objs, weights=weights, k=1)[0]

    def _sample_from_island_weighted(self, island_id):
        """MOQD-first parent sampling from per-cell Pareto fronts.

        The archive update is Pareto-based on declared objectives, so
        selection should share that target: pick a non-empty cell (weighted
        by its front size so denser fronts get slightly more pull), then
        pick a random member of that cell's front. This aligns evolution
        pressure with what the archive actually rewards and avoids the
        scalar-combined_score pull that could drag solutions off the
        objective front.

        Falls back to scalar combined_score weighting only when the island
        has no populated MOQD cells (e.g. very early in a run, or when the
        objectives config has no recomputable vectors).
        """
        island_idx = island_id % len(self.islands)
        island_programs = list(self.islands[island_idx])
        if not island_programs:
            return self._sample_random_parent()

        feature_map = self.island_feature_maps[island_idx] if island_idx < len(self.island_feature_maps) else {}
        live_cells: List[Tuple[str, List[str]]] = []
        for cell_key, front_ids in feature_map.items():
            live = [pid for pid in front_ids if pid in self.programs]
            if live:
                live_cells.append((cell_key, live))

        if live_cells:
            # Cell weight = best fitness among the cell's Pareto front
            # members, so higher-quality cells dominate selection. This
            # preserves MOQD diversity (all non-empty cells stay eligible)
            # while adding the fitness pressure that scalar-weighted
            # sampling provides. Falls back to 0.001 so zero-fitness
            # cells still have a floor.
            cell_best_fitness: List[float] = []
            for _, ids in live_cells:
                best = 0.0
                for pid in ids:
                    f = get_fitness_score(
                        self.programs[pid].metrics,
                        self.config.feature_dimensions,
                        self.config.objectives,
                    )
                    if f > best:
                        best = f
                cell_best_fitness.append(max(best, 0.001))
            total = sum(cell_best_fitness)
            if total > 0:
                cell_weights = [w / total for w in cell_best_fitness]
            else:
                cell_weights = [1.0 / len(live_cells)] * len(live_cells)
            chosen_cell_idx = random.choices(range(len(live_cells)), weights=cell_weights, k=1)[0]
            _, front_ids = live_cells[chosen_cell_idx]
            # Scalar-weighted pick WITHIN the chosen cell for fitness
            # pressure on the Pareto front.
            cell_programs = [self.programs[pid] for pid in front_ids]
            inner_weights = [
                max(
                    get_fitness_score(
                        p.metrics, self.config.feature_dimensions, self.config.objectives
                    ),
                    0.001,
                )
                for p in cell_programs
            ]
            inner_total = sum(inner_weights)
            if inner_total > 0:
                inner_weights = [w / inner_total for w in inner_weights]
            else:
                inner_weights = [1.0 / len(cell_programs)] * len(cell_programs)
            return random.choices(cell_programs, weights=inner_weights, k=1)[0]

        # Fallback: no populated cells — use scalar weighting.
        objs = [self.programs[pid] for pid in island_programs if pid in self.programs]
        if not objs:
            return self._sample_random_parent()
        weights = [max(get_fitness_score(p.metrics, self.config.feature_dimensions), 0.001) for p in objs]
        total = sum(weights)
        weights = [w / total for w in weights] if total > 0 else [1 / len(objs)] * len(objs)
        return random.choices(objs, weights=weights, k=1)[0]

    def _sample_from_island_random(self, island_id):
        island_id = island_id % len(self.islands)
        valid = [pid for pid in self.islands[island_id] if pid in self.programs]
        if not valid:
            return self._sample_random_parent()
        return self.programs[random.choice(valid)]

    def _sample_from_archive_for_island(self, island_id):
        """Sample an archive parent **restricted to the requested island**.

        Previously this fell back to any global archive member when the
        island-local archive was empty — a request for island 0 could
        return a parent living in island 1 or 2. That violates island
        isolation and skews migration/diversity invariants. We now fall
        back to the island-local weighted sampler instead, so cross-island
        parents are never returned from an island-tagged call.
        """
        if not self.archive:
            return self._sample_from_island_weighted(island_id)
        in_island = [
            pid for pid in self.archive
            if pid in self.programs
            and self.programs[pid].metadata.get("island") == island_id
        ]
        if not in_island:
            return self._sample_from_island_weighted(island_id)
        return self.programs[random.choice(in_island)]

    def _sample_inspirations(self, parent, n=5):
        inspirations = []
        parent_island = parent.metadata.get("island", self.current_island)
        island_ids = list(self.islands[parent_island])
        island_prgs = [self.programs[pid] for pid in island_ids if pid in self.programs]
        if not island_prgs:
            return []

        best_id = self.island_best_programs[parent_island]
        if best_id and best_id != parent.id and best_id in self.programs:
            inspirations.append(self.programs[best_id])

        top_n = max(1, int(n * self.config.elite_selection_ratio))
        for p in self.get_top_programs(n=top_n, island_idx=parent_island):
            if p.id not in [x.id for x in inspirations] and p.id != parent.id:
                inspirations.append(p)

        if len(island_prgs) > n and len(inspirations) < n:
            remaining = n - len(inspirations)
            excluded = {parent.id} | {p.id for p in inspirations}
            available = [pid for pid in island_ids if pid not in excluded and pid in self.programs]
            if available:
                chosen_ids = self._select_diverse_inspirations(
                    parent, inspirations, available, remaining
                )
                inspirations.extend([self.programs[pid] for pid in chosen_ids])

        return inspirations[:n]

    def _select_diverse_inspirations(
        self,
        parent: "Program",
        already_selected: List["Program"],
        available_ids: List[str],
        n_to_pick: int,
    ) -> List[str]:
        """Pick up to ``n_to_pick`` program ids from ``available_ids`` that are
        structurally diverse from the parent and the already-selected
        inspirations.

        Controlled by ``DatabaseConfig.inspiration_selection_mode``:
        - ``"structural"`` (default in v2): greedy max-min op-count distance from
          (parent.metrics ∪ already_selected.metrics). Forces the LLM to see
          inspirations that differ structurally from the parent, attacking the
          cross-model shared-local-optima convergence observed empirically.
        - ``"random"``: legacy behaviour, random sampling over the pool.

        If structural selection is requested but no candidate has an
        ``operation_counts`` signature, this silently degrades to random sampling
        so legacy programs / tests without full metrics keep working.
        """
        if n_to_pick <= 0 or not available_ids:
            return []

        mode = getattr(self.config, "inspiration_selection_mode", "structural")

        if mode != "structural":
            return random.sample(available_ids, min(n_to_pick, len(available_ids)))

        # Build (id, metrics) candidate pairs. Skip missing programs defensively.
        candidates: List[Tuple[str, Dict[str, Any]]] = []
        for pid in available_ids:
            prog = self.programs.get(pid)
            if prog is None:
                continue
            metrics = prog.metrics if isinstance(prog.metrics, dict) else {}
            candidates.append((pid, metrics))

        # If none of the candidates has a usable op-count signature, degrade
        # gracefully to random — this keeps legacy tests (which don't set
        # operation_counts) passing.
        if not any(
            isinstance(m.get("operation_counts"), dict) and m.get("operation_counts")
            for _, m in candidates
        ):
            return random.sample(available_ids, min(n_to_pick, len(available_ids)))

        # Build anchor set = parent metrics + already-picked inspirations' metrics.
        anchors: List[Dict[str, Any]] = []
        parent_metrics = parent.metrics if isinstance(parent.metrics, dict) else {}
        if parent_metrics:
            anchors.append(parent_metrics)
        for p in already_selected:
            if isinstance(p.metrics, dict) and p.metrics:
                anchors.append(p.metrics)

        chosen = max_min_structural_selection(candidates, n=n_to_pick, anchors=anchors)
        return [pid for pid in chosen if pid in self.programs]

    def _enforce_population_limit(self, exclude_program_id=None):
        if len(self.programs) <= self.config.population_size:
            return
        num_to_remove = len(self.programs) - self.config.population_size
        sorted_prgs = sorted(
            self.programs.values(),
            key=lambda p: get_fitness_score(p.metrics, self.config.feature_dimensions),
        )
        protected = {self.best_program_id, exclude_program_id} - {None}
        to_remove = [p for p in sorted_prgs if p.id not in protected][:num_to_remove]
        for p in to_remove:
            del self.programs[p.id]
            for island_idx, im in enumerate(self.island_feature_maps):
                cell_objs = self.island_cell_objectives[island_idx]
                for k, id_list in list(im.items()):
                    if p.id in id_list:
                        idx = id_list.index(p.id)
                        id_list.pop(idx)
                        if k in cell_objs and idx < len(cell_objs[k]):
                            cell_objs[k].pop(idx)
                        if not id_list:
                            del im[k]
                            cell_objs.pop(k, None)
            for island in self.islands:
                island.discard(p.id)
            self.archive.discard(p.id)
        self._cleanup_stale_island_bests()

    # --- Island management ---
    def set_current_island(self, idx):
        self.current_island = idx % len(self.islands)

    def next_island(self):
        self.current_island = (self.current_island + 1) % len(self.islands)
        return self.current_island

    def increment_island_generation(self, island_idx=None):
        idx = island_idx if island_idx is not None else self.current_island
        self.island_generations[idx] += 1

    def should_migrate(self):
        return (max(self.island_generations) - self.last_migration_generation) >= self.migration_interval

    def migrate_programs(self):
        """Migrate non-elite programs between neighboring islands.

        Following ShinkaEvolve's island elitism: the best program on each
        island is protected from migration to preserve island diversity.
        Non-elite programs are selected by fitness for cross-pollination.
        """
        if len(self.islands) < 2:
            return
        for i, island in enumerate(self.islands):
            if not island:
                continue
            prgs = [self.programs[pid] for pid in island if pid in self.programs]
            if not prgs:
                continue
            prgs.sort(key=lambda p: get_fitness_score(p.metrics, self.config.feature_dimensions), reverse=True)

            # Island elitism: protect the best program from migration
            # (ShinkaEvolve §3.2 — prevents islands from converging).
            # Exception: if the elite is the ONLY resident, protection
            # would strand the island and block migration altogether. In
            # that degenerate case fall back to migrating the elite so the
            # ring topology still propagates.
            elite_id = self.island_best_programs[i] if i < len(self.island_best_programs) else None
            if len(prgs) <= 1:
                eligible = list(prgs)
            else:
                eligible = [p for p in prgs if p.id != elite_id]
            if not eligible:
                continue

            num = max(1, int(len(eligible) * self.migration_rate))
            migrants = eligible[:num]
            targets = [(i + 1) % len(self.islands), (i - 1) % len(self.islands)]
            for m in migrants:
                if m.metadata.get("migrant", False):
                    continue
                for t in targets:
                    target_prgs = [self.programs[pid] for pid in self.islands[t] if pid in self.programs]
                    if any(p.code == m.code for p in target_prgs):
                        continue
                    copy = Program(
                        id=str(uuid.uuid4()), code=m.code,
                        language=m.language, parent_id=m.id,
                        generation=m.generation, metrics=m.metrics.copy(),
                        metadata={**m.metadata, "island": t, "migrant": True},
                    )
                    self.add(copy, target_island=t)
        self.last_migration_generation = max(self.island_generations)

    def _cleanup_stale_island_bests(self):
        for i, best_id in enumerate(self.island_best_programs):
            if best_id and (best_id not in self.programs or best_id not in self.islands[i]):
                self.island_best_programs[i] = None
        for i, best_id in enumerate(self.island_best_programs):
            if best_id is None and self.islands[i]:
                prgs = [self.programs[pid] for pid in self.islands[i] if pid in self.programs]
                if prgs:
                    self.island_best_programs[i] = max(
                        prgs, key=lambda p: get_fitness_score(p.metrics, self.config.feature_dimensions)
                    ).id

    def get_island_stats(self):
        stats = []
        for i, island in enumerate(self.islands):
            prgs = [self.programs[pid] for pid in island if pid in self.programs]
            if prgs:
                scores = [get_fitness_score(p.metrics, self.config.feature_dimensions) for p in prgs]
                best_score = max(scores)
                avg_score = sum(scores) / len(scores)
                diversity = self._calculate_island_diversity(prgs)
            else:
                best_score = avg_score = diversity = 0.0
            stats.append({
                "island": i, "population_size": len(prgs),
                "best_score": best_score, "average_score": avg_score,
                "diversity": diversity, "generation": self.island_generations[i],
                "is_current": i == self.current_island,
            })
        return stats

    def log_island_status(self):
        for stat in self.get_island_stats():
            marker = " *" if stat["is_current"] else "  "
            logger.info(
                f"{marker} Island {stat['island']}: {stat['population_size']} programs, "
                f"best={stat['best_score']:.4f}, avg={stat['average_score']:.4f}"
            )

    # --- Diversity ---
    def _calculate_island_diversity(self, programs):
        if len(programs) < 2:
            return 0.0
        sample_size = min(5, len(programs))
        sorted_prgs = sorted(programs, key=lambda p: p.id)[:sample_size]
        total = comparisons = 0
        for i, p1 in enumerate(sorted_prgs):
            for p2 in sorted_prgs[i + 1:]:
                if comparisons >= 6:
                    break
                total += self._fast_code_diversity(p1.code, p2.code)
                comparisons += 1
            if comparisons >= 6:
                break
        return total / max(1, comparisons)

    def _fast_code_diversity(self, c1, c2):
        if c1 == c2:
            return 0.0
        return abs(len(c1) - len(c2)) * 0.1 + abs(c1.count("\n") - c2.count("\n")) * 10 + len(set(c1).symmetric_difference(set(c2))) * 0.5

    def _get_cached_diversity(self, program):
        code_hash = hash(program.code)
        if code_hash in self.diversity_cache:
            return self.diversity_cache[code_hash]["value"]
        if not self.diversity_reference_set or len(self.diversity_reference_set) < self.diversity_reference_size:
            self._update_diversity_reference_set()
        scores = [self._fast_code_diversity(program.code, ref) for ref in self.diversity_reference_set if ref != program.code]
        diversity = sum(scores) / max(1, len(scores)) if scores else 0.0
        self._cache_diversity_value(code_hash, diversity)
        return diversity

    def _update_diversity_reference_set(self):
        if not self.programs:
            return
        all_prgs = list(self.programs.values())
        if len(all_prgs) <= self.diversity_reference_size:
            self.diversity_reference_set = [p.code for p in all_prgs]
        else:
            selected = [all_prgs.pop(random.randint(0, len(all_prgs) - 1))]
            while len(selected) < self.diversity_reference_size and all_prgs:
                best_idx = max(
                    range(len(all_prgs)),
                    key=lambda i: min(self._fast_code_diversity(all_prgs[i].code, s.code) for s in selected),
                )
                selected.append(all_prgs.pop(best_idx))
            self.diversity_reference_set = [p.code for p in selected]

    def _cache_diversity_value(self, code_hash, diversity):
        if len(self.diversity_cache) >= self.diversity_cache_size:
            oldest = min(self.diversity_cache, key=lambda k: self.diversity_cache[k]["timestamp"])
            del self.diversity_cache[oldest]
        self.diversity_cache[code_hash] = {"value": diversity, "timestamp": time.time()}

    # --- Feature scaling ---
    def _update_feature_stats(self, name, value):
        if name not in self.feature_stats:
            self.feature_stats[name] = {"min": value, "max": value, "values": []}
        s = self.feature_stats[name]
        s["min"] = min(s["min"], value)
        s["max"] = max(s["max"], value)
        s["values"].append(value)
        if len(s["values"]) > 1000:
            s["values"] = s["values"][-1000:]

    def _scale_feature_value(self, name, value):
        if name not in self.feature_stats:
            return min(1.0, max(0.0, value))
        s = self.feature_stats[name]
        mn, mx = s["min"], s["max"]
        if mx == mn:
            return 0.5
        return min(1.0, max(0.0, (value - mn) / (mx - mn)))

    def _serialize_feature_stats(self):
        out = {}
        for name, stats in self.feature_stats.items():
            out[name] = {k: (v[-100:] if k == "values" and isinstance(v, list) and len(v) > 100 else v) for k, v in stats.items()}
        return out

    def _deserialize_feature_stats(self, d):
        """Deserialise persisted feature_stats, tolerating malformed entries.

        - Non-dict entries are dropped with a warning so a corrupt
          checkpoint does not crash the reload path.
        - Dict entries missing ``min``/``max``/``values`` are accepted with
          sensible defaults so partially-written stats still load.
        """
        out = {}
        for name, stats in d.items():
            if not isinstance(stats, dict):
                logger.warning(
                    "Dropping malformed feature_stats entry | name=%s type=%s",
                    name, type(stats).__name__,
                )
                continue
            out[name] = {
                "min": float(stats.get("min", 0.0)),
                "max": float(stats.get("max", 1.0)),
                "values": list(stats.get("values", [])),
            }
        return out

    # --- MOQD scoring ---

    def get_moqd_score(self) -> float:
        """Return the MOQD-score: sum of per-cell hypervolumes across all islands."""
        ref = self.config.hypervolume_ref
        cell_fronts: Dict[str, List[List[float]]] = {}
        for island_cell_objs in self.island_cell_objectives:
            for key, objs in island_cell_objs.items():
                # Merge across islands (same cell key may appear in multiple islands)
                combined_key = key
                if combined_key not in cell_fronts:
                    cell_fronts[combined_key] = []
                cell_fronts[combined_key].extend(objs)
        return compute_moqd_score(cell_fronts, ref)

    def get_global_hypervolume(self) -> float:
        """Return the global hypervolume of the union of all Pareto fronts."""
        ref = self.config.hypervolume_ref
        cell_fronts: Dict[str, List[List[float]]] = {}
        for island_cell_objs in self.island_cell_objectives:
            for key, objs in island_cell_objs.items():
                if key not in cell_fronts:
                    cell_fronts[key] = []
                cell_fronts[key].extend(objs)
        return compute_global_hypervolume(cell_fronts, ref)

    def get_pareto_front_summary(self) -> Dict[str, Any]:
        """Return a summary of the MOQD archive state."""
        total_cells = 0
        total_solutions = 0
        for im in self.island_feature_maps:
            for key, id_list in im.items():
                total_cells += 1
                total_solutions += len(id_list)
        return {
            "occupied_cells": total_cells,
            "total_pareto_solutions": total_solutions,
            "moqd_score": self.get_moqd_score(),
            "global_hypervolume": self.get_global_hypervolume(),
        }

    # --- Artifacts ---
    def store_artifacts(self, program_id, artifacts):
        if not artifacts:
            return
        # Respect the ENABLE_ARTIFACTS environment toggle so callers can
        # disable artifact persistence globally. The evaluator already
        # checks this flag before passing artifacts, but external callers
        # (and the direct-API path) rely on the database to honour it.
        if os.environ.get("ENABLE_ARTIFACTS", "true").lower() == "false":
            return
        program = self.get(program_id)
        if not program:
            return
        small, large = {}, {}
        threshold = getattr(self.config, "artifact_size_threshold", 32 * 1024)
        for k, v in artifacts.items():
            (small if self._get_artifact_size(v) <= threshold else large)[k] = v
        if small:
            program.artifacts_json = json.dumps(small, default=self._artifact_serializer)
        if large:
            adir = self._create_artifact_dir(program_id)
            program.artifact_dir = adir
            for k, v in large.items():
                self._write_artifact_file(adir, k, v)

    def get_artifacts(self, program_id):
        program = self.get(program_id)
        if not program:
            return {}
        artifacts = {}
        if program.artifacts_json:
            try:
                artifacts.update(json.loads(program.artifacts_json))
            except json.JSONDecodeError:
                pass
        if program.artifact_dir and os.path.exists(program.artifact_dir):
            artifacts.update(self._load_artifact_dir(program.artifact_dir))
        return artifacts

    def _get_artifact_size(self, v):
        if isinstance(v, str):
            return len(v.encode("utf-8"))
        elif isinstance(v, bytes):
            return len(v)
        return len(str(v).encode("utf-8"))

    def _artifact_serializer(self, obj):
        if isinstance(obj, bytes):
            return {"__bytes__": base64.b64encode(obj).decode("utf-8")}
        raise TypeError(f"Not serializable: {type(obj)}")

    def _create_artifact_dir(self, pid):
        base = getattr(self.config, "artifacts_base_path", None) or (os.path.join(self.config.db_path or ".", "artifacts") if self.config.db_path else "./artifacts")
        d = os.path.join(base, pid)
        os.makedirs(d, exist_ok=True)
        return d

    def _cleanup_old_artifacts(self, checkpoint_path):
        if not self.config.cleanup_old_artifacts:
            return
        arts_base = os.path.join(checkpoint_path, "artifacts")
        if not os.path.isdir(arts_base):
            return
        now = time.time()
        retention = self.config.artifact_retention_days * 86400
        for d in os.listdir(arts_base):
            dp = os.path.join(arts_base, d)
            if os.path.isdir(dp):
                try:
                    if (now - os.path.getmtime(dp)) > retention:
                        shutil.rmtree(dp)
                except Exception:
                    pass

    def _write_artifact_file(self, adir, key, value):
        safe_key = "".join(c for c in key if c.isalnum() or c in "._-") or "artifact"
        fp = os.path.join(adir, safe_key)
        try:
            if isinstance(value, bytes):
                with open(fp, "wb") as f:
                    f.write(value)
            else:
                with open(fp, "w", encoding="utf-8") as f:
                    f.write(str(value))
        except Exception as e:
            logger.warning(f"Failed to write artifact {key}: {e}")

    def _load_artifact_dir(self, adir):
        artifacts = {}
        try:
            for fn in os.listdir(adir):
                fp = os.path.join(adir, fn)
                if os.path.isfile(fp):
                    try:
                        with open(fp, "r", encoding="utf-8") as f:
                            artifacts[fn] = f.read()
                    except UnicodeDecodeError:
                        with open(fp, "rb") as f:
                            artifacts[fn] = f.read()
        except Exception:
            pass
        return artifacts

    def log_prompt(self, program_id, template_key, prompt, responses=None):
        if not self.config.log_prompts:
            return
        if responses is None:
            responses = []
        prompt["responses"] = responses
        if self.prompts_by_program is None:
            self.prompts_by_program = {}
        if program_id not in self.prompts_by_program:
            self.prompts_by_program[program_id] = {}
        self.prompts_by_program[program_id][template_key] = prompt
