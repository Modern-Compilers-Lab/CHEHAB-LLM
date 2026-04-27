"""Program database for FHE-Evolve (MAP-Elites + Islands + MOQD).

This module is the *soul* of the evolutionary loop in FHE-Evolve. It owns
the complete population state during a run, decides which programs are
allowed to reproduce, decides which programs are evicted, and exposes the
sampling primitives the controller uses to build each LLM prompt. The
high-level architecture combines three classical EA ideas:

1. **MAP-Elites (per-cell archive).** Each correct program is hashed to a
   discrete *cell* in a feature grid (dimensions configured via
   ``DatabaseConfig.feature_dimensions`` — typically *complexity* and one
   or more semantic metrics). Within a cell we keep a **Pareto front**
   (multi-objective MAP-Elites, MOQD): rather than a single elite per
   cell we store up to ``pareto_front_max_size`` mutually non-dominated
   programs. New programs entering an existing cell go through
   ``update_pareto_front`` — they may join the front, evict dominated
   members, or be rejected outright.

2. **Islands (parallel sub-populations).** ``num_islands`` independent
   MAP-Elites archives evolve in parallel. Each island has its own
   feature map, hash dedup set, generation counter, and tracked best
   program. Children stay in the parent's island unless
   ``migrate_programs`` runs (see below). The set of all islands forms a
   ring topology for migration.

3. **MOQD score (Σ HV(cell)).** A scalar quality signal computed as the
   sum of per-cell hypervolumes across all islands' Pareto fronts. This
   simultaneously rewards **quality** (better trade-offs inside each cell)
   and **coverage** (more cells filled). The adaptive controller and UCB
   reward bandits consume ``(moqd_after − moqd_before)/(|moqd_before|+ε)``
   in place of a scalar fitness delta — see ``adaptive.py``.

Dual-layer memory (AVO-inspired)
--------------------------------
``self.programs`` stores **every** program, including evaluation failures,
for diagnostic prompt context (so the LLM can see what mutations broke
correctness). The evolutionary pool — ``self.islands``, ``self.archive``,
``self.island_feature_maps``, ``self.island_cell_objectives`` — only
admits programs with explicit ``metrics["correctness"] == 1.0``. This
prevents a runaway cascade where incorrect programs breed more incorrect
children. See ``add_with_status`` for the exact gate.

Deduplication
-------------
Hash-based, *not* embedding-based. ``utils.code_utils.expression_hash``
produces a normalized hash from the VecLang code; ``_expression_hashes``
tracks one set per island. There is no LLM novelty judge — duplicate
detection is deterministic and fully local.

Persistence
-----------
On-disk layout under ``config.db_path``:

* ``metadata.json`` — JSON dict containing the island feature maps, the
  per-cell objective vectors, the island membership lists, the archive
  ids, the global / per-island best ids, the iteration counters, the
  migration counters, and the (downsampled) ``feature_stats``.
* ``programs/{program_id}.json`` — one JSON file per ``Program`` (its
  ``to_dict()`` plus an optional ``prompts`` field when prompt logging
  is enabled).
* ``artifacts/{program_id}/{key}`` — large per-program artifacts
  (binaries or oversized strings) split out from ``Program.artifacts_json``
  when they exceed ``DatabaseConfig.artifact_size_threshold``.

No SQLite, no pickle. Everything round-trips through plain JSON, with
Base64 used only for in-line binary blobs in ``artifacts_json`` (see
``_artifact_serializer``).

Notes
-----
- Hash-based deduplication (normalized expression hash).
- No embedding-based novelty or LLM novelty judge.
- ``Program.embedding`` field intentionally removed.
"""

import base64
import json
import logging
import math
import os
import random
import shutil
import time
import uuid
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

from fhe_evolve.config import DatabaseConfig
from fhe_evolve.utils.code_utils import (
    expression_hash,
    max_min_structural_selection,
)
from fhe_evolve.utils.metrics_utils import (
    get_objective_vector,
    pareto_crowding_sort,
    structural_signature_distance,
)
from fhe_evolve.utils.moqd import (
    update_pareto_front,
    moqd_score as compute_moqd_score,
    global_hypervolume as compute_global_hypervolume,
    hypervolume_2d,
    non_dominated_sort,
)

logger = logging.getLogger(__name__)




@dataclass
class Program:
    """One candidate VecLang program — a single record in the population.

    A ``Program`` is the unit of evolution: it bundles the source code,
    the LLM-described mutation that produced it, the lineage pointer to
    its parent, the evaluation metrics, and any large artifacts (compiled
    output, traces, intermediate IRs) returned by the evaluator. Programs
    live forever in ``ProgramDatabase.programs`` (modulo the population-
    size cap), but only **correct** programs participate in the
    evolutionary pool (islands, archive, MAP-Elites cells).

    Lifecycle:

    1. Created by the controller / process_parallel sampler (initial
       seeds) or by the LLM mutation step (children).
    2. Evaluated by ``evaluate_veclang.py``, which fills in ``metrics``
       (correctness, latency, op counts, etc.) and possibly ``error``.
    3. Submitted via ``ProgramDatabase.add_with_status`` — assigned an
       island, hashed for dedup, and (if correct) routed to a feature cell.
    4. Persisted to ``programs/{id}.json`` if a checkpoint path is set.
    5. May be evicted later by ``_enforce_population_limit`` (worst-first)
       or by Pareto-front replacement inside its cell.
    """

    id: str  # Globally unique program id (uuid4 hex string by convention).
    code: str  # The VecLang expression — the *genome* of evolution. The expression hash of this string is the dedup key per island.
    changes_description: str = ""  # Free-form natural-language summary of how this program differs from its parent. Set by the LLM mutation step or copied from metadata for legacy records.
    language: str = "veclang"  # Source language tag. Currently always "veclang"; reserved for future multi-language support.

    parent_id: Optional[str] = None  # Lineage pointer; ``None`` for seed programs. Used to traverse evolution traces, locate the originating island via ``self.programs[parent_id].metadata["island"]``, and find recent failed siblings via :meth:`get_recent_failed_children`.
    generation: int = 0  # Distance (in mutation hops) from the original seed. Seeds are 0; child = parent.generation + 1 by controller convention.
    timestamp: float = field(default_factory=time.time)  # Wall-clock creation time (Unix epoch seconds). Used as a deterministic tiebreaker in :meth:`_is_better` when both programs lack metrics.
    iteration_found: int = 0  # The outer-loop iteration number at which this program was added. Drives ordering of failed-children lists and feeds evolution-trace exports.

    metrics: Dict[str, float] = field(default_factory=dict)  # Evaluator output. Canonical keys: ``correctness`` (1.0 == passes all tests; admission gate), ``error`` / ``error_category`` (failure tag, presence == diagnostic-only), plus any objectives configured in ``DatabaseConfig.objectives`` (e.g. ``noise``, ``mult_depth``, ``rotations``). May also carry ``operation_counts`` (dict of op-name → count) used by structural-distance heuristics.
    complexity: float = 0.0  # Optional scalar complexity score (legacy field). The MAP-Elites ``complexity`` feature dimension is currently computed from ``len(code)`` in :meth:`_calculate_feature_coords` rather than this field, but the field is preserved for backwards compatibility and downstream consumers.
    diversity: float = 0.0  # Optional scalar diversity score (legacy field). The live MAP-Elites diversity coordinate is computed via :meth:`_get_cached_diversity` against a maintained reference set, not this field.
    metadata: Dict[str, Any] = field(default_factory=dict)  # Free-form bag for orthogonal flags. Special keys honoured by this module: ``island`` (int — owning island, set by ``add_with_status``); ``migrant`` (bool — flags a copy created by :meth:`migrate_programs` so it isn't migrated again); ``changes_description`` / ``changes`` (legacy fallbacks read by :meth:`from_dict`).
    prompts: Optional[Dict[str, Any]] = None  # Optional record of the LLM prompts that produced this program; only populated when ``DatabaseConfig.log_prompts`` is true. Most prompts live in ``ProgramDatabase.prompts_by_program`` and are folded into JSON at save time — this field is a fallback for direct callers.

    # Artifact storage
    artifacts_json: Optional[str] = None  # JSON-encoded blob of *small* artifacts (under ``artifact_size_threshold``). Binary values are Base64-wrapped via :meth:`ProgramDatabase._artifact_serializer`.
    artifact_dir: Optional[str] = None  # Filesystem path to a directory of *large* artifacts (one file per artifact key). ``None`` when no oversized artifacts were stored.

    # No embedding field — hash-based dedup only

    def to_dict(self) -> Dict[str, Any]:
        """Serialise this ``Program`` to a plain JSON-safe dict.

        Returns:
            A ``Dict[str, Any]`` produced by :func:`dataclasses.asdict`,
            including every field declared above. Used by both the
            on-disk persistence path (``programs/{id}.json``) and any
            in-memory introspection.

        Called by:
            :meth:`ProgramDatabase._save_program`,
            :meth:`Program.from_dict` round-trip tests, and direct callers
            in ``evolution_trace.py`` / ``scripts/visualizer.py``.
        """
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Program":
        """Reconstruct a ``Program`` from a JSON-loaded dict, tolerating legacy keys.

        Two legacy concerns are handled:

        1. ``changes_description`` is a recent field. Older checkpoints
           stored the same information under ``metadata["changes_description"]``
           or ``metadata["changes"]``. We pull from those if the top-level
           field is missing, falling back to the literal string ``"empty"``.
        2. Newer (or older) checkpoints may carry fields we do not know
           about. We filter ``data`` to the current dataclass field set so
           unknown keys do not raise ``TypeError`` from ``cls(**...)``.

        Args:
            data: JSON-decoded dict, typically the contents of
                ``programs/{id}.json``.

        Returns:
            A populated ``Program`` instance.

        Called by:
            :meth:`ProgramDatabase.load` while iterating ``programs/`` on
            warm restart.
        """
        # Legacy migration: pull changes_description out of metadata if missing.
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

        # Drop any unknown keys so we don't blow up on schema drift.
        valid_fields = {f.name for f in fields(cls)}
        filtered_data = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered_data)


@dataclass
class AddProgramResult:
    """Status object returned by :meth:`ProgramDatabase.add_with_status`.

    Distinguishes the three possible outcomes of an insertion:

    * **Accepted** — passed the dedup hash, passed the strict correctness
      gate, and joined the evolutionary pool (an island + possibly a
      Pareto-cell front). ``accepted=True``, ``reason="accepted"``.
    * **Diagnostic-only** — failed the correctness gate (missing,
      ``< 1.0``, or carrying an ``error`` key). The program is still
      stored in ``self.programs`` for prompt context, but never enters
      islands / archive / MAP-Elites. ``accepted=False``,
      ``reason="diagnostic_only"``.
    * **Rejected (duplicate)** — its expression hash is already known on
      the target island. Not stored at all. ``accepted=False``,
      ``reason="duplicate_hash"``.

    Callers (notably ``process_parallel.py``) gate every "accepted child"
    side effect — adaptive-state updates, evolution tracing, pattern
    extraction, target-score checks, early-stopping signals — on the
    ``accepted`` boolean. Failures must NOT trigger those.
    """

    program_id: str  # The id of the program that was offered.
    accepted: bool  # ``True`` iff the program joined the evolutionary pool. NOT mere storage — diagnostic-only inserts return ``False`` here.
    island_idx: int  # The (modulo-corrected) island the program targeted.
    reason: str  # Human-readable outcome tag — one of ``"accepted"``, ``"diagnostic_only"``, ``"duplicate_hash"``. Used for logging and test assertions.
    expression_hash: Optional[str] = None  # Normalised-AST hash of ``program.code`` (set even for rejects so the controller can deduplicate at higher levels).
    # MOQD-score snapshot bracketing this insertion. The MOQD score is the
    # sum of per-cell hypervolumes (Σ HV(cell)) — it rewards both Pareto-front
    # quality within cells and coverage across cells, which matches the
    # MAP-Elites architecture. ``moqd_before`` is the value before the call,
    # ``moqd_after`` after. For rejected / diagnostic inserts they are equal.
    # Used by the adaptive controller and UCB rewards in place of scalar
    # fitness deltas.
    moqd_before: float = 0.0  # Σ HV(cell) immediately before this insertion.
    moqd_after: float = 0.0  # Σ HV(cell) immediately after this insertion. ``moqd_after == moqd_before`` for diagnostic / duplicate inserts.


class ProgramDatabase:
    """In-memory population store + MAP-Elites + Islands + MOQD archive.

    Owns the complete evolutionary state for a single FHE-Evolve run.
    Responsibilities:

    * **Storage** — every program ever offered (correct or failed) is
      stored in ``self.programs`` keyed by ``Program.id``. The dual-layer
      design separates this *diagnostic-context* layer from the *committed
      lineage* layer (islands + archive + MAP-Elites cells).
    * **Deduplication** — ``self._expression_hashes[island]`` blocks two
      programs with the same normalised AST hash from being admitted to
      the same island.
    * **MAP-Elites archive** — ``self.island_feature_maps[island]``
      partitions correct programs into discrete feature cells, with each
      cell holding a *Pareto front* (multi-objective MAP-Elites).
    * **Sampling** — exposes :meth:`sample_from_island`,
      :meth:`sample_crossover_partner`, :meth:`get_top_programs`, and
      :meth:`get_best_program` for the controller / process_parallel
      driver. Sampling distributions blend MOQD cell hypervolume,
      NSGA-II crowding distance, and structural distance to the island
      anchor — see method docstrings for the exact mixing rules.
    * **Migration** — periodically copies non-elite programs between
      islands in a ring topology (:meth:`migrate_programs`).
    * **Persistence** — JSON checkpoints under ``config.db_path``; see
      :meth:`save` and :meth:`load`.

    Lifecycle:

    1. Constructed from a ``DatabaseConfig``. If ``config.db_path`` exists,
       a previous checkpoint is loaded automatically.
    2. The controller calls :meth:`add` / :meth:`add_with_status` for
       every program produced (seeds, children, crossover offspring).
    3. ``process_parallel`` loops over :meth:`sample_from_island` to draw
       parents for each LLM mutation step, occasionally invoking
       :meth:`should_migrate` and :meth:`migrate_programs`.
    4. The controller persists the database via :meth:`save` at every
       checkpoint and on completion.

    Key state:
        config: The owning ``DatabaseConfig`` (immutable after init).
        programs: Master ``id → Program`` map. Contains failures.
        islands: ``num_islands`` sets of program ids — only correct.
        island_feature_maps: Per-island MAP-Elites grids.
        island_cell_objectives: Parallel storage of objective vectors.
        archive: Global elite set, capped at ``config.archive_size``.
        moqd_score: Σ HV(cell) — recomputed on every correct insert.

    Invariants (enforced throughout the module):

    * Every id in ``self.islands[i]`` lives in ``self.programs``.
    * Every id in any cell front lives in ``self.programs``.
    * ``self.programs[pid].metadata["island"] == i`` whenever
      ``pid in self.islands[i]``.
    * The ``correctness == 1.0`` gate is enforced *symmetrically* in
      :meth:`add_with_status` (live path) and
      :meth:`_is_evolutionary_candidate` (warm-restart path) — failed
      programs never reach an island in either path.
    * Hash-based dedup applies *per island*, not globally — the same
      expression may legitimately appear once per island.
    """

    def __init__(self, config: DatabaseConfig):
        """Construct an empty database (or warm-restart from ``config.db_path``).

        Args:
            config: ``DatabaseConfig`` carrying island count, feature
                dimensions, bin counts, archive size, population cap,
                migration parameters, hypervolume reference point,
                Pareto-front cap, persistence path, RNG seed, dedup flag,
                and inspiration-selection mode.
        """
        self.config = config
        self.programs: Dict[str, Program] = {}

        # --- MOQD: per-cell Pareto fronts ---
        # island_feature_maps[island][cell_key] = list of program IDs (Pareto front).
        # Each list is the set of currently non-dominated program ids inside
        # that island×cell. Cell keys are produced by
        # ``_feature_coords_to_key`` ("-".join of bin indices).
        self.island_feature_maps: List[Dict[str, List[str]]] = [
            {} for _ in range(config.num_islands)
        ]
        # Parallel storage of objective vectors per cell for fast Pareto operations.
        # island_cell_objectives[island][cell_key] = list of objective vectors
        # (parallel to island_feature_maps; index i in both lists refers to
        # the same program). Kept separate so update_pareto_front never has
        # to touch self.programs and we avoid quadratic dict lookups during
        # dominance checks.
        self.island_cell_objectives: List[Dict[str, List[List[float]]]] = [
            {} for _ in range(config.num_islands)
        ]
        # Per-cell hypervolume cache parallel to ``island_cell_objectives``.
        # ``island_cell_hvs[island_idx][cell_key] = float`` is the cached
        # ``hypervolume_2d(cell_objs, hypervolume_ref)`` for that cell's
        # current Pareto front. Maintained incrementally:
        # :meth:`add_with_status` updates the single touched cell's entry
        # and :meth:`_enforce_population_limit` updates each cell that
        # loses a front member. ``self.moqd_score`` is the running sum
        # over this cache; both are re-derived from
        # ``island_cell_objectives`` on warm restart via
        # :meth:`_rebuild_moqd_cache`.
        self.island_cell_hvs: List[Dict[str, float]] = [
            {} for _ in range(config.num_islands)
        ]

        # MOQD score (Σ HV(cell) across all islands' cells) maintained
        # incrementally via the ``island_cell_hvs`` cache: every cell
        # mutation adds the delta to ``self.moqd_score`` directly so a
        # full O(total_cells × front_size × log front_size) recompute
        # only happens on warm restart. The Pareto-MOQD pipeline uses
        # ``(moqd_after - moqd_before) / (|moqd_before| + ε)`` as the
        # canonical reward / control signal in place of scalar fitness
        # deltas. This rewards quality (better fronts within a cell) and
        # coverage (more cells filled) jointly. Initial value is 0
        # (empty archive).
        self.moqd_score: float = 0.0

        # Resolve scalar bin count. ``config.feature_bins`` may be an int
        # (single value applied to every dimension) or a dict (per-dim
        # override resolved further down into ``feature_bins_per_dim``).
        if isinstance(config.feature_bins, int):
            self.feature_bins = config.feature_bins
        else:
            # Default scalar fallback when the config is a per-dim dict.
            self.feature_bins = 10

        # Per-island sets of program ids that passed the correctness gate.
        # Disjoint by construction (a program id only ever belongs to one
        # island). Used as the candidate pool for parent / inspiration
        # sampling.
        self.islands: List[Set[str]] = [set() for _ in range(config.num_islands)]
        # Round-robin index used by add_with_status when no parent / explicit
        # target is supplied. Advanced via :meth:`next_island`.
        self.current_island: int = 0
        # Per-island generation counter. Incremented by the controller after
        # each successful child evaluation on that island; drives migration
        # cadence via :meth:`should_migrate`.
        self.island_generations: List[int] = [0] * config.num_islands
        # Generation index of the last completed migration sweep. Compared
        # against ``max(island_generations)`` to decide when to migrate.
        self.last_migration_generation: int = 0
        # Migration cadence (in generations). Defaults to 10 if the config
        # field is absent — kept lenient for legacy DatabaseConfig objects.
        self.migration_interval: int = getattr(config, "migration_interval", 10)
        # Fraction of each island's non-elite population copied during a
        # migration sweep. Defaults to 10%.
        self.migration_rate: float = getattr(config, "migration_rate", 0.1)
        # Global elite archive — bounded set of "good" program ids,
        # independent of MAP-Elites cells. Capped at ``config.archive_size``
        # via NSGA-II eviction in :meth:`_update_archive`.
        self.archive: Set[str] = set()
        # Tracked global Pareto-best program id. Updated only when a strictly
        # dominating program enters; consulted by :meth:`get_best_program`.
        self.best_program_id: Optional[str] = None
        # Per-island best program ids, used as anchors for structural
        # distance, crossover partner selection, and migration elitism.
        self.island_best_programs: List[Optional[str]] = [None] * config.num_islands
        # Highest ``iteration_found`` ever observed; advances monotonically.
        self.last_iteration: int = 0

        # Optional handle on the AdaptiveController owned by the
        # process-parallel controller. Wired in by the controller after
        # it instantiates both objects so the quality-weighted sampler
        # can read offspring counts without an explicit parameter on
        # every call. ``None`` => offspring penalty silently disabled.
        self.adaptive_controller = None

        # Warm-restart from a previous run if a checkpoint dir exists.
        if config.db_path and os.path.exists(config.db_path):
            self.load(config.db_path)

        # Lazy prompt log: id → template_key → prompt dict. Populated by
        # :meth:`log_prompt` only when ``config.log_prompts`` is true; else
        # remains ``None`` and is skipped during persistence.
        self.prompts_by_program: Dict[str, Dict[str, Dict[str, str]]] = None

        # Deterministic mode for tests / reproducible runs.
        if config.random_seed is not None:
            random.seed(config.random_seed)

        # Hash-based deduplication set (per island).
        # Each set stores normalised expression hashes of the programs
        # currently living in that island. Rebuilt from ``self.islands`` on
        # warm restart so stale failures never block fresh code.
        self._expression_hashes: List[Set[str]] = [set() for _ in range(config.num_islands)]

        # Diversity caching infrastructure.
        # ``diversity_cache`` maps ``hash(code) → {value, timestamp}`` for
        # the diversity-bin computation. The reference set is a sampled
        # subset of programs against which a candidate's diversity is
        # measured.
        self.diversity_cache: Dict[int, Dict[str, Union[float, float]]] = {}
        # LRU cap for the diversity cache; oldest entry is evicted by
        # timestamp when this size is reached.
        self.diversity_cache_size: int = 1000
        self.diversity_reference_set: List[str] = []
        # Number of programs to retain in the diversity reference set
        # (greedy max-min sampling, see :meth:`_update_diversity_reference_set`).
        self.diversity_reference_size: int = getattr(config, "diversity_reference_size", 20)

        # Feature scaling infrastructure.
        # ``feature_stats[name] = {"min", "max", "values"}`` — running
        # min/max plus a sliding window of recent values for adaptive
        # min-max normalisation (the ``"minmax"`` method).
        self.feature_stats: Dict[str, Dict[str, Union[float, float, List[float]]]] = {}
        self.feature_scaling_method: str = "minmax"

        # Per-dimension bin counts. If ``config.feature_bins`` is itself a
        # dict, treat it as the override; otherwise broadcast the scalar.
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
        """Compute the normalised AST hash of a VecLang expression.

        Thin wrapper over :func:`utils.code_utils.expression_hash`. The
        normalisation is deterministic and structure-aware — semantically
        identical expressions written with different whitespace / operand
        order should hash to the same value.

        Args:
            code: The VecLang source string.

        Returns:
            A short hex hash string suitable for use as a dedup key.

        Called by:
            :meth:`add_with_status`, :meth:`load` (rebuilding hash sets).
        Calls:
            :func:`fhe_evolve.utils.code_utils.expression_hash`.
        """
        return expression_hash(code)

    def _is_novel_hash(self, expr_hash: str, island_idx: int) -> bool:
        """Return True iff this hash is *not* present on the given island.

        Implements per-island novelty: the same expression may legitimately
        appear once in each island, but never twice within the same one.
        Honours ``DatabaseConfig.dedup_enabled`` — when dedup is disabled
        every hash is treated as novel and the dedup set is never written
        to (see :meth:`add_with_status`).

        Args:
            expr_hash: Hash returned by :meth:`_get_expression_hash`.
            island_idx: Target island index.

        Returns:
            ``True`` if the program may proceed; ``False`` if it should be
            rejected as a duplicate.

        Called by:
            :meth:`add_with_status`.
        """
        if not self.config.dedup_enabled:
            return True
        return expr_hash not in self._expression_hashes[island_idx]

    # ------------------------------------------------------------------
    # Core CRUD
    # ------------------------------------------------------------------

    def add_with_status(
        self, program: Program, iteration: int = None, target_island: Optional[int] = None
    ) -> AddProgramResult:
        """Submit a program for admission, returning a structured outcome.

        This is the canonical mutation point of the evolutionary state
        machine. The flow is:

        1. **Island routing.** If ``target_island`` is given, use it.
           Else if the program has a parent, use the parent's recorded
           island so children stay on their parent's island. Else fall
           back to ``self.current_island``. The result is recorded in
           ``program.metadata["island"]`` for later sampling.
        2. **Hash dedup.** Compute the expression hash; if it already
           exists on the target island and ``dedup_enabled`` is set,
           reject with ``reason="duplicate_hash"`` (the program is *not*
           stored anywhere).
        3. **Universal storage.** Place the program in ``self.programs``
           regardless of correctness — failures are kept as diagnostic
           context for the LLM.
        4. **Strict correctness gate.** A program enters the evolutionary
           pool (islands + archive + MAP-Elites) iff it has
           ``metrics["correctness"] == 1.0`` *and* no ``metrics["error"]``
           key. Anything else is "diagnostic_only".
        5. **MAP-Elites cell update (correct only).** Compute feature
           coordinates, derive a cell key, and either (a) start a new
           cell with this program, or (b) call ``update_pareto_front``
           to merge it into the existing cell front (possibly evicting
           dominated members). Strict Pareto admission only — a
           correct program lacking an objective vector is demoted to
           diagnostic-only via the second gate above; there is no
           scalar ``_is_better`` fallback at the cell level.
        6. **Archive / best-program updates** (correct only).
        7. **Population cap.** :meth:`_enforce_population_limit` prunes
           NSGA-II-worst programs, protecting the global best and the
           just-added program.
        8. **Persistence.** If a ``db_path`` is configured, the program's
           JSON file is written immediately. The metadata file is *not*
           rewritten on every add (only on :meth:`save`).
        9. **MOQD score recompute** (correct only) — diagnostic-only
           inserts cannot change the score so we skip the recompute.

        Args:
            program: The program to admit. Must already be evaluated (its
                ``metrics`` populated by ``evaluate_veclang.py``).
            iteration: Optional outer-loop iteration index. When given,
                stamps ``program.iteration_found`` and bumps
                ``self.last_iteration``.
            target_island: Optional explicit island override. Used by
                :meth:`migrate_programs` and the rare cross-island
                placement paths.

        Returns:
            ``AddProgramResult`` recording the program id, accept flag,
            island index, reason tag, expression hash, and the MOQD score
            bracket (``moqd_before`` / ``moqd_after``). The MOQD bracket
            powers the adaptive controller's reward signal — see
            ``adaptive.py``.

        Called by:
            :meth:`add` (thin wrapper), ``controller.py`` (initial seed
            insertion + post-evaluation admission), ``process_parallel.py``
            (parallel evaluation result handling), :meth:`migrate_programs`
            (via the recursive ``self.add(copy, target_island=t)`` call).
        Calls:
            :meth:`_get_expression_hash`, :meth:`_is_novel_hash`,
            :meth:`_calculate_feature_coords`,
            :meth:`_feature_coords_to_key`,
            :func:`fhe_evolve.utils.metrics_utils.get_objective_vector`,
            :func:`fhe_evolve.utils.moqd.update_pareto_front`,
            :meth:`_is_better`, :meth:`_update_archive`,
            :meth:`_update_best_program`, :meth:`_update_island_best_program`,
            :meth:`_enforce_population_limit`, :meth:`_save_program`,
            :meth:`_compute_moqd_score`.
        """
        # Stamp the iteration on the program and advance the monotonic
        # counter used by ordering and trace exports.
        if iteration is not None:
            program.iteration_found = iteration
            self.last_iteration = max(self.last_iteration, iteration)

        # Determine target island: explicit > parent's island > current.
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

        # Wrap defensively in case a caller passed an out-of-range index.
        island_idx = island_idx % len(self.islands)
        # Persist the assigned island on the program so future routing
        # (e.g. children inheriting their parent's island) is consistent.
        program.metadata["island"] = island_idx

        expr_hash = self._get_expression_hash(program.code)
        # Snapshot the MOQD score *before* any mutation so the result
        # object can carry an honest before/after bracket. The adaptive
        # controller turns this into a per-insertion reward signal.
        moqd_before = self.moqd_score

        # Hash-based novelty check — per-island. Same expression may
        # appear once per island legitimately, but never twice within one.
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
                moqd_before=moqd_before,
                moqd_after=moqd_before,
            )

        # Register the hash for future dedup checks — only when dedup is
        # enabled, to keep the set size bounded otherwise.
        #
        # DESIGN DECISION (intentional): the hash is registered BEFORE the
        # correctness gate runs below. A program that fails semantic
        # equivalence permanently blocks its normalised expression on
        # this island — the same expression cannot be retried even if
        # the evaluator's verdict would now change (e.g. after a
        # reference-program swap or a non-deterministic verifier flip).
        # We accept this asymmetry because:
        #   1. Re-trying a known-failed expression burns evaluator
        #      budget on a candidate the LLM has already produced and
        #      that the database already has the diagnostic for.
        #   2. The failed expression is still in ``self.programs`` so
        #      it shows up in the prompt's failed-children section,
        #      which is the channel for "stop generating this".
        #   3. Cross-island migration uses a fresh UUID per copy, so a
        #      failure on island A does not block the same expression
        #      from being explored on island B.
        # Caveat: warm restart re-derives the per-island hash sets from
        # live (correct) island members only — see
        # :meth:`_rebuild_expression_hashes_with_failures` (called by
        # :meth:`load`), which re-replays failed-program hashes back
        # into the dedup sets so the live and restart behaviour match.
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

        # Layer-2 storage: ALL programs (incl. failures) live here for
        # diagnostic-context use in prompt building.
        self.programs[program.id] = program

        # Strict correctness gate for the evolutionary pool. Admission
        # REQUIRES an explicit ``correctness == 1.0`` in the metrics dict.
        # Anything else — missing, partial, or an ``error`` field — keeps
        # the program in ``self.programs`` as diagnostic-only and out of
        # islands and the archive.
        metrics = program.metrics or {}
        has_error = "error" in metrics
        correctness = metrics.get("correctness") if metrics else None

        if has_error or correctness is None:
            # Either the evaluator surfaced an explicit error tag, or the
            # correctness key is absent entirely → treat as failure.
            is_correct = False
        else:
            try:
                # Strict equality with 1.0 — partial-credit metrics
                # (e.g. 0.95) deliberately do NOT pass the gate.
                is_correct = float(correctness) == 1.0
            except (TypeError, ValueError):
                # Non-numeric correctness → treat as failure.
                is_correct = False

        if is_correct:
            # Pareto-only admission: every correct program MUST carry a
            # valid 2-D objective vector for the configured objectives.
            # No scalar fallback exists — production always uses two
            # objectives and the database refuses to admit anything that
            # doesn't. Programs missing the objectives are demoted to
            # diagnostic-only so they remain visible to the prompt
            # builder but never enter islands / archive / cells.
            obj_vec = get_objective_vector(program.metrics, self.config.objectives)
            if obj_vec is None:
                logger.warning(
                    "Program %s passed the correctness gate but has no "
                    "objective vector for keys=%s — demoting to "
                    "diagnostic-only. (Pareto-MOQD requires every "
                    "configured objective; check your evaluator's metrics dict.)",
                    program.id, list(self.config.objectives),
                )
                is_correct = False

        if is_correct:
            # Layer 1: correct program → full evolutionary participation.
            # Map the program into a discrete cell in the MAP-Elites grid.
            feature_coords = self._calculate_feature_coords(program)
            feature_key = self._feature_coords_to_key(feature_coords)

            # --- MOQD: Pareto-based cell update ---
            # Multi-objective MAP-Elites: each cell holds a Pareto front
            # rather than a single elite. ``update_pareto_front`` enforces
            # non-domination + an optional cap. ``obj_vec`` is guaranteed
            # non-None by the demotion guard above.
            island_feature_map = self.island_feature_maps[island_idx]
            island_cell_objs = self.island_cell_objectives[island_idx]
            island_cell_hvs = self.island_cell_hvs[island_idx]
            ref = list(self.config.hypervolume_ref)
            # Snapshot the pre-mutation HV for the touched cell (0.0 for
            # a never-seen cell). The incremental MOQD update at the end
            # of this branch reads ``old_hv`` and the freshly recomputed
            # ``new_hv`` to apply ``moqd_score += new_hv - old_hv``.
            old_hv = island_cell_hvs.get(feature_key, 0.0)

            # Track whether the program was admitted into an existing
            # cell (vs. opening a new cell), and the front-size delta,
            # so we can emit a productive-progress INFO log alongside
            # the existing "New MAP-Elites cell occupied" line. Without
            # this, intra-cell Pareto improvements are silent and a
            # productive run can look idle in the logs.
            existing_cell_improvement = False
            front_size_before = 0
            front_size_after = 0

            if feature_key not in island_feature_map:
                # New cell — initialise with this program. Pure coverage
                # gain for MOQD: the cell's HV jumps from 0 to its full
                # value. ``old_hv`` is already 0.0 above.
                island_feature_map[feature_key] = [program.id]
                island_cell_objs[feature_key] = [list(obj_vec)]
                coords_dict = {
                    self.config.feature_dimensions[i]: feature_coords[i]
                    for i in range(len(feature_coords))
                }
                logger.info("New MAP-Elites cell occupied in island %d: %s", island_idx, coords_dict)
            else:
                # Existing cell — Pareto-front insertion.
                front_ids = island_feature_map[feature_key]
                front_objs = island_cell_objs.get(feature_key, [])

                # Clean stale entries (programs deleted elsewhere by the
                # population-size enforcer or by archive eviction). This
                # keeps the front lists honest before passing them through
                # the Pareto comparator.
                clean_ids, clean_objs = [], []
                for pid, ov in zip(front_ids, front_objs):
                    if pid in self.programs:
                        clean_ids.append(pid)
                        clean_objs.append(ov)

                # update_pareto_front returns the new front + the list of
                # evicted ids (members the new program dominated, plus
                # any over-cap members trimmed by crowding).
                new_objs, new_ids, evicted = update_pareto_front(
                    clean_objs, clean_ids,
                    obj_vec, program.id,
                    max_size=self.config.pareto_front_max_size,
                )
                island_feature_map[feature_key] = new_ids
                island_cell_objs[feature_key] = new_objs

                # Eviction propagates: programs kicked off the cell front
                # also leave the island membership set (they are no longer
                # part of the evolutionary pool, even though they remain
                # in self.programs for diagnostic purposes).
                for eid in evicted:
                    self.islands[island_idx].discard(eid)

                # Record whether *this* program made it onto the front.
                # Programs that fail to dominate or fill a non-dominated
                # niche are silently dropped by ``update_pareto_front``;
                # we only log when the program was actually admitted.
                if program.id in new_ids:
                    existing_cell_improvement = True
                    front_size_before = len(clean_ids)
                    front_size_after = len(new_ids)

            # --- Incremental MOQD update for the touched cell ---
            # We re-derive the cell's HV exactly once here (a single
            # ``hypervolume_2d`` call on the post-mutation front) instead
            # of summing over every island×cell. ``new_hv`` collapses to
            # 0.0 for empty fronts (evicted-empty cell) so the math
            # degrades gracefully.
            post_objs = island_cell_objs.get(feature_key) or []
            new_hv = hypervolume_2d(post_objs, ref) if post_objs else 0.0
            if new_hv > 0.0:
                island_cell_hvs[feature_key] = new_hv
            else:
                # Empty / collapsed-to-zero cell — drop the cache entry
                # so ``moqd_score`` stays consistent with the cell map.
                island_cell_hvs.pop(feature_key, None)
            self.moqd_score += new_hv - old_hv

            # Productive-progress log for intra-cell improvements (the
            # new-cell branch already logs above). Without this, a long
            # run that mostly sharpens existing cells looks idle in the
            # logs even though MOQD is climbing every iteration.
            if existing_cell_improvement:
                logger.info(
                    "Pareto front improved in cell %s on island %d: "
                    "front size %d -> %d, HV %.4g -> %.4g (delta=%+.4g)",
                    feature_key, island_idx,
                    front_size_before, front_size_after,
                    old_hv, new_hv, new_hv - old_hv,
                )

            # Optional debug-only drift check. Recomputes MOQD from
            # scratch every ``debug_moqd_verification_period`` accepted
            # inserts and asserts it matches the incremental cache.
            # O(all_cells × front_size) per check — never enable in
            # production. ``getattr`` keeps the path safe on older
            # configs that pre-date the flag.
            if getattr(self.config, "debug_moqd_verification", False):
                period = max(
                    1,
                    int(getattr(
                        self.config, "debug_moqd_verification_period", 50,
                    )),
                )
                # Use the per-instance accept counter as the trigger so
                # the check fires at a stable cadence regardless of how
                # many candidates the controller submits per iteration.
                self._moqd_verify_counter = (
                    getattr(self, "_moqd_verify_counter", 0) + 1
                )
                if self._moqd_verify_counter % period == 0:
                    fresh = self._compute_moqd_score()
                    drift = abs(self.moqd_score - fresh)
                    if drift > 1e-6 * max(1.0, abs(fresh)):
                        # Assertion-style failure; surface as ERROR so
                        # the user sees it during the dev run that
                        # introduced the drift.
                        logger.error(
                            "MOQD drift detected | incremental=%.6f "
                            "fresh=%.6f delta=%.6e (n_checks=%d)",
                            self.moqd_score, fresh, drift,
                            self._moqd_verify_counter,
                        )
                        raise AssertionError(
                            f"MOQD drift: incremental={self.moqd_score} "
                            f"fresh={fresh} delta={drift}"
                        )

            # Island membership and bookkeeping for the (now-correct)
            # program. Order matters: archive update reads
            # ``self.programs[pid].metrics``, so we add to the island
            # first to keep invariants tight.
            self.islands[island_idx].add(program.id)
            self._update_archive(program)
            self._update_best_program(program)
            self._update_island_best_program(program, island_idx)

            # Crossover-signal cache invalidation. ``D_k`` depends on
            # the island's correct-program set, which just changed.
            # ``_update_island_best_program`` handles ``Δ_k`` / ``Δ_max``
            # invalidation when the best actually moves.
            ac = getattr(self, "adaptive_controller", None)
            if ac is not None and hasattr(ac, "mark_island_population_dirty"):
                try:
                    ac.mark_island_population_dirty(island_idx)
                except Exception:
                    pass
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

        # ``self.moqd_score`` was already updated incrementally inside
        # the ``is_correct`` branch above (per-cell HV delta added once).
        # Diagnostic-only inserts never touch ``island_cell_objectives``,
        # so the running total is correct without any further work here.
        moqd_after = self.moqd_score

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
            moqd_before=moqd_before,
            moqd_after=moqd_after,
        )

    def add(
        self, program: Program, iteration: int = None, target_island: Optional[int] = None
    ) -> str:
        """Convenience wrapper around :meth:`add_with_status` returning just the id.

        Used by callers that don't care whether the program was accepted
        (e.g. tests, simple seed insertion) and only need the id back.

        Args:
            program: The program to admit.
            iteration: Optional iteration index — see :meth:`add_with_status`.
            target_island: Optional explicit island override.

        Returns:
            The program id (always — even if the program was rejected
            or stored as diagnostic-only).

        Called by:
            ``controller.py`` (initial seed), ``process_parallel.py``
            (best-of-island seeding for new islands), :meth:`migrate_programs`
            (creating migrant copies), many tests.
        Calls:
            :meth:`add_with_status`.
        """
        result = self.add_with_status(
            program,
            iteration=iteration,
            target_island=target_island,
        )
        return result.program_id

    def get(self, program_id: str) -> Optional[Program]:
        """Return the ``Program`` for ``program_id`` or ``None`` if absent.

        Args:
            program_id: The id to look up.

        Returns:
            The matching ``Program`` (which may be a diagnostic-only
            failure) or ``None``.

        Called by:
            :meth:`store_artifacts`, :meth:`get_artifacts`, the controller
            and process_parallel for lineage walks, evolution-trace
            exports, and tests.
        """
        return self.programs.get(program_id)

    def sample_from_island(
        self, island_id: int, num_inspirations: Optional[int] = None,
        adaptive_controller: Optional[Any] = None,
        alpha: Optional[float] = None,
    ) -> Tuple[Program, List[Program]]:
        """Draw one parent + a list of inspiration programs from an island.

        Single α-driven parent path: the parent is always sampled via
        :meth:`_sample_from_island_weighted` (HV-weighted cell pick + the
        log-space α-blended quality/diversity within-cell weighting).
        There is no coin-flip mixture, no static archive branch, and no
        uniform-random branch — every "exploration vs exploitation"
        behaviour is encoded in α via the log-blend, scaled by the
        offspring penalty inside :meth:`_quality_diverse_weights`.

        Inspirations are drawn uniformly at random from the rest of the
        island (the empty-island fallback uses
        :meth:`_sample_inspirations` for the structurally-diverse picks).

        Args:
            island_id: Target island. Wrapped modulo island count.
            num_inspirations: Inspiration count. Defaults to 5.
            adaptive_controller: Optional controller exposing
                ``compute_alpha(island_id)``. When supplied, its alpha
                **overrides** the ``alpha`` kwarg (the controller is the
                canonical source of truth for the per-island exploit
                axis). If both are passed, a ``WARNING`` is emitted at
                the call site so the override is not silent — pass
                either ``adaptive_controller`` for adaptive runs OR
                ``alpha`` for tests / static-mode runs, not both.
            alpha: Within-cell quality/structural blend factor in [0, 1].
                Used when no adaptive controller is wired in (tests,
                static-mode runs). ``1`` = pure quality (HV × log-time);
                ``0`` = pure structural distance to the anchor cloud.
                ``None`` (default) means "not supplied"; the function
                resolves it to ``1.0`` when no controller is wired in,
                and warns + ignores it when one is. **Ignored** when
                ``adaptive_controller`` is also supplied.

        Returns:
            ``(parent, inspirations)``.

        Called by:
            ``process_parallel.py`` (single sampling site).
        Calls:
            :meth:`_sample_random_parent`, :meth:`_sample_inspirations`,
            :meth:`_sample_from_island_weighted`,
            ``adaptive_controller.compute_alpha`` when supplied.
        """
        island_id = island_id % len(self.islands)
        island_programs = list(self.islands[island_id])

        if not island_programs:
            # Island is genuinely empty — fall back to a global random
            # sample for the parent and structural inspirations for the
            # context list. Callers that require strict island-locality
            # should check ``self.islands[island_id]`` themselves before
            # calling.
            parent = self._sample_random_parent()
            insp_count = num_inspirations if num_inspirations is not None else 5
            return parent, self._sample_inspirations(parent, n=insp_count)

        # Single α-driven parent path. No coin flip, no static archive
        # branch, no uniform-random branch — the log-space blend inside
        # ``_quality_diverse_weights`` (called via
        # ``_sample_from_island_weighted``) handles the entire
        # exploit/explore spectrum: α→1 collapses to pure HV-quality,
        # α→0 collapses to pure structural diversity to the basin.
        # Track whether the caller explicitly provided ``alpha`` so we
        # can warn when both ``adaptive_controller`` and a non-default
        # ``alpha`` are passed — the controller silently wins, which is
        # surprising in tests / third-party callers. Sentinel: ``alpha
        # is None`` means "not supplied".
        explicit_alpha = alpha
        if adaptive_controller is not None:
            if explicit_alpha is not None:
                # Both supplied → controller wins. Warn so the silent
                # override does not bite a test / third-party caller.
                # ``stacklevel=2`` points the warning at the caller's
                # ``sample_from_island(...)`` line, not this branch.
                logger.warning(
                    "sample_from_island: both ``adaptive_controller`` and "
                    "``alpha=%s`` were supplied; the controller's "
                    "compute_alpha(island=%d) result will be used and the "
                    "explicit alpha kwarg will be ignored. Pass either "
                    "``adaptive_controller`` for adaptive runs OR ``alpha`` "
                    "for static-mode / test runs, not both.",
                    explicit_alpha, island_id,
                )
            try:
                alpha = float(adaptive_controller.compute_alpha(island_id))
            except Exception:
                # Fall through to the explicit ``alpha`` arg when the
                # controller doesn't expose ``compute_alpha`` (legacy /
                # test-double cases). Never a hard error. Restore the
                # caller-provided value (or the documented 1.0 default
                # when nothing was passed) before the weighted sample.
                alpha = (
                    explicit_alpha if explicit_alpha is not None else 1.0
                )
        elif alpha is None:
            # Static-mode call with no explicit alpha — use the
            # documented default (pure-quality / pure-exploit).
            alpha = 1.0
        parent = self._sample_from_island_weighted(island_id, alpha=alpha)

        if num_inspirations is None:
            num_inspirations = 5

        # Inspirations: uniform random sample from the rest of the island
        # (the more sophisticated structural-diverse selection is reserved
        # for the empty-island fallback in :meth:`_sample_inspirations`).
        other_programs = [pid for pid in island_programs if pid != parent.id]
        if len(other_programs) < num_inspirations:
            inspiration_ids = other_programs
        else:
            inspiration_ids = random.sample(other_programs, num_inspirations)
        inspirations = [self.programs[pid] for pid in inspiration_ids if pid in self.programs]
        return parent, inspirations

    def sample_crossover_partner(
        self,
        island_idx: int,
        parent1: Program,
        alpha: float,
        basin: Optional[Sequence[Program]] = None,
    ) -> Optional[Tuple[Program, int]]:
        """Pick the second parent for a crossover mutation.

        Branches on ``alpha``:

        * **α > 0.5 (crossover_exploit)** — same island, quality-weighted
          via :meth:`_sample_quality_weighted_from`, deduped against
          *parent1*. The donor index returned is ``island_idx`` itself
          (P2 lives on the same island as P1).

        * **α ≤ 0.5 (crossover_explore)** — pick the donor island via the
          adaptive controller's :meth:`select_donor_island` (combines
          structural distance to the basin with the donor island's
          ``R_donor`` history). Then run
          :func:`max_min_structural_selection` on that donor island's
          correct programs to surface the candidate structurally furthest
          from ``[parent1] ∪ basin``. Returns ``None`` when no donor
          island has a viable candidate (caller is expected to have
          gated on ``AdaptiveController._can_crossover_explore`` before
          this call).

        Args:
            island_idx: Island ``parent1`` was drawn from. Wrapped modulo.
            parent1: The first parent — its id is excluded from candidates.
            alpha: Exploit/explore knob in ``[0, 1]``; > 0.5 picks the
                exploit branch.
            basin: Optional list of recently-explored programs added to
                the structural-distance anchor set on the explore branch.

        Returns:
            ``(P2, donor_island_idx)`` tuple on success.
            ``None`` when no viable partner exists.

        Called by:
            ``process_parallel.py`` crossover-mutation path.
        Calls:
            :meth:`_sample_quality_weighted_from`,
            :meth:`AdaptiveController.select_donor_island`,
            :func:`fhe_evolve.utils.code_utils.max_min_structural_selection`.
        """
        island_idx = island_idx % len(self.islands)
        basin = list(basin or [])

        # Boundary convention: ``α == 0.5`` is treated as crossover_explore
        # (cross-island), not as a tie or as crossover_exploit. The strict
        # ``>`` is intentional — when α has been driven to exactly the
        # mid-point (e.g. via the controller's degenerate-range fallback
        # in :meth:`AdaptiveController.compute_alpha`) we prefer to mix in
        # foreign material rather than re-sample within the same island.
        if alpha > 0.5:
            # Exploit branch: same island, quality-diverse weighted.
            # Basin = parent1 + caller-supplied basin metrics so the
            # diversity component pushes away from the lineage we already
            # selected, not just the island top-3.
            candidates = [
                self.programs[pid]
                for pid in self.islands[island_idx]
                if pid in self.programs and pid != parent1.id
            ]
            if not candidates:
                return None
            basin_metrics: List[Dict[str, Any]] = [parent1.metrics or {}]
            for b in basin:
                if isinstance(b, Program) and b.metrics:
                    basin_metrics.append(b.metrics)
            partner = self._sample_quality_weighted_from(
                candidates,
                island_idx=island_idx,
                alpha=alpha,
                basin_metrics=basin_metrics,
            )
            if partner is None:
                return None
            return (partner, island_idx)

        # α ≤ 0.5 → cross-island structural-max-min via the adaptive
        # controller's donor-island scorer. Falls back to a local
        # max-min selection when no controller is wired.
        anchor_metrics: List[Dict[str, Any]] = [parent1.metrics or {}]
        for b in basin:
            if isinstance(b, Program) and b.metrics:
                anchor_metrics.append(b.metrics)

        donor_idx: Optional[int] = None
        ac = getattr(self, "adaptive_controller", None)
        if ac is not None and hasattr(ac, "select_donor_island"):
            donor_idx = ac.select_donor_island(island_idx, anchor_metrics)

        # Fallback: pick the foreign island whose best is structurally
        # most distant from the anchor cloud. Fires only when
        # ``adaptive_controller`` is not wired (test path). In
        # production, ``_can_crossover_explore`` gating already prevents
        # this branch from being reached without a controller — the
        # controller's ``select_donor_island`` is the canonical donor
        # picker. The fallback exists so unit tests that instantiate
        # ``ProgramDatabase`` stand-alone (no controller) can still
        # exercise the crossover-exploit path deterministically.
        if donor_idx is None:
            other_islands = [
                k for k in range(len(self.islands))
                if k != island_idx
                and any(pid in self.programs for pid in self.islands[k])
            ]
            if other_islands:
                donor_idx = max(
                    other_islands,
                    key=lambda k: min(
                        (
                            structural_signature_distance(
                                (self.programs[self.island_best_programs[k]].metrics
                                 if 0 <= k < len(self.island_best_programs)
                                    and self.island_best_programs[k]
                                    and self.island_best_programs[k] in self.programs
                                 else {}),
                                b,
                            )
                            for b in anchor_metrics
                        ),
                        default=0.0,
                    ),
                )

        if donor_idx is None:
            # Genuine no-cross-island situation — caller should have
            # gated this. Log once per call so any stray gating bug is
            # auditable.
            logger.info(
                "crossover_explore: no donor island available for island %d "
                "(parent1=%s); returning None.",
                island_idx, parent1.id,
            )
            return None

        # Within the chosen foreign island, run a fine-grained max-min
        # selection to surface the program structurally furthest from
        # the anchor cloud.
        candidates_meta = [
            (self.programs[pid], self.programs[pid].metrics or {})
            for pid in self.islands[donor_idx]
            if pid in self.programs and pid != parent1.id
        ]
        if not candidates_meta:
            return None
        picked = max_min_structural_selection(
            candidates_meta, n=1, anchors=anchor_metrics,
        )
        if not picked:
            return None
        return (picked[0], donor_idx)

    def _sample_quality_weighted_from(
        self,
        candidates: List[Program],
        island_idx: int,
        alpha: float,
        basin_metrics: Optional[List[Dict[str, Any]]] = None,
    ) -> Program:
        """Pick one program from *candidates* via the quality-diverse pipeline.

        Distribution mirrors :meth:`_quality_diverse_weights` (HV-contribution
        × log-time penalty for the quality term, structural distance to
        ``basin_metrics`` for the diversity term, log-space α-blended,
        offspring penalty applied). When ``basin_metrics`` is ``None`` the
        method falls back to using the island's top-3 metrics as the basin
        anchor — same default the in-cell sampler uses.

        Args:
            candidates: Non-empty pool of correct programs to sample from.
            island_idx: Owning island; used for the structural-distance
                anchor and for offspring-count attribution.
            alpha: Exploit/explore knob in ``[0, 1]``. ``1`` collapses to
                pure quality, ``0`` to pure structural diversity (the
                anchored kind, not crowding distance).
            basin_metrics: Anchor metrics list for the diversity term. If
                ``None`` the island's top-3 programs' metrics are used.

        Returns:
            One ``Program`` from ``candidates``.

        Raises:
            ValueError: If ``candidates`` is empty.

        Called by:
            :meth:`sample_crossover_partner` (exploit branch).
        Calls:
            :meth:`_quality_diverse_weights`.
        """
        if not candidates:
            raise ValueError("no candidates supplied to quality-weighted sample")
        if len(candidates) == 1:
            return candidates[0]
        if basin_metrics is None:
            basin_metrics = self._default_basin_metrics(island_idx)
        weights = self._quality_diverse_weights(
            candidates, basin_metrics, island_idx, alpha,
        )
        total = sum(weights)
        if total <= 0:
            return random.choice(candidates)
        return random.choices(candidates, weights=weights, k=1)[0]

    def _sample_from_island_weighted_excluding(
        self, island_id: int, exclude_id: str, alpha: float,
    ) -> Program:
        """Sample a parent from an island while avoiding ``exclude_id``.

        Retries the underlying MOQD sampler up to 3 times; if every
        attempt collides with ``exclude_id`` (e.g. a tiny island with
        only one alive cell), falls back to a uniform-random pick from
        the rest of the island. The retry count is intentionally tight
        so degenerate populations don't burn the LLM budget on
        re-sampling.

        Args:
            island_id: Target island (wrapped modulo).
            exclude_id: Program id to avoid returning.
            alpha: Pass-through to :meth:`_sample_from_island_weighted`.

        Returns:
            A ``Program`` ideally distinct from ``exclude_id``; in the
            last-resort case may equal it.

        Called by:
            :meth:`sample_crossover_partner` (cross-island fallback).
        Calls:
            :meth:`_sample_from_island_weighted`.
        """
        for _ in range(3):
            candidate = self._sample_from_island_weighted(island_id, alpha=alpha)
            if candidate.id != exclude_id:
                return candidate
        # Uniform-random fallback over the rest of the island.
        valid = [
            self.programs[pid]
            for pid in self.islands[island_id % len(self.islands)]
            if pid in self.programs and pid != exclude_id
        ]
        if valid:
            return random.choice(valid)
        # Last resort: return the original even if it ties exclude_id —
        # crossover with a self-clone is degenerate but the caller already
        # handles the parent1 == parent2 case.
        return self._sample_from_island_weighted(island_id, alpha=alpha)

    def get_best_program(self, metric: Optional[str] = None) -> Optional[Program]:
        """Return the globally best ``Program`` known to the database.

        Two modes:

        * **Pareto mode** (``metric is None``, the default): returns the
          program at the head of an NSGA-II pareto-crowding sort over
          *all* programs (including failures — but failures lack
          objective vectors and rank last by construction). Trusts the
          cached ``self.best_program_id`` when valid; otherwise resorts.
        * **Single-metric mode**: returns the program with the largest
          value for the given metric key (descending sort, ``reverse=True``).

        Args:
            metric: Optional metric name. If given, sort by that metric
                descending instead of by Pareto rank.

        Returns:
            The best ``Program`` or ``None`` if no programs exist (or no
            program has the requested metric).

        Called by:
            ``controller.py`` (best-so-far reporting),
            ``process_parallel.py`` (target-score checks, evolution-trace
            export, periodic best logging), tests, scripts/visualizer.
        Calls:
            :func:`fhe_evolve.utils.metrics_utils.pareto_crowding_sort`.
        """
        if not self.programs:
            return None
        # Fast path: cached pointer still valid.
        if metric is None and self.best_program_id:
            if self.best_program_id in self.programs:
                return self.programs[self.best_program_id]
            else:
                # Cache invalidated by eviction — clear and resort below.
                self.best_program_id = None

        if metric:
            sorted_programs = sorted(
                [p for p in self.programs.values() if metric in p.metrics],
                key=lambda p: p.metrics[metric],
                reverse=True,
            )
        else:
            sorted_programs = pareto_crowding_sort(
                list(self.programs.values()), self.config.objectives
            )
        # Refresh the cache with whatever we found.
        if sorted_programs:
            self.best_program_id = sorted_programs[0].id
        return sorted_programs[0] if sorted_programs else None

    def get_top_programs(
        self, n: int = 10, metric: Optional[str] = None, island_idx: Optional[int] = None
    ) -> List[Program]:
        """Return the top ``n`` programs, globally or within an island.

        Same dual-mode contract as :meth:`get_best_program`: Pareto by
        default, single-metric descending if ``metric`` is given.

        Args:
            n: Maximum number of programs to return.
            metric: Optional metric name for single-metric ranking.
            island_idx: Optional island restriction. If given, only
                programs in ``self.islands[island_idx]`` are considered
                (note: this means *correct* programs only — failures
                never enter islands).

        Returns:
            A list of up to ``n`` programs, sorted best-first.

        Raises:
            IndexError: If ``island_idx`` is given but out of range.

        Called by:
            :meth:`_sample_inspirations`, ``controller.py`` /
            ``process_parallel.py`` for elite reporting, tests.
        Calls:
            :func:`fhe_evolve.utils.metrics_utils.pareto_crowding_sort`.
        """
        if island_idx is not None and (island_idx < 0 or island_idx >= len(self.islands)):
            raise IndexError(f"Island index {island_idx} out of range")
        if not self.programs:
            return []

        if island_idx is not None:
            # Island-restricted: only correct programs (failures never
            # enter self.islands).
            candidates = [
                self.programs[pid] for pid in self.islands[island_idx] if pid in self.programs
            ]
        else:
            # Global: includes diagnostic-only failures (which will sort last).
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
            sorted_programs = pareto_crowding_sort(candidates, self.config.objectives)
        return sorted_programs[:n]

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: Optional[str] = None, iteration: int = 0) -> None:
        """Persist the full database state to disk in JSON format.

        On-disk layout:

        ::

            <save_path>/
                metadata.json            # whole-DB state snapshot
                programs/
                    <program_id>.json    # one file per Program
                artifacts/
                    <program_id>/...     # large artifacts (see store_artifacts)

        ``metadata.json`` schema (top-level keys):

        * ``island_feature_maps`` — list of dicts, one per island, mapping
          cell key → list of program ids on the cell's Pareto front.
        * ``island_cell_objectives`` — parallel list of dicts mapping
          cell key → list of objective vectors (lists of floats).
        * ``islands`` — list of lists of program ids per island.
        * ``archive`` — list of program ids in the global elite archive.
        * ``best_program_id`` — global best id (or ``null``).
        * ``island_best_programs`` — list of best ids per island.
        * ``last_iteration`` — outer-loop iteration counter.
        * ``current_island`` — round-robin index.
        * ``island_generations`` — per-island generation counters.
        * ``last_migration_generation`` — last migration sweep generation.
        * ``feature_stats`` — downsampled (last 100 values) running
          min/max/values for every feature dimension.

        No SQLite, no pickle. Binary artifacts inside ``artifacts_json``
        are Base64-wrapped via :meth:`_artifact_serializer`.

        Args:
            path: Optional override for ``config.db_path``.
            iteration: Optional iteration to record in ``last_iteration``.
                When 0, ``self.last_iteration`` is used instead.

        Called by:
            ``controller.py`` (periodic checkpoint + on completion),
            ``cli.py``, tests.
        Calls:
            :meth:`_cleanup_old_artifacts`, :meth:`_save_program`,
            :meth:`_serialize_feature_stats`.
        """
        save_path = path or self.config.db_path
        if not save_path:
            return
        # Prune stale artifact directories before writing fresh state.
        self._cleanup_old_artifacts(save_path)
        os.makedirs(save_path, exist_ok=True)

        # Write one JSON file per program. Inline prompt logs from
        # prompts_by_program so a single file fully describes the program.
        for program in self.programs.values():
            prompts = None
            if self.config.log_prompts and self.prompts_by_program and program.id in self.prompts_by_program:
                prompts = self.prompts_by_program[program.id]
            self._save_program(program, save_path, prompts=prompts)

        # Whole-DB snapshot. Lists/dicts here must remain JSON-native
        # (no sets, no numpy arrays) — see :meth:`load` for the inverse.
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
        """Restore database state from a previously :meth:`save`'d directory.

        Reverses the JSON layout written by :meth:`save`. Tolerates a
        legacy MAP-Elites schema where each cell held a single program id
        (pre-MOQD) by wrapping bare strings in single-element lists.

        After loading the metadata + per-program JSON files this method:

        1. Calls :meth:`_reconstruct_islands` to rehydrate the island
           membership sets, applying the strict admission gate so failed
           programs persisted to disk are *not* revived into islands.
        2. Rebuilds ``_expression_hashes`` from the live island members
           only — stale failures don't block fresh code on warm restart.
        3. Recomputes ``moqd_score`` from the restored Pareto fronts so
           the adaptive controller / UCB rewards see continuity.
        4. Logs the per-island status for visibility.

        Args:
            path: Directory previously written by :meth:`save`.

        Called by:
            ``__init__`` (auto-resume when ``config.db_path`` exists),
            ``controller.py`` (explicit ``--resume``), ``cli.py``, tests.
        Calls:
            :meth:`_deserialize_feature_stats`,
            :meth:`Program.from_dict`, :meth:`_reconstruct_islands`,
            :meth:`_get_expression_hash`, :meth:`_compute_moqd_score`,
            :meth:`log_island_status`.
        """
        if not os.path.exists(path):
            return
        metadata_path = os.path.join(path, "metadata.json")
        saved_islands = []
        if os.path.exists(metadata_path):
            with open(metadata_path, "r") as f:
                metadata = json.load(f)
            raw_maps = metadata.get("island_feature_maps", [{} for _ in range(self.config.num_islands)])
            # Migrate legacy format: Dict[str, str] → Dict[str, List[str]].
            # Pre-MOQD checkpoints stored a single elite per cell rather
            # than a Pareto front. Wrap strings in a 1-element list so
            # downstream code can treat all cells uniformly.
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

        # Rehydrate every program JSON. Errors on individual files are
        # logged but do not abort the load — a partially-corrupted
        # checkpoint should still produce a usable resume state.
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

        # Rebuild hash sets so warm-restart dedup matches the live run.
        #
        # Stage 1 — replay every island's *correct* member hashes.
        # Stage 2 — replay *failed* programs' hashes too, keyed by
        # ``program.metadata["island"]`` (set by :meth:`add_with_status`
        # before the gate runs). Without stage 2 the live run's failure
        # blockers vanish on restart and the same broken expression can
        # be re-tried by the LLM, wasting evaluator budget. Stage 2
        # restores the live/restart symmetry that the in-memory dedup
        # set provides.
        self._expression_hashes = [set() for _ in range(len(self.islands))]
        live_member_ids = set()
        for island_idx, island in enumerate(self.islands):
            for program_id in island:
                program = self.programs.get(program_id)
                if program is not None:
                    self._expression_hashes[island_idx].add(self._get_expression_hash(program.code))
                    live_member_ids.add(program_id)
        # Stage 2: failed-program hashes (programs in ``self.programs``
        # that did not land on any island) keyed by their recorded
        # attempt island. ``metadata.get("island")`` falls back to 0
        # for ancient checkpoints that pre-date the metadata field.
        for program_id, program in self.programs.items():
            if program_id in live_member_ids:
                continue
            attempted_island = program.metadata.get("island", 0)
            if not isinstance(attempted_island, int):
                continue
            if 0 <= attempted_island < len(self._expression_hashes):
                self._expression_hashes[attempted_island].add(
                    self._get_expression_hash(program.code)
                )

        # Reseed the per-cell HV cache + MOQD score from the restored
        # Pareto fronts so the adaptive controller / UCB rewards see
        # continuity across resume. After this, every cell mutation is
        # incremental.
        self._rebuild_moqd_cache()

        logger.info(f"Loaded database with {len(self.programs)} programs from {path}")
        self.log_island_status()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _reconstruct_islands(self, saved_islands):
        """Rebuild ``self.islands`` from a saved-islands list (warm restart).

        The island count is the max of (saved islands count, configured
        islands count) so resuming with a smaller config never loses
        programs and resuming with a larger config grows the topology.
        Membership is restored as long as the program id is alive in
        ``self.programs``; ids referencing programs that failed to load
        are silently skipped.

        If no saved islands exist (cold start with pre-existing programs,
        e.g. tests), distribute programs round-robin via
        :meth:`_distribute_programs_to_islands`.

        Args:
            saved_islands: List of lists of program ids loaded from
                ``metadata.json`` (each inner list = one island's members).

        Called by:
            :meth:`load`.
        Calls:
            :meth:`_distribute_programs_to_islands`.
        """
        num_islands = max(len(saved_islands), self.config.num_islands)
        self.islands = [set() for _ in range(num_islands)]
        # Ensure MOQD data structures match the (possibly grown) island count.
        while len(self.island_feature_maps) < num_islands:
            self.island_feature_maps.append({})
        while len(self.island_cell_objectives) < num_islands:
            self.island_cell_objectives.append({})
        while len(self.island_cell_hvs) < num_islands:
            self.island_cell_hvs.append({})
        # Repopulate each island from disk; tag programs with their island
        # so future routing inherits correctly.
        for island_idx, program_ids in enumerate(saved_islands):
            if island_idx >= len(self.islands):
                continue
            for pid in program_ids:
                if pid in self.programs:
                    self.islands[island_idx].add(pid)
                    self.programs[pid].metadata["island"] = island_idx
        # Cold-start fallback: programs exist but no island assignments.
        if self.programs and sum(len(i) for i in self.islands) == 0:
            self._distribute_programs_to_islands()

    def _is_evolutionary_candidate(self, program: Program) -> bool:
        """Return True iff *program* is eligible for the evolutionary pool.

        Mirrors the strict admission gate in ``add_with_status``: carries
        no ``error`` field and ``correctness == 1.0``. Used by checkpoint
        reload so failed programs persisted as diagnostic-only on disk do
        NOT get revived into islands on a warm restart.

        Args:
            program: A program loaded from disk.

        Returns:
            ``True`` iff the program would pass the live admission gate.

        Called by:
            :meth:`_distribute_programs_to_islands`.
        """
        metrics = program.metrics or {}
        if "error" in metrics:
            return False
        correctness = metrics.get("correctness")
        if correctness is None:
            return False
        try:
            return float(correctness) == 1.0
        except (TypeError, ValueError):
            return False

    def _distribute_programs_to_islands(self):
        """Round-robin assign every eligible program to an island.

        Called only as a cold-start fallback by :meth:`_reconstruct_islands`
        when programs exist but no island assignments do (e.g. fresh load
        of a directory whose ``metadata.json`` lacks the ``islands`` key).

        Only programs that would pass the strict admission gate are
        eligible for island population on reload. Diagnostic-only
        failures stay in ``self.programs`` (for prompt context) but
        never enter ``self.islands`` — matching live behaviour.

        Called by:
            :meth:`_reconstruct_islands`.
        Calls:
            :meth:`_is_evolutionary_candidate`.
        """
        eligible = [
            pid for pid, p in self.programs.items() if self._is_evolutionary_candidate(p)
        ]
        for i, pid in enumerate(eligible):
            idx = i % len(self.islands)
            self.islands[idx].add(pid)
            self.programs[pid].metadata["island"] = idx

    def _save_program(self, program, base_path=None, prompts=None):
        """Write a single ``Program`` to ``programs/{id}.json``.

        File format: ``program.to_dict()`` (every dataclass field) plus
        an optional ``prompts`` key carrying the prompt log for that
        program. The directory is created lazily.

        Args:
            program: Program to persist.
            base_path: Override for ``self.config.db_path``.
            prompts: Optional prompt log to inline in the JSON.

        Called by:
            :meth:`add_with_status` (per-add persistence) and
            :meth:`save` (full snapshot).
        """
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

    def _compute_moqd_score(self) -> float:
        """MOQD score = Σ HV(cell) across all islands' per-cell Pareto fronts.

        Flattens ``island_cell_objectives`` into a single dict keyed by
        ``"<island>:<cell>"`` so each island×cell pair contributes its own
        per-cell hypervolume to the sum. Unlike a union HV this rewards both
        Pareto quality *and* cell coverage — adding a new occupied cell grows
        the score by that cell's HV from scratch, which matches the
        MAP-Elites/MOQD philosophy. Reference point is ``config.hypervolume_ref``.

        Hot-path callers (``add_with_status``, ``_enforce_population_limit``)
        no longer use this — they update ``self.moqd_score`` and
        ``self.island_cell_hvs`` incrementally per touched cell. The
        only production caller is :meth:`_rebuild_moqd_cache`, which
        is invoked on checkpoint load and when subsystem state changes
        bypass the incremental hooks (island spawning, manual archive
        surgery in tests). Optionally also called from
        :meth:`add_with_status` when ``config.debug_moqd_verification``
        is enabled — the result is asserted against the incremental
        ``self.moqd_score`` to catch drift during development. The cost
        of that assertion is O(all_cells × front_size), which is why
        it is gated rather than always-on.

        Does NOT mutate the cache.

        Returns:
            Float Σ HV(cell). ``0.0`` when the archive is entirely empty.

        Called by:
            :meth:`_rebuild_moqd_cache` (folds per-cell HVs into
            ``self.island_cell_hvs`` while computing the total) and,
            when ``debug_moqd_verification`` is enabled,
            :meth:`add_with_status` for periodic drift checks.
        Calls:
            :func:`fhe_evolve.utils.moqd.moqd_score`.
        """
        merged: Dict[str, List[List[float]]] = {}
        # Disambiguate cells from different islands by prefixing the
        # island index. Without this, two islands with the same cell key
        # would collide and the sum would be a union HV instead of Σ HV.
        for island_idx, island_objs in enumerate(self.island_cell_objectives):
            for cell_key, front in island_objs.items():
                if front:
                    merged[f"{island_idx}:{cell_key}"] = front
        if not merged:
            return 0.0
        return compute_moqd_score(merged, list(self.config.hypervolume_ref))

    def _rebuild_moqd_cache(self) -> None:
        """Recompute the per-cell HV cache + ``self.moqd_score`` from scratch.

        Called only on warm restart (``load``) and after subsystem state
        changes that bypass the incremental hooks (e.g. island spawning,
        manual archive surgery in tests). The hot path mutates the cache
        in place via the per-cell deltas inside :meth:`add_with_status`
        and :meth:`_enforce_population_limit`.

        Side effects:
            * Resizes ``self.island_cell_hvs`` to match
              ``self.island_cell_objectives``.
            * Overwrites every entry with the freshly computed
              ``hypervolume_2d(front, ref)``.
            * Sets ``self.moqd_score`` to the sum.
        """
        ref = list(self.config.hypervolume_ref)
        # Resize the cache list to match the current number of islands
        # (warm restart can grow the topology vs. the saved snapshot).
        while len(self.island_cell_hvs) < len(self.island_cell_objectives):
            self.island_cell_hvs.append({})
        total = 0.0
        for island_idx, island_objs in enumerate(self.island_cell_objectives):
            cache = self.island_cell_hvs[island_idx]
            cache.clear()
            for cell_key, front in island_objs.items():
                if not front:
                    continue
                hv = hypervolume_2d(front, ref)
                cache[cell_key] = hv
                total += hv
        self.moqd_score = total

    def _calculate_feature_coords(self, program: Program) -> List[int]:
        """Compute the integer cell coordinate vector for *program*.

        For each configured ``feature_dimensions`` entry:

        * If the dimension is a key in ``program.metrics``, use that value.
        * Else if the dimension is the built-in ``"complexity"``, compute
          from ``len(program.code)``.
        * Else if the dimension is the built-in ``"diversity"``, compute
          via :meth:`_get_cached_diversity` (returning bin 0 when fewer
          than 2 programs exist, since pairwise diversity is undefined).
        * Else log a warning and emit bin 0.

        The raw scalar is fed to :meth:`_update_feature_stats` to grow
        the running min/max window, then scaled to ``[0, 1]`` via
        :meth:`_scale_feature_value` and clamped into the bin index range
        ``[0, num_bins-1]``.

        Args:
            program: The program being placed.

        Returns:
            A list of bin indices, one per configured feature dimension.

        Called by:
            :meth:`add_with_status`.
        Calls:
            :meth:`_update_feature_stats`, :meth:`_scale_feature_value`,
            :meth:`_calculate_complexity_bin`, :meth:`_get_cached_diversity`,
            :meth:`_calculate_diversity_bin`.
        """
        coords = []
        for dim in self.config.feature_dimensions:
            if dim in program.metrics:
                score = program.metrics[dim]
                self._update_feature_stats(dim, score)
                scaled = self._scale_feature_value(dim, score)
                num_bins = self.feature_bins_per_dim.get(dim, self.feature_bins)
                # Clamp to a valid bin index. ``int(scaled * num_bins)``
                # produces ``num_bins`` exactly when scaled == 1.0, hence
                # the explicit upper-bound clamp.
                bin_idx = max(0, min(num_bins - 1, int(scaled * num_bins)))
                coords.append(bin_idx)
            elif dim == "complexity":
                # Built-in complexity feature: source code length in chars.
                complexity = len(program.code)
                coords.append(self._calculate_complexity_bin(complexity))
            elif dim == "diversity":
                if len(self.programs) < 2:
                    # Diversity is undefined with fewer than 2 programs.
                    coords.append(0)
                else:
                    diversity = self._get_cached_diversity(program)
                    coords.append(self._calculate_diversity_bin(diversity))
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
        """Bin index for the ``complexity`` built-in feature.

        Updates the running stats then scales/clamps via the standard
        min-max path. See :meth:`_calculate_feature_coords`.

        Args:
            complexity: Numeric complexity score (typically code length).

        Returns:
            Integer bin index in ``[0, num_bins-1]``.
        """
        self._update_feature_stats("complexity", float(complexity))
        scaled = self._scale_feature_value("complexity", float(complexity))
        num_bins = self.feature_bins_per_dim.get("complexity", self.feature_bins)
        return max(0, min(num_bins - 1, int(scaled * num_bins)))

    def _calculate_diversity_bin(self, diversity):
        """Bin index for the ``diversity`` built-in feature.

        Same scaling/clamping pattern as :meth:`_calculate_complexity_bin`.

        Args:
            diversity: Mean fast-code diversity to the reference set.

        Returns:
            Integer bin index in ``[0, num_bins-1]``.
        """
        self._update_feature_stats("diversity", diversity)
        scaled = self._scale_feature_value("diversity", diversity)
        num_bins = self.feature_bins_per_dim.get("diversity", self.feature_bins)
        return max(0, min(num_bins - 1, int(scaled * num_bins)))

    def _feature_coords_to_key(self, coords):
        """Encode a coordinate vector as a hyphen-joined string key.

        E.g. ``[3, 7, 2] → "3-7-2"``. JSON-safe and human-readable for
        log messages and ``metadata.json`` keys.

        Args:
            coords: Integer bin coordinates.

        Returns:
            String key suitable for indexing ``island_feature_maps``.
        """
        return "-".join(str(c) for c in coords)

    def _is_better(self, p1: Program, p2: Program) -> bool:
        """Strict Pareto-dominance: p1 is better than p2 iff p1 dominates p2.

        Used by archive / best-program tracking (non-cell decisions
        that pick a single program per slot); cells use the
        :func:`update_pareto_front` machinery directly so a cell can
        hold a full Pareto front rather than a single elite.

        Conservative on incomparable points — neither program is
        considered better when their objective vectors are mutually
        non-dominated. Programs without an objective vector lose by
        default (they can't enter the archive anyway under the strict
        correctness gate). Empty-metrics tiebreaker uses timestamp so
        synthetic-program tests retain deterministic behaviour.

        Args:
            p1: Candidate program.
            p2: Incumbent program.

        Returns:
            ``True`` iff p1 strictly Pareto-dominates p2.

        Called by:
            :meth:`add_with_status` (no-objective fallback path),
            :meth:`_update_archive`, :meth:`_update_best_program`,
            :meth:`_update_island_best_program`.
        Calls:
            :func:`fhe_evolve.utils.moqd.pareto_dominates`.
        """
        from fhe_evolve.utils.moqd import pareto_dominates

        # Empty-metrics → empty-metrics: tiebreak by timestamp (deterministic).
        if not p1.metrics and not p2.metrics:
            return p1.timestamp > p2.timestamp
        # One side has metrics, the other doesn't → metric-bearing side wins.
        if p1.metrics and not p2.metrics:
            return True
        if not p1.metrics and p2.metrics:
            return False
        # Both have metrics → compare objective vectors directly.
        v1 = get_objective_vector(p1.metrics, self.config.objectives)
        v2 = get_objective_vector(p2.metrics, self.config.objectives)
        if v1 is None and v2 is None:
            return p1.timestamp > p2.timestamp
        if v1 is not None and v2 is None:
            return True
        if v1 is None and v2 is not None:
            return False
        return pareto_dominates(v1, v2)

    def _update_archive(self, program):
        """Maintain ``self.archive`` under a bounded NSGA-II eviction policy.

        The archive is a global elite set capped at ``config.archive_size``.
        Insertion logic:

        1. If there is room, accept unconditionally.
        2. Else garbage-collect any stale ids (programs evicted from
           ``self.programs``) and try (1) again with the cleaned set.
        3. Else NSGA-II-rank the current archive; the *worst* member
           (last in best-first order) is the eviction candidate. If the
           new program strictly dominates the worst, swap them in.

        This keeps the archive monotonically improving in Pareto rank +
        crowding distance terms, and guarantees the size cap is honoured.

        Args:
            program: The just-admitted (correct) program.

        Called by:
            :meth:`add_with_status`.
        Calls:
            :func:`fhe_evolve.utils.metrics_utils.pareto_crowding_sort`,
            :meth:`_is_better`.
        """
        if len(self.archive) < self.config.archive_size:
            self.archive.add(program.id)
            return
        # Garbage-collect stale ids from the archive.
        valid = [self.programs[pid] for pid in self.archive if pid in self.programs]
        self.archive = {p.id for p in valid}
        if len(self.archive) < self.config.archive_size:
            self.archive.add(program.id)
            return
        if valid:
            # Evict the program ranked last by NSGA-II (highest non-dominated
            # rank, smallest crowding distance). pareto_crowding_sort returns
            # best-first, so the last element is the eviction candidate.
            ranked = pareto_crowding_sort(valid, self.config.objectives)
            worst = ranked[-1]
            if self._is_better(program, worst):
                self.archive.discard(worst.id)
                self.archive.add(program.id)

    def _update_best_program(self, program):
        """Refresh the global best-program pointer if *program* dominates the incumbent.

        Replacement is strict (Pareto domination); ties keep the incumbent.
        Self-heals the pointer when it has been invalidated by eviction.

        Args:
            program: The just-admitted (correct) program.

        Called by:
            :meth:`add_with_status`.
        Calls:
            :meth:`_is_better`.
        """
        if self.best_program_id is None:
            self.best_program_id = program.id
            return
        if self.best_program_id not in self.programs:
            # Pointer invalidated by population eviction — adopt this program.
            self.best_program_id = program.id
            return
        if self._is_better(program, self.programs[self.best_program_id]):
            self.best_program_id = program.id

    def _update_island_best_program(self, program, island_idx):
        """Refresh the per-island best-program pointer.

        Mirrors :meth:`_update_best_program` but scoped to a single
        island. Used by :meth:`migrate_programs` (elitism), the structural
        anchor selection in :meth:`_island_anchor_metrics`, and the
        cross-island distance heuristic in :meth:`sample_crossover_partner`.

        Args:
            program: The just-admitted (correct) program.
            island_idx: The island the program now belongs to.

        Called by:
            :meth:`add_with_status`.
        Calls:
            :meth:`_is_better`.
        """
        if island_idx >= len(self.island_best_programs):
            return
        cur = self.island_best_programs[island_idx]
        replaced = False
        if cur is None or cur not in self.programs:
            self.island_best_programs[island_idx] = program.id
            replaced = True
        elif self._is_better(program, self.programs[cur]):
            self.island_best_programs[island_idx] = program.id
            replaced = True

        # Best actually moved → invalidate Δ_k for every island and the
        # global Δ_max. Done here so any path that promotes an island's
        # best (admission, migration, restore) gets the same treatment.
        if replaced:
            ac = getattr(self, "adaptive_controller", None)
            if ac is not None and hasattr(ac, "mark_island_best_dirty"):
                try:
                    ac.mark_island_best_dirty(island_idx)
                except Exception:
                    pass

    # --- Sampling ---
    def _sample_random_parent(self):
        """Uniform random parent across all islands (last-resort fallback).

        Distribution: uniform over the union of every island's members
        (i.e. correct programs only). Falls back to a uniform pick over
        ``self.programs`` (which includes failures) when every island is
        empty — the only way this happens is if the database hasn't yet
        admitted a single correct program, which is practically only at
        the very start of a run.

        Returns:
            One ``Program`` chosen uniformly.

        Raises:
            ValueError: When ``self.programs`` is entirely empty.

        Called by:
            :meth:`sample_from_island` (empty-island fallback),
            :meth:`_sample_from_island_weighted` (no-cell fallback).
        """
        if not self.programs:
            raise ValueError("No programs available")

        # Prefer programs that are currently part of some island
        # (i.e. correct programs). This skips failures.
        active_ids = set()
        for island in self.islands:
            active_ids.update(pid for pid in island if pid in self.programs)

        if active_ids:
            return self.programs[random.choice(list(active_ids))]

        # Ultimate fallback — pick from raw self.programs (may pick a failure).
        return self.programs[random.choice(list(self.programs.keys()))]

    def _sample_from_island_weighted(self, island_id, alpha: float = 1.0):
        """MOQD-first parent sampling from per-cell Pareto fronts.

        Two-stage distribution:

        1. **Cell selection.** ``P(cell) ∝ HV(cell) / Σ HV(cell)`` over
           populated cells, with each cell HV floored at ``1e-6`` so a
           rare cell with degenerate HV (single point on the boundary)
           is still reachable.
        2. **Within-cell selection.** Per-program weight comes from the
           quality-diverse pipeline in :meth:`_quality_diverse_weights`:
           HV-contribution × log-time penalty for the quality term,
           structural distance to the island top-3 for the diversity
           term, log-space α-blended, then scaled by the offspring
           penalty.

        ``alpha`` ∈ [0, 1] interpolates between exploit-mode (alpha=1:
        pure quality, time pressure ON) and explore-mode (alpha=0:
        pure structural diversity, time pressure OFF). The adaptive
        controller is expected to drive *alpha* via :meth:`compute_alpha`;
        the default keeps exploit-only semantics for non-adaptive callers.

        Falls back to uniform random across the island when no MOQD cells
        are populated (e.g. very early in a run).

        Args:
            island_id: Target island (wrapped modulo).
            alpha: Within-cell quality/structural blend factor in [0, 1].

        Returns:
            One sampled ``Program``.

        Called by:
            :meth:`sample_from_island` (default exploit branch),
            :meth:`_sample_from_island_weighted_excluding`,
            :meth:`sample_from_island` (the only caller).
        Calls:
            :func:`fhe_evolve.utils.moqd.hypervolume_2d`,
            :meth:`_quality_diverse_weights`,
            :meth:`_default_basin_metrics`,
            :meth:`_sample_random_parent`.
        """

        island_idx = island_id % len(self.islands)
        island_programs = list(self.islands[island_idx])
        if not island_programs:
            return self._sample_random_parent()

        feature_map = self.island_feature_maps[island_idx] if island_idx < len(self.island_feature_maps) else {}
        cell_objs_map = (
            self.island_cell_objectives[island_idx]
            if island_idx < len(self.island_cell_objectives)
            else {}
        )
        # Build the live-cells list, skipping dead ids (programs evicted
        # from self.programs but still referenced in the maps).
        live_cells: List[Tuple[str, List[str], List[List[float]]]] = []
        for cell_key, front_ids in feature_map.items():
            live_pairs = [
                (pid, ov)
                for pid, ov in zip(front_ids, cell_objs_map.get(cell_key, []))
                if pid in self.programs
            ]
            if live_pairs:
                live_cells.append((
                    cell_key,
                    [pid for pid, _ in live_pairs],
                    [list(ov) for _, ov in live_pairs],
                ))

        if live_cells:
            # Cell weight = per-cell hypervolume against the global ref
            # point. Cells with richer / better-spread fronts dominate
            # selection, but every populated cell stays eligible (floor).
            ref = list(self.config.hypervolume_ref)
            cell_hvs = [
                max(hypervolume_2d(objs, ref), 1e-6) for _, _, objs in live_cells
            ]
            total = sum(cell_hvs)
            cell_weights = (
                [hv / total for hv in cell_hvs]
                if total > 0
                else [1.0 / len(live_cells)] * len(live_cells)
            )
            # Stage 1: pick the cell.
            chosen_cell_idx = random.choices(range(len(live_cells)), weights=cell_weights, k=1)[0]
            _, front_ids, front_objs = live_cells[chosen_cell_idx]
            cell_programs = [self.programs[pid] for pid in front_ids]
            # Stage 2: pick the parent inside the cell with the α-blend.
            basin = self._default_basin_metrics(island_idx)
            inner_weights = self._quality_diverse_weights(
                cell_programs, basin, island_idx, alpha,
            )
            return random.choices(cell_programs, weights=inner_weights, k=1)[0]

        # Fallback: no populated cells — uniform random across the island.
        objs = [self.programs[pid] for pid in island_programs if pid in self.programs]
        if not objs:
            return self._sample_random_parent()
        return random.choice(objs)

    # ------------------------------------------------------------------
    # Quality-diverse parent weighting (HV contribution × time, blended
    # log-space with structural diversity, scaled by offspring penalty).
    # ------------------------------------------------------------------

    def _offspring_count_for(self, program_id: str, island_idx: int) -> int:
        """Look up ``program_id``'s offspring count on a specific island.

        Reads the per-island counter on the wired-in
        :class:`AdaptiveController`. Returns 0 when no controller is
        attached, when the offspring penalty is disabled in config, or
        when ``island_idx`` is out of range — keeps the sampler agnostic
        of whether the run is adaptive or static.
        """
        ac = self.adaptive_controller
        if ac is None:
            return 0
        if not getattr(ac.config, "offspring_penalty_enabled", True):
            return 0
        try:
            return int(ac.offspring_count(program_id, island_idx))
        except Exception as exc:  # noqa: BLE001
            # Surface the underlying error so a controller bug does
            # not silently degrade parent selection to "no penalty
            # ever". The caller still gets a safe fallback (0) so the
            # iteration completes — but the warning makes the bug
            # visible in the logs instead of vanishing.
            logger.warning(
                "_offspring_count_for: lookup failed for program=%s "
                "island=%d (treating as 0) | err=%r",
                program_id, island_idx, exc,
            )
            return 0

    def _beta_q_base(self) -> float:
        """Quality-softmax sharpness base, sourced from the controller.

        Multiplied by α to give the per-iteration ``β_q`` that scales the
        IQR-normalised HV-contribution deviation in
        :meth:`_quality_diverse_weights`. Defaults to ``0.5`` when no
        controller is wired.
        """
        ac = self.adaptive_controller
        if ac is None:
            return 0.5
        return float(getattr(ac.config, "beta_q_base", 0.5))

    def _beta_time_base(self) -> float:
        """Log-time-penalty sharpness base, sourced from the controller.

        Multiplied by α to give the per-iteration ``β_time`` that scales
        the raw log-time deviation in :meth:`_compute_time_scores`.
        Smaller than ``β_q`` by default (``0.3``) because log-time
        deviations are not IQR-normalised — keeping the same magnitude
        of selection pressure across both axes.
        """
        ac = self.adaptive_controller
        if ac is None:
            return 0.3
        return float(getattr(ac.config, "beta_time_base", 0.5))

    def _beta_d_base(self) -> float:
        """Diversity-softmax sharpness base, sourced from the controller.

        Multiplied by ``(1 − α)`` to give the per-iteration ``β_d`` that
        scales the diversity-distance deviation in
        :meth:`_quality_diverse_weights`. Symmetric in α to ``β_q`` /
        ``β_time``: quality peaks at exploit, diversity peaks at
        explore. Defaults to ``0.5`` when no controller is wired.
        """
        ac = self.adaptive_controller
        if ac is None:
            return 0.5
        return float(getattr(ac.config, "beta_d_base", 0.5))

    def _default_basin_metrics(
        self, island_idx: int, k: int = 3,
    ) -> List[Dict[str, Any]]:
        """Top-``k`` island metrics used as the structural-distance anchor.

        Falls back to the island anchor (best/global best/first member)
        when ``get_top_programs`` returns an empty list (e.g. mid-warm-up).
        """
        out: List[Dict[str, Any]] = []
        try:
            tops = self.get_top_programs(n=k, island_idx=island_idx)
        except Exception:
            tops = []
        for prog in tops or []:
            metrics = prog.metrics if isinstance(prog.metrics, dict) else None
            if metrics:
                out.append(metrics)
        if not out:
            anchor = self._island_anchor_metrics(island_idx)
            if anchor:
                out.append(anchor)
        return out

    def _compute_hv_contributions(
        self, candidates: List[Program], ref: List[float],
    ) -> List[float]:
        """Per-candidate HV contribution against the local Pareto front.

        ``contrib_i = HV(front) - HV(front \\ {i})`` for non-dominated
        members; dominated members get ``0.0`` because removing them does
        not shrink the dominated region. Programs without an objective
        vector also score ``0.0`` (they cannot anchor any HV area).

        Returns a list parallel to ``candidates``.
        """
        n = len(candidates)
        out = [0.0] * n
        if n == 0:
            return out
        objs: List[Optional[List[float]]] = [
            get_objective_vector(p.metrics, self.config.objectives) for p in candidates
        ]
        valid_local: List[int] = [i for i, ov in enumerate(objs) if ov is not None]
        if len(valid_local) < 1:
            return out
        valid_objs = [list(objs[i]) for i in valid_local]
        # First non-dominated front within the candidates pool. Indices
        # returned are relative to ``valid_objs``.
        front_local_idx = non_dominated_sort(valid_objs)
        if not front_local_idx:
            return out
        front_objs = [valid_objs[k] for k in front_local_idx]
        ref_list = list(ref)
        hv_full = hypervolume_2d(front_objs, ref_list)
        for slot_in_front, k in enumerate(front_local_idx):
            front_without = [
                front_objs[j] for j in range(len(front_objs)) if j != slot_in_front
            ]
            hv_without = hypervolume_2d(front_without, ref_list)
            contrib = hv_full - hv_without
            out[valid_local[k]] = max(contrib, 0.0)
        return out

    def _compute_time_scores(
        self, candidates: List[Program], alpha: float, beta_time_base: float,
    ) -> List[float]:
        """Log-space island-median-relative time-score (Step 2 of the spec).

        ``time_score_i = exp(-beta_time * (log(t_i + ε) - median_log))``
        with ``beta_time = beta_time_base * alpha``. ``beta_time_base`` is
        independent of the quality-softmax sharpness ``beta_q_base`` —
        the two terms operate on different magnitudes so they need
        independent calibration. Programs without a measured execution
        time get a neutral score of ``1.0`` (so the lack of timing data
        does not penalise or boost them).
        """
        EPS_T = 1e-8
        beta_time = max(0.0, float(beta_time_base) * float(alpha))
        log_times: List[Optional[float]] = []
        for p in candidates:
            metrics = p.metrics or {}
            t = metrics.get("robust_execution_time_ms")
            if t is None:
                t = metrics.get("execution_time_ms")
            if not isinstance(t, (int, float)) or t < 0:
                log_times.append(None)
            else:
                log_times.append(math.log(float(t) + EPS_T))
        valid_logs = [lt for lt in log_times if lt is not None]
        if not valid_logs:
            # No timing signal at all — neutral across the board.
            return [1.0] * len(candidates)
        median_log = float(np.median(valid_logs))
        return [
            1.0 if lt is None else math.exp(-beta_time * (lt - median_log))
            for lt in log_times
        ]

    @staticmethod
    def _spread_with_floor(values: List[float]) -> float:
        """``IQR + mean(|v|) * 1e-3`` — scale floor used by the softmax steps."""
        if not values:
            return 1e-9
        arr = np.asarray(values, dtype=float)
        q75 = float(np.percentile(arr, 75))
        q25 = float(np.percentile(arr, 25))
        iqr = q75 - q25
        mean_abs = float(np.mean(np.abs(arr)))
        return max(iqr + mean_abs * 1e-3, 1e-9)

    @staticmethod
    def _softmax(logits: List[float]) -> List[float]:
        """Numerically-stable softmax over a list of logits."""
        if not logits:
            return []
        m = max(logits)
        exps = [math.exp(x - m) for x in logits]
        s = sum(exps)
        if s <= 0:
            return [1.0 / len(logits)] * len(logits)
        return [e / s for e in exps]

    def _quality_diverse_weights(
        self,
        candidates: List[Program],
        basin_metrics: List[Dict[str, Any]],
        island_idx: int,
        alpha: float,
    ) -> List[float]:
        """Selection weights that combine HV-quality, time, structural diversity.

        Pipeline (matches the agreed spec):

        1. ``q_i = hv_contribution(p_i) * time_score(p_i)``
           (with ``beta_time = beta_time_base * alpha``).
        2. ``p_quality = softmax(beta_q * (q - median(q)) / spread(q))``
           (with ``beta_q = beta_q_base * alpha``).
        3. ``d_i = min_{b ∈ basin} structural_distance(p_i, b)``;
           ``p_diversity = softmax(beta_d * d / spread(d))``
           (with ``beta_d = beta_d_base * (1 - alpha)`` — symmetric to
           β_q so neither term dominates by virtue of fixed sharpness
           at intermediate α).
        4. ``log_p_i = alpha * log(p_quality_i + ε) + (1 - alpha) * log(p_diversity_i + ε)``;
           ``p_blend = softmax(log_p)``.
        5. Multiply by ``1 / (1 + offspring_count(p_i))`` and normalise.

        ``alpha = 1`` collapses to pure quality (HV × time); ``alpha = 0``
        collapses to pure diversity. Single-program inputs short-circuit
        to a deterministic ``[1.0]``. The function is the canonical
        within-pool weighting used by both the in-cell parent sampler and
        the crossover-exploit partner sampler.

        Args:
            candidates: Pool of (correct) programs to rank.
            basin_metrics: Anchor metrics list for the diversity term;
                pass ``[]`` to disable diversity (everything collapses to
                quality-only).
            island_idx: Owning island; used only for offspring-count
                attribution (not strictly necessary here, but kept on the
                signature for symmetry with the other sampler entry
                points).
            alpha: Exploit/explore knob in ``[0, 1]``.

        Returns:
            A normalised weight per program in ``candidates`` (sums to
            1.0). Falls back to uniform when every component degenerates.
        """
        # ``island_idx`` is now used explicitly by the per-island
        # offspring lookup below — previously the comment claimed it
        # was unused, which was true under the global offspring map.
        n = len(candidates)
        if n == 0:
            return []
        if n == 1:
            return [1.0]

        a = max(0.0, min(1.0, float(alpha)))
        # Independent sharpness bases for all three terms — see the
        # AdaptiveConfig docstring for the full math. Quality and time
        # scale with α (exploit axis), diversity scales with (1−α)
        # (explore axis). The symmetric scaling keeps the within-cell
        # blend honest at intermediate α: without scaling β_d, the
        # diversity softmax stays sharp regardless of α and dominates
        # the (1−α)-weighted log-blend even when α intends a 50/50 mix.
        beta_q_base = self._beta_q_base()
        beta_time_base = self._beta_time_base()
        beta_d_base = self._beta_d_base()
        ref = list(self.config.hypervolume_ref)

        # Quality term: HV contribution × log-time penalty.
        hv_contribs = self._compute_hv_contributions(candidates, ref)
        time_scores = self._compute_time_scores(candidates, a, beta_time_base)
        q_scores = [hv * ts for hv, ts in zip(hv_contribs, time_scores)]
        q_med = float(np.median(q_scores))
        q_spread = self._spread_with_floor(q_scores)
        beta_q = max(0.0, beta_q_base * a)
        q_logits = [beta_q * (s - q_med) / q_spread for s in q_scores]
        p_quality = self._softmax(q_logits)

        # Diversity term: min structural distance to the basin anchors.
        if basin_metrics:
            d_scores: List[float] = []
            for p in candidates:
                metrics = p.metrics or {}
                d = min(
                    (
                        structural_signature_distance(metrics, b)
                        for b in basin_metrics
                    ),
                    default=0.0,
                )
                d_scores.append(d)
        else:
            d_scores = [0.0] * n
        d_spread = self._spread_with_floor(d_scores)
        # Symmetric α-scaling for the diversity softmax. β_d peaks at
        # explore (α → 0) and goes to zero at exploit (α → 1), matching
        # how β_q peaks at exploit. ``max(0.0, ...)`` guards against
        # tiny α > 1 due to floating-point drift.
        beta_d = max(0.0, beta_d_base * (1.0 - a))
        d_logits = [beta_d * (d / d_spread) for d in d_scores]
        p_diversity = self._softmax(d_logits)

        # Log-space α-blend.
        eps = 1e-8
        log_p = [
            a * math.log(pq + eps) + (1.0 - a) * math.log(pd + eps)
            for pq, pd in zip(p_quality, p_diversity)
        ]
        p_blend = self._softmax(log_p)

        # Offspring penalty: 1 / (1 + n_offspring(p_i, island_idx)).
        # The per-island offspring count means a parent that has been
        # heavily reproduced on island A is *not* penalised when sampled
        # on island B (e.g. via crossover_explore donation).
        weights = [
            pi / (1.0 + max(0, self._offspring_count_for(p.id, island_idx)))
            for p, pi in zip(candidates, p_blend)
        ]
        total = sum(weights)
        if total <= 0:
            return [1.0 / n] * n
        return [w / total for w in weights]

    def _island_anchor_metrics(self, island_idx: int) -> Dict[str, Any]:
        """Pick the metrics dict to anchor structural-distance comparisons.

        Preference order: the island's tracked best program → the global best
        → the first reachable program in the island. Returns ``{}`` if no
        program is available (callers tolerate empty signatures).

        The anchor is the "centre of mass" the explore-mode within-cell
        weighting tries to push *away* from — picking it from the island's
        best ensures structural novelty is measured relative to a
        meaningfully high-quality reference.

        Args:
            island_idx: Island whose anchor to fetch.

        Returns:
            A metrics dict (possibly empty).

        Called by:
            :meth:`_default_basin_metrics` (fallback when no top
            programs are available yet).
        """
        if 0 <= island_idx < len(self.island_best_programs):
            best_id = self.island_best_programs[island_idx]
            if best_id and best_id in self.programs:
                return self.programs[best_id].metrics or {}
        if self.best_program_id and self.best_program_id in self.programs:
            return self.programs[self.best_program_id].metrics or {}
        if 0 <= island_idx < len(self.islands):
            for pid in self.islands[island_idx]:
                if pid in self.programs:
                    return self.programs[pid].metrics or {}
        return {}

    def get_recent_failed_children(
        self, parent_id: str, limit: int = 3,
    ) -> List[Program]:
        """Return up to ``limit`` most recent failed mutations of *parent_id*.

        Failed children carry ``correctness != 1.0`` and an ``error`` /
        ``error_category`` pair in their metrics (set by ``_failure_result``
        in ``evaluate_veclang.py``). They live in ``self.programs`` as
        diagnostic-only records — they're never in ``self.islands`` or
        ``self.archive``, so callers asking for them have to query
        ``self.programs`` directly.

        Ordered by ``iteration_found`` descending so the freshest failure
        leads, with id as a tiebreaker for determinism.

        Args:
            parent_id: The lineage parent whose failed children to surface.
            limit: Maximum number of records to return.

        Returns:
            List of up to ``limit`` ``Program`` instances representing
            failed mutations of ``parent_id``, freshest-first.

        Called by:
            ``process_parallel.py`` and ``prompt/templates.py`` when
            building "what mutations break correctness" prompt context.
        """
        if not parent_id or not self.programs or limit <= 0:
            return []
        candidates: List[Program] = []
        for prog in self.programs.values():
            if getattr(prog, "parent_id", None) != parent_id:
                continue
            metrics = prog.metrics or {}
            # Skip the success path: a child with no error AND
            # correctness == 1.0 is not a "failed child".
            if "error" not in metrics and metrics.get("correctness") == 1.0:
                continue
            candidates.append(prog)
        # Freshest-first; id tiebreaker keeps ordering deterministic.
        candidates.sort(
            key=lambda p: (-(p.iteration_found or 0), p.id),
        )
        return candidates[:limit]

    def _sample_inspirations(self, parent, n=5):
        """Pick *n* inspiration programs to accompany a parent in the LLM prompt.

        Composition strategy (in order of preference):

        1. The island's tracked-best program (always first if non-parent).
        2. Top-k by Pareto rank, with k = ``n * elite_selection_ratio``.
        3. Remaining slots filled by :meth:`_select_diverse_inspirations`,
           which runs a structural max-min selection over the rest of
           the island so the LLM sees inspirations that differ
           structurally from the parent and the elites.

        Args:
            parent: The parent program. Its island is used as the source
                pool, and its id is excluded.
            n: Total inspirations to return.

        Returns:
            A list of up to ``n`` inspirations (may be shorter on small
            islands).

        Called by:
            :meth:`sample_from_island` (empty-island fallback).
        Calls:
            :meth:`get_top_programs`, :meth:`_select_diverse_inspirations`.
        """
        inspirations = []
        parent_island = parent.metadata.get("island", self.current_island)
        island_ids = list(self.islands[parent_island])
        island_prgs = [self.programs[pid] for pid in island_ids if pid in self.programs]
        if not island_prgs:
            return []

        # Slot 1: the island's best program (if non-parent and live).
        best_id = self.island_best_programs[parent_island]
        if best_id and best_id != parent.id and best_id in self.programs:
            inspirations.append(self.programs[best_id])

        # Slot 2: top-k elites by Pareto rank, with k = n * elite_ratio.
        top_n = max(1, int(n * self.config.elite_selection_ratio))
        for p in self.get_top_programs(n=top_n, island_idx=parent_island):
            if p.id not in [x.id for x in inspirations] and p.id != parent.id:
                inspirations.append(p)

        # Slot 3: diverse fillers — only when the island has enough room.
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

        Distribution / algorithm:

        Controlled by ``DatabaseConfig.inspiration_selection_mode``:

        - ``"structural"`` (default in v2): greedy max-min op-count distance from
          ``(parent.metrics ∪ already_selected.metrics)``. At each step the
          candidate maximising the minimum-distance to the *current anchor
          cloud* is picked, then added to the cloud for the next step.
          This forces the LLM to see inspirations that differ structurally
          from the parent, attacking the cross-model shared-local-optima
          convergence observed empirically.
        - ``"random"``: legacy behaviour, uniform random sample over the pool.

        If structural selection is requested but no candidate has an
        ``operation_counts`` signature, this silently degrades to random sampling
        so legacy programs / tests without full metrics keep working.

        Args:
            parent: Parent program (excluded; its metrics seed the anchor).
            already_selected: Inspirations already picked (their metrics
                also seed the anchor).
            available_ids: Pool of candidate program ids.
            n_to_pick: How many to return.

        Returns:
            Up to ``n_to_pick`` program ids — maximally structurally
            diverse from the anchor under the chosen mode.

        Called by:
            :meth:`_sample_inspirations`.
        Calls:
            :func:`fhe_evolve.utils.code_utils.max_min_structural_selection`.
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
        """Trim ``self.programs`` to ``config.population_size`` (worst-first).

        When the population exceeds the cap, evict programs in worst-first
        order from a Pareto-crowding sort, *protecting*:

        * The global best program (``self.best_program_id``).
        * The just-added program (``exclude_program_id``) — so a fresh
          insertion can't immediately evict itself.

        Each evicted program is removed from:

        * ``self.programs`` (the master dict).
        * Every per-island MAP-Elites cell front it appears in
          (``island_feature_maps`` + ``island_cell_objectives``, which
          are kept index-aligned during the removal). Empty cells are
          cleaned up.
        * Every island membership set.
        * The global archive.

        After removals, :meth:`_cleanup_stale_island_bests` heals any
        per-island best pointers invalidated by eviction.

        Args:
            exclude_program_id: Optional id to never evict (typically the
                program that just triggered this call).

        Called by:
            :meth:`add_with_status`.
        Calls:
            :func:`fhe_evolve.utils.metrics_utils.pareto_crowding_sort`,
            :meth:`_cleanup_stale_island_bests`.
        """
        if len(self.programs) <= self.config.population_size:
            return
        num_to_remove = len(self.programs) - self.config.population_size
        # Worst-first ordering: reverse the NSGA-II rank so the highest
        # non-dominated rank / smallest crowding distance is evicted first.
        sorted_prgs = list(reversed(
            pareto_crowding_sort(list(self.programs.values()), self.config.objectives)
        ))
        protected = {self.best_program_id, exclude_program_id} - {None}
        to_remove = [p for p in sorted_prgs if p.id not in protected][:num_to_remove]
        ref = list(self.config.hypervolume_ref)
        # Track islands that lose at least one member so the per-island
        # D_k cache (consumed by ``compute_p_crossover``) is invalidated
        # exactly once after the loop, not per-program-evicted.
        affected_islands: set = set()
        for p in to_remove:
            del self.programs[p.id]
            # Index-aligned removal from each cell front: pop the same
            # index in both ``id_list`` and ``cell_objs[k]`` so the two
            # parallel structures stay in sync. ``island_cell_hvs`` is
            # updated in lockstep so ``self.moqd_score`` stays accurate
            # without a full recompute.
            for island_idx, im in enumerate(self.island_feature_maps):
                cell_objs = self.island_cell_objectives[island_idx]
                cell_hvs = self.island_cell_hvs[island_idx]
                for k, id_list in list(im.items()):
                    if p.id in id_list:
                        idx = id_list.index(p.id)
                        id_list.pop(idx)
                        if k in cell_objs and idx < len(cell_objs[k]):
                            cell_objs[k].pop(idx)
                        old_hv = cell_hvs.get(k, 0.0)
                        # Clean up empty cells so they don't pollute
                        # MOQD scores or sampling distributions.
                        if not id_list:
                            del im[k]
                            cell_objs.pop(k, None)
                            cell_hvs.pop(k, None)
                            self.moqd_score -= old_hv
                        else:
                            new_hv = (
                                hypervolume_2d(cell_objs.get(k, []), ref)
                                if cell_objs.get(k) else 0.0
                            )
                            if new_hv > 0.0:
                                cell_hvs[k] = new_hv
                            else:
                                cell_hvs.pop(k, None)
                            self.moqd_score += new_hv - old_hv
            for island_idx, island in enumerate(self.islands):
                if p.id in island:
                    island.discard(p.id)
                    # Track every island whose membership shrank so
                    # we can invalidate the cached D_k after the loop.
                    # Without this the next ``compute_p_crossover``
                    # would compute the mean pairwise distance over a
                    # stale set that includes the evicted program.
                    affected_islands.add(island_idx)
            self.archive.discard(p.id)
        self._cleanup_stale_island_bests()
        # Pop D_k caches for every island that lost a member. Δ_k /
        # Δ_max are also invalidated because ``_cleanup_stale_island_bests``
        # may have replaced an island's best pointer; that path goes
        # through ``_update_island_best_program`` which fires
        # ``mark_island_best_dirty`` itself, so we only need to handle
        # the population-level invalidation here.
        ac = getattr(self, "adaptive_controller", None)
        if ac is not None and hasattr(ac, "mark_island_population_dirty"):
            for island_idx in affected_islands:
                try:
                    ac.mark_island_population_dirty(island_idx)
                except Exception:
                    pass

    # --- Island management ---
    def set_current_island(self, idx):
        """Set the round-robin ``current_island`` cursor (modular).

        Args:
            idx: Desired index. Wrapped modulo ``len(self.islands)``.

        Called by:
            tests, ``cli.py`` resume hooks.
        """
        self.current_island = idx % len(self.islands)

    def next_island(self):
        """Advance the round-robin ``current_island`` cursor by one and return it.

        Used by callers (notably ``process_parallel.py`` and tests) that
        cycle through islands round-robin during seeding or default-
        target placement.

        Returns:
            The new ``current_island`` index.

        Called by:
            ``process_parallel.py`` initial-seed loop, tests.
        """
        self.current_island = (self.current_island + 1) % len(self.islands)
        return self.current_island

    def increment_island_generation(self, island_idx=None):
        """Bump the per-island generation counter for a successful child.

        Generations are the unit of migration cadence — see
        :meth:`should_migrate`. The controller calls this after each
        accepted child evaluation on a given island.

        Args:
            island_idx: Island whose counter to bump. Defaults to
                ``self.current_island``.

        Called by:
            ``process_parallel.py`` after a successful child evaluation.
        """
        idx = island_idx if island_idx is not None else self.current_island
        self.island_generations[idx] += 1

    def should_migrate(self):
        """Decide whether a migration sweep is due.

        Returns ``True`` iff the *least-advanced non-empty* island's
        generation counter is at least ``migration_interval`` ahead of
        the last completed migration. Using ``min`` (not ``max``) over
        non-empty islands ties the cadence to the slowest island that's
        actually producing children — a single productive island cannot
        trigger migration on its own AND a permanently empty island
        cannot deadlock cadence forever. ``False`` if every island is
        empty (no programs to migrate) or if no non-empty island has
        caught up enough generations.

        Known limitation — accepted-child requirement:
            ``increment_island_generation`` is called by the controller
            ONLY after an accepted child (per
            ``process_parallel.py``). A run where every child fails
            correctness for an entire ``migration_interval`` window
            therefore never advances any island generation and never
            triggers migration. This is the deliberate trade-off: we'd
            rather pause migration than migrate stale state from
            non-productive islands.

        Known limitation — slow-island watermark:
            The watermark resets to ``min(active_gens)``. A single
            permanently-slow island (e.g. its workers wedge, its
            sampler keeps drawing duplicates) drags the watermark
            forever. We accept this because adding a failsafe (e.g.
            "migrate anyway after 3× the interval has elapsed on the
            fast islands") would let stale state from a stuck island
            pollute its neighbours, which is worse than no migration.

        Returns:
            Boolean.

        Called by:
            ``process_parallel.py`` on every accepted child.
        """
        active_gens = [
            g for g, island in zip(self.island_generations, self.islands) if island
        ]
        if not active_gens:
            return False
        return (min(active_gens) - self.last_migration_generation) >= self.migration_interval

    def migrate_programs(self):
        """Migrate non-elite programs between neighboring islands.

        Following ShinkaEvolve's island elitism: the best program on each
        island is protected from migration to preserve island diversity.
        Non-elite programs are selected by fitness for cross-pollination.

        Algorithm details:

        * Topology: ring (each island migrates to ``i+1`` and ``i-1``,
          modular). With <2 islands migration is a no-op.
        * Per-island migrant pool: take the top
          ``max(1, floor(len(eligible) * migration_rate))`` programs by
          Pareto-crowding rank (``int()`` is floor; ``max(1, ...)``
          lifts the degenerate ``0 < count < 1`` case to 1), *excluding*
          the island's elite (unless the island has ≤1 resident, in
          which case the elite is migrated too — otherwise the island
          could never participate in migration).
        * Migrants flagged as ``metadata["migrant"] == True`` are skipped
          to prevent reflux loops where copies bounce indefinitely.
        * Per-target dedup: skip if the target island already has a
          program with the same exact code (avoids polluting the
          target's island hash set / Pareto fronts).
        * The migrant copy is inserted via :meth:`add` with
          ``target_island`` set; this routes it through the standard
          admission gate, so a duplicate hash on the target is also
          caught at insertion time.
        * Bookkeeping: ``last_migration_generation`` is reset to the
          *min* of all island generations so the next interval check
          fires only when the slowest island has caught up.

        Returns:
            ``List[AddProgramResult]`` — one entry per migrant insert
            attempt (across all islands × ring neighbours). The
            controller iterates this list and feeds each accepted
            insert into ``AdaptiveController.update_state`` so the
            receiving island gets credit for any HV gain the migrant
            produced. Entries for duplicate-hash / dominated migrants
            still appear (with ``accepted=False``); callers filter.

        Called by:
            ``process_parallel.py`` (when :meth:`should_migrate` returns).
        Calls:
            :func:`fhe_evolve.utils.metrics_utils.pareto_crowding_sort`,
            :meth:`add_with_status`.
        """
        migrant_results: List[AddProgramResult] = []
        if len(self.islands) < 2:
            return migrant_results
        for i, island in enumerate(self.islands):
            if not island:
                continue
            prgs = [self.programs[pid] for pid in island if pid in self.programs]
            if not prgs:
                continue
            # Best-first NSGA-II ordering. Migrants are taken from the
            # top of this list (after elite exclusion).
            prgs = pareto_crowding_sort(prgs, self.config.objectives)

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

            # Migrant count = ceil-ish of migration_rate fraction.
            num = max(1, int(len(eligible) * self.migration_rate))
            migrants = eligible[:num]
            # Ring neighbours: +1 and -1 (modular).
            targets = [(i + 1) % len(self.islands), (i - 1) % len(self.islands)]
            for m in migrants:
                # Skip migrants flagged as already-a-migrant — prevents
                # reflux loops in the ring topology.
                if m.metadata.get("migrant", False):
                    continue
                for t in targets:
                    target_prgs = [self.programs[pid] for pid in self.islands[t] if pid in self.programs]
                    # Skip if the target island already has this exact
                    # code — avoids dedup churn at the target.
                    if any(p.code == m.code for p in target_prgs):
                        continue
                    # Build a fresh Program copy with a new id so the
                    # target island's hash set / cell fronts treat it as
                    # a new entry. ``parent_id`` points back to the
                    # original for lineage; ``migrant=True`` flags it so
                    # it cannot itself be migrated again.
                    copy = Program(
                        id=str(uuid.uuid4()), code=m.code,
                        language=m.language, parent_id=m.id,
                        generation=m.generation, metrics=m.metrics.copy(),
                        metadata={**m.metadata, "island": t, "migrant": True},
                    )
                    add_result = self.add_with_status(copy, target_island=t)
                    # Surface every migrant insert so the controller can
                    # feed accepted ones into ``AdaptiveController.update_state``
                    # and credit the receiving island for any HV gain.
                    migrant_results.append(add_result)
        # Reset the migration watermark to the slowest *non-empty*
        # island's generation so the next ``should_migrate`` test starts
        # counting from "the slowest active island after this sweep".
        # Mirrors the same filter in :meth:`should_migrate` so an
        # empty island cannot deadlock cadence. If every island is empty
        # we leave the watermark untouched.
        active_gens = [
            g for g, island in zip(self.island_generations, self.islands) if island
        ]
        if active_gens:
            self.last_migration_generation = min(active_gens)
        return migrant_results

    def _cleanup_stale_island_bests(self):
        """Heal ``island_best_programs`` after eviction wipes pointers.

        Two passes:

        1. Null out any pointer whose target was deleted from
           ``self.programs`` or removed from its claimed island.
        2. Re-elect a best for each island still missing one, by
           Pareto-crowding-sorting the live members and taking the head.

        Called by:
            :meth:`_enforce_population_limit`.
        Calls:
            :func:`fhe_evolve.utils.metrics_utils.pareto_crowding_sort`.
        """
        for i, best_id in enumerate(self.island_best_programs):
            if best_id and (best_id not in self.programs or best_id not in self.islands[i]):
                self.island_best_programs[i] = None
        for i, best_id in enumerate(self.island_best_programs):
            if best_id is None and self.islands[i]:
                prgs = [self.programs[pid] for pid in self.islands[i] if pid in self.programs]
                if prgs:
                    ranked = pareto_crowding_sort(prgs, self.config.objectives)
                    self.island_best_programs[i] = ranked[0].id

    def get_island_stats(self):
        """Return per-island summary statistics.

        For each island, computes:

        * ``population_size`` — number of live programs.
        * ``front_size`` — size of the first non-dominated front,
          calculated by walking the Pareto-crowding sort and stopping at
          the first program that is dominated by an earlier one. (We
          cannot just call ``non_dominated_sort`` because it requires
          objective vectors — programs with missing vectors break the
          contiguous block.)
        * ``cells_occupied`` — count of distinct MAP-Elites cells.
        * ``diversity`` — average pairwise fast-code diversity over a
          small bounded sample.
        * ``generation`` — the per-island generation counter.
        * ``is_current`` — whether this is the round-robin cursor.

        Returns:
            List[dict] of stats, one per island.

        Called by:
            :meth:`log_island_status`, ``cli.py`` reporting, tests.
        Calls:
            :func:`fhe_evolve.utils.metrics_utils.pareto_crowding_sort`,
            :func:`fhe_evolve.utils.moqd.pareto_dominates`,
            :meth:`_calculate_island_diversity`.
        """
        stats = []
        for i, island in enumerate(self.islands):
            prgs = [self.programs[pid] for pid in island if pid in self.programs]
            if prgs:
                # Pareto-front size = # programs in the island's first
                # non-dominated rank. Replaces best/avg scalar scores under
                # the Pareto-MOQD pipeline.
                ranked = pareto_crowding_sort(prgs, self.config.objectives)
                front_size = 0
                from fhe_evolve.utils.moqd import pareto_dominates
                first_objs = [
                    get_objective_vector(p.metrics, self.config.objectives)
                    for p in ranked
                ]
                # Walk ranked order; first contiguous block of non-dominated
                # programs (relative to those before it) defines the front.
                seen_objs: List[List[float]] = []
                for ov in first_objs:
                    if ov is None:
                        break
                    dominated = any(pareto_dominates(s, ov) for s in seen_objs)
                    if dominated:
                        break
                    seen_objs.append(list(ov))
                    front_size += 1
                cells_occupied = len(self.island_feature_maps[i]) if i < len(self.island_feature_maps) else 0
                diversity = self._calculate_island_diversity(prgs)
            else:
                front_size = cells_occupied = 0
                diversity = 0.0
            stats.append({
                "island": i, "population_size": len(prgs),
                "front_size": front_size, "cells_occupied": cells_occupied,
                "diversity": diversity, "generation": self.island_generations[i],
                "is_current": i == self.current_island,
            })
        return stats

    def log_island_status(self):
        """Log a single line per island summarising :meth:`get_island_stats`.

        Marks the current island with a ``*`` for visual scanning.

        Called by:
            :meth:`load` (post-resume sanity check), ``cli.py``, tests.
        Calls:
            :meth:`get_island_stats`.
        """
        for stat in self.get_island_stats():
            marker = " *" if stat["is_current"] else "  "
            logger.info(
                f"{marker} Island {stat['island']}: {stat['population_size']} programs, "
                f"front={stat['front_size']}, cells={stat['cells_occupied']}, "
                f"diversity={stat['diversity']:.3f}"
            )

    # --- Diversity ---
    def _calculate_island_diversity(self, programs):
        """Bounded mean pairwise fast-code diversity within an island.

        Heuristic / intentionally cheap. Picks at most 5 programs (sorted
        by id for determinism), then averages :meth:`_fast_code_diversity`
        over at most 6 unordered pairs. The double break-on-cap is a
        budget guard: with 5 programs there are 10 pairs, and we want to
        cap the cost regardless of island size.

        Args:
            programs: Live programs from one island.

        Returns:
            Mean diversity score (≥ 0). ``0.0`` for sub-2 islands.

        Called by:
            :meth:`get_island_stats`.
        Calls:
            :meth:`_fast_code_diversity`.
        """
        if len(programs) < 2:
            return 0.0
        sample_size = min(5, len(programs))
        # Deterministic sort by id ensures reproducible diversity numbers
        # in tests across runs with the same seed.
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
        """Cheap heuristic distance between two code strings.

        Distance components (summed, all weights chosen empirically):

        * ``|len(c1) − len(c2)| * 0.1`` — length difference, lightly weighted.
        * ``|newline_count_diff| * 10`` — line-count gap (heaviest weight,
          since program structure usually correlates with line count).
        * ``|set(c1) △ set(c2)| * 0.5`` — character-set symmetric
          difference (catches alphabet-level changes).

        Identical strings short-circuit to ``0.0``.

        Args:
            c1: First code string.
            c2: Second code string.

        Returns:
            Non-negative distance. NOT a true edit distance — purely a
            cheap proxy used as an MAP-Elites feature and as a tiebreaker
            in diversity-based reference set construction.

        Called by:
            :meth:`_calculate_island_diversity`,
            :meth:`_get_cached_diversity`,
            :meth:`_update_diversity_reference_set`.
        """
        if c1 == c2:
            return 0.0
        return abs(len(c1) - len(c2)) * 0.1 + abs(c1.count("\n") - c2.count("\n")) * 10 + len(set(c1).symmetric_difference(set(c2))) * 0.5

    def _get_cached_diversity(self, program):
        """Return ``program``'s diversity score against the reference set, with caching.

        The cache key is ``hash(program.code)``. On cache miss, the
        reference set is rebuilt if undersized, and the candidate's mean
        :meth:`_fast_code_diversity` against every non-self reference
        member is computed, cached, and returned.

        Args:
            program: Program whose diversity to evaluate.

        Returns:
            Mean diversity score (≥ 0) against the reference set.

        Called by:
            :meth:`_calculate_feature_coords` (diversity built-in dim).
        Calls:
            :meth:`_update_diversity_reference_set`,
            :meth:`_fast_code_diversity`,
            :meth:`_cache_diversity_value`.
        """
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
        """Rebuild the diversity reference set via greedy max-min sampling.

        Algorithm:

        * Seed with one uniformly-random program.
        * Iteratively add the program whose minimum
          :meth:`_fast_code_diversity` to the already-selected set is
          maximal — i.e. greedy max-min coverage. This produces a
          structurally well-spread reference set rather than a random one,
          giving the diversity feature a stable, meaningful axis.
        * Stop at ``diversity_reference_size`` or when the pool runs out.
        * Tiny populations (≤ size) just snapshot every program's code.

        Side effects:
            Overwrites ``self.diversity_reference_set``.

        Called by:
            :meth:`_get_cached_diversity` on cache miss.
        Calls:
            :meth:`_fast_code_diversity`.
        """
        if not self.programs:
            return
        all_prgs = list(self.programs.values())
        if len(all_prgs) <= self.diversity_reference_size:
            self.diversity_reference_set = [p.code for p in all_prgs]
        else:
            # Seed with a random pick (we ``pop`` so duplicates can't appear).
            selected = [all_prgs.pop(random.randint(0, len(all_prgs) - 1))]
            while len(selected) < self.diversity_reference_size and all_prgs:
                # Greedy max-min: pick the candidate whose closest
                # selected neighbour is furthest. This spreads the
                # reference set across the population.
                best_idx = max(
                    range(len(all_prgs)),
                    key=lambda i: min(self._fast_code_diversity(all_prgs[i].code, s.code) for s in selected),
                )
                selected.append(all_prgs.pop(best_idx))
            self.diversity_reference_set = [p.code for p in selected]

    def _cache_diversity_value(self, code_hash, diversity):
        """LRU-on-timestamp insert into ``self.diversity_cache``.

        When the cache is full, evict the entry with the oldest
        ``timestamp`` field before inserting the new one.

        Args:
            code_hash: ``hash(program.code)``.
            diversity: Computed diversity score.

        Called by:
            :meth:`_get_cached_diversity`.
        """
        if len(self.diversity_cache) >= self.diversity_cache_size:
            oldest = min(self.diversity_cache, key=lambda k: self.diversity_cache[k]["timestamp"])
            del self.diversity_cache[oldest]
        self.diversity_cache[code_hash] = {"value": diversity, "timestamp": time.time()}

    # --- Feature scaling ---
    def _update_feature_stats(self, name, value):
        """Grow the running min/max + sliding window for a feature dimension.

        Maintains ``self.feature_stats[name] = {"min", "max", "values"}``
        where ``values`` is a recent-1000 window used by other consumers
        (e.g. visualisation). Min/max grow monotonically — they are not
        decayed when older programs are evicted, which is intentional:
        the feature scaling needs a stable axis across a run, otherwise
        cells would shift over time and the MAP-Elites grid would lose
        its meaning.

        Args:
            name: Feature dimension name.
            value: Newly observed scalar value.

        Called by:
            :meth:`_calculate_feature_coords`,
            :meth:`_calculate_complexity_bin`,
            :meth:`_calculate_diversity_bin`.
        """
        if name not in self.feature_stats:
            self.feature_stats[name] = {"min": value, "max": value, "values": []}
        s = self.feature_stats[name]
        s["min"] = min(s["min"], value)
        s["max"] = max(s["max"], value)
        s["values"].append(value)
        # Sliding window: trim to the most recent 1000 observations so
        # this list doesn't grow unbounded across long runs.
        if len(s["values"]) > 1000:
            s["values"] = s["values"][-1000:]

    def _scale_feature_value(self, name, value):
        """Min-max scale ``value`` into ``[0, 1]`` using the running stats.

        * Unknown feature: clamp to [0, 1] directly (best effort).
        * Constant feature (``mx == mn``): return 0.5 (exactly the middle
          of the range — avoids div-by-zero, lands every program in the
          same cell as expected when the feature carries no information).
        * Otherwise: standard ``(value - min) / (max - min)`` clamped to
          ``[0, 1]``.

        Args:
            name: Feature dimension name.
            value: Raw scalar.

        Returns:
            Float in ``[0, 1]``.

        Called by:
            :meth:`_calculate_feature_coords`,
            :meth:`_calculate_complexity_bin`,
            :meth:`_calculate_diversity_bin`.
        """
        if name not in self.feature_stats:
            return min(1.0, max(0.0, value))
        s = self.feature_stats[name]
        mn, mx = s["min"], s["max"]
        if mx == mn:
            return 0.5
        return min(1.0, max(0.0, (value - mn) / (mx - mn)))

    def _serialize_feature_stats(self):
        """Snapshot ``feature_stats`` for ``metadata.json``, downsampling values.

        ``values`` lists are trimmed to the last 100 entries so the
        checkpoint file doesn't balloon over long runs (the live in-memory
        window is 1000 — see :meth:`_update_feature_stats`).

        Returns:
            JSON-safe dict mirror of ``self.feature_stats``.

        Called by:
            :meth:`save`.
        """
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

        Args:
            d: Raw dict loaded from ``metadata.json``.

        Returns:
            Cleaned ``Dict[str, Dict[str, Any]]`` ready to assign to
            ``self.feature_stats``.

        Called by:
            :meth:`load`.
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
        """Public MOQD-score: sum of per-cell hypervolumes (cross-island merged).

        Note: this differs subtly from :meth:`_compute_moqd_score`. Here
        cells with the same key in different islands are *merged* into a
        single front before hypervolume is computed. The internal
        ``_compute_moqd_score`` keeps them separate so each island×cell
        contributes its own HV. Both views are useful — this one is the
        external "what's the archive's overall quality?" view.

        Returns:
            Float Σ HV(merged-cell) over the configured reference point.

        Called by:
            ``controller.py``, evolution-trace exports, tests.
        Calls:
            :func:`fhe_evolve.utils.moqd.moqd_score`.
        """
        ref = self.config.hypervolume_ref
        cell_fronts: Dict[str, List[List[float]]] = {}
        for island_cell_objs in self.island_cell_objectives:
            for key, objs in island_cell_objs.items():
                # Merge across islands (same cell key may appear in multiple islands).
                combined_key = key
                if combined_key not in cell_fronts:
                    cell_fronts[combined_key] = []
                cell_fronts[combined_key].extend(objs)
        return compute_moqd_score(cell_fronts, ref)

    def get_global_hypervolume(self) -> float:
        """Global hypervolume of the union of all Pareto fronts.

        Same merging behaviour as :meth:`get_moqd_score` but routes
        through the *union HV* primitive instead of per-cell HV summing.
        Captures total Pareto coverage ignoring the cell partition.

        Returns:
            Float HV against ``config.hypervolume_ref``.

        Called by:
            :meth:`get_pareto_front_summary`, evolution-trace exports.
        Calls:
            :func:`fhe_evolve.utils.moqd.global_hypervolume`.
        """
        ref = self.config.hypervolume_ref
        cell_fronts: Dict[str, List[List[float]]] = {}
        for island_cell_objs in self.island_cell_objectives:
            for key, objs in island_cell_objs.items():
                if key not in cell_fronts:
                    cell_fronts[key] = []
                cell_fronts[key].extend(objs)
        return compute_global_hypervolume(cell_fronts, ref)

    def get_pareto_front_summary(self) -> Dict[str, Any]:
        """Return a compact summary of the MOQD archive state.

        Returns:
            Dict with keys ``occupied_cells``, ``total_pareto_solutions``,
            ``moqd_score``, ``global_hypervolume``.

        Called by:
            ``controller.py`` periodic logging, ``cli.py``,
            ``evolution_trace.py`` exports.
        Calls:
            :meth:`get_moqd_score`, :meth:`get_global_hypervolume`.
        """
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
        """Attach evaluation artifacts to a program, splitting small vs large.

        Storage policy:

        * **Small artifacts** (size ≤ ``artifact_size_threshold``, default
          32 KiB) are JSON-encoded inline into ``program.artifacts_json``.
          Binary values are wrapped via :meth:`_artifact_serializer` as
          ``{"__bytes__": base64-string}``.
        * **Large artifacts** are written to one file per key under
          ``artifacts/{program_id}/<safe_key>``. The directory is recorded
          on ``program.artifact_dir``.

        Honoured environment toggle: ``ENABLE_ARTIFACTS=false`` disables
        artifact persistence globally — the evaluator already checks this
        before passing artifacts, but external callers (and the
        direct-API path) rely on the database to honour it too.

        Args:
            program_id: The owning program's id.
            artifacts: Dict of artifact key → value (str / bytes / other).

        Called by:
            ``process_parallel.py`` after each successful child evaluation,
            tests.
        Calls:
            :meth:`_get_artifact_size`, :meth:`_artifact_serializer`,
            :meth:`_create_artifact_dir`, :meth:`_write_artifact_file`.
        """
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
        # Bucket each artifact by encoded-byte size.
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
        """Reconstruct a program's artifacts dict by merging both stores.

        Reads ``program.artifacts_json`` (small inline artifacts) and the
        directory at ``program.artifact_dir`` (large artifacts). On JSON
        decode error the inline portion is silently skipped — the goal is
        best-effort retrieval, not strict consistency.

        Args:
            program_id: Owning program id.

        Returns:
            Dict of key → value (string for text, bytes for binary). Empty
            dict if the program is unknown or has no artifacts.

        Called by:
            ``process_parallel.py`` (handing artifacts back to the
            evaluator's child-context builder), tests.
        Calls:
            :meth:`_load_artifact_dir`.
        """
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
        """Approximate UTF-8 byte size of an artifact value.

        Args:
            v: Artifact value of any type.

        Returns:
            Integer byte count. ``str`` is encoded UTF-8, ``bytes`` is
            ``len()``, anything else is ``str()``-coerced and encoded.

        Called by:
            :meth:`store_artifacts`.
        """
        if isinstance(v, str):
            return len(v.encode("utf-8"))
        elif isinstance(v, bytes):
            return len(v)
        return len(str(v).encode("utf-8"))

    def _artifact_serializer(self, obj):
        """Custom JSON serialiser hook that Base64-wraps ``bytes``.

        Wrapped form: ``{"__bytes__": base64-utf8-str}``. Non-bytes
        non-JSON-native objects raise ``TypeError`` so the JSON encoder
        surfaces a clean error.

        Args:
            obj: Object the JSON encoder can't natively handle.

        Returns:
            JSON-safe replacement for ``obj``.

        Raises:
            TypeError: When ``obj`` is not ``bytes``.

        Called by:
            ``json.dumps(..., default=self._artifact_serializer)`` inside
            :meth:`store_artifacts`.
        """
        if isinstance(obj, bytes):
            return {"__bytes__": base64.b64encode(obj).decode("utf-8")}
        raise TypeError(f"Not serializable: {type(obj)}")

    def _create_artifact_dir(self, pid):
        """Create and return the per-program artifacts directory path.

        Resolution order:

        1. ``config.artifacts_base_path`` (explicit override) if set.
        2. ``<db_path>/artifacts`` if ``db_path`` is configured.
        3. ``./artifacts`` as a last-resort cwd-relative fallback.

        The final path is ``<base>/<program_id>/`` and is created with
        ``exist_ok=True``.

        Args:
            pid: Program id.

        Returns:
            Absolute or relative directory path string.

        Called by:
            :meth:`store_artifacts`.
        """
        base = getattr(self.config, "artifacts_base_path", None) or (os.path.join(self.config.db_path or ".", "artifacts") if self.config.db_path else "./artifacts")
        d = os.path.join(base, pid)
        os.makedirs(d, exist_ok=True)
        return d

    def _cleanup_old_artifacts(self, checkpoint_path):
        """Delete artifact directories older than the configured retention.

        Walks ``<checkpoint_path>/artifacts/*`` and removes each
        subdirectory whose mtime is older than
        ``config.artifact_retention_days`` (in seconds). Errors are
        swallowed silently so a stuck artifact (open file handle, perms)
        doesn't break the save path.

        Args:
            checkpoint_path: The save-root passed to :meth:`save`.

        Called by:
            :meth:`save` (before writing fresh state).
        """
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
        """Persist one large artifact to disk.

        Filename is ``key`` filtered to ``[A-Za-z0-9._-]`` (with
        ``"artifact"`` as a fallback if every char is filtered out).
        Bytes are written in binary mode; everything else is
        ``str(value)``-coerced and written as UTF-8 text. IO errors are
        logged but not raised.

        Args:
            adir: Per-program artifacts directory.
            key: Artifact key (sanitised into a safe filename).
            value: Artifact value (bytes or anything stringable).

        Called by:
            :meth:`store_artifacts`.
        """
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
        """Load every file in ``adir`` into a dict keyed by filename.

        Tries UTF-8 text first; falls back to binary bytes on
        ``UnicodeDecodeError``. Outer exceptions are swallowed so a
        partially-broken artifact directory still yields the readable
        files.

        Args:
            adir: Directory of artifact files.

        Returns:
            Dict of filename → str | bytes.

        Called by:
            :meth:`get_artifacts`.
        """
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
        """Record a prompt + responses for a given program.

        No-op when ``config.log_prompts`` is false. Stored under
        ``self.prompts_by_program[program_id][template_key]``; the
        ``prompt`` dict is mutated to include a ``responses`` key
        (defaulting to ``[]``) so a single dict captures the full I/O.

        At save time the recorded entries are inlined into each program's
        JSON file (see :meth:`save`).

        Args:
            program_id: Program id the prompt produced.
            template_key: Logical name of the template (e.g.
                ``"full_rewrite_user"``).
            prompt: Prompt dict (will be mutated in place).
            responses: Optional list of LLM responses; defaults to ``[]``.

        Called by:
            ``process_parallel.py`` (immediately after each LLM call when
            prompt logging is on).
        """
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
