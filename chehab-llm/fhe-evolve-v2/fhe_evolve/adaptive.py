"""
Adaptive evolution control for FHE-Evolve.

Implements ideas from AdaEvolve and ShinkaEvolve:
- Accumulated improvement signal (G_t) per island
- Adaptive exploration intensity (I_t)
- UCB1-based island selection (replacing round-robin)
- Dynamic island spawning on global stagnation
- Transformation pattern tracking for meta-guidance
- Adaptive LLM temperature tied to exploration intensity

References:
- AdaEvolve: Hierarchical adaptive framework (Levels 1-3)
- ShinkaEvolve: Performance x novelty weighting, crossover mutation
"""

import logging
import math
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class AdaptiveConfig:
    """Configuration for adaptive evolution mechanisms."""

    # Level 1: Local adaptation (exploration intensity)
    i_min: float = 0.10  # Minimum exploration probability
    i_max: float = 0.70  # Maximum exploration probability
    rho: float = 0.92  # Decay factor for exponential moving averages
    epsilon: float = 1e-8  # Numerical stability constant

    # Level 2: Global adaptation (UCB island selection)
    ucb_c: float = 1.414  # UCB exploration constant (sqrt(2))
    stagnation_spawn_threshold: float = 0.02  # tau_S: spawn island when all G_t below this
    max_islands: int = 8  # Cap on dynamic island spawning

    # Level 3: Meta-guidance
    meta_stagnation_threshold: float = 0.12  # tau_M: trigger meta-guidance
    meta_pattern_window: int = 50  # Number of recent iterations to analyze
    max_meta_hints: int = 3  # Max hints to inject into prompts

    # Crossover mutation
    crossover_probability: float = 0.15  # Probability of crossover vs full rewrite

    # Retry on cheap failures
    max_retries_on_parse_fail: int = 2  # Retries for parse/type-check failures

    # Adaptive temperature
    temp_min: float = 0.4  # Temperature when fully exploiting
    temp_max: float = 1.0  # Temperature when fully exploring
    base_temperature: float = 0.7  # Fallback temperature

    # ShinkaEvolve-style offspring penalty
    offspring_penalty_enabled: bool = True
    sigmoid_lambda: float = 5.0

    # Phase 2: stagnation diagnosis + break-basin mutation mode
    stagnation_diagnosis_enabled: bool = False
    stagnation_threshold: int = 30       # iters with no improvement -> trigger
    break_basin_window: int = 20          # iters of break_basin mutation mode per trigger
    stagnation_diagnosis_cooldown: int = 40  # iters after break_basin before re-trigger  # Selection pressure for sigmoid scaling


@dataclass
class IslandState:
    """Adaptive state tracked per island."""

    # Accumulated improvement signal (G_t) - AdaEvolve Eq. 2
    g_t: float = 0.0

    # UCB statistics - AdaEvolve Eq. 5-6
    R_t: float = 0.0  # Decayed cumulative reward
    V_t: float = 0.0  # Decayed visit count
    n_k: int = 0  # Raw visit count

    # Local best fitness
    f_best: float = 0.0

    # Exploration intensity (computed, not stored permanently)
    last_i_t: float = 0.5

    # Phase 2: stagnation tracking
    # - iterations_since_improvement: incremented every completed iteration on this
    #   island, reset on a strict improvement in update_state().
    # - break_basin_remaining: when >0 the island is inside a break_basin window;
    #   the iteration submitter should route through the break_basin prompt
    #   branch. Decremented each time a break_basin iteration is submitted.
    # - diagnosis_cooldown: blocks stagnation diagnosis re-trigger for this many
    #   post-window iterations. Decremented every completed iteration while >0.
    # - active_diagnosis: the most recent StagnationDiagnosis dict (or None)
    #   currently driving the break_basin window.
    iterations_since_improvement: int = 0
    break_basin_remaining: int = 0
    diagnosis_cooldown: int = 0
    active_diagnosis: Optional[Dict[str, Any]] = None


class AdaptiveController:
    """
    Manages adaptive evolution across islands.

    Level 1: Per-island exploration intensity I_t derived from G_t
    Level 2: UCB1 island selection with globally normalized rewards
    Level 3: Meta-guidance via transformation pattern tracking
    """

    def __init__(self, config: AdaptiveConfig, num_islands: int):
        self.config = config
        self.num_islands = num_islands
        self.islands: List[IslandState] = [IslandState() for _ in range(num_islands)]
        self.f_global_best: float = 0.0
        self.total_iterations: int = 0

        # Transformation pattern tracking (meta-guidance)
        self._recent_improvements: List[Dict[str, Any]] = []
        self._meta_hints: List[str] = []
        self._last_meta_iteration: int = 0

        # Offspring tracking (ShinkaEvolve Idea 1)
        self._offspring_count: Dict[str, int] = {}

        logger.info(
            "AdaptiveController initialized | islands=%d rho=%.3f i_range=[%.2f, %.2f] ucb_c=%.3f",
            num_islands, config.rho, config.i_min, config.i_max, config.ucb_c,
        )

    # ------------------------------------------------------------------
    # Level 1: Local adaptation — exploration intensity
    # ------------------------------------------------------------------

    def compute_exploration_intensity(self, island_idx: int) -> float:
        """
        Compute I_t for an island. AdaEvolve Eq. 3:
        I_t = I_min + (I_max - I_min) / (1 + sqrt(G_{t-1} + eps))

        High G (productive) → low I (exploit). Low G (stagnant) → high I (explore).
        """
        state = self.islands[island_idx]
        g = state.g_t
        cfg = self.config

        denominator = 1.0 + math.sqrt(g + cfg.epsilon)
        i_t = cfg.i_min + (cfg.i_max - cfg.i_min) / denominator

        state.last_i_t = i_t
        return i_t

    def compute_adaptive_temperature(self, island_idx: int) -> float:
        """
        Map exploration intensity to LLM temperature.
        High exploration → high temperature (more creative).
        High exploitation → low temperature (more focused).
        """
        i_t = self.islands[island_idx].last_i_t
        cfg = self.config

        # Linear interpolation: I_t range [i_min, i_max] → temp range [temp_min, temp_max]
        i_range = cfg.i_max - cfg.i_min
        if i_range < cfg.epsilon:
            return cfg.base_temperature

        normalized = (i_t - cfg.i_min) / i_range  # 0 = full exploit, 1 = full explore
        return cfg.temp_min + normalized * (cfg.temp_max - cfg.temp_min)

    # ------------------------------------------------------------------
    # Level 2: Global adaptation — UCB island selection
    # ------------------------------------------------------------------

    def select_island(self) -> int:
        """
        Select island using UCB1. AdaEvolve Eq. 6:
        k* = argmax_k [ R_k/V_k + C * sqrt(ln(N) / n_k) ]

        Falls back to least-visited island if any island has n_k = 0.
        """
        self.total_iterations += 1
        N = self.total_iterations

        # Force-visit unvisited islands first
        unvisited = [i for i in range(self.num_islands) if self.islands[i].n_k == 0]
        if unvisited:
            chosen = random.choice(unvisited)
            logger.debug("UCB: force-visiting unvisited island %d", chosen)
            return chosen

        best_score = -float("inf")
        best_island = 0
        ln_N = math.log(N)

        for i in range(self.num_islands):
            state = self.islands[i]

            # Exploitation term: average recent reward
            exploitation = state.R_t / max(state.V_t, self.config.epsilon)

            # Exploration term: uncertainty bonus
            exploration = self.config.ucb_c * math.sqrt(ln_N / max(state.n_k, 1))

            ucb_score = exploitation + exploration

            if ucb_score > best_score:
                best_score = ucb_score
                best_island = i

        logger.debug(
            "UCB selected island %d | scores=%s",
            best_island,
            [
                f"i{i}: {self.islands[i].R_t / max(self.islands[i].V_t, 1e-8):.4f}+{self.config.ucb_c * math.sqrt(math.log(N) / max(self.islands[i].n_k, 1)):.4f}"
                for i in range(self.num_islands)
            ],
        )
        return best_island

    def update_state(self, island_idx: int, child_fitness: float, parent_id: Optional[str] = None) -> float:
        """
        Update adaptive state after evaluating a child program.
        AdaEvolve Algorithm 6 (UPDATESTATE).

        Returns the raw improvement delta (for logging).
        """
        state = self.islands[island_idx]
        rho = self.config.rho
        eps = self.config.epsilon

        delta = 0.0
        reward = 0.0

        if child_fitness > state.f_best:
            # Improvement found
            delta = (child_fitness - state.f_best) / (abs(state.f_best) + eps)
            state.g_t = rho * state.g_t + (1 - rho) * (delta ** 2)

            # Globally normalized reward (AdaEvolve Eq. 4)
            reward = (child_fitness - state.f_best) / (abs(self.f_global_best) + eps)

            state.f_best = child_fitness
            if child_fitness > self.f_global_best:
                self.f_global_best = child_fitness

            # Phase 2: reset stagnation counter on strict improvement. An
            # improvement ends the "stuck" state — we do NOT cancel an active
            # break_basin window (let it finish to see if the diagnosis bears
            # further fruit), but we do clear cool-down so the island can enter
            # a future diagnosis window promptly if it gets stuck again.
            state.iterations_since_improvement = 0
            state.diagnosis_cooldown = 0

            logger.info(
                "Improvement on island %d | delta=%.4f G_t=%.6f reward=%.4f new_best=%.4f",
                island_idx, delta, state.g_t, reward, child_fitness,
            )
        else:
            # No improvement — G_t decays
            state.g_t = rho * state.g_t
            state.iterations_since_improvement += 1

        # Update UCB statistics (AdaEvolve Eq. 5)
        state.R_t = rho * state.R_t + reward
        state.V_t = rho * state.V_t + 1
        state.n_k += 1

        # Track offspring
        if parent_id:
            self._offspring_count[parent_id] = self._offspring_count.get(parent_id, 0) + 1

        return delta

    def initialize_island_fitness(self, island_idx: int, fitness: float):
        """Set initial best fitness for an island (from seed program)."""
        if island_idx < len(self.islands):
            self.islands[island_idx].f_best = fitness
            if fitness > self.f_global_best:
                self.f_global_best = fitness

    # ------------------------------------------------------------------
    # ShinkaEvolve: Performance × Offspring-novelty weighted sampling
    # ------------------------------------------------------------------

    def compute_parent_weight(
        self, program_fitness: float, program_id: str, median_fitness: float
    ) -> float:
        """
        ShinkaEvolve-style parent weighting:
        w_i = s_i * h_i
        where s_i = sigmoid(lambda * (fitness - median)) [performance]
              h_i = 1 / (1 + offspring_count) [novelty/diversity]
        """
        lam = self.config.sigmoid_lambda

        # Performance component: sigmoid scaling
        s_i = 1.0 / (1.0 + math.exp(-lam * (program_fitness - median_fitness)))

        # Novelty component: offspring penalty
        if self.config.offspring_penalty_enabled:
            n_offspring = self._offspring_count.get(program_id, 0)
            h_i = 1.0 / (1.0 + n_offspring)
        else:
            h_i = 1.0

        return s_i * h_i

    def get_offspring_count(self, program_id: str) -> int:
        return self._offspring_count.get(program_id, 0)

    # ------------------------------------------------------------------
    # Level 3: Meta-guidance — transformation pattern tracking
    # ------------------------------------------------------------------

    def record_improvement(
        self,
        island_idx: int,
        parent_code: str,
        child_code: str,
        parent_fitness: float,
        child_fitness: float,
        changes_description: str,
        iteration: int,
        parent_metrics: Optional[Dict[str, Any]] = None,
        child_metrics: Optional[Dict[str, Any]] = None,
        llm_reflection: Optional[Any] = None,
    ):
        """Record a successful improvement with two layers of reflection.

        Layer 1 (always): metric-delta analysis — deterministic, precise, free.
        Layer 2 (when available): LLM structural analysis — names the transformation
        pattern and suggests what to try next.
        """
        if child_fitness <= parent_fitness:
            return

        # Layer 1: metric-delta reflection (deterministic)
        metric_reflection = self._reflect_on_improvement(
            parent_code, child_code, parent_metrics or {}, child_metrics or {},
            parent_fitness, child_fitness,
        )

        # Layer 2: LLM structural reflection (when provided by ReflectionEngine)
        llm_hint = ""
        if llm_reflection is not None:
            llm_hint = llm_reflection.to_hint() if hasattr(llm_reflection, "to_hint") else str(llm_reflection)

        self._recent_improvements.append({
            "island": island_idx,
            "delta": child_fitness - parent_fitness,
            "description": changes_description,
            "reflection": metric_reflection,
            "llm_reflection": llm_hint,
            "parent_len": len(parent_code),
            "child_len": len(child_code),
            "child_fitness": child_fitness,
            "iteration": iteration,
            "metric_deltas": self._compute_metric_deltas(parent_metrics or {}, child_metrics or {}),
        })

        # Keep window bounded
        if len(self._recent_improvements) > self.config.meta_pattern_window * 2:
            self._recent_improvements = self._recent_improvements[-self.config.meta_pattern_window:]

    @staticmethod
    def _compute_metric_deltas(parent_m: Dict[str, Any], child_m: Dict[str, Any]) -> Dict[str, float]:
        """Compute per-metric deltas between parent and child."""
        deltas = {}
        for key in ("raw_mul_depth", "raw_weighted_cost", "raw_rotation_count",
                     "raw_total_ops", "raw_expression_depth", "execution_time_ms",
                     "remaining_noise_budget"):
            pv = parent_m.get(key)
            cv = child_m.get(key)
            if isinstance(pv, (int, float)) and isinstance(cv, (int, float)):
                deltas[key] = cv - pv
        return deltas

    @staticmethod
    def _reflect_on_improvement(
        parent_code: str, child_code: str,
        parent_m: Dict[str, Any], child_m: Dict[str, Any],
        parent_fitness: float, child_fitness: float,
    ) -> str:
        """
        Generate a domain-level reflection on WHY this mutation improved fitness.

        Analyzes metric deltas to produce actionable insight like:
        "Reduced mul_depth from 5→3 (-2) by factoring shared sub-expressions.
         This was the dominant improvement; weighted_cost also dropped 30%."

        This is the ReEvo-inspired per-mutation reflection — no LLM call needed,
        pure metric analysis gives precise, reliable domain knowledge.
        """
        parts: List[str] = []
        delta = child_fitness - parent_fitness

        parts.append(f"Score {parent_fitness:.2f}→{child_fitness:.2f} (+{delta:.2f}).")

        # Analyze which metrics improved and which regressed
        improvements: List[str] = []
        regressions: List[str] = []

        for key, label, direction in [
            ("raw_mul_depth", "mul_depth", "lower_better"),
            ("raw_weighted_cost", "weighted_cost", "lower_better"),
            ("raw_rotation_count", "rotations", "lower_better"),
            ("raw_total_ops", "total_ops", "lower_better"),
            ("raw_expression_depth", "expr_depth", "lower_better"),
            ("execution_time_ms", "runtime", "lower_better"),
            ("remaining_noise_budget", "noise_budget", "higher_better"),
        ]:
            pv = parent_m.get(key)
            cv = child_m.get(key)
            if not (isinstance(pv, (int, float)) and isinstance(cv, (int, float))):
                continue
            if pv == cv:
                continue

            diff = cv - pv
            better = (diff < 0) if direction == "lower_better" else (diff > 0)
            magnitude = abs(diff)

            if isinstance(pv, int) and isinstance(cv, int):
                desc = f"{label} {pv}→{cv} ({diff:+d})"
            else:
                desc = f"{label} {pv:.1f}→{cv:.1f} ({diff:+.1f})"

            if better:
                improvements.append(desc)
            else:
                regressions.append(desc)

        if improvements:
            parts.append("Improved: " + ", ".join(improvements) + ".")
        if regressions:
            parts.append("Trade-offs: " + ", ".join(regressions) + ".")

        # Structural analysis: size change
        len_diff = len(child_code) - len(parent_code)
        if abs(len_diff) > 50:
            if len_diff < 0:
                parts.append(f"Expression shortened by {-len_diff} chars (simplification).")
            else:
                parts.append(f"Expression grew by {len_diff} chars (likely vectorization or factoring).")

        return " ".join(parts)

    # ------------------------------------------------------------------
    # Phase 2: per-island stagnation diagnosis + break_basin lifecycle
    # ------------------------------------------------------------------

    def should_trigger_stagnation_diagnosis(self, island_idx: int) -> bool:
        """Return True iff this island has stagnated long enough to warrant an
        LLM diagnosis call, and is not already inside a break_basin window or
        post-window cool-down.

        The threshold check uses ``>=`` so that the first eligible iteration
        after crossing the counter fires exactly once (then break_basin_remaining
        becomes non-zero and suppresses further triggers).
        """
        if not self.config.stagnation_diagnosis_enabled:
            return False
        if island_idx >= len(self.islands):
            return False
        state = self.islands[island_idx]
        if state.break_basin_remaining > 0:
            return False
        if state.diagnosis_cooldown > 0:
            return False
        return state.iterations_since_improvement >= self.config.stagnation_threshold

    def begin_break_basin(
        self, island_idx: int, diagnosis: Optional[Dict[str, Any]] = None
    ) -> None:
        """Enter a break_basin window for ``island_idx``.

        Callers are expected to have already produced ``diagnosis`` via the
        LLM diagnosis engine. Passing ``None`` still opens the window but the
        break_basin prompt will have no diagnosis-driven hints — useful for
        tests that exercise the lifecycle without touching the LLM.
        """
        if island_idx >= len(self.islands):
            return
        state = self.islands[island_idx]
        state.break_basin_remaining = self.config.break_basin_window
        state.active_diagnosis = diagnosis
        logger.info(
            "Break-basin opened on island %d | window=%d has_diagnosis=%s",
            island_idx, state.break_basin_remaining, diagnosis is not None,
        )

    def in_break_basin(self, island_idx: int) -> bool:
        """True iff this island currently has an open break_basin window."""
        if island_idx >= len(self.islands):
            return False
        return self.islands[island_idx].break_basin_remaining > 0

    def get_active_diagnosis(self, island_idx: int) -> Optional[Dict[str, Any]]:
        """Return the diagnosis currently driving break_basin on this island."""
        if island_idx >= len(self.islands):
            return None
        return self.islands[island_idx].active_diagnosis

    def consume_break_basin_slot(self, island_idx: int) -> None:
        """Decrement the break_basin counter after a break_basin iteration has
        been submitted. Transitions the island into the diagnosis cool-down
        state at the boundary (counter hits 0).
        """
        if island_idx >= len(self.islands):
            return
        state = self.islands[island_idx]
        if state.break_basin_remaining <= 0:
            return
        state.break_basin_remaining -= 1
        if state.break_basin_remaining == 0:
            state.diagnosis_cooldown = self.config.stagnation_diagnosis_cooldown
            state.active_diagnosis = None
            logger.info(
                "Break-basin closed on island %d | cooldown=%d iters",
                island_idx, state.diagnosis_cooldown,
            )

    def tick_diagnosis_cooldown(self, island_idx: int) -> None:
        """Decrement post-window cool-down counter. Call once per completed
        iteration on this island. Called after ``update_state`` so that
        a fresh improvement (which also zeroes the cooldown) is not
        inadvertently shifted.
        """
        if island_idx >= len(self.islands):
            return
        state = self.islands[island_idx]
        if state.diagnosis_cooldown > 0:
            state.diagnosis_cooldown -= 1

    def check_global_stagnation(self) -> bool:
        """Check if ALL islands are below meta-stagnation threshold."""
        return all(
            state.g_t <= self.config.meta_stagnation_threshold
            for state in self.islands
        )

    def check_spawn_stagnation(self) -> bool:
        """Check if ALL islands are below spawn threshold (deeper stagnation)."""
        return all(
            state.g_t <= self.config.stagnation_spawn_threshold
            for state in self.islands
        )

    def should_spawn_island(self) -> bool:
        """Check if we should dynamically spawn a new island."""
        return (
            self.check_spawn_stagnation()
            and self.num_islands < self.config.max_islands
            and self.total_iterations > self.num_islands * 5  # Min iterations before spawning
        )

    def spawn_island(self) -> int:
        """Add a new island with fresh adaptive state. Returns new island index."""
        new_idx = self.num_islands
        self.islands.append(IslandState())
        self.num_islands += 1
        logger.info(
            "Spawned new island %d | total_islands=%d trigger=global_stagnation",
            new_idx, self.num_islands,
        )
        return new_idx

    def get_meta_hints(self) -> List[str]:
        """
        Generate meta-guidance from statistical analysis of recent improvements.

        Unlike generic LLM reflection, this does deterministic metric-delta
        analysis. For FHE expressions, the metrics are quantifiable and the
        cost model is known — statistical patterns over (parent→child) deltas
        tell us exactly which optimizations are productive and which trade-offs
        are worth making.

        Produces three kinds of insight:
        1. Per-mutation reflections: what changed in the best recent improvements
        2. Metric correlations: which metric reductions drive the biggest score gains
        3. Trade-off analysis: which regressions are acceptable for net improvement
        """
        if not self._recent_improvements:
            return []

        recent = self._recent_improvements[-self.config.meta_pattern_window:]
        hints: List[str] = []

        # --- 1. Per-mutation reflections from top improvements ---
        # Prefer LLM reflections (structural insight) when available,
        # fall back to metric-delta reflections (quantitative)
        top = sorted(recent, key=lambda r: r["delta"], reverse=True)[:3]
        reflections: List[str] = []
        for r in top:
            llm_ref = r.get("llm_reflection", "")
            metric_ref = r.get("reflection", "")
            # LLM reflection names the pattern; metric reflection gives the numbers.
            # Combine both when available for maximum insight.
            if llm_ref and metric_ref:
                reflections.append(f"{llm_ref} ({metric_ref})")
            elif llm_ref:
                reflections.append(llm_ref)
            elif metric_ref:
                reflections.append(metric_ref)
        if reflections:
            hints.append("Best recent mutations:\n" + "\n".join(f"  - {r}" for r in reflections))

        if len(recent) < 3:
            return hints[:self.config.max_meta_hints]

        # --- 2. Metric correlation: which reductions drive score gains? ---
        # For each metric, compute how often reducing it coincided with improvement
        metric_labels = [
            ("raw_mul_depth", "mul_depth"),
            ("raw_weighted_cost", "weighted_cost"),
            ("raw_rotation_count", "rotations"),
            ("raw_total_ops", "total_ops"),
        ]
        # Correlate metric deltas with fitness deltas
        best_correlate = None
        best_correlate_rate = 0.0
        for key, label in metric_labels:
            reduced_and_improved = sum(
                1 for r in recent
                if r.get("metric_deltas", {}).get(key, 0) < 0
            )
            rate = reduced_and_improved / len(recent) if recent else 0
            if rate > best_correlate_rate:
                best_correlate_rate = rate
                best_correlate = label

        if best_correlate and best_correlate_rate >= 0.5:
            hints.append(
                f"Reducing {best_correlate} correlated with improvement in "
                f"{best_correlate_rate:.0%} of recent successful mutations — "
                f"prioritize {best_correlate} reduction."
            )

        # --- 3. Trade-off analysis: acceptable regressions ---
        # Find metrics that regressed in most improvements (trade-offs the optimizer is making)
        for key, label in metric_labels:
            regressed_but_net_positive = sum(
                1 for r in recent
                if r.get("metric_deltas", {}).get(key, 0) > 0  # metric got worse
                and r["delta"] > 0  # but overall score improved
            )
            rate = regressed_but_net_positive / len(recent) if recent else 0
            if rate >= 0.4:
                hints.append(
                    f"Trade-off pattern: {label} increased in {rate:.0%} of improvements "
                    f"— acceptable when other metrics improve more."
                )
                break  # Only report the most common trade-off

        return hints[:self.config.max_meta_hints]

    # ------------------------------------------------------------------
    # Evaluation feedback synthesis
    # ------------------------------------------------------------------

    @staticmethod
    def synthesize_evaluation_feedback(
        metrics: Dict[str, Any],
        reference_metrics: Optional[Dict[str, Any]] = None,
        parent_metrics: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Generate a rich diagnostic from evaluation metrics.

        Instead of just numbers, this produces an execution-trace-level analysis
        telling the LLM what the dominant bottleneck is, what phase failed,
        and what specific action would improve the score most.
        """
        if not metrics:
            return ""

        parts: List[str] = []

        # --- Phase failures: tell the LLM exactly what went wrong ---
        error = metrics.get("error")
        correctness = metrics.get("correctness", 1.0)
        penalty = metrics.get("penalty_coeff", 0.0)

        if correctness < 1.0 and error:
            if "parse error" in str(error).lower():
                parts.append(f"FAILED at Phase 1 (parse): {error}. Fix S-expression syntax.")
            elif "type error" in str(error).lower():
                parts.append(f"FAILED at Phase 3 (type-check): {error}. Check operator arity and scalar/vector types.")
            elif "semantic mismatch" in str(error).lower():
                parts.append(f"FAILED at Phase 4 (correctness): expression is not semantically equivalent to the reference. Do NOT change the mathematical meaning.")
            elif "compiler failure" in str(error).lower():
                parts.append(f"FAILED at Phase 5 (compiler): {error}. The expression compiles but crashes at runtime.")
            elif "noise budget" in str(error).lower():
                parts.append(f"FAILED at Phase 6 (noise): {error}. Multiplicative depth is too high for the FHE parameters — reduce mul chains.")
            else:
                parts.append(f"FAILED: {error} (penalty={penalty:.0%}).")
            # For failed programs, the most important info is what failed
            return " ".join(parts)

        # --- Successful program: identify the dominant bottleneck ---
        cost = metrics.get("raw_weighted_cost", 0)
        mul_depth = metrics.get("raw_mul_depth", 0)
        rotation_count = metrics.get("raw_rotation_count", 0)
        total_ops = metrics.get("raw_total_ops", 0)
        expr_depth = metrics.get("raw_expression_depth", 0)
        combined = metrics.get("combined_score", 0)
        compiler_ran = metrics.get("compiler_evaluated", False)
        noise_budget = metrics.get("remaining_noise_budget")
        exec_time = metrics.get("execution_time_ms")
        runtime_cv = metrics.get("runtime_cv")

        parts.append(f"Score={combined:.2f}.")

        # Cost breakdown: identify what dominates weighted_cost
        if cost > 0:
            # weighted_cost: ct×ct mul=200, rotation=150, mul-by-const=15, add=1
            # Estimate dominant cost contributions
            mul_cost_estimate = total_ops * 200 if total_ops else 0
            rotation_cost_estimate = rotation_count * 150 if rotation_count else 0
            if mul_cost_estimate > cost * 0.5:
                parts.append(f"BOTTLENECK: multiplications dominate cost ({total_ops} ops × 200 = ~{total_ops*200}). Reduce ct×ct multiplications or restructure to expose constant operands (cost 15 instead of 200).")
            elif rotation_cost_estimate > cost * 0.3:
                parts.append(f"BOTTLENECK: rotations account for {rotation_count}×150={rotation_count*150} of {cost:.0f} total cost. Fuse into VecAddRot/VecMulRot or eliminate unnecessary rotations.")

        # Mul depth analysis
        if reference_metrics:
            ref_depth = reference_metrics.get("raw_mul_depth", 0)
            ref_cost = reference_metrics.get("raw_weighted_cost", 1)
            if ref_depth and ref_depth > 0:
                depth_ratio = mul_depth / ref_depth
                if depth_ratio > 1.3:
                    parts.append(f"Mul depth {mul_depth} is {depth_ratio:.1f}× reference ({ref_depth}). Balance mul trees: `(* (* a b) (* c d))` is depth 2 vs `(* (* (* a b) c) d)` depth 3.")
                elif depth_ratio < 0.8:
                    parts.append(f"Mul depth {mul_depth} is already {depth_ratio:.1f}× reference — good. Focus on reducing weighted_cost instead.")
            if ref_cost and ref_cost > 0:
                cost_ratio = cost / ref_cost
                if cost_ratio > 1.5:
                    parts.append(f"Weighted cost {cost:.0f} is {cost_ratio:.1f}× reference ({ref_cost:.0f}).")
                elif cost_ratio < 0.8:
                    parts.append(f"Weighted cost already {cost_ratio:.1f}× reference — competitive.")
        else:
            if mul_depth > 5:
                parts.append(f"Mul depth={mul_depth}. Try balancing multiplication trees.")
            if rotation_count > 10:
                parts.append(f"Rotations={rotation_count}. Try VecAddRot/VecMulRot fusion.")

        # Compiler runtime details (only when available)
        if compiler_ran:
            if noise_budget is not None:
                if noise_budget <= 2:
                    parts.append(f"WARNING: noise budget nearly exhausted ({noise_budget} remaining). Reducing mul_depth is critical.")
                elif noise_budget > 10:
                    parts.append(f"Noise budget comfortable ({noise_budget}). Can trade depth for lower cost.")
            if exec_time is not None:
                if runtime_cv is not None and runtime_cv > 0.2:
                    parts.append(f"Runtime {exec_time:.1f}ms but high variance (CV={runtime_cv:.2f}) — measurement unreliable.")
                elif exec_time is not None:
                    parts.append(f"Runtime {exec_time:.1f}ms.")

        # Delta from parent (if parent metrics available)
        if parent_metrics:
            parent_score = parent_metrics.get("combined_score", 0)
            if parent_score > 0 and combined > 0:
                delta = combined - parent_score
                if delta > 0:
                    parts.append(f"Improved +{delta:.2f} over parent ({parent_score:.2f}→{combined:.2f}).")
                elif delta < -1:
                    parts.append(f"Regressed {delta:.2f} from parent ({parent_score:.2f}→{combined:.2f}).")

        return " ".join(parts)

    # ------------------------------------------------------------------
    # Crossover support
    # ------------------------------------------------------------------

    def should_crossover(self) -> bool:
        """Decide whether this mutation should be a crossover."""
        return random.random() < self.config.crossover_probability

    # ------------------------------------------------------------------
    # Serialization (for checkpoints)
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        return {
            "num_islands": self.num_islands,
            "f_global_best": self.f_global_best,
            "total_iterations": self.total_iterations,
            "islands": [
                {
                    "g_t": s.g_t, "R_t": s.R_t, "V_t": s.V_t,
                    "n_k": s.n_k, "f_best": s.f_best, "last_i_t": s.last_i_t,
                    "iterations_since_improvement": s.iterations_since_improvement,
                    "break_basin_remaining": s.break_basin_remaining,
                    "diagnosis_cooldown": s.diagnosis_cooldown,
                    "active_diagnosis": s.active_diagnosis,
                }
                for s in self.islands
            ],
            "offspring_count": dict(self._offspring_count),
            "recent_improvements": self._recent_improvements[-self.config.meta_pattern_window:],
            "meta_hints": self._meta_hints,
        }

    def load_dict(self, data: Dict[str, Any]):
        if not data:
            return
        self.f_global_best = data.get("f_global_best", 0.0)
        self.total_iterations = data.get("total_iterations", 0)

        for i, sd in enumerate(data.get("islands", [])):
            if i < len(self.islands):
                s = self.islands[i]
                s.g_t = sd.get("g_t", 0.0)
                s.R_t = sd.get("R_t", 0.0)
                s.V_t = sd.get("V_t", 0.0)
                s.n_k = sd.get("n_k", 0)
                s.f_best = sd.get("f_best", 0.0)
                s.last_i_t = sd.get("last_i_t", 0.5)
                s.iterations_since_improvement = sd.get("iterations_since_improvement", 0)
                s.break_basin_remaining = sd.get("break_basin_remaining", 0)
                s.diagnosis_cooldown = sd.get("diagnosis_cooldown", 0)
                s.active_diagnosis = sd.get("active_diagnosis")

        # Restore additional islands if saved state has more
        saved_count = data.get("num_islands", self.num_islands)
        while len(self.islands) < saved_count:
            self.islands.append(IslandState())
            self.num_islands = len(self.islands)

        self._offspring_count = data.get("offspring_count", {})
        self._recent_improvements = data.get("recent_improvements", [])
        self._meta_hints = data.get("meta_hints", [])

        logger.info(
            "Restored adaptive state | islands=%d total_iter=%d f_global=%.4f",
            self.num_islands, self.total_iterations, self.f_global_best,
        )
