"""Adaptive evolution control for FHE-Evolve.

Purpose
-------
This module is the *steering* layer of the evolutionary loop. The base
loop in ``process_parallel.py`` produces and evaluates VecLang programs
on each island; this module decides:

  * Which island the next mutation should target (UCB1 island selection).
  * How "explorative" that mutation should be (exploration intensity
    ``I_t`` and the LLM sampling temperature derived from it).
  * Which mode the iteration runs in — pure exploit, exploit-leaning
    crossover, explore, or explore-leaning crossover.
  * Whether to spawn a brand-new island when every existing island has
    flatlined (dynamic island spawning under global stagnation).
  * Whether the iteration is inside a "break-basin" window driven by an
    LLM stagnation diagnosis (Phase 2 lifecycle).
  * Which parents the database should bias selection toward (performance
    × offspring-novelty re-weighting).
  * What meta-guidance hints to inject into the next prompt batch
    (statistical pattern mining over recent improvements).

When invoked
------------
The orchestrator (``ProcessParallelController`` in ``process_parallel.py``)
constructs a single ``AdaptiveController`` from ``config.adaptive`` at
startup. It is consulted on essentially every iteration:

  * Before submitting an iteration: ``select_island``,
    ``compute_exploration_intensity``, ``compute_adaptive_temperature``,
    ``compute_alpha``, ``select_mode``, ``in_break_basin``,
    ``get_active_diagnosis``.
  * On global stagnation: ``should_spawn_island`` / ``spawn_island``.
  * After the child is evaluated: ``update_state`` (always),
    ``tick_diagnosis_cooldown`` (always), ``record_improvement`` (only on
    MOQD gain), ``should_trigger_stagnation_diagnosis``,
    ``begin_break_basin`` once a diagnosis arrives, and
    ``consume_break_basin_slot`` once a break-basin iteration is submitted.
  * Per-iteration submit: ``compute_n_candidates`` to derive how many
    children the worker should fan out to from one prompt.
  * Periodically (every ``meta_pattern_window`` iterations): the
    controller calls ``get_meta_hints`` for prompt construction.
  * On checkpoint save / restore: ``to_dict`` / ``load_dict``.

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

# Composite structural distance over (op-count cosine, expression depth,
# rotation share). Used by the crossover-related signal helpers below
# to score island diversity / inter-island divergence / donor distance.
from fhe_evolve.utils.metrics_utils import structural_signature_distance
from fhe_evolve.utils.moqd import relative_moqd_delta

logger = logging.getLogger(__name__)


@dataclass
class AdaptiveConfig:
    """Configuration for adaptive evolution mechanisms.

    Holds the static knobs read by ``AdaptiveController`` at every step.
    All defaults here are also surfaced (with the same names) on
    ``config.adaptive`` in ``fhe_evolve/config.py`` so YAML overrides
    apply transparently.

    Attributes:
        i_min: Lower bound on the exploration intensity ``I_t``. With
            ``g_t -> infinity`` (highly productive island) ``I_t``
            saturates at this value. 0.10 means we still pay 10%
            exploration even on a winning island so the search does not
            collapse.
        i_max: Upper bound on ``I_t``. With ``g_t -> 0`` (fully stagnant
            island) ``I_t`` saturates at this value. 0.70 ensures even a
            "fully exploring" island still leaves 30% mass on
            exploitation/refinement.
        rho: Decay factor for the exponential moving averages of
            ``g_t`` (improvement signal) and the UCB statistics
            ``R_t`` / ``V_t``. 0.92 gives an effective half-life of
            ``log(0.5)/log(0.92) ~ 8`` iterations.
        epsilon: Tiny constant injected into denominators and
            ``sqrt`` arguments to avoid divide-by-zero / sqrt(0).
        ucb_c: UCB1 exploration constant. Default ``sqrt(2)`` is the
            theoretical optimum for [0,1]-bounded rewards.
        stagnation_spawn_threshold: ``tau_S``. When *every* island has
            ``g_t <= tau_S`` we treat the population as deeply stagnant
            and consider spawning a fresh island.
        max_islands: Hard cap on dynamic spawns; prevents runaway
            island creation if the search is structurally unsolvable.
        meta_stagnation_threshold: ``tau_M``. Higher than ``tau_S``;
            used by ``check_global_stagnation`` to decide whether
            meta-guidance is appropriate.
        meta_pattern_window: Number of recent improvements analysed by
            ``get_meta_hints``. Also used by ``process_parallel`` as
            the period for periodic reflection-window resets.
        max_meta_hints: Cap on how many distinct hint strings the
            controller emits per call (avoids prompt bloat).
        max_retries_on_parse_fail: Caller-side retry budget for cheap
            parse/type errors. Surface here so YAML can change it.
        temp_min: LLM temperature when the island is fully exploiting
            (``I_t = i_min``). Lower temperature -> more deterministic.
        temp_max: LLM temperature when the island is fully exploring
            (``I_t = i_max``). Higher temperature -> more creative.
        base_temperature: Fallback temperature returned by
            ``compute_adaptive_temperature`` when the configured
            ``[i_min, i_max]`` range collapses to zero.
        offspring_penalty_enabled: Whether the database's quality-weighted
            sampler multiplies each parent weight by the ShinkaEvolve
            novelty factor ``1 / (1 + offspring_count)`` to discourage
            re-mining one lineage.
        beta_base: Base sharpness coefficient for the quality softmax and
            the log-space time-score penalty. Effective per-iteration
            sharpness is ``beta_base * alpha`` so exploit-leaning islands
            (α≈1) sharpen the preference for high-HV-contribution programs
            and explore-leaning islands (α≈0) flatten it toward uniform.
        n_candidates_max: Hard cap on the number of children generated per
            submitted iteration. Per-island N is
            ``round(1 + (1 - alpha) * (n_candidates_max - 1))`` — exploit
            collapses to N=1, explore fans out to N=n_candidates_max
            parallel candidates from the same prompt.
        stagnation_diagnosis_enabled: Master switch for the Phase 2
            LLM diagnosis + break-basin lifecycle.
        stagnation_threshold: Iterations without improvement on a
            single island before ``should_trigger_stagnation_diagnosis``
            fires. Default 30.
        break_basin_window: Number of iterations the island stays in
            break-basin mode after a diagnosis is opened. Each time a
            break-basin iteration is submitted, the counter is decremented.
        stagnation_diagnosis_cooldown: Iterations after break-basin closes
            during which re-triggering of diagnosis is blocked. Prevents
            the diagnosis from firing every iteration once the island
            settles back into stagnation post-window.
    """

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

    # Retry on cheap failures
    max_retries_on_parse_fail: int = 2  # Retries for parse/type-check failures

    # Adaptive temperature
    temp_min: float = 0.4  # Temperature when fully exploiting
    temp_max: float = 1.0  # Temperature when fully exploring
    base_temperature: float = 0.7  # Fallback temperature

    # ShinkaEvolve-style offspring penalty (kept as multiplicative weight
    # downstream; toggled at the database call site, not here).
    offspring_penalty_enabled: bool = True

    # Sharpness coefficients for the within-cell quality/diversity blend
    # used by ``_quality_diverse_weights``. All three are α-scaled, with
    # quality and time-penalty scaling with α (exploit axis) and the
    # diversity softmax scaling symmetrically with (1−α) (explore axis):
    #
    #   β_q    = beta_q_base    · α        (quality softmax — peaks at exploit)
    #   β_time = beta_time_base · α        (log-time penalty — exploit only)
    #   β_d    = beta_d_base    · (1 − α)  (diversity softmax — peaks at explore)
    #
    # Why symmetric scaling for diversity?
    # ------------------------------------
    # Without the (1−α) factor on β_d, diversity logits keep a fixed
    # sharpness regardless of α. The log-space blend
    # ``log_p = α · log(p_q) + (1−α) · log(p_d)`` then yields effective
    # coefficients ``α · β_q`` on the quality contribution but
    # ``(1−α) · β_d`` (with β_d fixed) on the diversity contribution.
    # At α = 0.5 with the default ``β_q_base = β_d_base = 0.5`` and
    # ``β_d_fixed ≈ 1`` (i.e. the unscaled ``1/d_spread`` regime) the
    # diversity term dominates by ~4×, even though the blend
    # nominally weights them 50/50. Scaling β_d by (1−α) restores the
    # intended symmetry: at intermediate α both softmaxes flatten so
    # neither term dominates by virtue of fixed sharpness, and the
    # blend coefficients alone control the exploit/explore balance.
    #
    # Why independent bases?
    # ----------------------
    # The three terms operate on different magnitudes. β_q multiplies an
    # IQR-normalised quantity whose range is ~[-2.5, 2.5]; β_time
    # multiplies a raw log-time deviation whose range is ~[-3.5, 3.5]
    # (FHE programs span 3+ orders of magnitude in execution time);
    # β_d multiplies a ``d / d_spread`` deviation whose range is
    # roughly [0, 3]. Sharing a single base would couple these together
    # and produce one term that drowns out the others; tune each
    # independently to its own selection pressure.
    beta_q_base: float = 0.5
    beta_time_base: float = 0.5
    beta_d_base: float = 0.5
    n_candidates_max: int = 2

    # Phase 2: stagnation diagnosis + break-basin mutation mode
    stagnation_diagnosis_enabled: bool = False
    stagnation_threshold: int = 30       # iters with no improvement -> trigger
    break_basin_window: int = 20          # iters of break_basin mutation mode per trigger
    stagnation_diagnosis_cooldown: int = 40  # iters after break_basin before re-trigger

    # Global breakthrough-guidance gate. Independent of stagnation
    # diagnosis: stagnation_diagnosis fires per-island on a cost
    # plateau, breakthrough-guidance fires globally when ALL islands'
    # G_t fall below ``meta_stagnation_threshold``. Both can be on,
    # off, or independently toggled by ablation overlays. Default True
    # so legacy configs (which never specified the field) keep their
    # historical behaviour, while the c4/c6 overlays which DO specify
    # ``guidance_enabled: false`` actually flow through to runtime.
    guidance_enabled: bool = True

    # Crossover probability signal (independent of alpha).
    # Drives ``compute_p_crossover`` which combines three sources:
    #   1. internal-island diversity D_k (raw, in [0,1]; low → crossover)
    #   2. inter-island divergence   Δ_norm = Δ_k / (Δ_max + ε)  (high → crossover)
    #   3. single-parent plateau     plateau_norm  (long → crossover)
    # Final p_cross = sigmoid(w1*(1-D_k) + w2*Δ_norm + w3*plateau_norm - bias).
    #
    # ``p_crossover_bias`` is calibrated against a representative neutral
    # state on the *raw D_k* signal (since D_k is no longer divided by a
    # global D_max). At a typical neutral mid-run state:
    #   D_k ≈ 0.3   → (1 - D_k) ≈ 0.7
    #   Δ_norm ≈ 0.6  (self-calibrated, moderate divergence)
    #   plateau_norm ≈ 0.5
    # the unbiased argument is w1*0.7 + w2*0.6 + w3*0.5 = 1.0 + 0.6 + 0.25 = 1.55.
    # Targeting p_cross ≈ 0.15 at neutral (sigmoid arg ≈ ln(0.15/0.85) ≈ -1.74)
    # gives bias ≈ 1.55 + 1.74 ≈ 3.3.
    plateau_threshold: int = 30           # iters before plateau signal saturates
    p_crossover_w1: float = 1.0           # weight: internal diversity
    p_crossover_w2: float = 1.0           # weight: inter-island divergence
    p_crossover_w3: float = 0.5           # weight: plateau
    p_crossover_bias: float = 3.3         # sigmoid offset (see docstring above)
    # Donor reward discount. Only applied to the donor island's
    # ``R_donor`` accumulator; never affects UCB.
    gamma_donor: float = 0.3


@dataclass
class IslandState:
    """Adaptive state tracked per island.

    One instance lives per island inside ``AdaptiveController.islands``.
    Holds both the AdaEvolve EMAs (``g_t``, ``R_t``, ``V_t``) and the
    Phase-2 break-basin lifecycle counters.

    Attributes:
        g_t: Accumulated improvement signal (AdaEvolve Eq. 2). EMA of
            ``delta**2`` over iterations where the child grew the
            archive's MOQD score, decayed by ``rho`` on every step.
            High ``g_t`` => island is productive; low ``g_t`` =>
            stagnant. Drives both ``I_t`` (Eq. 3) and the meta-stagnation
            checks.
        R_t: Decayed cumulative UCB reward (AdaEvolve Eq. 5). Same
            decay ``rho`` as ``g_t``. Numerator of the exploitation
            term in UCB1.
        V_t: Decayed visit count (AdaEvolve Eq. 5). Denominator of the
            exploitation term in UCB1. Decayed alongside ``R_t``.
        n_k: Raw (un-decayed) visit count. Used by the UCB1 exploration
            term ``sqrt(ln(N) / n_k)`` because that bound assumes
            integer pulls.
        (Note: a ``last_i_t`` cache field used to live here. It was
        deleted because every downstream consumer
        (``compute_adaptive_temperature``, ``compute_alpha``) recomputes
        from ``g_t`` directly via :meth:`compute_exploration_intensity`.
        The cache was effectively write-only.)
        iterations_since_improvement: Counter incremented every
            completed iteration on this island, reset to 0 when a child
            from this island grows the global hypervolume
            (``delta > 0``). Drives the Phase-2 stagnation trigger.
        break_basin_remaining: When ``> 0`` the island is inside an
            open break-basin window. The iteration submitter routes
            through the break-basin prompt branch and decrements this
            counter via ``consume_break_basin_slot``. Reaching 0 closes
            the window and arms the cooldown.
        diagnosis_cooldown: Post-window cooldown counter. While ``> 0``,
            ``should_trigger_stagnation_diagnosis`` returns ``False`` so
            we do not fire diagnosis again the moment the window closes.
            Decremented every completed iteration by
            ``tick_diagnosis_cooldown``.
        active_diagnosis: ``StagnationDiagnosis.to_dict()`` (or ``None``)
            currently driving the open break-basin window. Cleared when
            the window closes.
    """

    # Accumulated improvement signal (G_t) - AdaEvolve Eq. 2
    g_t: float = 0.0

    # UCB statistics - AdaEvolve Eq. 5-6
    R_t: float = 0.0  # Decayed cumulative reward
    V_t: float = 0.0  # Decayed visit count
    n_k: int = 0  # Raw visit count

    # Phase 2: stagnation tracking (HV-based after PR 2).
    # - iterations_since_improvement: incremented every completed iteration on
    #   this island, reset when a child from this island grows the global
    #   hypervolume (delta > 0).
    # - break_basin_remaining: when >0 the island is inside a break_basin
    #   window; the iteration submitter should route through the break_basin
    #   prompt branch. Decremented each time a break_basin iteration is
    #   submitted.
    # - diagnosis_cooldown: blocks stagnation diagnosis re-trigger for this
    #   many post-window iterations. Decremented every completed iteration
    #   while >0.
    # - active_diagnosis: the most recent StagnationDiagnosis dict (or None)
    #   currently driving the break_basin window.
    iterations_since_improvement: int = 0
    # Cost-plateau counter — incremented every completed iteration on
    # this island that did not lower ``best_cost_seen``, reset when a
    # correct child sets a new island-low cost. Used as the actual
    # stagnation-diagnosis trigger (the MOQD-based counter above is
    # left intact for legacy/UCB consumers but is too easily reset by
    # archive-cell-only gains to be a useful plateau signal).
    iterations_since_cost_improvement: int = 0
    best_cost_seen: Optional[float] = None
    break_basin_remaining: int = 0
    diagnosis_cooldown: int = 0
    active_diagnosis: Optional[Dict[str, Any]] = None

    # Donor accounting for crossover_explore. ``R_donor`` is a decayed
    # reward stream of children produced *via* this island as a donor
    # (their P2 came from here); ``n_donor`` counts donations decayed by
    # the same ``rho`` so ``donor_quality = R_donor / (n_donor + 1)``
    # remains a stable EMA ratio rather than collapsing toward zero on
    # long runs. Both feed ``select_donor_island``'s scoring but are
    # intentionally NEVER mixed into the UCB ``R_t/V_t/n_k`` of this
    # island — donating genetic material is not the same as being chosen
    # for mutation.
    R_donor: float = 0.0
    n_donor: float = 0.0

    # ----- Crossover-signal caches -----
    # ``D_k`` (mean pairwise structural distance among correct programs
    # on this island) and ``Δ_k`` (max structural distance from this
    # island's best to any other island's best) are pure functions of
    # database state. Recomputing them every iteration is wasteful: the
    # island's population only changes on accepted inserts, and the
    # island's best only changes on Pareto-improving inserts. We cache
    # the values and invalidate via dirty flags set by the database.
    #
    # ``_d_k_program_ids`` is the frozen set of program ids that were
    # present when the cached ``D_k`` was computed. A defensive guard:
    # if the dirty flag was somehow missed but the population diverged,
    # we still recompute. ``Δ_k`` is invalidated whenever this island's
    # best changes OR when any *other* island's best changes (handled
    # via the controller-level Δ_max dirty flag, which sets every
    # island's Δ_k dirty bit on best-change events).
    _d_k_cache: float = 0.0
    _d_k_dirty: bool = True
    _d_k_program_ids: Optional[frozenset] = None
    _delta_k_cache: float = 0.0
    _delta_k_dirty: bool = True


class AdaptiveController:
    """Manages adaptive evolution across islands.

    Role:
        Single-instance steering object owned by
        ``ProcessParallelController``. Encodes the AdaEvolve three-level
        adaptation hierarchy plus the ShinkaEvolve novelty / crossover
        ideas plus the Phase-2 stagnation-diagnosis lifecycle.

    Lifecycle:
        Constructed once at controller startup with ``num_islands`` from
        the seeded archive. Lives for the entire run. State is
        checkpointed via ``to_dict`` / ``load_dict``. Islands can be
        appended at runtime via ``spawn_island`` but never removed.

    Levels:
        Level 1: Per-island exploration intensity ``I_t`` derived from
        ``g_t`` (``compute_exploration_intensity``,
        ``compute_adaptive_temperature``, ``compute_alpha``,
        ``select_mode``).
        Level 2: UCB1 island selection (``select_island``) with
        decayed reward statistics (``update_state``) and dynamic
        spawning on global stagnation (``check_spawn_stagnation``,
        ``should_spawn_island``, ``spawn_island``).
        Level 3: Meta-guidance via transformation-pattern tracking
        (``record_improvement``, ``get_meta_hints``).
        Phase 2: Per-island stagnation diagnosis lifecycle
        (``should_trigger_stagnation_diagnosis``, ``begin_break_basin``,
        ``in_break_basin``, ``get_active_diagnosis``,
        ``consume_break_basin_slot``, ``tick_diagnosis_cooldown``).

    Key state:
        islands: ``List[IslandState]`` indexed by island id.
        total_iterations: Global UCB ``N`` — incremented every
            ``select_island`` call.
        _recent_improvements: Bounded ring of successful mutations
            for meta-guidance.
        _offspring_count: ``program_id -> n_children`` for the
            ShinkaEvolve novelty penalty.
    """

    def __init__(self, config: AdaptiveConfig, num_islands: int):
        """Initialise an empty controller for ``num_islands`` islands.

        Args:
            config: ``AdaptiveConfig`` populated from
                ``config.adaptive``.
            num_islands: Number of islands at construction time
                (matches the database's island count).

        Called by:
            ``ProcessParallelController.__init__`` in
            ``process_parallel.py`` (gated on
            ``config.adaptive.enabled``).
        """
        self.config = config
        self.num_islands = num_islands
        # Allocate a fresh IslandState per island. All EMAs start at 0
        # so the very first iteration on every island falls into the
        # "force-visit unvisited" branch of select_island.
        self.islands: List[IslandState] = [IslandState() for _ in range(num_islands)]
        self.total_iterations: int = 0

        # Transformation pattern tracking (meta-guidance)
        # _recent_improvements is a bounded ring fed by record_improvement;
        # capped at 2x meta_pattern_window in the ring (trimmed back to
        # meta_pattern_window) so we always have at least one full window
        # of history available even mid-trim.
        self._recent_improvements: List[Dict[str, Any]] = []

        # Offspring tracking (ShinkaEvolve Idea 1) — *per island*.
        # ``self._offspring_count_per_island[k][program_id]`` is the number
        # of children that ``program_id`` has produced *while living on
        # island k*. Both the primary parent (P1, on the iteration's
        # receiving island) AND the crossover partner (P2, on its own
        # home island — same as P1 for ``crossover_exploit``, the donor
        # island for ``crossover_explore``) are credited in their
        # respective island's dict.
        # The penalty is therefore scoped: a parent that has been
        # over-reproduced on island 0 is NOT down-weighted when the same
        # program is sampled on a different island (post-migration with
        # a fresh id, or via crossover_explore donation). Counters are
        # never decayed or trimmed.
        self._offspring_count_per_island: List[Dict[str, int]] = [
            {} for _ in range(num_islands)
        ]

        # Optional database backref. Set by ``ProcessParallelController``
        # right after it constructs the controller (the database wires
        # itself onto ``self.adaptive_controller`` and we mirror the link
        # the other way). Required by ``compute_p_crossover`` and
        # ``select_donor_island`` because they need population stats; left
        # as ``None`` for stand-alone use (tests construct the controller
        # without a database, in which case p_crossover falls back to a
        # neutral default). Type kept as ``Any`` to avoid a circular
        # import with :mod:`fhe_evolve.database`.
        self.database: Any = None

        # ``Δ_max`` is the maximum pairwise structural distance between
        # any two islands' bests. Used as the denominator for
        # ``delta_norm`` (and ``dist_norm`` in ``select_donor_island``).
        # Pure function of every island's tracked best — cache it and
        # invalidate when ANY island's best changes. The dirty flag is
        # set by ``database._update_island_best_program``.
        self._delta_max_cache: float = 0.0
        self._delta_max_dirty: bool = True

        logger.info(
            "AdaptiveController initialized | islands=%d rho=%.3f i_range=[%.2f, %.2f] ucb_c=%.3f",
            num_islands, config.rho, config.i_min, config.i_max, config.ucb_c,
        )

    # ------------------------------------------------------------------
    # Level 1: Local adaptation — exploration intensity
    # ------------------------------------------------------------------

    def compute_exploration_intensity(self, island_idx: int) -> float:
        """Compute the exploration intensity ``I_t`` for an island.

        Formula:
            ``I_t = I_min + (I_max - I_min) / (1 + sqrt(G_t + eps))``
            ``alpha = 1 - normalize(I_t)``  (computed by :meth:`compute_alpha`)

        Heuristic:
            High ``g_t`` (productive island) -> small denominator
            correction -> ``I_t`` close to ``i_min`` (exploit).
            Low ``g_t`` (stagnant island) -> denominator approx 1 ->
            ``I_t`` close to ``i_max`` (explore).
            ``epsilon`` keeps ``sqrt`` finite when ``g_t == 0``.

        Args:
            island_idx: Index into ``self.islands``.

        Returns:
            ``I_t`` in ``[i_min, i_max]``.

        Called by:
            ``ProcessParallelController`` indirectly via
            ``compute_adaptive_temperature`` / ``compute_alpha`` /
            ``select_mode`` per iteration.
        Calls:
            ``math.sqrt``.
        """
        state = self.islands[island_idx]
        g = state.g_t
        cfg = self.config

        # AdaEvolve Eq. 3 verbatim. The +epsilon under the sqrt keeps
        # the derivative defined at g_t == 0; without it the denominator
        # would be exactly 1 there and any rounding noise could push it
        # below 1, mildly inflating I_t.
        denominator = 1.0 + math.sqrt(g + cfg.epsilon)
        return cfg.i_min + (cfg.i_max - cfg.i_min) / denominator

    def compute_adaptive_temperature(self, island_idx: int) -> float:
        """Map exploration intensity to an LLM sampling temperature.

        High exploration (``I_t`` near ``i_max``) -> high temperature
        (more creative / diverse samples).
        High exploitation (``I_t`` near ``i_min``) -> low temperature
        (more focused / deterministic samples).

        Recomputes ``I_t`` from the current ``g_t`` on every call so the
        result never depends on stale cached state.

        Args:
            island_idx: Island whose ``g_t`` drives the temperature.

        Returns:
            Temperature in ``[temp_min, temp_max]``, or
            ``base_temperature`` if the configured ``[i_min, i_max]``
            interval has collapsed (degenerate config).

        Called by:
            ``ProcessParallelController`` when assembling the
            generation payload for the LLM sampler.
        Calls:
            ``self.compute_exploration_intensity`` (refreshes the cache).
        """
        # Always recompute I_t from g_t so the temperature reflects the
        # current adaptive state — never a cached value left over from a
        # prior iteration.
        i_t = self.compute_exploration_intensity(island_idx)
        cfg = self.config

        # Linear interpolation: I_t range [i_min, i_max] → temp range [temp_min, temp_max]
        # Guard the divide-by-zero case where someone configures i_min == i_max.
        # In that pathological config we fall back to base_temperature so the
        # rest of the system stays numerically sane.
        i_range = cfg.i_max - cfg.i_min
        if i_range < cfg.epsilon:
            return cfg.base_temperature

        normalized = (i_t - cfg.i_min) / i_range  
        return cfg.temp_min + normalized * (cfg.temp_max - cfg.temp_min)

    # ------------------------------------------------------------------
    # Level 2: Global adaptation — UCB island selection
    # ------------------------------------------------------------------

    def select_island(self) -> int:
        """Select the *receiving* island for the next regular iteration via UCB1.

        Scope:
            This is the UCB1 dispatch decision: it picks the island that
            will own the next regular mutation iteration (parent sample +
            child evaluation + archive admission). It is invoked exactly
            once per call to ``ProcessParallelController._submit_iteration``
            on the dispatch loop.

            Donor selection for ``crossover_explore`` is a *separate*
            decision handled by :meth:`select_donor_island`, which does
            NOT call this method, does NOT touch ``total_iterations``,
            and does NOT touch UCB ``R_t``/``V_t``/``n_k``. Picking a
            donor is "where does P2 come from", not "which island gets
            the next iteration" — they are orthogonal events.

        Implements AdaEvolve Eq. 6:
            ``k* = argmax_k [ R_k / V_k + C * sqrt(ln(N) / n_k) ]``

        The first term (exploitation) preFQfers islands that have produced
        large MOQD gains recently; the second term (exploration) prefers
        islands that have been visited fewer times relative to the
        global iteration count.

        Args:
            None.

        Returns:
            Index of the chosen island in ``self.islands``.

        Side effects:
            Increments ``self.total_iterations`` (the global UCB ``N``).
            Donor selection in crossover_explore does NOT increment
            this counter — donor visits are tracked separately in
            ``IslandState.n_donor`` / ``R_donor``.

        Called by:
            ``ProcessParallelController._submit_iteration`` (line 1593
            of ``process_parallel.py``) on every iteration when the
            adaptive controller is enabled.
        Calls:
            ``random.choice``, ``math.log``, ``math.sqrt``.
        """
        # Bumping the global counter BEFORE the formula is intentional —
        # ln(N) needs N >= 1 for every island, and on the very first
        # iteration N must be 1 (not 0) to avoid log(0).
        self.total_iterations += 1
        N = self.total_iterations

        # Force-visit unvisited islands first.
        # UCB1's regret bound assumes every arm has been pulled at least
        # once. Until that's true, the exploration term is undefined
        # (n_k=0). We pick a random unvisited island to break ties
        # without bias.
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

            # Exploitation term: average recent reward.
            # max(V_t, epsilon) protects against the (rare) case where
            # rho-decay has driven V_t to a near-zero value despite n_k > 0.
            exploitation = state.R_t / max(state.V_t, self.config.epsilon)

            # Exploration term: classic UCB1 uncertainty bonus.
            # max(n_k, 1) is defensive — n_k > 0 here because we cleared
            # the unvisited branch above, but the guard makes the line
            # safe under future refactors.
            exploration = self.config.ucb_c * math.sqrt(ln_N / max(state.n_k, 1))

            ucb_score = exploitation + exploration

            if ucb_score > best_score:
                best_score = ucb_score
                best_island = i

        # Debug log shows the per-island UCB decomposition for tuning
        # ucb_c / rho. The hardcoded 1e-8 in the format string mirrors
        # config.epsilon — keep them in sync if epsilon ever changes.
        logger.debug(
            "UCB selected island %d | scores=%s",
            best_island,
            [
                f"i{i}: {self.islands[i].R_t / max(self.islands[i].V_t, 1e-8):.4f}+{self.config.ucb_c * math.sqrt(math.log(N) / max(self.islands[i].n_k, 1)):.4f}"
                for i in range(self.num_islands)
            ],
        )
        return best_island

    def update_state(
        self,
        island_idx: int,
        moqd_before: float,
        moqd_after: float,
        parent_id: Optional[str] = None,
        partner_id: Optional[str] = None,
        *,
        mode: Optional[str] = None,
        donor_island_idx: Optional[int] = None,
        child_cost: Optional[float] = None,
        child_correctness: Optional[float] = None,
    ) -> float:
        """Update all adaptive state after evaluating a child program.

        The control / reward signal is the MOQD-score gain (sum of
        ``HV(cell)`` across the archive) produced by this child,
        normalised by ``moqd_before``. The score grows when a cell's
        Pareto front improves *or* a new cell is first populated; it
        does not change on dominated / duplicate / rejected inserts.
        ``delta >= 0`` in normal operation; ``delta == 0`` is the
        "no archive change" case.

        Args:
            island_idx: Index of the island whose child was evaluated.
            moqd_before: Sum of cell hypervolumes before this child
                was inserted.
            moqd_after: Sum of cell hypervolumes after the (possibly
                rejected) insert.
            parent_id: Database id of the primary parent. Used for the
                offspring-count novelty penalty.
            partner_id: Database id of the crossover partner (if any).
                Both parents are credited symmetrically.
            mode: Optional iteration mode (``"exploit"`` /
                ``"crossover_exploit"`` / ``"explore"`` /
                ``"crossover_explore"``). Required to be
                ``"crossover_explore"`` for donor accounting to fire.
            donor_island_idx: Optional donor-island index for
                ``crossover_explore``. When supplied alongside
                ``mode="crossover_explore"``, the donor island's
                ``R_donor`` (decayed by ``rho``) and ``n_donor`` (raw
                count) are updated with ``gamma_donor·delta``. Donor
                accounting NEVER touches the donor's UCB
                ``R_t/V_t/n_k``.

        Returns:
            The relative MOQD delta (``(moqd_after - moqd_before) /
            (|moqd_before| + epsilon)``), suitable for logging.

        Called by:
            ``ProcessParallelController`` at line 1396 of
            ``process_parallel.py`` after every evaluated child.
        Calls:
            None (math/dict ops only).
        """
        state = self.islands[island_idx]
        rho = self.config.rho
        eps = self.config.epsilon

        # Relative MOQD gain — single source of truth in
        # ``utils.moqd.relative_moqd_delta``, shared with the early-
        # stopping plateau check in ``process_parallel`` so the two
        # signals stay in lock-step.
        delta = relative_moqd_delta(moqd_before, moqd_after, eps)
        reward = delta  # UCB reward IS the relative MOQD gain

        if delta > 0:
            # AdaEvolve Eq. 2: EMA of delta**2. Squaring rewards big
            # jumps disproportionately so a single breakthrough decays
            # slowly, while a string of tiny improvements does not
            # falsely inflate g_t.
            state.g_t = rho * state.g_t + (1 - rho) * (delta ** 2)
            # Reset stagnation counter on a real MOQD gain. We do NOT cancel
            # an active break_basin window (let it finish to see if the
            # diagnosis bears further fruit), but we do clear cool-down so
            # the island can enter a future diagnosis window promptly if it
            # gets stuck again.
            state.iterations_since_improvement = 0
            state.diagnosis_cooldown = 0

            logger.info(
                "MOQD gain on island %d | delta=%.6f G_t=%.6f moqd=%.4f -> %.4f",
                island_idx, delta, state.g_t, moqd_before, moqd_after,
            )
        else:
            # No MOQD change — G_t decays
            # Pure exponential decay (no input term) — over time this
            # drives g_t back toward 0 so a long-stagnant island has
            # I_t close to i_max.
            state.g_t = rho * state.g_t
            state.iterations_since_improvement += 1

        # Cost-plateau counter (independent of MOQD). Only correct
        # children are admitted as best-cost candidates — a rejected
        # child's metrics dict can still carry a fallback cost number,
        # but counting it as "the island made progress" would defeat
        # the whole point. We require ``child_correctness >= 0.99``
        # (i.e. the same threshold the evaluator uses for "correct").
        # Migration / non-cost call sites pass ``child_cost=None`` and
        # we just tick the counter — that's the desired behaviour: a
        # migrated program isn't this island's own search progress.
        if child_cost is not None and (
            child_correctness is None or child_correctness >= 0.99
        ):
            if state.best_cost_seen is None or child_cost < state.best_cost_seen:
                state.best_cost_seen = float(child_cost)
                state.iterations_since_cost_improvement = 0
            else:
                state.iterations_since_cost_improvement += 1
        else:
            state.iterations_since_cost_improvement += 1

        # Update UCB statistics (AdaEvolve Eq. 5).
        # ``delta`` is non-negative in practice: archive insertion is
        # monotone, so ``moqd_after >= moqd_before`` and the
        # ``relative_moqd_delta`` helper returns ``>= 0``. Failed and
        # duplicate inserts emit ``delta == 0`` (the gate skips this
        # branch entirely for them). The ``+ reward`` form is kept
        # for future-proofing if a non-monotone admission policy is
        # ever introduced — until then ``R_t`` is a non-negative EMA
        # and ``R_t / V_t`` is a non-negative average reward.
        state.R_t = rho * state.R_t + reward
        state.V_t = rho * state.V_t + 1
        state.n_k += 1

        # Track offspring (per-island). Crossover credits both parents —
        # they each contributed structural material to the child, so
        # both should take the diversity penalty next time they're
        # sampled. Each parent is credited on the island it was sampled
        # *from*: the primary parent on the iteration's receiving island
        # (``island_idx``), and the partner on its own home island
        # (same as ``island_idx`` for crossover_exploit, ``donor_island_idx``
        # for crossover_explore — defaults to ``island_idx`` when
        # ``donor_island_idx`` is not supplied so non-crossover paths
        # remain correct).
        if 0 <= island_idx < len(self._offspring_count_per_island):
            if parent_id:
                bucket = self._offspring_count_per_island[island_idx]
                bucket[parent_id] = bucket.get(parent_id, 0) + 1
            if partner_id:
                # Donor's island for crossover_explore; same island for
                # crossover_exploit and other branches.
                partner_island = (
                    donor_island_idx
                    if (
                        mode == "crossover_explore"
                        and donor_island_idx is not None
                        and 0 <= donor_island_idx < len(self._offspring_count_per_island)
                    )
                    else island_idx
                )
                bucket = self._offspring_count_per_island[partner_island]
                bucket[partner_id] = bucket.get(partner_id, 0) + 1

        # Donor accounting for ``crossover_explore``. The donor island
        # gets a separate decayed-reward stream and a raw donation
        # counter; these feed :meth:`select_donor_island` but never
        # enter the donor's UCB ``R_t/V_t/n_k``. Donating genetic
        # material to a productive child is *not* the same as being
        # picked for mutation, so the two budgets stay separate.
        if (
            mode == "crossover_explore"
            and donor_island_idx is not None
            and 0 <= donor_island_idx < len(self.islands)
            and donor_island_idx != island_idx
        ):
            donor = self.islands[donor_island_idx]
            donor.R_donor = rho * donor.R_donor + self.config.gamma_donor * delta
            # Decay ``n_donor`` symmetrically with ``R_donor`` so the
            # ratio ``donor_quality = R_donor / (n_donor + ε)`` stays a
            # stable EMA rather than a lifetime average that collapses
            # toward zero on long runs. Same ``rho`` as everything else.
            donor.n_donor = rho * donor.n_donor + 1.0

        return delta

    # ------------------------------------------------------------------
    # Offspring tracking + N-candidates coupling
    # ------------------------------------------------------------------

    def offspring_count(self, program_id: str, island_idx: int) -> int:
        """Return the number of children attributed to ``program_id`` on ``island_idx``.

        Reads the per-island counter maintained by :meth:`update_state`,
        which increments BOTH the primary parent AND the optional crossover
        partner — each on their respective home island.

        The database's quality-weighted sampler multiplies each candidate's
        weight by ``1 / (1 + offspring_count)`` so heavily re-mined parents
        take a diminishing-returns penalty *scoped to the island they live
        on*. A program migrated to a new island starts with a fresh
        counter on that island.

        Args:
            program_id: Database id to look up.
            island_idx: Island in whose context to read the counter.

        Returns:
            Non-negative offspring count; ``0`` for unknown ids or
            out-of-range islands.
        """
        if not (0 <= island_idx < len(self._offspring_count_per_island)):
            return 0
        return self._offspring_count_per_island[island_idx].get(program_id, 0)

    def compute_n_candidates(self, island_idx: int) -> int:
        """Return how many children a worker should fan out to this iteration.

        Formula: ``N = round(1 + (1 - alpha) * (n_candidates_max - 1))``
        evaluated against this island's current alpha. Exploit-leaning
        islands (α≈1) collapse to ``N=1`` so the LLM budget concentrates
        on the focused refinement; explore-leaning islands (α≈0) fan out
        to ``n_candidates_max`` parallel candidates from the same prompt
        so distinct trajectories can be evaluated in one shot.

        Args:
            island_idx: Island whose alpha governs the fan-out.

        Returns:
            An integer in ``[1, n_candidates_max]``.

        Called by:
            ``ProcessParallelController._submit_iteration`` when
            populating ``adaptive_params["n_candidates"]``.
        Calls:
            :meth:`compute_alpha`.
        """
        n_max = max(1, int(self.config.n_candidates_max))
        if n_max == 1:
            return 1
        alpha = self.compute_alpha(island_idx)
        n = round(1.0 + (1.0 - alpha) * (n_max - 1))
        # Defensive clamp — rounding at the boundary can overshoot by 1
        # against the formula's nominal range.
        return max(1, min(n_max, int(n)))

    # ------------------------------------------------------------------
    # Level 3: Meta-guidance — transformation pattern tracking
    # ------------------------------------------------------------------

    def record_improvement(
        self,
        island_idx: int,
        parent_code: str,
        child_code: str,
        moqd_delta: float,
        changes_description: str,
        iteration: int,
        parent_metrics: Optional[Dict[str, Any]] = None,
        child_metrics: Optional[Dict[str, Any]] = None,
        llm_reflection: Optional[Any] = None,
    ):
        """Record a successful improvement with two layers of reflection.

        Layer 1 (always): metric-delta analysis — deterministic, precise,
        free. Produced by ``_reflect_on_improvement``.
        Layer 2 (when available): LLM structural analysis — names the
        transformation pattern and suggests what to try next. Provided
        by the optional ``ReflectionEngine`` from ``reflection.py``.

        ``moqd_delta`` is the relative MOQD-score gain produced by this
        child (from the controller's ``update_state``). Callers only
        invoke this when ``moqd_delta > 0``; the leading guard is
        defensive.

        Args:
            island_idx: Island that produced the child.
            parent_code: Source code of the parent (S-expression text).
            child_code: Source code of the child.
            moqd_delta: Relative MOQD gain from ``update_state``.
            changes_description: Free-form summary supplied by the
                caller (e.g. mutation mode label, partner id, etc.).
            iteration: Global iteration counter at insert time.
            parent_metrics: Evaluation metrics of the parent (may be
                missing for synthetic seeds).
            child_metrics: Evaluation metrics of the child.
            llm_reflection: Optional ``Reflection`` (or any object with
                ``to_hint()``) from ``ReflectionEngine``.

        Returns:
            None. Pushes a record onto ``self._recent_improvements``.

        Called by:
            ``ProcessParallelController`` at line 1443 of
            ``process_parallel.py`` after ``update_state`` reports
            ``delta > 0``.
        Calls:
            ``self._reflect_on_improvement``,
            ``self._compute_metric_deltas``.
        """
        # Defensive guard — caller is supposed to filter, but if a
        # neutral / negative delta slips through we must not pollute
        # the meta-guidance ring with non-improvements.
        if moqd_delta <= 0:
            return

        # Layer 1: metric-delta reflection (deterministic)
        metric_reflection = self._reflect_on_improvement(
            parent_code, child_code, parent_metrics or {}, child_metrics or {},
            moqd_delta,
        )

        # Layer 2: LLM structural reflection (when provided by ReflectionEngine).
        # We accept any duck-typed object that exposes to_hint(); fall back
        # to str() for anything else so the field is always populated.
        # ``llm_reflection_full`` additionally captures the FULL parsed
        # reflection (including ``raw_response``) so checkpoint restore
        # round-trips the original LLM output, not just the rendered hint.
        llm_hint = ""
        llm_reflection_full: Optional[Dict[str, Any]] = None
        if llm_reflection is not None:
            llm_hint = llm_reflection.to_hint() if hasattr(llm_reflection, "to_hint") else str(llm_reflection)
            if hasattr(llm_reflection, "to_dict"):
                try:
                    llm_reflection_full = llm_reflection.to_dict()
                except Exception:
                    llm_reflection_full = None

        self._recent_improvements.append({
            "island": island_idx,
            "delta": moqd_delta,
            "description": changes_description,
            "reflection": metric_reflection,
            "llm_reflection": llm_hint,
            # Full parsed reflection (transformation/why/next/raw_response)
            # — None when no LLM reflection was produced this iteration.
            "llm_reflection_full": llm_reflection_full,
            "parent_len": len(parent_code),
            "child_len": len(child_code),
            "iteration": iteration,
            "metric_deltas": self._compute_metric_deltas(parent_metrics or {}, child_metrics or {}),
        })

        # Keep window bounded.
        # We let the buffer grow to 2x the meta_pattern_window before
        # trimming so we don't reallocate every iteration. After trim
        # we keep exactly the most recent meta_pattern_window entries.
        if len(self._recent_improvements) > self.config.meta_pattern_window * 2:
            self._recent_improvements = self._recent_improvements[-self.config.meta_pattern_window:]

    @staticmethod
    def _compute_metric_deltas(parent_m: Dict[str, Any], child_m: Dict[str, Any]) -> Dict[str, float]:
        """Compute per-metric ``child - parent`` deltas.

        Args:
            parent_m: Parent evaluation metrics dict.
            child_m: Child evaluation metrics dict.

        Returns:
            Dict mapping each known metric key to ``child - parent``,
            *only* for keys present (and numeric) in both. Missing /
            non-numeric keys are silently dropped.

        Called by:
            ``record_improvement`` (this module), ``get_meta_hints``
            (consumes the stored deltas downstream).
        Calls:
            None.
        """
        deltas = {}
        # Whitelist of FHE-relevant metrics. Listing them explicitly (rather
        # than iterating over child_m.keys()) keeps the meta-guidance signal
        # focused on cost-model dimensions and avoids leaking unrelated
        # diagnostic fields into the LLM prompts.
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
        moqd_delta: float,
    ) -> str:
        """Generate a deterministic, domain-level reflection.

        Analyses per-objective deltas to produce actionable insight like:
        ``"MOQD +3.2%. Improved: mul_depth 5->3, weighted_cost 60k->52k.
        Trade-offs: rotations 2->4."``

        ReEvo-inspired per-mutation reflection — no LLM call needed,
        pure metric analysis gives precise, reliable domain knowledge.
        Used standalone when no LLM reflection is configured, and as
        a complement to LLM reflections when both exist.

        Args:
            parent_code: Parent S-expression text.
            child_code: Child S-expression text.
            parent_m: Parent metrics.
            child_m: Child metrics.
            moqd_delta: Relative MOQD gain (non-negative).

        Returns:
            A single-line human-readable string. Empty deltas produce
            just the leading "MOQD score gain" sentence.

        Called by:
            ``record_improvement`` (this module),
            ``ProcessParallelController`` at line 1430 of
            ``process_parallel.py`` (used as the ``metric_delta_summary``
            fed into the LLM reflection prompt).
        Calls:
            None.
        """
        parts: List[str] = []

        parts.append(f"MOQD score gain: {moqd_delta * 100:+.2f}%.")

        # Analyze which metrics improved and which regressed.
        # The (key, label, direction) tuple drives the formatting:
        #   - ``key`` is the dict key in metrics dicts.
        #   - ``label`` is the short tag shown to the LLM/operator.
        #   - ``direction`` declares whether smaller-is-better
        #     (cost / depth metrics) or larger-is-better
        #     (remaining noise budget).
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

        # Structural analysis: size change.
        # 50-char threshold is arbitrary but empirically good — small
        # whitespace / parens differences are noise; only meaningful
        # restructurings (a new VecAddRot, a factored sub-expression)
        # exceed this. We don't try to be clever about *what* changed,
        # just whether the expression got materially bigger or smaller.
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

    def tick_cost_plateau(self, island_idx: int) -> None:
        """Increment the cost-plateau counter for ``island_idx`` by one.

        Used by the iteration loop to advance the plateau counter on
        REJECTED children — i.e. iterations that didn't go through
        :meth:`update_state` because the database refused the insert
        (incorrect, dominated, duplicate-hash, etc.). Accepted children
        increment the same counter from inside :meth:`update_state`'s
        else branch when they fail to lower ``best_cost_seen``.

        Without this method the cost-plateau counter only advanced on
        accepted-but-non-improving children, which on a typical run
        with a ~10% acceptance rate left the counter ~10x too sparse
        to ever reach :attr:`AdaptiveConfig.stagnation_threshold` and
        the diagnosis call effectively never fired.

        Bounds-checks defensively so spawn-island races and stale
        checkpoints can't IndexError.
        """
        if island_idx < 0 or island_idx >= len(self.islands):
            return
        self.islands[island_idx].iterations_since_cost_improvement += 1

    def should_trigger_stagnation_diagnosis(self, island_idx: int) -> bool:
        """Decide whether to fire the LLM stagnation diagnosis on an island.

        Returns ``True`` iff this island has stagnated long enough to
        warrant an LLM diagnosis call, and is not already inside a
        break-basin window or post-window cool-down.

        The threshold check uses ``>=`` so that the first eligible
        iteration after crossing the counter fires exactly once (then
        ``break_basin_remaining`` becomes non-zero and suppresses
        further triggers).

        Args:
            island_idx: Island to evaluate. Out-of-range indices return
                ``False`` defensively.

        Returns:
            ``True`` if the caller should now invoke
            ``StagnationDiagnosisEngine.diagnose_sync`` and feed the
            result into ``begin_break_basin``.

        Called by:
            ``ProcessParallelController`` at line 1410 of
            ``process_parallel.py`` after every iteration's
            post-processing.
        Calls:
            None.
        """
        # Master switch — if Phase 2 isn't enabled, never trigger.
        if not self.config.stagnation_diagnosis_enabled:
            return False
        # Defensive bounds check: callers may pass an island id that has
        # been removed in a future refactor or that came from stale
        # checkpoint data.
        if island_idx >= len(self.islands):
            return False
        state = self.islands[island_idx]
        # Already inside a break-basin window — don't re-trigger.
        if state.break_basin_remaining > 0:
            return False
        # Inside post-window cool-down — don't re-trigger.
        if state.diagnosis_cooldown > 0:
            return False
        # Trigger on cost-plateau (no new island-low correct cost in
        # ``stagnation_threshold`` iterations). The MOQD-based counter
        # is unsuitable here: any new (vec_ratio, rotation_share) cell
        # entry resets it, so on a healthy 8-island archive the 30-iter
        # threshold is essentially unreachable even on long cost
        # plateaus.
        return (
            state.iterations_since_cost_improvement
            >= self.config.stagnation_threshold
        )

    def begin_break_basin(
        self, island_idx: int, diagnosis: Optional[Dict[str, Any]] = None
    ) -> None:
        """Open a break-basin window on ``island_idx``.

        Callers are expected to have already produced ``diagnosis`` via
        the LLM diagnosis engine (``StagnationDiagnosisEngine`` in
        ``reflection_stagnation.py``). Passing ``None`` still opens the
        window but the break-basin prompt will have no diagnosis-driven
        hints — useful for tests that exercise the lifecycle without
        touching the LLM.

        Args:
            island_idx: Island to enter break-basin mode on.
            diagnosis: ``StagnationDiagnosis.to_dict()`` payload, or
                ``None`` for a "soft" open.

        Returns:
            None.

        Called by:
            ``ProcessParallelController._fire_stagnation_diagnosis``
            at line 1910 of ``process_parallel.py``.
        Calls:
            None.
        """
        if island_idx >= len(self.islands):
            return
        state = self.islands[island_idx]
        # Reset the counter to the full break-basin window. Any prior
        # state on this island is overwritten — the new diagnosis takes
        # precedence over a potentially-stale earlier one.
        state.break_basin_remaining = self.config.break_basin_window
        state.active_diagnosis = diagnosis
        # Reset the cost-plateau counter when entering break-basin: we
        # are about to give the island ``break_basin_window`` iterations
        # of diagnosis-guided mutations, and the post-window cooldown
        # check should compare against THAT window's progress, not against
        # the now-stale plateau that just triggered the diagnosis.
        state.iterations_since_cost_improvement = 0
        logger.info(
            "Break-basin opened on island %d | window=%d has_diagnosis=%s",
            island_idx, state.break_basin_remaining, diagnosis is not None,
        )

    def in_break_basin(self, island_idx: int) -> bool:
        """Report whether an island has an open break-basin window.

        Args:
            island_idx: Island to query.

        Returns:
            ``True`` iff ``break_basin_remaining > 0``. Out-of-range
            indices return ``False`` defensively.

        Called by:
            ``ProcessParallelController`` during prompt routing.
        Calls:
            None.
        """
        if island_idx >= len(self.islands):
            return False
        return self.islands[island_idx].break_basin_remaining > 0

    def get_active_diagnosis(self, island_idx: int) -> Optional[Dict[str, Any]]:
        """Return the active diagnosis dict for an island, or ``None``.

        Args:
            island_idx: Island to query.

        Returns:
            The diagnosis dict that ``begin_break_basin`` was called
            with, or ``None`` if the window has closed (or never opened,
            or the index is out of range).

        Called by:
            ``ProcessParallelController`` during prompt assembly inside
            a break-basin iteration.
        Calls:
            None.
        """
        if island_idx >= len(self.islands):
            return None
        return self.islands[island_idx].active_diagnosis

    def consume_break_basin_slot(self, island_idx: int) -> None:
        """Decrement the break-basin counter after submitting an iteration.

        Transitions the island into the diagnosis cool-down state at
        the boundary (counter hits 0): ``diagnosis_cooldown`` is armed
        and ``active_diagnosis`` is cleared.

        Args:
            island_idx: Island whose break-basin slot was just used.

        Returns:
            None.

        Called by:
            ``ProcessParallelController`` at line 2108 of
            ``process_parallel.py`` once a break-basin iteration has
            been submitted.
        Calls:
            None.
        """
        if island_idx >= len(self.islands):
            return
        state = self.islands[island_idx]
        # If we're not actually in break-basin (counter already 0), this
        # is a no-op rather than an error — keeps the caller's
        # bookkeeping branch-free.
        if state.break_basin_remaining <= 0:
            return
        state.break_basin_remaining -= 1
        if state.break_basin_remaining == 0:
            # Window just closed: arm cooldown to suppress immediate
            # re-trigger and drop the now-stale diagnosis payload.
            state.diagnosis_cooldown = self.config.stagnation_diagnosis_cooldown
            state.active_diagnosis = None
            logger.info(
                "Break-basin closed on island %d | cooldown=%d iters",
                island_idx, state.diagnosis_cooldown,
            )

    def tick_diagnosis_cooldown(self, island_idx: int) -> None:
        """Decrement the post-window cool-down counter for an island.

        Call once per completed iteration on this island. Called *after*
        ``update_state`` so that a fresh improvement (which also zeroes
        the cooldown) is not inadvertently shifted.

        Args:
            island_idx: Island whose cooldown advances by one tick.

        Returns:
            None.

        Called by:
            ``ProcessParallelController`` at line 1407 of
            ``process_parallel.py`` immediately after ``update_state``.
        Calls:
            None.
        """
        if island_idx >= len(self.islands):
            return
        state = self.islands[island_idx]
        if state.diagnosis_cooldown > 0:
            state.diagnosis_cooldown -= 1

    def check_global_stagnation(self) -> bool:
        """Check if ALL islands are below the meta-guidance threshold.

        Returns:
            ``True`` iff every island has ``g_t <= meta_stagnation_threshold``.
            Used as a softer "the whole population is sluggish" signal —
            higher than the spawn threshold so meta-guidance kicks in
            before island spawning.

        Called by:
            ``ProcessParallelController._submit_iteration`` — gates the
            breakthrough-guidance LLM call (``_generate_breakthrough_guidance``)
            that adds a paragraph to the next prompt's ``guidance_section``.
        Calls:
            None.
        """
        return all(
            state.g_t <= self.config.meta_stagnation_threshold
            for state in self.islands
        )

    def check_spawn_stagnation(self) -> bool:
        """Check if ALL islands are below the deeper spawn threshold.

        Returns:
            ``True`` iff every island has
            ``g_t <= stagnation_spawn_threshold``. The spawn threshold
            is *lower* than the meta threshold — only deep, population-
            wide stagnation justifies adding a new island.

        Called by:
            ``should_spawn_island``.
        Calls:
            None.
        """
        return all(
            state.g_t <= self.config.stagnation_spawn_threshold
            for state in self.islands
        )

    def should_spawn_island(self) -> bool:
        """Decide whether to dynamically spawn a new island.

        Three preconditions must all hold:
          * Every island is below the deep spawn threshold.
          * We're below the configured ``max_islands`` cap.
          * We've run at least ``5 * num_islands`` total iterations —
            i.e. each existing island has had a fair chance.

        Returns:
            ``True`` if the caller should call ``spawn_island`` next.

        Called by:
            ``ProcessParallelController`` at line 1596 of
            ``process_parallel.py`` once per iteration.
        Calls:
            ``check_spawn_stagnation``.
        """
        return (
            self.check_spawn_stagnation()
            and self.num_islands < self.config.max_islands
            and self.total_iterations > self.num_islands * 5  # Min iterations before spawning
        )

    def spawn_island(self) -> int:
        """Append a fresh island and return its index.

        The new island starts with all-zero adaptive state, so it is
        immediately the "least-explored" choice for ``select_island``
        and will get force-visited next.

        Returns:
            Index of the newly created island in ``self.islands``.

        Called by:
            ``ProcessParallelController`` at line 1597 of
            ``process_parallel.py`` when ``should_spawn_island`` is true.
        Calls:
            None.
        """
        new_idx = self.num_islands
        self.islands.append(IslandState())
        # Per-island offspring counter must grow alongside the island
        # list — without this the new island has no offspring bucket and
        # subsequent ``offspring_count(..., new_idx)`` lookups fall
        # through to 0 (which is correct only by accident).
        self._offspring_count_per_island.append({})
        self.num_islands += 1
        logger.info(
            "Spawned new island %d | total_islands=%d trigger=global_stagnation",
            new_idx, self.num_islands,
        )
        return new_idx

    def get_meta_hints(self) -> List[str]:
        """Generate meta-guidance hints from recent improvements.

        Unlike generic LLM reflection, this does deterministic
        metric-delta analysis. For FHE expressions, the metrics are
        quantifiable and the cost model is known — statistical
        patterns over (parent->child) deltas tell us exactly which
        optimizations are productive and which trade-offs are worth
        making.

        Produces three kinds of insight, each emitted as a separate
        hint string and capped at ``max_meta_hints`` total:

          1. Per-mutation reflections: what changed in the *best*
             recent improvements (top 3 by delta).
          2. Metric correlations: which metric *reductions* coincided
             with improvement most often.
          3. Trade-off analysis: which metric *regressions* are
             apparently acceptable in net-positive mutations.

        Args:
            None.

        Returns:
            List of human-readable hint strings, possibly empty if no
            improvements have been recorded yet. Length is bounded by
            ``self.config.max_meta_hints``.

        Called by:
            ``ProcessParallelController`` during prompt assembly when
            building meta-guidance sections.
        Calls:
            None.
        """
        if not self._recent_improvements:
            return []

        # Take only the most recent meta_pattern_window improvements.
        # This makes hints reflect the *current* basin of search, not
        # ancient history that may have come from a different lineage.
        recent = self._recent_improvements[-self.config.meta_pattern_window:]
        hints: List[str] = []

        # --- 1. Per-mutation reflections from top improvements ---
        # Prefer LLM reflections (structural insight) when available,
        # fall back to metric-delta reflections (quantitative).
        # Top 3 by delta keeps the hint compact while still covering the
        # most informative recent successes.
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

        # With fewer than 3 recent improvements the correlation signal
        # is too noisy to be useful — bail out with just the per-mutation
        # reflections, capped at the hint budget.
        if len(recent) < 3:
            return hints[:self.config.max_meta_hints]

        # --- 2. Metric correlation: which reductions drive score gains? ---
        # For each metric, compute how often reducing it coincided with improvement.
        # Note: every record in ``recent`` is by construction an improvement
        # (delta > 0), so this is really asking "which metrics tend to drop
        # when the score improves".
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

        # 50% threshold = "more often than not" — a defensible cut-off
        # for declaring a correlation worth surfacing as a hint. Below
        # this, the signal is plausibly random.
        if best_correlate and best_correlate_rate >= 0.5:
            hints.append(
                f"Reducing {best_correlate} correlated with improvement in "
                f"{best_correlate_rate:.0%} of recent successful mutations — "
                f"prioritize {best_correlate} reduction."
            )

        # --- 3. Trade-off analysis: acceptable regressions ---
        # Find metrics that regressed in most improvements (trade-offs the optimizer is making).
        # We loop in the same order as ``metric_labels`` and ``break`` after the
        # first hit, so only the highest-priority metric's trade-off is reported.
        for key, label in metric_labels:
            regressed_but_net_positive = sum(
                1 for r in recent
                if r.get("metric_deltas", {}).get(key, 0) > 0  # metric got worse
                and r["delta"] > 0  # but overall score improved
            )
            rate = regressed_but_net_positive / len(recent) if recent else 0
            # 40% is a slightly looser bar than the 50% used for positive
            # correlations — a "trade-off" only needs to be a recurring
            # pattern, not a majority signal, to be worth flagging.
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
        """Generate a rich diagnostic string from evaluation metrics.

        Instead of just numbers, this produces an execution-trace-level
        analysis telling the LLM what the dominant bottleneck is, what
        phase failed, and what specific action would improve the score
        most. The output is meant to be embedded directly in the next
        mutation prompt as feedback text.

        The function distinguishes failed programs (where we mainly
        report the failing phase + error) from successful programs
        (where we identify the bottleneck and suggest a target).

        Args:
            metrics: Evaluation metrics for the candidate program.
            reference_metrics: Optional metrics for a reference /
                baseline program; enables ratio-based comparison.
            parent_metrics: Optional metrics for the parent that
                produced this candidate; enables per-objective
                ``parent -> child`` deltas.

        Returns:
            A single-line, possibly long, human-readable diagnostic.
            Empty string if ``metrics`` is empty.

        Called by:
            ``ProcessParallelController`` and prompt-assembly code that
            constructs feedback sections for the LLM.
        Calls:
            None.
        """
        if not metrics:
            return ""

        parts: List[str] = []

        # --- Phase failures: tell the LLM exactly what went wrong ---
        # The evaluator runs through six phases (parse, IR-build,
        # type-check, correctness, compile, noise). When any of them
        # fails we want the LLM's next attempt to attack the *specific*
        # phase rather than randomly mutate. error_category is the
        # canonical signal; we also string-match the error text as a
        # fallback for older traces.
        error = metrics.get("error")
        # Default-to-1.0 only when the key is absent. ``metrics.get(...)``
        # with a default does NOT distinguish "missing" from "present-but-None",
        # so coerce explicitly: None / non-numeric → treat as 0.0 (i.e. NOT
        # correct), which surfaces the failure path below instead of crashing
        # on ``None < 1.0``.
        raw_correctness = metrics.get("correctness")
        if raw_correctness is None:
            correctness = 1.0 if "correctness" not in metrics else 0.0
        else:
            try:
                correctness = float(raw_correctness)
            except (TypeError, ValueError):
                correctness = 0.0
        category = metrics.get("error_category")

        if correctness < 1.0 and error:
            if category == "parse" or "parse error" in str(error).lower():
                parts.append(f"FAILED at Phase 1 (parse): {error}. Fix S-expression syntax.")
            elif category == "type" or "type error" in str(error).lower():
                parts.append(f"FAILED at Phase 3 (type-check): {error}. Check operator arity and scalar/vector types.")
            elif category == "semantic" or "semantic mismatch" in str(error).lower():
                parts.append(f"FAILED at Phase 4 (correctness): expression is not semantically equivalent to the reference. Do NOT change the mathematical meaning.")
            elif category == "compiler" or "compiler failure" in str(error).lower():
                parts.append(f"FAILED at Phase 5 (compiler): {error}. The expression compiles but crashes at runtime.")
            elif category == "noise" or "noise budget" in str(error).lower():
                parts.append(f"FAILED at Phase 6 (noise): {error}. Multiplicative depth is too high for the FHE parameters — reduce mul chains.")
            else:
                parts.append(f"FAILED: {error}.")
            # For failed programs, the most important info is what failed
            return " ".join(parts)

        # --- Successful program: identify the dominant bottleneck ---
        # ``metrics.get(key, 0)`` does NOT distinguish "missing" from
        # "present-but-None" — a None value would crash the ``> 0``
        # comparisons below. Coerce explicitly: missing or non-numeric
        # → 0 for required scalars, None for optional diagnostics.
        def _num(key: str, default: float = 0.0) -> float:
            v = metrics.get(key)
            if v is None:
                return default
            try:
                return float(v)
            except (TypeError, ValueError):
                return default

        cost = _num("raw_weighted_cost")
        mul_depth = _num("raw_mul_depth")
        rotation_count = _num("raw_rotation_count")
        total_ops = _num("raw_total_ops")
        expr_depth = _num("raw_expression_depth")
        compiler_ran = bool(metrics.get("compiler_evaluated", False))
        # Optional diagnostics: keep None semantics so callers below can
        # distinguish "not measured" from "measured 0".
        noise_budget = metrics.get("remaining_noise_budget")
        exec_time = metrics.get("execution_time_ms")
        runtime_cv = metrics.get("runtime_cv")

        # Cost breakdown: identify what dominates weighted_cost.
        # We don't have op-level breakdown here so we *upper-bound* each
        # category using the heaviest-weight op of that class. This is
        # intentionally pessimistic — better to flag a multiplicative
        # hot-spot that turns out to be cheap than to silently ignore
        # an expensive cluster.
        if cost > 0:
            # weighted_cost: ct×ct mul=200, rotation=150, mul-by-const=15, add=1
            # Estimate dominant cost contributions
            mul_cost_estimate = total_ops * 200 if total_ops else 0
            rotation_cost_estimate = rotation_count * 150 if rotation_count else 0
            # 50%-of-total threshold means we only call something a
            # "bottleneck" when it plausibly accounts for at least half
            # the cost. Below that, multiple categories share the budget
            # and a single recommendation would be misleading.
            if mul_cost_estimate > cost * 0.5:
                parts.append(f"BOTTLENECK: multiplications dominate cost ({total_ops} ops × 200 = ~{total_ops*200}). Reduce ct×ct multiplications or restructure to expose constant operands (cost 15 instead of 200).")
            elif rotation_cost_estimate > cost * 0.3:
                parts.append(f"BOTTLENECK: rotations account for {rotation_count}×150={rotation_count*150} of {cost:.0f} total cost. Fuse into VecAddRot/VecMulRot or eliminate unnecessary rotations.")

        # Mul depth analysis.
        # When we have a reference program (the original / human-written
        # baseline), we report ratios — these are far more actionable to
        # the LLM than absolute numbers because they implicitly carry
        # the difficulty of the workload.
        if reference_metrics:
            def _ref_num(key: str, default: float) -> float:
                v = reference_metrics.get(key)
                if v is None:
                    return default
                try:
                    return float(v)
                except (TypeError, ValueError):
                    return default
            ref_depth = _ref_num("raw_mul_depth", 0.0)
            ref_cost = _ref_num("raw_weighted_cost", 1.0)
            if ref_depth and ref_depth > 0:
                depth_ratio = mul_depth / ref_depth
                # 1.3x = "30% worse than baseline" — empirically the
                # threshold at which depth becomes the obvious target.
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
            # Without a reference, fall back to absolute thresholds.
            # mul_depth > 5 starts forcing larger FHE parameters; rotations
            # > 10 typically means there's room for VecAddRot/VecMulRot fusion.
            if mul_depth > 5:
                parts.append(f"Mul depth={mul_depth}. Try balancing multiplication trees.")
            if rotation_count > 10:
                parts.append(f"Rotations={rotation_count}. Try VecAddRot/VecMulRot fusion.")

        # Compiler runtime details (only when available).
        # The compiler only runs on programs that pass earlier phases,
        # so these fields can legitimately be missing for cheaply-rejected
        # candidates.
        if compiler_ran:
            if noise_budget is not None:
                # 2 remaining bits == one more multiplication and we're
                # done — flag this as a hard bottleneck. > 10 means we
                # have headroom to trade depth for cost reductions
                # elsewhere (e.g. accept a deeper expression if cost drops).
                if noise_budget <= 2:
                    parts.append(f"WARNING: noise budget nearly exhausted ({noise_budget} remaining). Reducing mul_depth is critical.")
                elif noise_budget > 10:
                    parts.append(f"Noise budget comfortable ({noise_budget}). Can trade depth for lower cost.")
            if exec_time is not None:
                # CV (coefficient of variation) > 0.2 == standard deviation
                # >20% of mean — a noisy measurement we shouldn't lean on.
                # We still tell the LLM, but mark the unreliability so it
                # doesn't over-fit to the runtime number.
                if runtime_cv is not None and runtime_cv > 0.2:
                    parts.append(f"Runtime {exec_time:.1f}ms but high variance (CV={runtime_cv:.2f}) — measurement unreliable.")
                elif exec_time is not None:
                    parts.append(f"Runtime {exec_time:.1f}ms.")

        # Per-objective deltas vs parent (if parent metrics available).
        # Replaces the old scalar "Improved/Regressed" line — the LLM gets
        # direct per-metric movement which is more actionable than a number.
        if parent_metrics:
            obj_deltas: List[str] = []
            for key, label in (
                ("raw_mul_depth", "mul_depth"),
                ("raw_weighted_cost", "weighted_cost"),
            ):
                pv = parent_metrics.get(key)
                cv = metrics.get(key)
                if isinstance(pv, (int, float)) and isinstance(cv, (int, float)) and pv != cv:
                    obj_deltas.append(f"{label} {pv}→{cv}")
            if obj_deltas:
                parts.append("Vs parent: " + ", ".join(obj_deltas) + ".")

        return " ".join(parts)

    # ------------------------------------------------------------------
    # Crossover support
    # ------------------------------------------------------------------

    def compute_alpha(self, island_idx: int) -> float:
        """Return alpha in ``[0, 1]`` for the given island.

        ``alpha = 1`` => full exploit (low ``I_t``, productive island,
        crowding / quality dominate).
        ``alpha = 0`` => full explore (high ``I_t``, stagnant island,
        structural distance dominates).
        Used by both the cell weighting in MAP-Elites parent sampling
        and the four-mode dispatch below.

        Recomputes ``I_t`` from the current ``g_t`` on every call so the
        result never depends on stale cached state.

        Returns 0.5 when the controller has no ``I_t`` range configured
        — keeps callers numerically safe rather than dividing by zero.

        Args:
            island_idx: Island whose ``g_t`` drives alpha.

        Returns:
            ``alpha`` in ``[0, 1]``.

        Called by:
            ``select_mode`` (this module),
            ``ProcessParallelController`` for cell weighting.
        Calls:
            ``self.compute_exploration_intensity`` (refreshes the cache).
        """
        cfg = self.config
        i_range = cfg.i_max - cfg.i_min
        if i_range < cfg.epsilon:
            return 0.5
        # Always recompute I_t from g_t so alpha reflects the current
        # adaptive state — never a cached value left over from a prior
        # iteration.
        i_t = self.compute_exploration_intensity(island_idx)
        # Normalise I_t into [0, 1] then flip — alpha is the *exploit*
        # axis whereas I_t is the *explore* axis.
        normalized = (i_t - cfg.i_min) / i_range
        # Defensive clamp in case I_t somehow drifted outside [i_min, i_max].
        normalized = max(0.0, min(1.0, normalized))
        return 1.0 - normalized

    # ------------------------------------------------------------------
    # Crossover probability — independent of alpha, drives mode dispatch
    # ------------------------------------------------------------------

    def _correct_programs_on_island(self, island_idx: int) -> List[Any]:
        """Return live ``Program`` objects on island ``island_idx``.

        Reads ``self.database.islands[island_idx]`` (a set of program
        ids) and dereferences each id via ``self.database.programs``.
        Filters defensively: ids that no longer point at a live record
        are skipped so the caller doesn't trip on a stale id from an
        eviction that hasn't propagated.

        Returns ``[]`` when the database is unavailable (stand-alone
        controller) or the island is empty.
        """
        if self.database is None:
            return []
        if island_idx < 0 or island_idx >= len(self.database.islands):
            return []
        out: List[Any] = []
        for pid in self.database.islands[island_idx]:
            prog = self.database.programs.get(pid)
            if prog is not None:
                out.append(prog)
        return out

    def _island_best(self, island_idx: int) -> Optional[Any]:
        """Return the tracked best ``Program`` for an island, or ``None``.

        Reads ``self.database.island_best_programs[island_idx]`` and
        dereferences. Skips when the database is unavailable or the
        island has no tracked best yet.
        """
        if self.database is None:
            return None
        if island_idx < 0 or island_idx >= len(self.database.island_best_programs):
            return None
        pid = self.database.island_best_programs[island_idx]
        if not pid:
            return None
        return self.database.programs.get(pid)

    def _island_member_count(self, island_idx: int) -> int:
        """Cheap correct-member count for the availability gates.

        Reads ``len(self.database.islands[island_idx])`` directly —
        avoids the per-id ``self.programs`` dereference that
        :meth:`_correct_programs_on_island` performs to hand back
        live ``Program`` objects. ``select_mode`` calls the gates
        every iteration, so cutting the cost from O(N) to O(1) per
        island matters even though N is small.
        """
        if self.database is None:
            return 0
        if island_idx < 0 or island_idx >= len(self.database.islands):
            return 0
        return len(self.database.islands[island_idx])

    def _can_crossover_exploit(self, island_idx: int) -> bool:
        """At least 2 correct programs needed on the same island.

        When the controller has no database backref (stand-alone use,
        unit tests), the gate is *permissive* — we cannot check
        availability, so we let ``select_mode`` keep crossover_exploit
        in the dispatch and rely on downstream graceful handling.
        """
        if self.database is None:
            return True
        return self._island_member_count(island_idx) >= 2

    def _can_crossover_explore(self, island_idx: int) -> bool:
        """At least 1 correct on this island AND at least 1 on any other.

        Same stand-alone permissiveness as :meth:`_can_crossover_exploit`.
        Uses :meth:`_island_member_count` (a length read on the
        underlying set) rather than reconstructing the full
        ``Program``-object list — saves an O(N) dereference per island
        on every ``select_mode`` call.
        """
        if self.database is None:
            return True
        if self._island_member_count(island_idx) < 1:
            return False
        for k in range(self.num_islands):
            if k == island_idx:
                continue
            if self._island_member_count(k) >= 1:
                return True
        return False

    def mark_island_population_dirty(self, island_idx: int) -> None:
        """Invalidate the per-island ``D_k`` cache.

        Called by :meth:`database.ProgramDatabase.add_with_status`
        immediately after a program is admitted to the island so the
        next ``compute_p_crossover`` call recomputes the mean-pairwise
        structural distance for that island.
        """
        if 0 <= island_idx < len(self.islands):
            self.islands[island_idx]._d_k_dirty = True

    def mark_island_best_dirty(self, island_idx: int) -> None:
        """Invalidate the per-island ``Δ_k`` and the global ``Δ_max``.

        Called by :meth:`database.ProgramDatabase._update_island_best_program`
        whenever an island's tracked best is replaced. A best change on
        island ``k`` invalidates:

        * island ``k``'s own ``Δ_k`` (its anchor moved),
        * every other island's ``Δ_k`` (the comparison target moved),
        * the global ``Δ_max`` (one of the input pairs changed).
        """
        for s in self.islands:
            s._delta_k_dirty = True
        self._delta_max_dirty = True

    def _compute_d_k(self, island_idx: int) -> float:
        """Mean pairwise structural distance among correct programs.

        Returns the raw distance value in ``[0, 1]`` (no normalisation
        across islands — ``structural_signature_distance`` is already
        bounded to ``[0, 1]`` by construction). Result is cached per
        island and invalidated by ``mark_island_population_dirty`` or
        on a population-set drift.
        """
        state = self.islands[island_idx]
        programs = self._correct_programs_on_island(island_idx)
        ids_now: frozenset = frozenset(getattr(p, "id", id(p)) for p in programs)
        # Defensive freshness check: even if the dirty flag was missed,
        # a divergent population set forces recomputation.
        if (
            not state._d_k_dirty
            and state._d_k_program_ids is not None
            and state._d_k_program_ids == ids_now
        ):
            return state._d_k_cache
        if len(programs) < 2:
            value = 0.0
        else:
            distances: List[float] = []
            for i in range(len(programs)):
                for j in range(i + 1, len(programs)):
                    distances.append(
                        structural_signature_distance(
                            programs[i].metrics or {},
                            programs[j].metrics or {},
                        )
                    )
            value = sum(distances) / len(distances) if distances else 0.0
        state._d_k_cache = value
        state._d_k_program_ids = ids_now
        state._d_k_dirty = False
        return value

    def _compute_delta_k(self, island_idx: int) -> float:
        """Max structural distance from this island's best to any other.

        Cached per island and invalidated by ``mark_island_best_dirty``.
        Returns ``0.0`` when this island has no tracked best or every
        other island is empty.
        """
        state = self.islands[island_idx]
        if not state._delta_k_dirty:
            return state._delta_k_cache
        my_best = self._island_best(island_idx)
        if my_best is None:
            value = 0.0
        else:
            my_metrics = my_best.metrics or {}
            deltas: List[float] = []
            for k in range(self.num_islands):
                if k == island_idx:
                    continue
                other_best = self._island_best(k)
                if other_best is None:
                    continue
                deltas.append(
                    structural_signature_distance(
                        my_metrics, other_best.metrics or {},
                    )
                )
            value = max(deltas) if deltas else 0.0
        state._delta_k_cache = value
        state._delta_k_dirty = False
        return value

    def _compute_delta_max(self) -> float:
        """Largest pairwise distance between any two islands' bests.

        Used as the denominator in ``delta_norm`` for
        ``compute_p_crossover`` and ``dist_norm`` for
        ``select_donor_island``. Cached on the controller and invalidated
        by ``mark_island_best_dirty`` (any island's best change
        invalidates the global max).
        """
        if not self._delta_max_dirty:
            return self._delta_max_cache
        bests: List[Any] = []
        for k in range(self.num_islands):
            best = self._island_best(k)
            if best is not None:
                bests.append(best)
        if len(bests) < 2:
            value = 0.0
        else:
            value = 0.0
            for i in range(len(bests)):
                for j in range(i + 1, len(bests)):
                    d = structural_signature_distance(
                        bests[i].metrics or {}, bests[j].metrics or {},
                    )
                    if d > value:
                        value = d
        self._delta_max_cache = value
        self._delta_max_dirty = False
        return value

    # Backwards-compatible aliases — older call sites and tests reach
    # for these names directly. They now route through the cached path.
    def _global_max_internal_diversity(self) -> float:  # pragma: no cover
        max_d = 0.0
        for k in range(self.num_islands):
            d = self._compute_d_k(k)
            if d > max_d:
                max_d = d
        return max_d

    def _global_max_interdivergence(self) -> float:  # pragma: no cover
        return self._compute_delta_max()

    def compute_p_crossover(self, island_idx: int) -> float:
        """Crossover probability for an island, independent of alpha.

        Combines three orthogonal signals via a sigmoid:

            p_cross = σ(w1·(1 - D_k) + w2·Δ_norm + w3·plateau_norm - bias)

        where:

        * ``D_k`` — internal diversity of this island, mean pairwise
          structural distance among its correct programs. ``D_k`` is
          already in ``[0, 1]`` because
          :func:`structural_signature_distance` returns a normalised
          distance, so it is used **raw** (no division by a global max).
          *Low* ``D_k`` (basin collapse) → ``(1 - D_k)`` is large →
          push toward crossover to mix in fresh structure.

        * ``Δ_norm = Δ_k / (Δ_max + ε)`` — inter-island divergence
          self-calibrated against the largest island-best pair distance
          in the system. Self-calibration matters because absolute
          distances start tiny in early evolution and grow as the
          archive diversifies; without normalisation the signal would
          fail to fire early. *High* divergence → encourage
          cross-pollination (other islands have something to offer).

        * ``plateau_norm = min(iters_since_hv_improvement /
          plateau_threshold, 1.0)`` — single-parent plateau signal.
          The longer this island has produced no MOQD gain under
          single-parent mutations, the higher the plateau term, and
          crossover becomes more attractive.

        Returns ``0.5`` when the database is unavailable (controller
        used stand-alone in tests) — neutral default lets ``select_mode``
        defer to alpha.

        Implementation note:
            ``D_k``, ``Δ_k`` and ``Δ_max`` are pure functions of
            database state that change only on accepted inserts and
            best-program replacements. They are cached on
            :class:`IslandState` / the controller and recomputed lazily
            when the corresponding dirty flag is set by the database.

        Args:
            island_idx: Island whose state drives the computation.

        Returns:
            Float in ``(0, 1)``.
        """
        if self.database is None:
            return 0.5

        cfg = self.config
        # --- Signal 1: internal diversity (raw D_k in [0, 1]) ------------
        d_k = self._compute_d_k(island_idx)

        # --- Signal 2: inter-island divergence (self-calibrated) ---------
        delta_k = self._compute_delta_k(island_idx)
        delta_max = self._compute_delta_max()
        delta_norm = delta_k / (delta_max + cfg.epsilon)

        # --- Signal 3: single-parent plateau ----------------------------
        plateau = self.islands[island_idx].iterations_since_improvement
        plateau_norm = min(
            plateau / max(cfg.plateau_threshold, 1), 1.0
        )

        # --- Sigmoid combination ----------------------------------------
        argument = (
            cfg.p_crossover_w1 * (1.0 - d_k)
            + cfg.p_crossover_w2 * delta_norm
            + cfg.p_crossover_w3 * plateau_norm
            - cfg.p_crossover_bias
        )
        # ``math.exp`` can overflow on huge negative arguments; clamp
        # defensively to keep the numerical path stable.
        argument = max(-50.0, min(50.0, argument))
        return 1.0 / (1.0 + math.exp(-argument))

    def select_donor_island(
        self,
        island_idx: int,
        anchor_metrics: List[Dict[str, Any]],
    ) -> Optional[int]:
        """Pick the donor island for a crossover_explore iteration.

        Score per candidate island:

            score_k = 0.7 · dist_norm_k + 0.3 · donor_quality_k

        where ``dist_norm_k`` is the minimum structural distance from
        island k's best to the anchor cloud (``[P1] ∪ basin``)
        normalised by the global max divergence, and ``donor_quality_k =
        R_donor_k / (n_donor_k + 1)`` is the island's track record as a
        donor (decayed reward divided by raw donation count, with a +1
        smoothing so untouched islands don't explode the ratio).

        Returns ``None`` when no island other than ``island_idx`` has a
        correct program (caller should already have gated on
        ``_can_crossover_explore``).

        Args:
            island_idx: Excluded from the donor search.
            anchor_metrics: Anchor cloud — ``[P1.metrics] + basin metrics``.

        Returns:
            Donor island index, or ``None``.
        """
        if self.database is None:
            return None
        delta_max = self._compute_delta_max()
        best_k: Optional[int] = None
        best_score = -1.0
        for k in range(self.num_islands):
            if k == island_idx:
                continue
            programs = self._correct_programs_on_island(k)
            if not programs:
                continue
            island_best = self._island_best(k)
            if island_best is None:
                # Fallback: pick the program with the smallest mul-depth
                # if the cached best id is stale.
                island_best = programs[0]
            # Distance from current basin to this island's best.
            best_metrics = island_best.metrics or {}
            dist = min(
                (
                    structural_signature_distance(best_metrics, a)
                    for a in anchor_metrics
                ),
                default=0.0,
            )
            dist_norm = dist / (delta_max + self.config.epsilon)

            donor_state = self.islands[k]
            # ``n_donor`` is decayed (EMA), so use a small epsilon floor
            # rather than +1 — the ratio is now an EMA donor reward
            # rather than a per-donation average.
            donor_quality = donor_state.R_donor / (
                donor_state.n_donor + self.config.epsilon
            )

            score = 0.7 * dist_norm + 0.3 * donor_quality
            if score > best_score:
                best_score = score
                best_k = k
        return best_k

    # ------------------------------------------------------------------
    # Mode selection (alpha × p_crossover dispatch)
    # ------------------------------------------------------------------

    def select_mode(self, island_idx: int) -> str:
        """Pick one of four iteration modes from alpha and p_crossover.

        Two independent decisions are combined into one weighted sample:

        * ``alpha`` (returned by :meth:`compute_alpha`) — exploit vs.
          explore flavour.
        * ``p_cross`` (returned by :meth:`compute_p_crossover`) —
          single-parent vs. crossover.

        Weights:
          * ``exploit``           : ``(1 - p_cross) · alpha``
          * ``crossover_exploit`` : ``p_cross · alpha``
          * ``explore``           : ``(1 - p_cross) · (1 - alpha)``
          * ``crossover_explore`` : ``p_cross · (1 - alpha)``

        These sum identically to 1: ``α + (1-α) = 1`` and ``p + (1-p) = 1``
        give ``α·p + α·(1-p) + (1-α)·p + (1-α)·(1-p) = 1``.

        Availability gating: when a crossover mode lacks viable
        candidates (insufficient correct programs on this island for
        ``crossover_exploit``, no other-island correct program for
        ``crossover_explore``), the mode's mass is *redistributed* to its
        single-parent peer before sampling — the unavailable mode never
        gets picked.

        Returns ``"exploit"`` if the entire weight vector sums to 0
        (degenerate config; should not occur in normal use).
        """
        alpha = self.compute_alpha(island_idx)
        p_cross = self.compute_p_crossover(island_idx)

        w_exploit = (1.0 - p_cross) * alpha
        w_crossover_exploit = p_cross * alpha
        w_explore = (1.0 - p_cross) * (1.0 - alpha)
        w_crossover_explore = p_cross * (1.0 - alpha)

        # Availability gating: redirect unavailable crossover mass into
        # the corresponding single-parent peer. We do this *before*
        # ``random.choices`` so an unavailable mode is impossible to pick
        # rather than relying on retry.
        if not self._can_crossover_exploit(island_idx):
            w_exploit += w_crossover_exploit
            w_crossover_exploit = 0.0
        if not self._can_crossover_explore(island_idx):
            w_explore += w_crossover_explore
            w_crossover_explore = 0.0

        modes = ["exploit", "crossover_exploit", "explore", "crossover_explore"]
        weights = [w_exploit, w_crossover_exploit, w_explore, w_crossover_explore]

        total = sum(weights)
        if total <= 0:
            return "exploit"
        return random.choices(modes, weights=weights, k=1)[0]

    # ------------------------------------------------------------------
    # Serialization (for checkpoints)
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Serialise full controller state for checkpointing.

        Returns:
            A JSON-serialisable dict mirroring all per-island state plus
            offspring counts, recent improvements (capped to one
            meta_pattern_window), and cached meta hints. Consumed by
            ``load_dict`` on restore.

        Called by:
            ``EvolutionController._save_checkpoint`` at line 542 of
            ``controller.py``.
        Calls:
            None.
        """
        return {
            "num_islands": self.num_islands,
            "total_iterations": self.total_iterations,
            "islands": [
                {
                    "g_t": s.g_t, "R_t": s.R_t, "V_t": s.V_t,
                    "n_k": s.n_k,
                    "iterations_since_improvement": s.iterations_since_improvement,
                    "iterations_since_cost_improvement": s.iterations_since_cost_improvement,
                    "best_cost_seen": s.best_cost_seen,
                    "break_basin_remaining": s.break_basin_remaining,
                    "diagnosis_cooldown": s.diagnosis_cooldown,
                    "active_diagnosis": s.active_diagnosis,
                    "R_donor": s.R_donor,
                    "n_donor": s.n_donor,
                }
                for s in self.islands
            ],
            # Per-island offspring counters (list, parallel to islands).
            # Older checkpoints used a flat ``offspring_count`` dict; the
            # restore path tolerates either shape — see ``load_dict``.
            "offspring_count_per_island": [
                dict(b) for b in self._offspring_count_per_island
            ],
            "recent_improvements": self._recent_improvements[-self.config.meta_pattern_window:],
        }

    def load_dict(self, data: Dict[str, Any]):
        """Restore controller state from a checkpoint dict.

        Tolerant of:
          * Missing or empty ``data`` (no-op).
          * Saved checkpoints with *more* islands than the live
            controller (extra islands are appended).
          * Saved checkpoints with *fewer* islands than the live
            controller (extra live islands keep their default state).
          * Older checkpoints lacking Phase-2 fields (``.get`` defaults).

        Args:
            data: Dict produced by ``to_dict`` (or empty / falsy).

        Returns:
            None. Mutates this controller in place.

        Called by:
            ``EvolutionController._load_checkpoint`` at line 587 of
            ``controller.py``.
        Calls:
            None.
        """
        if not data:
            return
        self.total_iterations = data.get("total_iterations", 0)

        for i, sd in enumerate(data.get("islands", [])):
            if i < len(self.islands):
                s = self.islands[i]
                s.g_t = sd.get("g_t", 0.0)
                s.R_t = sd.get("R_t", 0.0)
                s.V_t = sd.get("V_t", 0.0)
                s.n_k = sd.get("n_k", 0)
                # ``last_i_t`` was an unused cache field; legacy
                # checkpoints may carry it. Silently ignore.
                s.iterations_since_improvement = sd.get("iterations_since_improvement", 0)
                # Older checkpoints lack the cost-plateau counter; default
                # to 0 / None so the next ``update_state`` call repopulates.
                s.iterations_since_cost_improvement = sd.get(
                    "iterations_since_cost_improvement", 0
                )
                s.best_cost_seen = sd.get("best_cost_seen")
                s.break_basin_remaining = sd.get("break_basin_remaining", 0)
                s.diagnosis_cooldown = sd.get("diagnosis_cooldown", 0)
                s.active_diagnosis = sd.get("active_diagnosis")
                # Donor accounting fields (post-crossover-redesign).
                s.R_donor = sd.get("R_donor", 0.0)
                # ``n_donor`` is now a decayed float; tolerate legacy
                # checkpoints that stored it as int.
                s.n_donor = float(sd.get("n_donor", 0.0))

        # Restore additional islands if saved state has more
        saved_count = data.get("num_islands", self.num_islands)
        while len(self.islands) < saved_count:
            self.islands.append(IslandState())
            self.num_islands = len(self.islands)

        # Per-island offspring counters. Tolerate three shapes:
        #   1. New shape — list[dict] under ``offspring_count_per_island``.
        #   2. Legacy flat ``offspring_count: Dict[str, int]`` from
        #      pre-per-island checkpoints; we deposit the whole dict on
        #      island 0 (best approximation when island provenance is
        #      lost), other islands start empty.
        #   3. Missing → all islands start empty.
        per_island = data.get("offspring_count_per_island")
        if isinstance(per_island, list):
            self._offspring_count_per_island = [
                dict(b) if isinstance(b, dict) else {} for b in per_island
            ]
            # Pad with empty dicts if checkpoint had fewer islands than
            # we currently have (e.g. config grew the island count).
            while len(self._offspring_count_per_island) < self.num_islands:
                self._offspring_count_per_island.append({})
        else:
            legacy_flat = data.get("offspring_count")
            self._offspring_count_per_island = [{} for _ in range(self.num_islands)]
            if isinstance(legacy_flat, dict) and legacy_flat and self.num_islands > 0:
                self._offspring_count_per_island[0] = dict(legacy_flat)

        self._recent_improvements = data.get("recent_improvements", [])
        # ``meta_hints`` was never populated by the live loop; legacy
        # checkpoints may carry it. Silently ignore.

        logger.info(
            "Restored adaptive state | islands=%d total_iter=%d",
            self.num_islands, self.total_iterations,
        )
