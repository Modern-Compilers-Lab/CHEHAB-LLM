# FHE-Evolve: Method

This document presents a formal description of the FHE-Evolve method as
implemented in the cleaned v1 codebase. It is intended for inclusion in the
manuscript chapter on LLM-driven evolutionary optimisation for fully
homomorphic encryption (FHE) compilers.

The text uses formal academic register and avoids colloquial phrasing. All
mathematical formulae use LaTeX inline syntax suitable for direct inclusion in
a TeX document.

## 1. Overview

FHE-Evolve is an LLM-driven evolutionary optimiser for VecLang, a vectorised
S-expression intermediate representation targeting FHE back-ends such as
CHEHAB. The method optimises a seed VecLang expression with respect to two FHE
relevant objectives, namely multiplicative depth and a calibrated weighted
operation cost, while preserving semantic equivalence with the seed.

The optimiser couples four ideas drawn from the recent literature on
LLM-assisted program synthesis and quality-diversity search. First, an LLM
ensemble proposes complete program rewrites or crossover combinations of
existing candidates. Second, a multi-objective MAP-Elites archive (MOQD)
admits programs based on Pareto dominance within behavioural cells. Third, a
three-level adaptive controller, inspired by AdaEvolve and ShinkaEvolve,
balances exploration and exploitation per island and selects the next island
to operate on through a UCB1 bandit. Fourth, a two-layer reflection mechanism
records both deterministic metric deltas and LLM-generated transformation
hints, which are injected into prompts when global stagnation is detected.

The method is implemented as a parallel multi-process loop. The single scalar
that summarises run quality is the MOQD score, defined as the sum of per-cell
hypervolumes against a configurable nadir point. The relative change of this
score between consecutive iterations governs early stopping.

## 2. Notation

Let $\mathcal{P}$ denote the set of all VecLang expressions produced during a
run. For each candidate $p \in \mathcal{P}$ the evaluator returns a metrics
dictionary $\mathbf{m}(p)$ that contains, when the candidate is correct,

1. an objective vector $\mathbf{o}(p) = (o_1(p), o_2(p))$, with $o_1(p)$ the
   raw multiplicative depth and $o_2(p)$ the weighted execution cost;
2. a behavioural descriptor $\mathbf{b}(p) = (b_1(p), b_2(p))$, with $b_1(p)$
   the vectorisation ratio and $b_2(p)$ the rotation share;
3. auxiliary metrics including operation counts and runtime statistics.

Both objectives are minimised. The discretised behavioural space is
$\mathcal{C} = \{0, \ldots, B-1\}^2$, where $B$ is the number of bins per
descriptor (default $B = 10$). A candidate $p$ is mapped to a cell
$c(p) \in \mathcal{C}$ by min-max binning over the running statistics of each
descriptor.

The archive is partitioned into $K$ islands. Each island $k$ maintains its own
MAP-Elites grid, and within every populated cell stores a bounded Pareto front
$F_{k,c}$ of size at most $M$ (default $M = 15$). The union of these fronts
defines the live evolutionary population.

## 3. Evaluation pipeline

A user-supplied function $\mathrm{evaluate}: \mathcal{P} \to \mathbf{m}$ is
invoked for every candidate in a six-phase pipeline. The default evaluator
shipped with FHE-Evolve performs

1. **Parsing**: a hand-rolled S-expression parser produces an abstract syntax
   tree.
2. **Static metrics**: cost and behavioural descriptors are computed from the
   AST without compilation.
3. **Type-checking**: a contract-based validator rejects ill-formed VecLang.
4. **Semantic equivalence**: a three-stage cascade compares the candidate
   against the seed. Random testing (twenty deterministic random valuations)
   provides cheap counter-example detection. Symbolic polynomial
   canonicalisation is sound but partial. Two SMT solvers (Z3 and cvc5)
   provide complete corroboration on representative input distributions. A
   disagreement between corroborators downgrades the verdict to inconclusive
   rather than selecting one solver as authoritative.
5. **Compiler execution**: the candidate is compiled by the CHEHAB FHE
   back-end, executed under representative homomorphic parameters, and timed
   over $r$ runs (default $r = 3$). A negative remaining noise budget rejects
   the candidate.
6. **Robust statistics**: the run timings are aggregated into a 20%-trimmed
   mean (when at least five runs are available) or a median, together with the
   coefficient of variation.

The pipeline is engineered so that no failure raises an exception. Each
failure mode returns a uniform dictionary with $\mathrm{correctness} = 0$ and a
diagnostic category, allowing the controller to continue without ad hoc
exception handling.

## 4. Multi-objective archive

### 4.1 Pareto-MOQD admission

For a correct candidate $p$ with cell $c(p) = c$ on island $k$, the existing
front is denoted $F_{k,c}$. The MOME-PGX admission rule applies the following
sequence.

1. If there exists $q \in F_{k,c}$ with $\mathbf{o}(q) \preceq \mathbf{o}(p)$
   and $\mathbf{o}(q) \neq \mathbf{o}(p)$, reject $p$. Here $\preceq$ denotes
   componentwise less-or-equal.
2. Otherwise, remove from $F_{k,c}$ every $q$ such that
   $\mathbf{o}(p) \preceq \mathbf{o}(q)$ and $\mathbf{o}(p) \neq \mathbf{o}(q)$.
3. Insert $p$ into $F_{k,c}$.
4. If $|F_{k,c}| > M$, evict the front element with the smallest NSGA-II
   crowding distance.

Hash-based deduplication is performed before admission: a normalised
expression hash is rejected if already present on the target island. Failed
candidates are stored in a separate diagnostic context dictionary so that
prompts can include recent failures, but they are excluded from parent
sampling, archive accounting, and adaptive-state updates.

### 4.2 Hypervolume and the MOQD score

For each cell $c$ on island $k$, the cell hypervolume against the nadir
$\mathbf{r} = (r_1, r_2)$ is

$$
\mathrm{HV}(F_{k,c}; \mathbf{r}) = \mathrm{Lebesgue}\left(\bigcup_{q \in F_{k,c}} \prod_{i=1}^{2} [o_i(q), r_i]\right).
$$

The MOQD score is the total hypervolume across all cells and islands,

$$
\mathrm{MOQD} = \sum_{k=1}^{K} \sum_{c \in \mathcal{C}} \mathrm{HV}(F_{k,c}; \mathbf{r}).
$$

The score is updated incrementally on every admission. The relative MOQD
delta between iterations $t-1$ and $t$,

$$
\Delta_t = \frac{\mathrm{MOQD}_t - \mathrm{MOQD}_{t-1}}{\max(\mathrm{MOQD}_{t-1}, \varepsilon)},
$$

is used both as the reward signal of the adaptive controller and as the
plateau detector for early stopping. Both subsystems read $\Delta_t$ from a
single canonical implementation in `utils/moqd.py`.

## 5. Adaptive control

The adaptive controller is structured as three nested levels.

### 5.1 Level 1: per-island exploration intensity

Each island $k$ maintains an accumulated improvement signal $G_t^{(k)}$
defined recursively. After observing a child fitness $f$ on island $k$ with
prior best $f^{\star}$, the relative improvement is

$$
\delta = \frac{f - f^{\star}}{|f^{\star}| + \varepsilon},
$$

and the signal updates as

$$
G_t^{(k)} = \begin{cases}
\rho\, G_{t-1}^{(k)} + (1 - \rho)\, \delta^2 & \text{if } f > f^{\star},\\
\rho\, G_{t-1}^{(k)} & \text{otherwise}.
\end{cases}
$$

The exponential decay factor $\rho$ defaults to $0.92$. The exploration
intensity for island $k$ at iteration $t$ is

$$
I_t^{(k)} = I_{\min} + \frac{I_{\max} - I_{\min}}{1 + \sqrt{G_{t-1}^{(k)} + \varepsilon}}.
$$

The mapping is monotonically decreasing in $G_t$. A productive island
($G_t$ large) is steered toward exploitation ($I_t$ near $I_{\min}$), while a
stagnant island ($G_t$ small) is steered toward exploration ($I_t$ near
$I_{\max}$). The intensity is then mapped linearly to the LLM sampling
temperature in $[T_{\min}, T_{\max}]$.

### 5.2 Level 2: UCB1 island selection

Let $N$ denote the total number of iterations completed so far and let
$n_k$ denote the visit count of island $k$. Each island maintains decayed
reward and visit statistics

$$
R_t^{(k)} = \rho\, R_{t-1}^{(k)} + r_t^{(k)}, \qquad
V_t^{(k)} = \rho\, V_{t-1}^{(k)} + 1,
$$

where the reward is the globally normalised improvement,

$$
r_t^{(k)} = \frac{\max(f - f^{\star}, 0)}{|f_{\mathrm{best}}^{\mathrm{global}}| + \varepsilon}.
$$

Selection follows UCB1,

$$
k^{\star} = \arg\max_{k}\left[\frac{R_t^{(k)}}{V_t^{(k)}} + C\sqrt{\frac{\ln N}{n_k}}\right],
$$

with the standard exploration constant $C = \sqrt{2}$. Unvisited islands are
forced first to ensure finite sample coverage. The decay term prevents stale
rewards from dominating selection in long runs.

### 5.3 Level 3: meta-guidance through reflection

Two reflection layers operate on every accepted improvement.

**Layer 1** is a deterministic metric-delta analyser. Given parent metrics
$\mathbf{m}_p$ and child metrics $\mathbf{m}_c$, the analyser produces a
human-readable diagnostic such as $\text{``mul\_depth 5} \to 3, \text{weighted\_cost 1240} \to 870\text{''}$.
This requires no LLM call and provides reliable information at zero variance
and zero cost.

**Layer 2** is an LLM reflection engine. When it is enabled and the relative
improvement exceeds a threshold, an evaluator-class LLM is asked to identify
the transformation pattern (for example, "rotation fusion via VecAddRot",
"tree balancing through reassociation") and to suggest a next target. Layer 2
is rate-limited per pattern window to bound cost.

The reflections are injected into mutation prompts when global stagnation is
detected, defined as $G_t^{(k)} \le \tau_M$ for every island $k$, where
$\tau_M$ is the meta-stagnation threshold. This converts accumulated
diagnostic knowledge into directional pressure precisely when undirected
search has lost traction.

### 5.4 Adaptive batch size

The number of children requested per controller step is

$$
N_t = \mathrm{round}\!\left(1 + (1 - \alpha_t)\,(N_{\max} - 1)\right),
$$

where $\alpha_t$ is the EMA blend of the per-island intensities. More
exploration enlarges the batch, increasing the chance of escaping a basin in
fewer wall-clock iterations.

## 6. Mutation operators

Two operators populate the search.

### 6.1 Full-expression rewrite

The default operator presents the LLM with the seed expression, the parent's
own metrics, a small set of inspirations, and a mode-aware fragment that
encodes the current exploration intensity. The model returns a complete
replacement expression. This operator favours large, semantically motivated
edits over local syntactic perturbations.

### 6.2 Sigmoid-weighted crossover

With probability $p_X$ (default $0.15$) the operator switches to crossover.
Two parents are sampled from the active island under a ShinkaEvolve-style
weight,

$$
w_i = \sigma\!\left(\lambda\,(f_i - f_{\mathrm{med}})\right) \cdot \frac{1}{1 + n_{\mathrm{off}}(i)},
$$

where $\sigma$ is the logistic function, $\lambda$ is a selection-pressure
parameter, $f_{\mathrm{med}}$ is the population median fitness, and
$n_{\mathrm{off}}(i)$ is the number of children already produced from parent
$i$. The first factor concentrates probability on above-median performers,
while the second prevents a single high-fitness program from monopolising the
breeding pool. The two parents are presented to a crossover prompt that asks
the model to combine their strengths.

## 7. Parent sampling

Within an island, parent selection draws a uniform random number and
dispatches to one of three modes by configurable ratios.

1. **Exploration** (probability $\pi_E$): a uniform random parent from the
   current island.
2. **Exploitation** (probability $\pi_X$): a uniform random parent from the
   global archive, preferring members of the current island when available.
3. **Random** (residual probability $1 - \pi_E - \pi_X$): a uniform random
   parent from the union of all populated islands.

The stochastic mix preserves diversity across runs without requiring a fitness
ranking, which makes the algorithm robust to noisy evaluations.

## 8. Migration

Every $T_{\mathrm{mig}}$ generations, a fraction $r_{\mathrm{mig}}$ of each
island's population migrates to a neighbour in a ring topology. Migrants are
flagged in metadata so that the migration logic does not loop on the same
program. Migration counteracts the tendency of independent islands to converge
to local fronts and ensures cross-pollination of structural patterns.

## 9. Algorithm

The full procedure is summarised in Algorithm 1. We use $\mathrm{evaluate}$
for the user-supplied evaluator, $\mathrm{LLM}$ for the ensemble, and
$\mathrm{Database}$ for the program archive.

```
Algorithm 1: FHE-Evolve

Input:  seed expression p_0, evaluator E, configuration cfg
Output: archive of Pareto-non-dominated VecLang programs

Initialise:
  Database with p_0 placed on each island after E(p_0)
  AdaptiveController with K islands, all G_t^{(k)} = 0
  global_best <- E(p_0)

for t = 1, 2, ..., T_max do
  k <- AdaptiveController.select_island()                   (Section 5.2)
  I_t^{(k)} <- AdaptiveController.compute_intensity(k)      (Section 5.1)
  T_LLM    <- map_intensity_to_temperature(I_t^{(k)})
  N_t      <- adaptive_batch_size(I_t^{(k)})                (Section 5.4)

  for i = 1, ..., N_t in parallel do
    if rand() < cfg.crossover_probability then
      p, q <- sigmoid_weighted_pair(k)                      (Section 6.2)
      candidate <- LLM.crossover_prompt(p, q, T_LLM)
    else
      p <- three_mode_sample(k)                             (Section 7)
      candidate <- LLM.full_rewrite_prompt(p, T_LLM)
    end if

    m <- E(candidate)                                       (Section 3)
    result <- Database.add_with_status(candidate, m, k)     (Section 4)
    if result.accepted and m.correctness == 1 then
      AdaptiveController.update_state(k, m, parent=p.id)    (Section 5)
      AdaptiveController.record_improvement(...)            (Section 5.3)
    end if
  end for

  if t mod T_mig == 0 then
    Database.migrate(rate = r_mig)                          (Section 8)
  end if

  delta <- relative_moqd_delta(t)
  if early_stopping(delta) then break
end for

return Database.archive
```

## 10. Implementation notes

The implementation lives under `chehab-llm/fhe-evolve-v1/fhe_evolve/`.
Key correspondences between the formal description and the source are:

| Section | Source location |
|---------|-----------------|
| 4.1 admission | `database.add_with_status` and `utils/moqd.py` |
| 4.2 MOQD score | `utils/moqd.relative_moqd_delta` |
| 5.1 intensity | `adaptive.AdaptiveController.compute_exploration_intensity` |
| 5.2 UCB1 | `adaptive.AdaptiveController.select_island`, `update_state` |
| 5.3 reflection | `reflection.ReflectionEngine`, `adaptive.record_improvement` |
| 5.4 batch size | `process_parallel.ProcessParallelController` |
| 6.1 rewrite | `prompt/sampler.PromptSampler.build_prompt` |
| 6.2 crossover | `prompt/sampler.PromptSampler.build_crossover_prompt` and `adaptive.compute_parent_weight` |
| 7 sampling | `database._sample_parent`, `_sample_exploration_parent`, `_sample_exploitation_parent`, `_sample_random_parent` |
| 8 migration | `database.migrate_programs` |

Default hyper-parameters used in the published 68-benchmark experiments are
$K = 4$, $B = 10$, $M = 15$, $\rho = 0.92$, $C = \sqrt{2}$, $I_{\min} = 0.10$,
$I_{\max} = 0.70$, $T_{\min} = 0.4$, $T_{\max} = 1.0$, $p_X = 0.15$,
$\lambda = 5.0$, $T_{\mathrm{mig}} = 25$, and $r_{\mathrm{mig}} = 0.10$.
The hypervolume reference is $\mathbf{r} = (20, 10^5)$.

## 11. Relation to prior work

FHE-Evolve combines, adapts, and specialises mechanisms from several lines of
work on evolutionary search and LLM-driven program synthesis.

* The MAP-Elites archive and its quality-diversity formulation follow Mouret
  and Clune (2015). The bounded per-cell Pareto front and crowding-distance
  eviction follow MOME-PGX (Pierrot et al., 2023).
* The accumulated improvement signal $G_t$, the corresponding mapping to
  exploration intensity, and the UCB1 island bandit are direct adaptations
  of the AdaEvolve framework.
* The sigmoid-weighted crossover with offspring penalty derives from
  ShinkaEvolve.
* The two-layer reflection design draws on ReEvo and on the AVO
  committed-lineage / diagnostic-context separation.

The contribution of FHE-Evolve relative to these references is the integration
of the four mechanisms inside an FHE-specific evaluation pipeline that scores
programs on multiplicative depth, calibrated weighted cost, runtime, and
remaining noise budget, together with a verification cascade that combines
random testing, polynomial canonicalisation, and dual-SMT corroboration.

## 12. Reproducibility

Every run produces a deterministic-where-possible artifact tree under
`<output_dir>/`:

* `checkpoints/checkpoint_<n>/`: serialised database, adaptive state, best
  program, and metadata for resumption.
* `evolution_trace.jsonl`: one record per accepted parent-child transition,
  containing parent and child metrics, the improvement delta, the island
  index, the generation count, the iteration time, the LLM model used, and
  the exploration intensity at the time of the call.
* `evolution_summary.json`: top-level run summary including the best
  program, archive size, per-island sizes, and the final MOQD score.
* `logs/`: structured logs of every adaptive decision and admission outcome.

Setting `random_seed` in the configuration controls all stochastic decisions
internal to the controller and the database. LLM responses remain a source of
external nondeterminism even at fixed temperature when the provider does not
expose a seed; this is acknowledged explicitly in the experiments rather than
suppressed.

## 13. Limitations

The method has several limitations relevant to the experimental analysis.

* The MOQD score is sensitive to the choice of the nadir point
  $\mathbf{r}$. We report the score with the calibrated nadir
  $(20, 10^5)$ used during the runs and provide cross-benchmark
  rescaling for comparisons.
* The cost model used inside the evaluator approximates HE execution time
  through an op-weighted proxy. Empirical execution times are also recorded
  and used in the reward, so reward and proxy are kept distinct rather than
  conflated.
* The verification cascade is sound on disprove and fail-soft on
  inconclusive. A residual fraction of inconclusive equivalences is reported
  per benchmark and these candidates are admitted as diagnostic-only rather
  than as breeders.
* The LLM ensemble introduces external variance not controlled by the
  random seed. We mitigate this by repeating each benchmark configuration
  across multiple seeds and reporting both individual seed traces and
  aggregated statistics.

## 14. Summary

FHE-Evolve performs LLM-guided evolutionary search over a vectorised FHE
intermediate representation. It uses a multi-objective MAP-Elites archive with
bounded per-cell Pareto fronts, a three-level adaptive controller that derives
exploration intensity from a per-island improvement signal and selects
islands through a UCB1 bandit, a two-layer reflection mechanism that injects
both deterministic metric deltas and LLM-generated transformation hints into
prompts under stagnation, and a six-phase evaluator with a fail-soft
verification cascade. The cleaned v1 implementation removes dead code and
unused feature flags but preserves every algorithmic mechanism described
above.
