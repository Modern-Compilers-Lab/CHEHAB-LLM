"""
Tests for Phase 1 structural-distance inspiration selection.

Covers:
- op_count_distance() correctness (symmetry, identity, disjoint ops, missing counts).
- max_min_structural_selection() greedy behaviour + fallbacks.
- ProgramDatabase._select_diverse_inspirations() config-gated behaviour and
  graceful fallback when operation_counts are missing.
"""

import unittest
from typing import Any, Dict, Optional

from fhe_evolve.config import Config
from fhe_evolve.database import Program, ProgramDatabase
from fhe_evolve.utils.code_utils import (
    max_min_structural_selection,
    op_count_distance,
)


class TestOpCountDistance(unittest.TestCase):
    """Structural distance between two operation-count signatures."""

    def test_identity_is_zero(self):
        m = {"operation_counts": {"Vec": 9, "VecAdd": 8}}
        self.assertEqual(op_count_distance(m, m), 0.0)

    def test_symmetric(self):
        a = {"operation_counts": {"VecAdd": 1, "Vec": 2, "+": 356}}
        b = {"operation_counts": {"VecAdd": 2, "Vec": 3, "+": 292}}
        self.assertAlmostEqual(
            op_count_distance(a, b), op_count_distance(b, a), places=9
        )

    def test_both_empty_is_zero(self):
        self.assertEqual(op_count_distance({}, {}), 0.0)
        self.assertEqual(
            op_count_distance({"operation_counts": {}}, {"operation_counts": {}}),
            0.0,
        )

    def test_one_empty_other_populated_is_positive(self):
        a = {"operation_counts": {"Vec": 9, "VecAdd": 8}}
        b = {}
        # Should equal sqrt(|union|) — fully disjoint w/ empty side = 1.0 per op
        # sqrt(2) for 2 op-types.
        self.assertAlmostEqual(op_count_distance(a, b), 2 ** 0.5, places=9)

    def test_cousins_closer_than_genuinely_different(self):
        partial_vec_a = {"operation_counts": {"VecAdd": 1, "Vec": 2, "+": 356}}
        partial_vec_b = {"operation_counts": {"VecAdd": 2, "Vec": 3, "+": 292}}
        fully_vectorized = {"operation_counts": {"Vec": 9, "VecAdd": 8}}

        cousin_dist = op_count_distance(partial_vec_a, partial_vec_b)
        far_dist = op_count_distance(partial_vec_a, fully_vectorized)

        # Cousins of the same algorithmic class should be at least 2x closer
        # than a program in a genuinely different structural class.
        self.assertLess(cousin_dist, 0.8)
        self.assertGreater(far_dist, 1.4)
        self.assertGreater(far_dist, 2 * cousin_dist)

    def test_disjoint_op_sets_saturate(self):
        a = {"operation_counts": {"Vec": 5, "VecMul": 2}}
        b = {"operation_counts": {"+": 10, "-": 5}}
        # Four disjoint op-types, every term contributes 1.0 -> sqrt(4) = 2.
        self.assertAlmostEqual(op_count_distance(a, b), 2.0, places=9)

    def test_missing_operation_counts_key(self):
        # Robustness: metrics without the key should not raise.
        a: Dict[str, Any] = {"combined_score": 57.0}
        b: Dict[str, Any] = {"operation_counts": {"Vec": 1}}
        self.assertEqual(op_count_distance(a, a), 0.0)
        # a (empty) vs b (one op) => full contribution on one dim = 1.0.
        self.assertAlmostEqual(op_count_distance(a, b), 1.0, places=9)


class TestMaxMinStructuralSelection(unittest.TestCase):
    """Greedy max-min structural-distance selection."""

    def test_empty_pool_returns_empty(self):
        self.assertEqual(max_min_structural_selection([], n=3), [])

    def test_zero_n_returns_empty(self):
        cands = [("a", {"operation_counts": {"Vec": 1}})]
        self.assertEqual(max_min_structural_selection(cands, n=0), [])

    def test_n_larger_than_pool_returns_all_candidates(self):
        a = ("a", {"operation_counts": {"Vec": 1}})
        b = ("b", {"operation_counts": {"Vec": 2}})
        selected = max_min_structural_selection([a, b], n=5)
        self.assertEqual(set(selected), {"a", "b"})

    def test_anchor_picks_furthest_first(self):
        anchor = {"operation_counts": {"VecAdd": 1, "Vec": 2, "+": 356}}
        cousin = ("cousin", {"operation_counts": {"VecAdd": 2, "Vec": 3, "+": 292}})
        far = ("far", {"operation_counts": {"Vec": 9, "VecAdd": 8}})
        selected = max_min_structural_selection(
            [cousin, far], n=2, anchors=[anchor]
        )
        # "far" must come first because it's structurally more distant
        # from the anchor than the cousin.
        self.assertEqual(selected[0], "far")
        self.assertEqual(set(selected), {"far", "cousin"})

    def test_already_selected_becomes_reference_for_next_pick(self):
        # Three candidates spanning two structural clusters.
        cluster_A1 = ("A1", {"operation_counts": {"+": 100, "Vec": 1}})
        cluster_A2 = ("A2", {"operation_counts": {"+": 110, "Vec": 1}})
        cluster_B = ("B", {"operation_counts": {"Vec": 8, "VecAdd": 7}})

        # No anchor, pick 2. The first pick is deterministic-by-volume
        # (largest total op count). The second pick must come from a
        # structurally DIFFERENT cluster — greedy max-min guarantees cluster B
        # is picked second, not the remaining cluster-A program.
        selected = max_min_structural_selection(
            [cluster_A1, cluster_A2, cluster_B], n=2
        )
        self.assertEqual(len(selected), 2)
        # Must include cluster B (the structurally distant cluster).
        self.assertIn("B", selected)
        # Exactly one of the cluster-A candidates should be picked — not both,
        # because the second pick would prefer B over the other cousin.
        cluster_a_picked = {x for x in selected if x in {"A1", "A2"}}
        self.assertEqual(len(cluster_a_picked), 1)

    def test_legacy_candidates_without_metrics_still_work(self):
        # When no op-count signatures are available the helper should still
        # produce selections (ties broken arbitrarily but deterministically).
        cands = [("a", {}), ("b", {}), ("c", {})]
        selected = max_min_structural_selection(cands, n=2)
        self.assertEqual(len(selected), 2)
        self.assertTrue(set(selected).issubset({"a", "b", "c"}))


class TestDatabaseInspirationSelection(unittest.TestCase):
    """End-to-end: ProgramDatabase._sample_inspirations honours the config flag
    and remains backward-compatible when operation_counts are absent."""

    def _make_db(self, mode: str = "structural") -> ProgramDatabase:
        config = Config()
        config.database.in_memory = True
        config.database.num_islands = 1
        config.database.inspiration_selection_mode = mode
        # Keep the archive small so the fallback "random / structural" fill path
        # fires (we want more island programs than the elite slice can provide).
        config.database.elite_selection_ratio = 0.1
        return ProgramDatabase(config.database)

    def _add(
        self,
        db: ProgramDatabase,
        pid: str,
        ops: Dict[str, int],
        score: float = 0.5,
        cell_seed: Optional[int] = None,
    ) -> Program:
        # Spread programs across MAP-Elites cells via distinct feature
        # descriptors so the per-cell Pareto-front update doesn't collapse
        # the population to one survivor; the inspiration tests need the
        # full pool present.
        seed = cell_seed if cell_seed is not None else hash(pid) & 0xFFFF
        metrics: Dict[str, Any] = {
            "score": score,
            "correctness": 1.0,
            "raw_mul_depth": 1.0 - score,
            "raw_weighted_cost": 1.0 - score,
            "vectorization_ratio": (seed % 23) / 23.0,
            "rotation_share": ((seed * 7) % 19) / 19.0,
        }
        if ops:
            metrics["operation_counts"] = ops
        prog = Program(
            id=pid,
            code=f"(Vec {pid})",
            language="veclang",
            metrics=metrics,
            metadata={"island": 0},
        )
        db.add(prog, target_island=0)
        return prog

    def _populate_diversity_suite(self, db: ProgramDatabase) -> Program:
        """Seed the database with one parent + 8 cousins (cluster A) + 2 far
        programs (cluster B). The cousin:far ratio (8:2) is deliberately
        unbalanced so that random sampling of a small fill slice has a
        non-trivial probability of missing the far programs entirely —
        structural selection should never miss them.
        """
        parent = self._add(db, "parent", {"VecAdd": 1, "Vec": 2, "+": 356}, score=0.90)
        # Cluster A (cousins): 8 programs, same structural class as parent.
        for i, plus_count in enumerate([360, 355, 350, 345, 340, 335, 330, 325]):
            self._add(
                db,
                f"cousin_{i}",
                {"VecAdd": 1, "Vec": 2, "+": plus_count},
                score=0.55 - i * 0.005,
            )
        # Cluster B (far): 2 fully-vectorized programs, structurally distant.
        for i, vec_count in enumerate([9, 10]):
            self._add(
                db,
                f"far_{i}",
                {"Vec": vec_count, "VecAdd": vec_count - 1},
                score=0.45 - i * 0.005,
            )
        return parent

    def test_structural_mode_prefers_distant_inspirations(self):
        db = self._make_db(mode="structural")
        parent = self._populate_diversity_suite(db)

        # Request a small n so the fill path has choices. With n=3 and
        # elite_selection_ratio=0.1, we get 1 elite + 2 fill picks from a pool
        # of 9 non-excluded programs (7 cousins + 2 fars). Structural selection
        # must include a far_* program every time.
        far_picks = 0
        trials = 10
        for _ in range(trials):
            inspirations = db._sample_inspirations(parent, n=3)
            far_ids = {"far_0", "far_1"}
            if any(p.id in far_ids for p in inspirations):
                far_picks += 1

        self.assertEqual(
            far_picks,
            trials,
            "structural mode must always include a far_* program in the fill "
            f"slice; got {far_picks}/{trials}",
        )

    def test_random_mode_does_not_always_include_far_programs(self):
        db = self._make_db(mode="random")
        self._populate_diversity_suite(db)
        parent = db.programs["parent"]

        # With random fill over a 7-cousin + 2-far pool, P(no far in 2 picks)
        # = C(7,2)/C(9,2) = 21/36 ≈ 58%. Over 30 trials we expect the vast
        # majority to miss far_* at least once.
        trials = 30
        no_far_trials = 0
        for _ in range(trials):
            inspirations = db._sample_inspirations(parent, n=3)
            far_ids = {"far_0", "far_1"}
            if not any(p.id in far_ids for p in inspirations):
                no_far_trials += 1

        self.assertGreater(
            no_far_trials,
            0,
            "random mode never excluded far_* programs across 30 trials — "
            "the distribution should allow some 'no-far' samples",
        )

    def test_structural_mode_falls_back_when_metrics_missing(self):
        # Regression check: pre-existing tests / legacy programs without
        # operation_counts should not crash and should still return inspirations.
        db = self._make_db(mode="structural")
        parent = self._add(db, "parent", ops={}, score=0.60)
        self._add(db, "other1", ops={}, score=0.55)
        self._add(db, "other2", ops={}, score=0.50)

        inspirations = db._sample_inspirations(parent, n=2)
        # We should get back at most 2 program objects with valid ids from the island.
        self.assertLessEqual(len(inspirations), 2)
        for insp in inspirations:
            self.assertIn(insp.id, {"other1", "other2"})


if __name__ == "__main__":
    unittest.main()
