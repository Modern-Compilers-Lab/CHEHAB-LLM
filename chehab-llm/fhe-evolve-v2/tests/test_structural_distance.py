"""Unit tests for structural_signature_distance + the alpha-blended
quality-diverse weighting in :meth:`ProgramDatabase._quality_diverse_weights`.

The blend pipeline is:

  q_i        = hv_contribution(p_i) * time_score(p_i)        # quality
  p_quality  = softmax(beta * (q - median(q)) / spread(q))   # beta = beta_base * alpha
  d_i        = min_{b in basin} struct_dist(p_i, b)          # diversity
  p_diverse  = softmax(d / spread(d))
  log_p_i    = alpha * log(p_quality_i) + (1 - alpha) * log(p_diverse_i)
  p_blend    = softmax(log_p)
  w_i        = p_blend_i / (1 + offspring_count(p_i))

alpha = 1 collapses to pure quality, alpha = 0 collapses to pure structural
diversity from the basin anchors.
"""

from __future__ import annotations

import unittest

from fhe_evolve.config import Config
from fhe_evolve.database import Program, ProgramDatabase
from fhe_evolve.utils.metrics_utils import (
    _STRUCT_W_DEPTH,
    _STRUCT_W_OPS,
    _STRUCT_W_ROT,
    structural_signature_distance,
)


def _metrics(
    *,
    ops: dict | None = None,
    depth: float = 5.0,
    rot_share: float = 0.0,
    mul_depth: float = 1.0,
    weighted_cost: float = 50.0,
    vec_ratio: float = 0.5,
) -> dict:
    return {
        "operation_counts": dict(ops or {}),
        "raw_expression_depth": depth,
        "raw_mul_depth": mul_depth,
        "raw_weighted_cost": weighted_cost,
        "rotation_share": rot_share,
        "vectorization_ratio": vec_ratio,
        "correctness": 1.0,
        "compiler_evaluated": True,
    }


class TestStructuralSignatureDistance(unittest.TestCase):
    def test_identical_metrics_distance_zero(self):
        m = _metrics(ops={"+": 4, "VecAdd": 1}, depth=5.0, rot_share=0.0)
        self.assertEqual(structural_signature_distance(m, m), 0.0)

    def test_distance_in_unit_interval(self):
        # Maximally different non-empty signatures: orthogonal op vectors,
        # very different depths, opposite rotation shares.
        a = _metrics(ops={"+": 10}, depth=2.0, rot_share=0.0)
        b = _metrics(ops={"VecMulRot": 10}, depth=20.0, rot_share=1.0)
        d = structural_signature_distance(a, b)
        self.assertGreaterEqual(d, 0.0)
        self.assertLessEqual(d, 1.0)
        # Each component is at its individual ceiling, so the composite
        # should be very close to 1.0.
        self.assertGreater(d, 0.9)

    def test_op_component_dominates(self):
        # Same depth and rotation share; only op signatures differ.
        a = _metrics(ops={"+": 8}, depth=5.0, rot_share=0.0)
        b = _metrics(ops={"VecAdd": 8}, depth=5.0, rot_share=0.0)
        d = structural_signature_distance(a, b)
        # Cosine distance for orthogonal vectors is 1.0; depth and rot
        # contribute 0, so the composite must equal exactly _STRUCT_W_OPS.
        self.assertAlmostEqual(d, _STRUCT_W_OPS, places=6)

    def test_depth_only_component(self):
        a = _metrics(ops={"+": 4}, depth=3.0, rot_share=0.0)
        b = _metrics(ops={"+": 4}, depth=9.0, rot_share=0.0)
        d = structural_signature_distance(a, b)
        # Depth gap = 6, normalized by max(3, 9, 1) = 9 → 6/9 ≈ 0.667.
        # Op cosine = 0 (identical vectors), rot = 0.
        self.assertAlmostEqual(d, _STRUCT_W_DEPTH * (6.0 / 9.0), places=6)

    def test_rotation_only_component(self):
        a = _metrics(ops={"+": 4}, depth=5.0, rot_share=0.1)
        b = _metrics(ops={"+": 4}, depth=5.0, rot_share=0.7)
        d = structural_signature_distance(a, b)
        self.assertAlmostEqual(d, _STRUCT_W_ROT * 0.6, places=6)

    def test_partial_metrics_no_crash(self):
        # Missing depth and rotation share — should still return op-based
        # distance with the other components contributing 0.
        a = {"operation_counts": {"+": 4}}
        b = {"operation_counts": {"VecAdd": 4}}
        d = structural_signature_distance(a, b)
        self.assertAlmostEqual(d, _STRUCT_W_OPS, places=6)

    def test_empty_metrics_distance_zero(self):
        self.assertEqual(structural_signature_distance({}, {}), 0.0)


class TestQualityDiverseWeights(unittest.TestCase):
    """Behavioural test for :meth:`ProgramDatabase._quality_diverse_weights`.

    Three Pareto-front programs (``near``, ``middle``, ``far``) sampled
    against a fixed structural anchor. Verify that:

    * α=1 (pure quality) prefers the HV-extreme front members.
    * α=0 (pure diversity) prefers the structural outlier vs the anchor.
    * All blends produce normalised, strictly-positive weights.
    """

    def setUp(self):
        cfg = Config()
        cfg.database.num_islands = 1
        cfg.database.feature_dimensions = ["vectorization_ratio", "rotation_share"]
        cfg.database.feature_bins = 4
        cfg.database.objectives = ["raw_mul_depth", "raw_weighted_cost"]
        # Tight reference point so HV contributions of the three front
        # members are on the same order of magnitude (otherwise the
        # default ref [20, 100000] makes one boundary swamp the others
        # and the test scenario degenerates).
        cfg.database.hypervolume_ref = [20.0, 20.0]
        cfg.database.population_size = 50
        cfg.database.archive_size = 50
        self.db = ProgramDatabase(cfg.database)

        # Anchor — used as the explicit structural reference for the
        # diversity term in the tests below.
        self.anchor = Program(
            id="anchor",
            code="(+ a b)",
            metrics=_metrics(
                ops={"+": 16},
                depth=4.0, rot_share=0.0,
                mul_depth=1.0, weighted_cost=16.0,
                vec_ratio=0.05,
            ),
            metadata={"island": 0},
        )
        self.db.add(self.anchor)

        self.near = Program(
            id="near",
            code="(+ a b)",
            metrics=_metrics(
                ops={"+": 8, "VecAdd": 1},
                depth=4.0, rot_share=0.05,
                mul_depth=2.0, weighted_cost=12.0,
                vec_ratio=0.5,
            ),
            metadata={"island": 0},
        )
        self.middle = Program(
            id="middle",
            code="(VecAdd a b)",
            metrics=_metrics(
                ops={"VecAdd": 6, "+": 1},
                depth=5.0, rot_share=0.05,
                mul_depth=3.0, weighted_cost=10.0,
                vec_ratio=0.5,
            ),
            metadata={"island": 0},
        )
        self.far = Program(
            id="far",
            code="(VecMulRot a b)",
            metrics=_metrics(
                ops={"VecMulRot": 5, "VecAddRot": 2},
                depth=20.0, rot_share=0.05,
                mul_depth=4.0, weighted_cost=8.0,
                vec_ratio=0.5,
            ),
            metadata={"island": 0},
        )
        for p in (self.near, self.middle, self.far):
            self.db.add(p)

        self.candidates = [self.near, self.middle, self.far]
        self.basin = [self.anchor.metrics]

    def test_alpha_one_promotes_quality_extreme(self):
        # All three lie on a single Pareto front, so each has a positive
        # HV contribution. The two HV-extreme members (``near`` with the
        # smallest mul_depth, ``far`` with the smallest weighted_cost)
        # cover wider rectangles than the interior point and therefore
        # dominate quality.
        w = self.db._quality_diverse_weights(
            self.candidates, self.basin, island_idx=0, alpha=1.0,
        )
        self.assertGreater(w[0], w[1])  # near (boundary) > middle
        self.assertGreater(w[2], w[1])  # far (boundary)  > middle

    def test_alpha_zero_promotes_structural_outlier(self):
        # Pure quality vs pure diversity. The anchor's op signature is
        # ``{+: 16}``; ``far`` has an orthogonal signature and a much
        # larger depth → it carries the largest structural distance to
        # the basin anchor. Explore mode must rank by structural
        # distance, not by Pareto quality.
        #
        # Under the symmetric β scaling (β_d = β_d_base * (1 - α)),
        # explore mode's diversity softmax is intentionally less sharp
        # than the previous fixed-sharpness regime — so we no longer
        # require ``w_explore[2] > w_exploit[2]`` (both regimes can
        # rank ``far`` highest, just for different reasons). What the
        # test verifies instead is the *structure* of the explore
        # ranking: it must follow structural distance from the anchor
        # (far > middle > near), whereas exploit ranks by Pareto-HV
        # contribution (which puts ``middle`` last because it sits
        # interior to the front).
        w_exploit = self.db._quality_diverse_weights(
            self.candidates, self.basin, island_idx=0, alpha=1.0,
        )
        w_explore = self.db._quality_diverse_weights(
            self.candidates, self.basin, island_idx=0, alpha=0.0,
        )
        # ``far`` is modal under explore.
        self.assertEqual(w_explore.index(max(w_explore)), 2)
        # Explore ranking matches structural-distance order:
        # far > middle > near.
        self.assertGreater(
            w_explore[2], w_explore[1],
            f"explore: far should outrank middle: {w_explore}",
        )
        self.assertGreater(
            w_explore[1], w_explore[0],
            f"explore: middle should outrank near: {w_explore}",
        )
        # Exploit ranking is driven by quality, not diversity, so the
        # explore and exploit rankings should disagree on the runner-up
        # (interior ``middle`` ranks below both boundary points under
        # exploit, but above ``near`` under explore). This is the
        # signal that the two regimes are using different criteria.
        self.assertNotEqual(
            sorted(range(3), key=lambda i: w_explore[i]),
            sorted(range(3), key=lambda i: w_exploit[i]),
            f"explore and exploit produced identical orderings: "
            f"explore={w_explore}, exploit={w_exploit}",
        )

    def test_blend_weights_normalised(self):
        for a in (0.0, 0.25, 0.5, 0.75, 1.0):
            w = self.db._quality_diverse_weights(
                self.candidates, self.basin, island_idx=0, alpha=a,
            )
            self.assertAlmostEqual(sum(w), 1.0, places=6, msg=f"alpha={a}")
            self.assertTrue(all(x > 0 for x in w), f"alpha={a}: {w}")

    def test_single_candidate_is_deterministic(self):
        w = self.db._quality_diverse_weights(
            [self.near], self.basin, island_idx=0, alpha=0.5,
        )
        self.assertEqual(w, [1.0])

    def test_empty_basin_collapses_to_quality(self):
        # No structural anchors → diversity contribution is constant
        # across candidates, so the blend reduces to a quality-only
        # ranking even at α=0.5. Boundary members still beat middle.
        w = self.db._quality_diverse_weights(
            self.candidates, [], island_idx=0, alpha=0.5,
        )
        self.assertAlmostEqual(sum(w), 1.0, places=6)
        self.assertGreater(w[0], w[1])
        self.assertGreater(w[2], w[1])


if __name__ == "__main__":
    unittest.main()
