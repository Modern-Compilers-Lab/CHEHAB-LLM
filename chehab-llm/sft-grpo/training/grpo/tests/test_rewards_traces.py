import json
import unittest
from pathlib import Path

from training.grpo import environment
from training.grpo import rewards


ROOT = Path(__file__).resolve().parents[3]
TRACE_PATH = ROOT / "egraphs" / "benchmarks_traces.json"
CHUNK_SIZE = 1024 * 1024


def _first_entry(path: Path):
    decoder = json.JSONDecoder()
    buf = ""
    with path.open() as handle:
        while True:
            ch = handle.read(1)
            if not ch:
                return None
            if ch.isspace():
                continue
            if ch == "[":
                break
            raise ValueError("Expected JSON array in benchmarks_traces.json")

        while True:
            chunk = handle.read(CHUNK_SIZE)
            if not chunk and not buf:
                return None
            buf += chunk
            try:
                obj, _ = decoder.raw_decode(buf.lstrip())
                return obj
            except json.JSONDecodeError:
                if not chunk:
                    return None


class TestRewardsFromTraces(unittest.TestCase):
    def test_reward_matches_trace_step(self):
        self.assertTrue(TRACE_PATH.exists(), f"Missing trace file: {TRACE_PATH}")
        example = _first_entry(TRACE_PATH)
        self.assertIsNotNone(example, "Failed to load first trace entry")

        trace = example.get("trace") or []
        self.assertTrue(trace, "Trace list is empty")

        step = trace[0]
        before = step.get("whole_before_ids")
        after_expected = step.get("whole_after_ids")
        rule = step.get("rule")
        target_id = step.get("target_id")
        direction = str(step.get("type", "forward")).lower()

        self.assertTrue(before and after_expected, "Missing before/after expressions")
        self.assertIsNotNone(rule, "Missing rule in trace step")
        self.assertIsNotNone(target_id, "Missing target_id in trace step")
        self.assertEqual(direction, "forward")

        state = environment.parse_state(before)
        self.assertIsNotNone(state, "Failed to parse before expression")

        action = environment.RewriteAction(rule=rule, target_id=int(target_id), direction=direction)
        new_root, applied = environment.apply_action(state, action)
        self.assertTrue(applied, "Failed to apply trace action")

        expected_state = environment.parse_state(after_expected)
        self.assertIsNotNone(expected_state, "Failed to parse expected after expression")

        weights = rewards.RewardWeights()
        before_cost = environment.compute_cost(state.root, weights.cost_weights)
        after_cost = environment.compute_cost(new_root, weights.cost_weights)
        improvement = max(0.0, (before_cost - after_cost) / max(1.0, before_cost))
        expected_reward = weights.valid_json + weights.applicable
        if improvement > 0:
            expected_reward += weights.improvement * min(1.0, improvement)

        completion = (
            "```json\n"
            f"{{\"rule\": \"{rule}\", \"target_id\": {int(target_id)}, \"direction\": \"forward\"}}\n"
            "```"
        )
        rewards_list = rewards.compute_rewards([completion], before, weights)
        self.assertEqual(len(rewards_list), 1)
        self.assertAlmostEqual(rewards_list[0], expected_reward, places=6)


if __name__ == "__main__":
    unittest.main()
