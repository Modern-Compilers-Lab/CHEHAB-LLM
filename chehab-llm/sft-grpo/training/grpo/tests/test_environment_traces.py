import json
import os
import unittest
from pathlib import Path

from training.grpo import environment


ROOT = Path(__file__).resolve().parents[3]
TRACE_PATH = ROOT / "egraphs" / "benchmarks_traces.json"
_examples_env = os.getenv("GRPO_TRACE_TEST_EXAMPLES", "2").strip().lower()
MAX_EXAMPLES = None if _examples_env in {"all", "full"} else int(_examples_env)
MAX_STEPS = int(os.getenv("GRPO_TRACE_TEST_STEPS", "5"))
CHUNK_SIZE = 1024 * 1024


def _strip_ids(node: environment.ExprNode):
    return (node.op, tuple(_strip_ids(child) for child in node.children))


def _iter_benchmark_entries(path: Path, max_items):
    decoder = json.JSONDecoder()
    buf = ""
    with path.open() as handle:
        while True:
            ch = handle.read(1)
            if not ch:
                return
            if ch.isspace():
                continue
            if ch == "[":
                break
            raise ValueError("Expected JSON array in benchmarks_traces.json")

        while True:
            chunk = handle.read(CHUNK_SIZE)
            if not chunk and not buf:
                return
            buf += chunk

            while True:
                stripped = buf.lstrip()
                if not stripped:
                    break
                if stripped[0] == "]":
                    return
                if stripped[0] == ",":
                    buf = stripped[1:]
                    continue
                try:
                    obj, idx = decoder.raw_decode(stripped)
                except json.JSONDecodeError:
                    break

                yield obj
                if max_items is not None:
                    max_items -= 1
                    if max_items <= 0:
                        return

                consumed = len(buf) - len(stripped) + idx
                buf = buf[consumed:]


class TestEnvironmentTraceReplay(unittest.TestCase):
    def test_trace_steps_apply(self):
        self.assertTrue(TRACE_PATH.exists(), f"Missing trace file: {TRACE_PATH}")
        if MAX_EXAMPLES is not None:
            self.assertGreater(MAX_EXAMPLES, 0)
        self.assertGreater(MAX_STEPS, 0)

        checked_examples = 0
        skipped_empty = 0
        for example in _iter_benchmark_entries(TRACE_PATH, MAX_EXAMPLES):
            trace = example.get("trace") or []
            if not trace:
                skipped_empty += 1
                continue

            checked_steps = 0
            for step in trace:
                if str(step.get("type", "forward")).lower() != "forward":
                    continue

                before = step.get("whole_before_ids")
                after_expected = step.get("whole_after_ids")
                rule = step.get("rule")
                target_id = step.get("target_id")
                if not (before and after_expected and rule is not None and target_id is not None):
                    continue

                state = environment.parse_state(before)
                self.assertIsNotNone(state, "Failed to parse before expression")
                action = environment.RewriteAction(
                    rule=rule,
                    target_id=target_id,
                    direction=str(step.get("type", "forward")),
                )
                new_root, applied = environment.apply_action(state, action)
                self.assertTrue(
                    applied,
                    msg=(
                        f"Failed to apply rule {rule} at target {target_id} "
                        f"(example {checked_examples})"
                    ),
                )

                expected_state = environment.parse_state(after_expected)
                self.assertIsNotNone(expected_state, "Failed to parse expected expression")
                self.assertEqual(_strip_ids(new_root), _strip_ids(expected_state.root))

                checked_steps += 1
                if checked_steps >= MAX_STEPS:
                    break

            self.assertGreater(checked_steps, 0, "No forward steps validated")
            checked_examples += 1

        self.assertGreater(
            checked_examples,
            0,
            f"No examples validated from trace file (skipped_empty={skipped_empty})",
        )


if __name__ == "__main__":
    unittest.main()
