import subprocess
import sys
import unittest
from pathlib import Path

from training.grpo.pipeline.constrained_advantage import (
    ConstrainedAdvantageConfig,
    build_constrained_reward_fn_and_callback,
)


ROOT = Path(__file__).resolve().parents[3]
GRPO_ROOT = ROOT / "training" / "grpo"


class TestPipelineImports(unittest.TestCase):
    def _run_import(self, code: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-c", code],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
        )

    def test_package_import_mode(self):
        result = self._run_import(
            "import importlib; "
            "mod = importlib.import_module('training.grpo.pipeline.constrained_advantage'); "
            "print(mod.ConstrainedAdvantageConfig.__name__)"
        )
        self.assertEqual(
            result.returncode,
            0,
            msg=f"stderr:\n{result.stderr}\nstdout:\n{result.stdout}",
        )
        self.assertIn("ConstrainedAdvantageConfig", result.stdout)

    def test_script_style_import_mode(self):
        result = self._run_import(
            "import importlib, sys; "
            f"sys.path.insert(0, {str(GRPO_ROOT)!r}); "
            "mod = importlib.import_module('pipeline.constrained_advantage'); "
            "print(mod.ConstrainedAdvantageConfig.__name__)"
        )
        self.assertEqual(
            result.returncode,
            0,
            msg=f"stderr:\n{result.stderr}\nstdout:\n{result.stdout}",
        )
        self.assertIn("ConstrainedAdvantageConfig", result.stdout)

    def test_callback_exposes_trainer_lifecycle_hooks(self):
        _, callback = build_constrained_reward_fn_and_callback(
            ConstrainedAdvantageConfig(group_size=2)
        )
        control = object()
        self.assertTrue(callable(getattr(callback, "on_init_end")))
        self.assertIs(callback.on_init_end(None, None, control), control)
        self.assertTrue(callable(getattr(callback, "on_train_begin")))
        self.assertIs(callback.on_train_begin(None, None, control), control)


if __name__ == "__main__":
    unittest.main()
