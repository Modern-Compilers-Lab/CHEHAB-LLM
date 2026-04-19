"""Add the GRPO training package to ``sys.path`` so we can import it as-is.

The inference code lives in ``chehab-llm/sft-grpo/training/grpo/`` and is not
installable as a distribution (it's a research folder). To reuse it without
copying code we add ``chehab-llm/sft-grpo`` to ``sys.path`` at import time so
``from training.grpo import ...`` resolves.

Importing this module has side effects. Do it once, at the top of the engine.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _resolve_repo_root() -> Path:
    """Best-effort discovery of the repo root.

    Order of preference:
      1. ``CHEHAB_ROOT`` env var (set by the SLURM launcher)
      2. Walk up from this file until we see ``chehab-llm/`` + ``web/``
    """
    env_root = os.environ.get("CHEHAB_ROOT")
    if env_root:
        root = Path(env_root).resolve()
        if (root / "chehab-llm").is_dir():
            return root

    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "chehab-llm").is_dir() and (parent / "web").is_dir():
            return parent

    raise RuntimeError(
        "Could not locate the Chehab repo root. Set CHEHAB_ROOT to the "
        "directory containing chehab-llm/ and web/."
    )


REPO_ROOT: Path = _resolve_repo_root()
GRPO_PKG_ROOT: Path = REPO_ROOT / "chehab-llm" / "sft-grpo"
GRPO_MODULE_DIR: Path = GRPO_PKG_ROOT / "training" / "grpo"

if not GRPO_MODULE_DIR.is_dir():
    raise RuntimeError(
        f"Expected GRPO training package at {GRPO_MODULE_DIR}, but it does not exist."
    )

# Insert at front so the local ``training`` package shadows any stale installs.
for path in (str(GRPO_PKG_ROOT),):
    if path not in sys.path:
        sys.path.insert(0, path)
