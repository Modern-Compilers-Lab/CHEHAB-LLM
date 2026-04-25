"""FHE-Evolve: Evolutionary optimization for FHE veclang expressions.

Top-level package entry point. FHE-Evolve is an LLM-driven evolutionary
compiler that mutates VecLang programs (a vector DSL targeting Fully
Homomorphic Encryption back-ends such as CHEHAB), scores each child on
FHE-relevant cost metrics (multiplicative depth, rotation count,
ciphertext-ciphertext op cost), and reinserts survivors into a population
database that uses island-based MAP-Elites with a Pareto-MOQD admission
policy.

Where it fits in the algorithm:
    This module is the public façade. End users do not reach for the
    sub-modules directly — they import :class:`Config` (the YAML-backed
    configuration object) and :class:`FHEEvolve` (the orchestrator
    controller) from here. The CLI (``fhe_evolve.cli``) and the high-level
    library API (``fhe_evolve.api``) both build on top of these two
    symbols.

Talks to:
    - ``fhe_evolve._version``: source of ``__version__``.
    - ``fhe_evolve.config``: ``Config`` dataclass and YAML loader.
    - ``fhe_evolve.controller``: ``FHEEvolve`` evolution orchestrator.

Public symbols (re-exported in ``__all__``):
    Config: typed configuration object, normally loaded from YAML.
    FHEEvolve: evolution controller; see ``controller.py``.
    __version__: package version string.
"""

# Re-export the package version so users can query it as
# ``fhe_evolve.__version__`` without touching the private module.
from fhe_evolve._version import __version__
# ``Config`` is the user-facing knobs object — loaded once at startup and
# threaded through every sub-component (database, sampler, evaluator, ...).
from fhe_evolve.config import Config
# ``FHEEvolve`` is the controller that actually runs the evolution loop.
# Importing it here lets users write ``from fhe_evolve import FHEEvolve``.
from fhe_evolve.controller import FHEEvolve

# ``__all__`` documents what is considered the public surface of this
# package. Anything else under ``fhe_evolve.*`` is internal and may move.
__all__ = [
    "Config",
    "FHEEvolve",
    "__version__",
]
