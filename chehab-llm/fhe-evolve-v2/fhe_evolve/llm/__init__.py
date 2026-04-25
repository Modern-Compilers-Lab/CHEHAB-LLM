"""LLM module initialization for FHE-Evolve.

This sub-package abstracts the LLM that performs the actual program
mutations. The evolutionary controller does not talk to OpenAI / Anthropic
APIs directly — it asks an :class:`LLMInterface` for completions, which
underneath may be a single concrete provider (e.g. :class:`OpenAILLM`) or
a weighted :class:`LLMEnsemble` that load-balances across several models.

Where it fits in the algorithm:
    The mutation step. After the controller has sampled a parent program
    and built a prompt (see ``fhe_evolve.prompt``), it calls
    ``LLMInterface.generate(...)`` to get a child program. The returned
    text is then parsed, validated, and evaluated. LLM choice, weights,
    and reasoning-effort settings come from ``Config.llm``.

Talks to:
    - ``fhe_evolve.llm.base``: abstract :class:`LLMInterface`.
    - ``fhe_evolve.llm.openai``: OpenAI-compatible HTTP client.
    - ``fhe_evolve.llm.ensemble``: weighted multi-model wrapper.
    - (sibling) ``fhe_evolve.llm.mutation_tools``: structured-edit helper
      utilities (not re-exported from here; imported directly where
      needed).

Called by:
    - ``fhe_evolve.controller``: builds the LLM stack at startup.
    - ``fhe_evolve.config``: ``LLMModelConfig.rebuild_models`` constructs
      provider instances based on user config.
    - ``fhe_evolve.process_parallel``: workers re-create the LLM stack
      inside each child process.
"""

# Abstract interface every concrete LLM client must implement.
from fhe_evolve.llm.base import LLMInterface
# Weighted multi-model wrapper — picks one underlying provider per call
# according to per-model weights (used to mix exploration vs. exploitation
# models, or fallback chains across providers).
from fhe_evolve.llm.ensemble import LLMEnsemble
# OpenAI-compatible HTTP client. Works with vanilla OpenAI as well as
# any provider that exposes the OpenAI Chat Completions schema (e.g.
# vLLM, Together, local proxies).
from fhe_evolve.llm.openai import OpenAILLM

# Public LLM façade. Concrete client classes are exported so users / tests
# can construct them explicitly; everything else is internal plumbing.
__all__ = ["LLMInterface", "OpenAILLM", "LLMEnsemble"]
