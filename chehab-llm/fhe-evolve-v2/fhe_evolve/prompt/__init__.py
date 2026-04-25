"""Prompt module initialization for FHE-Evolve.

Owns the construction of every LLM prompt the controller dispatches.
Prompts are built from on-disk Jinja-style templates plus dynamic
"slots" (top program, inspirations, fragments, mode context, fitness
reflection, ...). The :class:`PromptSampler` is the orchestrator that
picks parents, picks inspirations, fills slots, and renders the final
prompt; :class:`TemplateManager` is the file-backed template loader.

Where it fits in the algorithm:
    Pre-mutation step. Once the database has chosen which island/cell to
    mutate from, the sampler:
      1. Selects the "top" parent program for that island.
      2. Picks structural / Pareto-neighbour inspirations.
      3. Optionally injects matched memory patterns and a fitness
         reflection summary.
      4. Renders the chosen template (full-rewrite, diff, crossover,
         exploration, exploitation, random, ...) into a chat-style
         prompt for the LLM.

Talks to:
    - ``fhe_evolve.prompt.sampler``: the live ``PromptSampler``.
    - ``fhe_evolve.prompt.templates``: file/template registry.
    - ``fhe_evolve.prompts/`` (data dir): on-disk text templates and
      ``fragments.json`` libraries.

Called by:
    - ``fhe_evolve.controller``: instantiates ``PromptSampler``.
    - ``fhe_evolve.process_parallel``: workers hold their own
      ``PromptSampler`` instance.
    - ``tests/test_prompt_sampler*.py`` and friends.
"""

# ``PromptSampler`` — the high-level prompt builder used by the
# controller / parallel workers.
from fhe_evolve.prompt.sampler import PromptSampler
# ``TemplateManager`` — loads and caches the Jinja-style text templates
# bundled under ``fhe_evolve/prompts/``.
from fhe_evolve.prompt.templates import TemplateManager

# Public surface. Sampler internals (slot helpers, fragment loaders) live
# inside ``sampler.py`` and are not re-exported.
__all__ = ["PromptSampler", "TemplateManager"]
