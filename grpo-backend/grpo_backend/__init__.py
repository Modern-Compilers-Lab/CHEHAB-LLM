"""FastAPI serving layer for the GRPO FHE-optimization model.

Reuses the training-time inference code in
``chehab-llm/sft-grpo/training/grpo/test_grpo_opt_loop.py`` so that:

- prompt templates (INDEX / non-indexed, with/without CoT)
- tokenizer setup (chat_template fallback, padding side, pad_token_id)
- 4-bit quantisation / dtype / device_map
- the rewrite environment + cost model

behave identically to what the checkpoint was trained against. The single
source of truth for all of the above is the ``training.grpo`` package; this
backend only adds a process-long model handle, request batching, and HTTP
plumbing on top.
"""

__version__ = "0.1.0"
