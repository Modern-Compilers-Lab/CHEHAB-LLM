"""Verification and semantics tooling for Chehab VecLang expressions.

This sub-package is the back-end-agnostic VecLang toolbox: it parses
S-expression VecLang programs, computes static cost metrics
(multiplicative depth, rotation count, weighted FHE cost), enforces type
correctness, checks semantic equivalence, drives the CHEHAB compiler /
HE-runtime via the :mod:`veclang_runner`, and produces replay proofs.

Where it fits in the algorithm:
    The "trusted base layer" beneath the evaluator. Every candidate
    program from the LLM is funnelled through these modules in the
    following order (see ``evaluate_veclang.py``):

      parser       -> AST                 (syntax)
      semantics    -> validate_chehab     (types)
      metrics      -> proxy cost / depth  (cheap fitness proxy)
      normal_form  -> polynomial encoding (symbolic equivalence)
      semantics    -> evaluate_expr       (random-test equivalence)
      veclang_runner -> CHEHAB compile + run (HE runtime + noise budget)

Modules in this package (not re-exported here; imported directly by
callers):
    ast           -- ``Expr`` AST node + ``to_sexpr`` printer.
    parser        -- ``parse_sexpr`` and ``ParseError``.
    semantics     -- type validation, free-var collection, env-based
                     interpreter, random-assignment generator.
    metrics       -- depth / rotation / weighted-cost computation +
                     MAP-Elites descriptors (vectorization_ratio,
                     rotation_share).
    normal_form   -- polynomial-form encoding for symbolic equivalence
                     checks (with ``SymbolicLimits`` to bound work).
    contracts     -- shared protocol / dataclass definitions.
    proof_artifacts -- structured artefacts attached to verification.
    replay_proof  -- generates a deterministic replay/proof bundle.
    smt           -- SMT-backed equivalence (Z3) for hard cases.
    verify        -- top-level orchestration of the proof pipeline.
    veclang_runner -- subprocess driver for the CHEHAB compiler and HE
                      runtime; produces execution_time / noise_budget.

Talks to:
    - The CHEHAB workspace and its build directory (env vars
      ``CHEHAB_WORKSPACE_ROOT`` / ``CHEHAB_BUILD_DIR``) via
      ``veclang_runner``.

Called by:
    - ``evaluate_veclang.py``: the canonical evaluator script.
    - ``fhe_evolve.reflection`` / ``fhe_evolve.llm.mutation_tools``:
      parse / re-validate LLM outputs.
    - Many tests under ``tests/`` and the bundled audit harnesses.
"""
