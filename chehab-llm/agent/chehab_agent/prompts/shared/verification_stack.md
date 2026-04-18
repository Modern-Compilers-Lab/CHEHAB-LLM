# Verification stack

Every VecLang candidate that reaches runtime measurement MUST have passed
all layers below. Candidates that fail any layer are recorded as
`rejected` and never executed.

| Layer | Catches | Typical cost | Verdict kind |
| --- | --- | --- | --- |
| Local parse (`chehab_agent.veclang.parser`) | unknown head, bad arity, non-literal rotation amount | microseconds | structural |
| `chehab.veclang_parse_check` (MCP) | drift from the Rust grammar in `egraphs/src/veclang.rs` | ~1 ms | structural |
| Random testing (`chehab_agent.veclang.random_testing`) | coarse inequivalence on concrete integer inputs | <10 ms for 32 trials | disproof-only (counterexample on failure) |
| SMT over Z (`chehab_agent.veclang.smt`, Z3) | subtle inequivalence, proves equivalence | <100 ms for typical trees | **proof of equivalence** on unsat; counterexample on sat |
| Objective metrics (`chehab_agent.veclang.objective`) | static cost / depth of surviving candidates | microseconds | informational |

## How to use the verdicts

- `parse_ok = False` -> the rewrite is garbage, do not measure it.
- `random_ok = False` -> the rewrite is **not equivalent**. The returned
  `first_disagreement` is a concrete counterexample.
- `smt_ok = True` -> equivalence is **proved** over integer slot vectors
  in Z (strictly stronger than BFV's Z/q semantics for *equivalence*
  claims).
- `smt_ok = False` -> SMT found an input where the two differ, even if
  random testing missed it. Reject.
- `smt_ok = None` -> Z3 was unavailable or timed out. Treat as "no SMT
  evidence", not as a pass. Random-only verification is acceptable for
  downstream measurement but should be flagged.

## Self-repair

When the proposer receives a rejected candidate back with a verdict, it
is expected to emit a corrected rewrite that:

- fixes the exact issue named in the verdict, and
- still targets at least one objective improvement, and
- keeps every input symbol from the baseline unchanged.

Returning the same rejected expression is never acceptable.
