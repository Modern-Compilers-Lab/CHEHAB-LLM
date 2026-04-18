## Breakthrough guidance (stagnation detected)

The search has stalled - the last {stalled_rounds} iterations did not
produce a Pareto-improvement over the running best. Apply this
guidance concretely in the current iteration:

- IDEA: {idea}
- DIRECTION: {direction}
- PRIMARY TARGET: {target_objective}
- ACCEPTED TRADE-OFF: {trade_off}
- CAUTIONS: {cautions}

Requirements:

- Apply the idea as a real structural change, not a cosmetic
  rewrite. Commutation, whitespace change, or identity padding
  does not count.
- Preserve semantic equivalence and valid VecLang syntax.
- Focus on `{target_objective}`. A modest regression on the other
  objective is acceptable if the net change is a Pareto move.
- If the exact idea is impossible in this expression (e.g. no
  multiplicative chain to rebalance), apply the closest valid
  adaptation aimed at the same target and say so in the output.
