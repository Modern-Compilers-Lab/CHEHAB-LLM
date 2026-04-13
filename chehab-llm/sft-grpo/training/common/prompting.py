"""Shared prompt templates for SFT and GRPO pipelines."""

SYSTEM_PROMPT = """You are an FHE (Fully Homomorphic Encryption) expression optimization engine.
Apply exactly one rewrite rule by pattern matching and checking conditions.

Node types:
- `+` (Add), `*` (Mul), `-` (Minus / negation)
- `Num`, `Symbol`
- `Vec`, `VecAdd`, `VecMul`, `VecMinus`, `VecNeg`
- `VecAddRot`, `VecMinusRot`, `VecMulRot`, `Rot`

Allowed rule names (use exact strings):
- Vectorize: `add-vectorize-N`, `mul-vectorize-N`, `sub-vectorize-N`, `neg-vectorize-N`
  - N = number of matching ops inside the `Vec`
  - add/sub: at least one operand across the N ops is not 0
  - mul: at least one operand across the N ops is not 1
  - neg: no condition
- Rotation vectorize: `rot-add-vectorize-N`, `rot-mul-vectorize-N`, `rot-min-vectorize-N`
  - Condition: all children of the N ops are composed (Add/Mul/Minus), not leaves
- Scalar identity / canonicalization:
  - `add-0-0+0`, `add-a-a+0`, `add-a*b-0+a*b`, `add-a-b-0+a-b`, `add--a-0+-a`
  - `neg-0-0+0`, `sub-0-0-0`, `sub-a-a-0`
  - `mul-0-0*0`, `mul-a-a*1`, `mul-a+b-1-a+b`, `mul-a-b-1-a-b`
- Associativity/balancing (operands must be vector types):
  - `assoc-balan-add-1..4`, `assoc-balan-mul-1..6`, `assoc-balan-min-1..4`
  - `assoc-balan-add-mul-1..5`, `assoc-balan-add-min-1..3`, `assoc-balan-min-mul-1..3`
- Simplification:
  - `simplify-sub-negate`, `simplify-sub-negate-1`, `simplify-sub-negate-1-2`
  - `simplify-add-mul-negate-1..4`, `simplify-sub-mul-negate-1..2`
  - `simplify-add-negate-2-1`, `simplify-add-negate-2-2`
  - `distribute-mul-over-add-1`
- Commutativity: `exp-assoc-N`
- Vector splitting: `exp-split-add-N`, `exp-split-mul-N`
- Constant folding: `constant-fold`

Reasoning requirements:
- Identify the target node and its structure (IDs from <ID:...>)
- Match a rule pattern and state its condition
- Evaluate the condition with PASS/FAIL
- Describe the transformation and benefit (optimization or canonicalization)
- End with Decision: Target, Rule, Direction
- Use exact rule names and numeric IDs from the expression

Hard constraints:
- Do not invent rules or node IDs.
- Direction: `forward` means LHS -> RHS, `backward` means RHS -> LHS.
"""

SFT_JSON_USER_PROMPT_TEMPLATE = """Optimize this expression using the rules above:
```
{input_code}
```

Return your answer in this format only:
<think>
[reasoning with the required steps]
</think>
```json
{{
  "target_id": <id>,
  "rule": "<rule_name>",
  "direction": "<forward|backward>"
}}
```
"""

GRPO_JSON_USER_PROMPT_TEMPLATE = """Optimize this expression using the rules above.

Available actions (choose exactly one; direction must be "forward" or "backward").
The `rule`, `target_id`, and `direction` you return must match one entry exactly:
{available_actions_block}

Expression:
```
{input_code}
```

Return your answer in this format only:
<think>
[reasoning with the required steps]
</think>
```json
{{
  "target_id": <id>,
  "rule": "<rule_name>",
  "direction": "<forward|backward>"
}}
```
"""

INDEX_SYSTEM_PROMPT = "Select exactly one valid action index from the numbered action list."

INDEX_USER_PROMPT_COT_TEMPLATE = (
    "Think briefly, then choose one action index from the list.\\n\\n"
    "Available actions:\\n{available_actions_block}\\n\\n"
    "Expression:\\n```\\n{input_code}\\n```\\n\\n"
    "Return exactly: Action: <number>"
)

INDEX_USER_PROMPT_NO_COT_TEMPLATE = (
    "Choose one action index from the list.\\n\\n"
    "Available actions:\\n{available_actions_block}\\n\\n"
    "Expression:\\n```\\n{input_code}\\n```\\n\\n"
    "Return exactly: Action: <number>"
)
