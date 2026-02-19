# FHE Optimizer Verification Layer

This document describes the current verification layer implementation in
`agentic-approach/.codex/skills/fhe-optimizer/tools/`, including architecture,
contracts, proving paths, artifact generation, replay, and known limitations.

## 1. Purpose and Scope

The verifier checks observational equivalence between two VecLang expressions:

- `actual` (baseline)
- `optimized` (candidate rewrite)

The core design is contract-based equivalence:

- equality is not hardcoded to strict shape/lane identity
- each side is mapped through an explicit adapter contract
- scalar-to-vector and layout-changing rewrites are supported

## 2. Module Map

- `tools/contracts.py`
  - adapters and contracts
  - dynamic broadcast width resolution
  - adapter application over concrete and symbolic domains

- `tools/normal_form.py`
  - exact symbolic polynomial encoding for supported VecLang fragment
  - canonical lane-wise polynomial equality
  - complexity guards for blowup control

- `tools/smt.py`
  - Z3 encoding and contract-aware SMT checking
  - optional cross-solver corroboration via exported SMT-LIB query
  - statuses: `proved | disproved | inconclusive | invalid`

- `tools/verify.py`
  - orchestrates random checks, symbolic proof, SMT fallback
  - emits persistent proof artifacts when requested

- `tools/proof_artifacts.py`
  - writes manifest/certificates/query artifacts
  - records tool versions and deterministic hashes

- `tools/replay_proof.py`
  - replay utility for independently re-checking saved manifests

## 3. Contract Model

### 3.1 OutputAdapter kinds

Defined in `tools/contracts.py`:

- `identity`
- `lane`
- `broadcast`
- `sum` (weighted reduction)
- `permute` (layout normalization)

### 3.2 EquivalenceContract

`EquivalenceContract(left=..., right=..., name=...)` defines the observable
comparison relation. `resolve(left_width, right_width)`:

- validates adapter preconditions
- infers unspecified broadcast width when possible
- ensures equal output width after adapters

### 3.3 Built-in contracts

- `strict_contract()`
  - identity/identity
  - full lane-wise equality with matching width

- `lane_contract(i)`
  - lane(i)/lane(i)
  - use only when API semantics truly observe one lane

- `singleton_broadcast_contract("left" | "right")`
  - singleton/scalar to vector broadcast semantics

## 4. Verification Pipeline

Implemented in `verify_equivalence(...)` (`tools/verify.py`).

1. Parse expressions if input is text.
2. Type-check and resolve contract.
3. Run randomized concrete checks under the contract.
4. Attempt exact symbolic proof.
5. On symbolic skip/failure-to-decide, run SMT fallback.
6. Optionally emit proof artifacts (`proof_output_dir`).
7. Return `VerifyResult`.

### 4.1 Status semantics

- `proved`: definitive proof (symbolic equality or SMT UNSAT)
- `disproved`: concrete witness/counterexample found
- `inconclusive`: no proof nor disproof (for example SMT `unknown` or solver disagreement)
- `invalid`: parse/type/contract/encoding/configuration error

## 5. Symbolic Exact Path

`tools/normal_form.py` encodes each lane as canonical multivariate polynomial over `Z`.

Supported operators:

- scalar: `+`, `-`, `*`
- vector: `Vec`, `VecAdd`, `VecMinus`, `VecMul`, `VecNeg`
- rotation/fused rotation: `<<`, `VecAddRot`, `VecMinusRot`, `VecMulRot`

Limits:

- `SymbolicLimits.max_terms_per_poly` (default `50000`)
- `SymbolicLimits.max_total_terms` (default `400000`)

Exceeding limits triggers `SymbolicComplexityError` and SMT fallback.

## 6. SMT Path and Corroboration

`tools/smt.py` builds the negated contract-equivalence query:

- encode both sides
- apply resolved adapters
- assert lane mismatch exists
- check satisfiability

Interpretation:

- `unsat` -> `proved`
- `sat` -> `disproved` + model counterexample
- `unknown` -> `inconclusive`

Corroboration:

- optional secondary solvers consume exported `query.smt2`
- default corroborator list is `("cvc5",)`
- if a corroborator returns a contradictory definitive result (`sat` vs `unsat`),
  final SMT status is downgraded to `inconclusive`

## 7. Scalar->Vector Equivalence Handling

Lane-0 projection is insufficient for most FHE reductions. For singleton-to-wide
vector equivalence, use singleton broadcast contracts.

Example intent:

- `actual`: width-1 reduction
- `optimized`: width-N SIMD vector with replicated reduction value

Correct contract:

- `singleton_broadcast_contract("left")`

This enforces all lanes, not only lane 0.

## 8. Public API Summary

### 8.1 High-level verification

- `verify_equivalence(expr_a, expr_b, contract=None, trials=50, seed=0, smt_timeout_ms=5000, symbolic_limits=..., smt_corroborate_with=("cvc5",), proof_output_dir=None) -> VerifyResult`

`VerifyResult` fields:

- `status`
- `message`
- `counterexample` (optional)
- `smt_result` (optional)
- `proof_artifact_dir` (optional)
- `proof_manifest_path` (optional)
- `.ok` convenience property

### 8.2 SMT-only check

- `check_equivalence(expr_a, expr_b, contract=None, timeout_ms=5000, corroborate_with=("cvc5",)) -> SmtResult`

`SmtResult` fields:

- `status`
- `message`
- `counterexample` (optional)
- `reason_unknown` (optional)
- `smt2_query` (optional)
- `corroboration` (optional list of external solver outcomes)
- `backend`
- `.equivalent` convenience property

## 9. Proof Artifacts and Replay

When `proof_output_dir` is set, verifier emits one run directory with:

- `manifest.json`
  - expressions + hashes
  - contract metadata
  - config and tool versions
  - stage logs (`random`, `symbolic`, `smt`)
  - final status/message

- `symbolic_certificate.json` (if symbolic path ran)
- `query.smt2` (if SMT path ran)
- `counterexample.json` (if disproved)

Replay utility:

- `python -m tools.replay_proof <path/to/manifest.json>`

Replay validates:

- stored expression hashes
- re-run verifier status match
- optional external solver replay from saved SMT-LIB query

## 10. Double-Check Audit (Current Implementation)

### 10.1 What was validated

- Test suites:
  - `uv run python -m pytest tests`
  - Result: `18 passed`

- Additional manual checks:
  - strict scalar-vs-vector mismatch -> `invalid`
  - singleton broadcast scalar->vector -> `proved`
  - custom `permute` contract -> `proved`
  - custom `sum` contract -> `proved`
  - manifest replay -> `status_match=True`

### 10.2 Robustness changes applied

- deterministic variable ordering in random checks (`tools/verify.py`)
- deterministic variable ordering in assignment helper (`tools/semantics.py`)
- contract coverage expanded (`sum`, `permute`)
- proof artifacts and replay tests added (`tests/test_proof_artifacts.py`)
- solver disagreement handling added in SMT corroboration logic

### 10.3 Remaining limitations

- arithmetic semantics are over `Z`, not full BFV plaintext ring semantics
- nonlinear arithmetic fallback can still return `unknown`
- corroboration strength depends on locally available external solver binaries

## 11. Recommended Usage Policy

- default to `strict_contract()` when layout/shape must match
- use `singleton_broadcast_contract(...)` for singleton-to-vector reductions
- use `permute` and `sum` contracts for explicit layout/reduction observations
- treat `inconclusive` as non-proof
- enable `proof_output_dir` for experiment/paper runs

## 12. Minimal Usage Examples

```python
from tools.contracts import EquivalenceContract, OutputAdapter, strict_contract, singleton_broadcast_contract
from tools.verify import verify_equivalence

# strict
res = verify_equivalence("(Vec a b)", "(Vec a b)", contract=strict_contract())

# singleton/scalar -> vector broadcast
res = verify_equivalence(
    "(+ a b)",
    "(Vec (+ a b) (+ a b) (+ a b))",
    contract=singleton_broadcast_contract("left"),
)

# layout-normalized equivalence
perm_contract = EquivalenceContract(
    left=OutputAdapter("identity"),
    right=OutputAdapter("permute", perm=(3, 0, 1, 2)),
    name="undo_left_rotate_1",
)
res = verify_equivalence("(Vec a b c d)", "(<< (Vec a b c d) 1)", contract=perm_contract)

# publishable artifact package
res = verify_equivalence(
    "(+ a b)",
    "(+ b a)",
    contract=strict_contract(),
    proof_output_dir="/tmp/fhe_proofs",
)
# replay:
# python -m tools.replay_proof /tmp/fhe_proofs/.../manifest.json
```
