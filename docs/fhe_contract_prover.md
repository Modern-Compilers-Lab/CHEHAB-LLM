# Contract-Based Equivalence Proving for Shape-Changing FHE Vector Programs

## Abstract
This document specifies a rigorous verifier design for VecLang-style FHE optimization traces, especially for shape-changing rewrites (for example scalar/singleton to wide vector outputs after SIMD batching). The key idea is to replace ad hoc equivalence modes with a formal **contract-based observational equivalence**. It provides the semantic model, proof obligations, correctness argument, known theoretical limits, and an implementation roadmap for a publishable prover pipeline.

## Motivation and Problem
In packed BFV/BGV workflows, shape changes are common:

- Baseline expression computes a scalar reduction and returns `Vec(s)` (width 1).
- Optimized expression uses SIMD lanes and rotations, returning width `N` where each lane stores the same reduced value.

Example (dot-product style):

```lisp
actual_expression:
(Vec (+ (+ (+ (* v1_0 v2_0) (* v1_1 v2_1))
           (+ (* v1_2 v2_2) (* v1_3 v2_3)))
        (+ (+ (* v1_4 v2_4) (* v1_5 v2_5))
           (+ (* v1_6 v2_6) (* v1_7 v2_7)))))

optimized_expression:
(VecAddRot (VecAddRot (VecAddRot
  (VecMul (Vec v1_0 ... v1_7) (Vec v2_0 ... v2_7)) 2) 4) 1)
```

Under strict shape equality, this is a mismatch (`vector[1]` vs `vector[8]`), even though semantics may be equivalent under the intended observation.

## Why Lane-0 Projection Is Not Sufficient
Lane-0 projection checks only:

`for all assignments sigma: a_0(sigma) = b_0(sigma)`

It does not constrain other lanes.

Counterexample:

- `a(sigma) = [s(sigma)]`
- `b(sigma) = [s(sigma), s(sigma)+1, 999, ...]`

Lane-0 succeeds while the vector representation is incorrect for many downstream consumers.

## Semantic Model
### Expression Semantics
Let `Sigma` be the set of variable assignments. Each expression `e` denotes:

`[[e]] : Sigma -> Z^{w(e)}`

where `w(e) > 0` is output width.

Scalars are represented as width-1 vectors for uniformity.

### Observational Equivalence Contracts
An adapter is a total function:

`A : Z^m -> Z^k`

for fixed arities `(m, k)`.

A contract is a pair `C = (A_L, A_R)` applied to left and right outputs.  
Expressions `e_L, e_R` are equivalent under `C` iff:

`for all sigma in Sigma: A_L([[e_L]](sigma)) = A_R([[e_R]](sigma))`

This gives one general framework that subsumes strict, lane projection, broadcast, reduction, and layout transformations.

## Adapter Set for FHE Benchmarks
Minimal adapter family used in practice:

- **Identity**: `A(v) = v`
- **Lane extraction**: `A(v) = [v_i]`
- **Broadcast**: `A([s]) = [s, ..., s]` in `Z^N`
- **Reduction**: `A(v) = [sum_i alpha_i * v_i]` (sum is `alpha_i = 1`)
- **Permutation/Layout**: `A(v) = P v` where `P` is a permutation/selection map

For scalar/singleton to vector in BFV batching, the correct default is **singleton-broadcast contract**, not lane-0 projection.

## Proof Obligation and SMT Encoding
Given contract `C = (A_L, A_R)`, define:

- `g_L(sigma) = A_L([[e_L]](sigma))`
- `g_R(sigma) = A_R([[e_R]](sigma))`

Equivalence proof reduces to unsatisfiability of:

`exists sigma: OR_j ( g_L(sigma)[j] != g_R(sigma)[j] )`

Interpretation:

- `UNSAT`: proved equivalent under contract
- `SAT`: model gives counterexample assignment
- `UNKNOWN`: inconclusive

## Completeness Envelope
### Exact Symbolic Path (Preferred)
For the polynomial fragment (operators `+`, `-`, `*`, vectors, fixed rotations, lane-wise vector ops), each output lane is a multivariate integer polynomial in input symbols. If polynomials are canonicalized (monomial dictionary normal form), lane equality is decidable by syntactic equality of canonical forms.

Claim:

- For expressions in this polynomial fragment and adapters that are linear/permutation/broadcast over lanes, canonical polynomial comparison is sound and complete for contract equivalence.

### SMT Path (Fallback)
When outside the exact fragment, use SMT over nonlinear integer arithmetic. This path is sound when decisive but not complete in general (`UNKNOWN` is possible).

## Known Theoretical Limits
- Program equivalence in general is undecidable.
- Quantifier-free nonlinear integer arithmetic (`QF_NIA`) is incomplete in practice; solvers may return `UNKNOWN`.
- Therefore “cover everything” means complete within a declared fragment + contract language, with explicit inconclusive status outside it.

## Prover Architecture
### Pipeline
1. Parse and type-check both expressions.
2. Parse/validate contract metadata.
3. Compile expressions to lane semantics.
4. Apply adapters to align observables.
5. Try exact symbolic proof (canonical polynomial path).
6. If unsupported, run SMT check on negated contract equality.
7. Return `proved`, `disproved`, or `inconclusive`.
8. Persist artifacts (proof query, solver version/options, status, model/reason).

### Result Types
- `proved`: definitive UNSAT of negated contract.
- `disproved`: SAT with concrete counterexample.
- `inconclusive`: UNKNOWN with recorded reason(s).

## Soundness Statements
### Contract Soundness
If prover returns `proved` for `(e_L, e_R, C)`, then:

`for all sigma: A_L([[e_L]](sigma)) = A_R([[e_R]](sigma))`

### Counterexample Soundness
If prover returns `disproved` with model `sigma*`, then:

`A_L([[e_L]](sigma*)) != A_R([[e_R]](sigma*))`

## Implementation Plan
### Data Structures
- `tools/contracts.py`: adapter/contract schemas and adapter application helpers (`apply_adapter_*`)
- `tools/normal_form.py`: polynomial canonicalization engine
- `tools/proof_artifacts.py`: persistent manifest/query/certificate artifacts
- `tools/replay_proof.py`: independent replay/check pipeline

### Tool Integration
- `tools/verify.py`: accept contract, run random + exact + SMT
- `tools/smt.py`: encode adapter-aware equivalence constraints and optional cross-solver corroboration
- `tools/verify.py`: optional proof artifact emission (`proof_output_dir`) for publication-grade reproducibility

### Benchmark Metadata
Store per-benchmark contract explicitly in results or sidecar metadata:

```json
{
  "equivalence_contract": {
    "left":  {"kind": "identity"},
    "right": {"kind": "broadcast", "width": 8}
  }
}
```

## Test Strategy
1. Unit tests for each adapter and composition.
2. Regression tests for known shape-changing cases (dot product, L2 distance, hamming distance reductions).
3. Negative tests where lane-0 passes but broadcast fails.
4. Differential tests: exact symbolic path vs SMT on random generated expressions.
5. Inconclusive-path tests with mocked solver `UNKNOWN` reasons.

## Evaluation Criteria
- Definitive proof rate (`proved/disproved` vs `inconclusive`)
- Counterexample quality (human-readable and replayable)
- Runtime split (exact path vs SMT fallback)
- Reproducibility (artifact completeness)
- Agreement under dual-solver mode (optional publishable profile)

## Threats and Mitigations
- **Threat**: wrong contract declaration  
  **Mitigation**: contract linting + benchmark-level review

- **Threat**: fragment escape (unsupported ops)  
  **Mitigation**: explicit fallback and inconclusive statuses

- **Threat**: solver `UNKNOWN` in hard nonlinear cases  
  **Mitigation**: exact symbolic first, SMT fallback, optional cross-checking

## Conclusion
To robustly verify shape-changing FHE rewrites, the prover must be contract-based, not mode-heuristic. This yields:

- mathematically precise obligations for scalar-to-vector and layout-changing optimizations
- complete proofs inside a well-defined polynomial fragment
- principled SMT fallback with explicit uncertainty reporting

## Appendix: Dot-Product Contract Instance
Let baseline output be `[s]` and optimized output be `v in Z^8`. Use:

- `A_L([s]) = [s, s, s, s, s, s, s, s]`
- `A_R(v) = v`

Equivalence condition:

`for all sigma, for all i in {0,...,7}: v_i(sigma) = s(sigma)`

## References
1. SMT-LIB Standard: https://smt-lib.org/
2. SMT-COMP results: https://smt-comp.github.io/
3. de Moura, Jovanovic. IJCAR 2012 (nonlinear arithmetic): https://leodemoura.github.io/files/IJCAR2012.pdf
4. cvc5 TACAS 2022: https://doi.org/10.1007/978-3-030-99524-9_24
5. cvc5 nonlinear arithmetic IJCAR 2022: https://doi.org/10.1007/978-3-031-10769-6_7
6. Alive2 PLDI 2021: https://doi.org/10.1145/3453483.3454030
7. Microsoft SEAL examples: https://github.com/microsoft/SEAL/tree/main/native/examples
8. OpenFHE reductions API docs: https://openfheorg.github.io/openfhe-python/html/cryptocontext.html
