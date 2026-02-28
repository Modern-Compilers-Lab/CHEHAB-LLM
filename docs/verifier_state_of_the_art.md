# State-of-the-Art Theoretical Study for Verifiers

## 1. Scope and Goal

This study targets verifier design for optimizer pipelines like CHEHAB/egraphs, where we must decide whether an optimized program is equivalent to a baseline under a declared observation model.

In this context, a verifier should answer one of four outcomes:

- `proved`: optimization is valid under the declared semantics/contract
- `disproved`: a concrete counterexample exists
- `inconclusive`: no proof or counterexample was found within limits
- `invalid`: malformed input, ill-typed expression, unsupported contract, etc.

This is consistent with the contract-based verification model already documented in this repository (`docs/verification_layer.md`, `docs/fhe_contract_prover.md`).

## 2. Formal Problem Statement

Let:

- `Sigma` be input assignments,
- `[[e]]_S : Sigma -> O` be semantics of expression `e` under semantic domain `S`,
- `C = (A_L, A_R)` be an observational contract with adapters `A_L`, `A_R`.

Then equivalence is:

`forall sigma in Sigma: A_L([[e_L]]_S(sigma)) = A_R([[e_R]]_S(sigma))`

Verifier obligations:

1. Soundness: if it returns `proved`, the formula above is true.
2. Counterexample soundness: if it returns `disproved`, reported witness violates the formula.
3. Explicit uncertainty: outside complete fragments, return `inconclusive` (not false confidence).

## 3. Theoretical Limits (Why "full coverage" needs envelopes)

### 3.1 General equivalence is undecidable

For expressive languages, full program equivalence is undecidable. So "cover all cases" cannot mean complete decision for arbitrary programs.

### 3.2 Arithmetic limits

- Nonlinear integer arithmetic is undecidable in general (Z3 guide states no complete terminating procedure for all NIA inputs).
- Nonlinear real arithmetic is decidable in theory, but expensive in practice and often incomplete in SMT workflows due heuristics/timeouts.

Implication: production verifiers must define a complete core fragment and an explicit fallback policy.

## 4. Verifier Families: State of the Art

### 4.1 Equality saturation / e-graph verifiers

Core idea: saturate equalities under rewrite rules and prove equivalence when both terms land in the same e-class.

State of the art:

- `egg` made equality saturation practical and extensible via rebuilding and e-class analyses.
- Recent theory work (ICDT 2025) formalizes equality saturation semantics and termination perspectives.

Strengths:

- Excellent for algebraic rewrite-heavy optimization.
- Produces strong normalization-style evidence in supported rewrite spaces.

Limits:

- Completeness depends on rewrite system coverage and resource limits.
- By itself, not a decision procedure for all arithmetic semantics.

### 4.2 SMT-based equivalence checking

Core idea: encode inequivalence and query satisfiability.

`exists sigma: A_L([[e_L]](sigma)) != A_R([[e_R]](sigma))`

Interpretation:

- `unsat` -> `proved`
- `sat` -> `disproved` + model
- `unknown` -> `inconclusive`

State of the art signals:

- SMT-COMP 2025 shows strong specialization by logic:
  - `QF_Bitvec` single-query leaders are Bitwuzla variants.
  - `QF_NonLinearIntArith` single-query leader is Z3-alpha.
  - `QF_NonLinearRealArith` single-query leader is Z3-alpha.
  - `QF_Equality_NonLinearArith` single-query leader is Yices2.

Strengths:

- Clear proof/counterexample semantics.
- Broad automation.

Limits:

- NIA/complex nonlinear fragments can return `unknown` or timeout.
- Correctness depends on trusted solver + parser + encoding chain.

### 4.3 Translation validation

Core idea: verify each compiled transformation instance rather than proving compiler globally.

State of the art:

- Alive2 (PLDI 2021) established bounded translation validation for LLVM and found many real bugs (47 reported in paper evaluation).

Strengths:

- Practical, high-impact, catches optimizer regressions quickly.
- No need to fully verify entire compiler implementation.

Limits:

- Boundedness and unsupported IR features limit completeness.

### 4.4 Fully verified compiler approach

Core idea: machine-check compiler correctness proof once, then trust compiled outputs by theorem.

State of the art:

- CompCert continues to be the canonical production-grade example (current manual version 3.17 dated February 13, 2026; latest release listed as 3.16 in September 2025 on downloads page).

Strengths:

- Highest assurance for verified passes.

Limits:

- High proof engineering cost.
- Usually partial end-to-end coverage (toolchain boundary remains).

### 4.5 Model checking / CEGAR / abstract interpretation

Core idea: explore state space (symbolic or abstract), refine abstractions from spurious counterexamples.

State of the art signals:

- SV-COMP 2025 reports very large-scale benchmarked progress, including witness validation track.
- CPAchecker ecosystem remains a top practical platform for configurable analyses and witness workflows.
- Frama-C (Eva/WP) combines abstract interpretation and deductive verification with ACSL contracts.
- CBMC remains a strong bit-precise bounded-model-checking baseline for C/C++.

Strengths:

- Excellent for safety properties, witnesses, and control-flow rich code.

Limits:

- Property-specific; equivalence proofs for algebraic rewrites may be indirect.

### 4.6 Proof-producing + independently checked verification

Core idea: reduce trust in solver internals by checking proof artifacts externally.

State of the art:

- cvc5 supports proof production (CPC internally, export to Alethe/LFSC, etc.).
- Alethe ecosystem includes independent checker/elaborator Carcara.
- veriT is proof-producing and historically central to Alethe evolution.
- SAT side widely uses DRAT/LRAT-style certification (DRAT-trim tooling).

Strengths:

- Strong trust story for safety-critical settings.

Limits:

- Proof generation/checking overhead.
- Theory coverage can lag behind solver solving capabilities.

### 4.7 Randomized and differential testing (semi-verification)

Core idea: aggressively search counterexamples by random testing, fuzzing, and differential checking.

Role in SOTA:

- Extremely effective bug-finding layer (e.g., Csmith era evidence in compiler testing, and modern differential workflows).

Strengths:

- Cheap and effective falsification.

Limits:

- Never a proof by itself.

### 4.8 Verifiable FHE computation (malicious evaluator setting)

This is a different verifier axis: not just semantic optimization correctness, but proving remote homomorphic evaluation was done correctly/honestly.

State of the art examples:

- Fherret (IACR ePrint 2025/700): proof of correct-and-honest FHE evaluation with circuit privacy focus.
- Verifiable FHE via lattice SNARKs (IACR ePrint 2024/032).
- Publicly verifiable FHE proposals (e.g., IACR ePrint 2024/1764).

Implication: if threat model includes malicious evaluator behavior, equivalence verifier alone is insufficient; cryptographic verification layer is needed.

## 5. "All Cases" Coverage Matrix for CHEHAB-like Verifiers

Below is the practical coverage decomposition that avoids false completeness claims.

### Case A: Algebraic rewrite equivalence over unbounded integers

- Best method: canonical symbolic normalization + e-graph support
- Status: complete if fragment is restricted to polynomial/vector algebra with supported operators

### Case B: Modular ring semantics (BFV/BGV plaintext ring)

- Best method: SMT/decision procedures over finite domains or ring-aware symbolic encoding
- Risk: proving over `Z` can be unsound for modulo wraparound behavior

### Case C: Approximate semantics (CKKS)

- Best method: relational tolerance contracts + error-bound reasoning
- Risk: strict equality is wrong abstraction; must verify bounded numerical error

### Case D: Bit-precise implementation semantics

- Best method: bit-vector SMT / BMC
- Status: decidable, often expensive but robust

### Case E: Undefined behavior / low-level language semantics

- Best method: translation validation (Alive2 style), UB-aware interpreters, model checking

### Case F: Concurrency and scheduling-sensitive behavior

- Best method: CEGAR/model checking with concurrency support

### Case G: Malicious remote evaluator

- Best method: verifiable computation layer (SNARK/MPCitH/trusted-hardware-based approach, depending on threat model)

No single verifier family covers A-G completely with one engine and full completeness.

## 6. Current Competitive Snapshot (dated facts)

As of February 22, 2026, with public 2025 competition data:

- SMT-COMP 2025 (results generated August 11, 2025):
  - `QF_Bitvec`: Bitwuzla-MachBV leads sequential/parallel overall.
  - `QF_NonLinearIntArith`: Z3-alpha leads sequential/parallel overall.
  - `QF_NonLinearRealArith`: Z3-alpha leads sequential/parallel overall.
  - `QF_Equality_NonLinearArith`: Yices2 leads sequential/parallel overall.
- SV-COMP 2025 report: 35 active verification tools, 13 active validation tools, very large C/Java task sets, explicit witness-validation emphasis.
- CompCert documentation currently shows v3.17 manual dated 2026-02-13; download page lists v3.16 as latest release (2025-09).

## 7. Recommended Architecture for CHEHAB Verifier

### 7.1 Multi-layer proving pipeline

1. Input validation + typing + contract resolution.
2. Fast falsification (random/differential checks).
3. Exact symbolic prover in complete fragment.
4. e-graph saturation check as strong heuristic/auxiliary proof path.
5. SMT fallback by semantic domain:
   - bit-vector backend for implementation-precise checks,
   - arithmetic backend for algebraic/ring checks.
6. Optional corroboration with second solver for critical runs.
7. Proof artifact export (SMT-LIB, certificates, models, hashes).
8. Optional external proof checking (Alethe/Carcara or SAT certificate validation).

### 7.2 Contract-first semantics

Keep equivalence contract explicit in metadata for each benchmark/optimization:

- strict lane equality,
- permutation-normalized equality,
- broadcast/scalar-to-vector equivalence,
- reduction equality,
- tolerance contract for approximate schemes.

### 7.3 Mandatory status discipline

`inconclusive` must remain first-class. Never auto-upgrade uncertainty to proof.

## 8. Trust and Certification Perspective

Trust base for a practical verifier includes:

- parser and type checker,
- semantic encoder,
- solver,
- artifact serializer,
- optional external checker.

Best practice for high assurance:

- prefer proof-producing modes for publication/safety-critical experiments,
- keep replayable manifests and deterministic hashes,
- re-check critical proofs with independent toolchains where feasible.

## 9. Research Gaps and Open Problems

1. Complete, scalable ring-aware equivalence for realistic BFV/BGV circuits with all maintenance ops.
2. Practical proof-producing support for heavy nonlinear arithmetic at scale.
3. CKKS-specific correctness contracts combining functional equivalence and bounded approximation error.
4. Unified optimization verification + malicious-evaluator verifiability stack.
5. Better termination/completeness criteria for equality saturation in real optimizer rule sets.

## 10. Concrete Takeaway

A truly "full" verifier strategy is not a single algorithm. It is a layered portfolio with:

- explicit semantic contracts,
- a complete core fragment with exact proofs,
- solver/model-checking fallbacks for wider fragments,
- certificate and replay infrastructure,
- explicit `inconclusive` handling.

That is the current state-of-the-art direction for trustworthy verifier engineering.

## References (Primary URLs)

- Local CHEHAB docs:
  - `docs/verification_layer.md`
  - `docs/fhe_contract_prover.md`
  - `egraphs/src/verify_main.rs`

- Equality saturation:
  - egg (POPL 2021): https://doi.org/10.1145/3434304
  - Semantic Foundations of Equality Saturation (ICDT 2025): https://doi.org/10.4230/LIPIcs.ICDT.2025.11

- Translation validation / verified compilers:
  - Alive2 (PLDI 2021): https://doi.org/10.1145/3453483.3454030
  - Alive2 project: https://github.com/AliveToolkit/alive2
  - CompCert main page: https://compcert.org/
  - CompCert docs (v3.17): https://compcert.org/doc/
  - CompCert downloads (v3.16 release info): https://compcert.org/download.html

- SMT and proofs:
  - SMT-COMP 2025 results index: https://smt-comp.github.io/2025/results/
  - QF_Bitvec 2025 results: https://smt-comp.github.io/2025/results/qf_bitvec-single-query/
  - QF_NonLinearIntArith 2025 results: https://smt-comp.github.io/2025/results/qf_nonlinearintarith-single-query/
  - QF_NonLinearRealArith 2025 results: https://smt-comp.github.io/2025/results/qf_nonlinearrealarith-single-query/
  - QF_Equality_NonLinearArith 2025 results: https://smt-comp.github.io/2025/results/qf_equality_nonlineararith-single-query/
  - SMT-COMP 2025 model validation track: https://smt-comp.github.io/2025/model/
  - cvc5 proof production: https://cvc5.github.io/docs/cvc5-1.3.0/proofs/proofs.html
  - cvc5 Alethe output: https://cvc5.github.io/docs-ci/docs-main/proofs/output_alethe.html
  - cvc5 TACAS 2022 system paper: https://doi.org/10.1007/978-3-030-99524-9_24
  - Z3 arithmetic guide (NIA/NRA limits): https://microsoft.github.io/z3guide/docs/theories/Arithmetic/
  - Z3 proof API: https://z3prover.github.io/api/html/ml/Z3.Proof.html
  - veriT solver: https://verit-solver.org/
  - Carcara checker: https://github.com/ufmg-smite/carcara
  - DRAT-trim checker: https://github.com/marijnheule/drat-trim

- Software verification/model checking ecosystems:
  - SV-COMP 2025 overview: https://sv-comp.sosy-lab.org/2025/
  - SV-COMP 2025 report chapter: https://doi.org/10.1007/978-3-031-90660-2_9
  - CPAchecker: https://cpachecker.sosy-lab.org/
  - CBMC: https://www.cprover.org/cbmc/
  - Frama-C and WP plugin: https://frama-c.com/ and https://www.frama-c.com/fc-plugins/wp.html

- FHE compiler and verifiable FHE directions:
  - HEIR project: https://heir.dev/
  - HEIR repository: https://github.com/google/heir
  - HEIR NDSS publication info: https://eprint.iacr.org/2023/1445
  - Correct-by-construction FHE model (Dafny): https://eprint.iacr.org/2023/281
  - Fherret (correct-and-honest FHE eval): https://eprint.iacr.org/2025/700
  - Verifiable FHE via lattice SNARKs: https://eprint.iacr.org/2024/032
  - Publicly verifiable FHE proposal: https://eprint.iacr.org/2024/1764
