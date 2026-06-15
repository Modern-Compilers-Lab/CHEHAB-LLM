# Testing & Validation

This document describes how the CHEHAB project is **tested** and how its
experimental results were **validated**. "Testing" here spans two very different
worlds. The first is the classic automated test suite of the CHEHAB compiler
itself: a set of hand-written C++ programs under [tests/](../tests) that exercise
the frontend DSL and the SEAL/BFV backend. The second is the
*correctness-by-construction* and *correctness-by-proof* machinery built into the
LLM optimisation approaches (FHE-Evolve, FHE-Agentic, SFT-GRPO, the MCP server),
where the unit of validation is not "did the test pass" but "is this rewritten
expression provably equivalent to the original".

Throughout, the practical answer to "how do we know the reported numbers are
real?" is the benchmark harness: [run_benchmarks.py](../run_benchmarks.py) and
the per-approach result captures under [results/](../results), which compile each
benchmark, run it under real homomorphic encryption, and record measured depth,
operation counts, execution time, and remaining noise budget.

> **Update:** the **web application now has a four-layer automated test suite**
> (pytest API + Vitest unit + Playwright E2E + live integration), documented in
> [web/TESTING.md](../web/TESTING.md) with a per-run results table at
> [web/server/tests/TEST_REPORT.md](../web/server/tests/TEST_REPORT.md). See
> [Section 4](#4-test-coverage-by-subsystem). (The CHEHAB C++ compiler is tested
> separately; the LLM solutions carry their own correctness machinery below.)

---

## 1. The testing landscape in one paragraph

CHEHAB is validated at three layers. At the **compiler layer**, two C++ test
binaries are built and run: `frontendtests` exercises the `fhecompiler` DSL
(building circuits, applying operators, invoking `compile()` to emit SEAL code),
and `backendtests` exercises the generated code plus the `ufhe`/SEAL runtime by
actually encrypting inputs, executing the homomorphic program, and decrypting the
result. At the **LLM-solution layer**, every candidate rewrite is checked for
*semantic equivalence* before it is ever accepted — through an escalating cascade
(random differential testing → symbolic polynomial comparison → SMT proof with
Z3/cvc5) in FHE-Evolve and FHE-Agentic, or by *structural soundness* in SFT-GRPO
(every action is a proven equational identity, so no verifier is needed). Each of
these subsystems also ships its own `pytest` suites. At the **results layer**,
the benchmark harness compiles and executes the full benchmark set under real
FHE, capturing the metrics that become the thesis tables and the
`generate_statistics_graphs/` figures. The web application sits outside all of
this and is not covered by any automated test.

---

## 2. The CHEHAB compiler test suites

These are the main automated tests of the compiler. They live under
[tests/](../tests) and are ordinary C++ programs compiled with CMake and run
directly — there is no third-party unit-test framework (no GoogleTest/Catch2); a
test "passes" if it runs to completion without throwing, and prints a
confirmation line.

```
tests/
├── CMakeLists.txt          # top-level: adds frontend_tests + backend_tests
├── build_tests.sh          # configure + build both suites
├── run_tests.sh            # run both binaries
├── frontend_tests/
│   ├── CMakeLists.txt       # builds `frontendtests`, links `fhecompiler`
│   ├── frontend_tester.cpp  # main(): calls test1_frontend()..test21_frontend()
│   ├── frontend_tester.hpp  # declarations
│   ├── frontend_tests_const.hpp   # shared const: out_dir = "out"
│   └── test1.cpp .. test22.cpp
└── backend_tests/
    ├── CMakeLists.txt       # builds `backendtests`, links `ufhe` + SEAL::seal
    ├── backend_tester.cpp   # main(): calls test12_backend()
    ├── backend_tester.hpp
    └── test1.cpp test2.cpp test12.cpp test13.cpp
```

### 2.1 Frontend tests — DSL, IR construction, codegen

The frontend tests cover the **compiler front end**: building circuits with the
`fhecompiler` C++ DSL, applying the operator surface, and driving the compiler
through `fhecompiler::compile(...)` so that it parses the program, constructs the
internal IR, and emits a SEAL-targeted `.hpp` into the `out/` directory. They do
**not** execute homomorphic encryption — they validate that a well-formed DSL
program is accepted and compiles without error.

A representative case, [tests/frontend_tests/test1.cpp](../tests/frontend_tests/test1.cpp):

```cpp
void test1_frontend()
{
  try
  {
    fhecompiler::init("test1", fhecompiler::Scheme::bfv, fhecompiler::Backend::SEAL);

    // data provided at compile time
    fhecompiler::Ciphertext x = fhecompiler::Ciphertext::encrypt(std::vector<int64_t>({1,2,3,4,5,6}));
    fhecompiler::Ciphertext y = fhecompiler::Ciphertext::encrypt(std::vector<int64_t>({2,3,4,5,6,7}));

    fhecompiler::Ciphertext sum_output("sum_output", fhecompiler::VarType::output);
    sum_output = x + y;

    params_selector::EncryptionParameters params;
    params.set_plaintext_modulus(786433);
    params.set_polynomial_modulus_degree(4096);

    fhecompiler::compile(out_dir + "/" + "test1.hpp", &params);   // emits SEAL code
  }
  catch (const char *emessage) { std::cerr << emessage << "\n"; }
}
```

Each `testN_frontend()` follows the same shape — `init` the scheme/backend,
declare typed inputs/outputs (`VarType::input` / `VarType::output`), build an
expression, set encryption parameters, and call `compile()` — and exercises a
different language feature:

- **test1** — compile-time ciphertext encryption and ciphertext addition.
- **test10** ([test10.cpp](../tests/frontend_tests/test10.cpp)) — named input
  ciphertexts, rotation operators (`<<` / `>>`), `square`, and multiple outputs.
- **test22** ([test22.cpp](../tests/frontend_tests/test22.cpp)) — explicitly a
  **common-subexpression-elimination** case: `(ct1 + ct1) + (ct1 + ct1)`, which
  the optimiser should fold.

The harness ([frontend_tester.cpp](../tests/frontend_tests/frontend_tester.cpp))
is a flat driver: `main()` calls `test1_frontend()` … `test21_frontend()` in
order, printing `"testN passed\n"` after each returns. Because each test body
wraps its work in `try { … } catch (const char *)`, a thrown compiler error is
*caught and printed* rather than aborting the run — so the gate is "does the
program reach the end and emit its `.hpp`". (Note a minor mismatch:
[frontend_tester.cpp](../tests/frontend_tests/frontend_tester.cpp) drives 21
tests and the harness declares through `test21_frontend`, while the CMake source
list and the `testN.cpp` files go up to `test22`; `test22` is compiled but not
invoked by the default driver.)

### 2.2 Backend tests — generated code + homomorphic execution correctness

The backend tests close the loop: they `#include` the **header the frontend tests
generated** (e.g. `../build/frontend_tests/out/test12.hpp`), set up a real
SEAL/`ufhe` BFV context, encrypt concrete inputs, call the generated function,
then **decrypt and print the result** — validating that the compiled homomorphic
program computes the intended value end to end.

[tests/backend_tests/test12.cpp](../tests/backend_tests/test12.cpp) is the live
case wired into the driver. Its `ufhe_version_test12()`:

1. Builds a BFV `EncryptionParams` (poly modulus degree 8192, an explicit coeff
   modulus chain, plain modulus 1032193) and an `EncryptionContext`.
2. Generates relin/Galois/public keys, batch-encodes clear data `{1..6}`, and
   encrypts it into `ct1` / `ct2`.
3. Calls the **generated** `test12(...)` over those encrypted inputs.
4. Decrypts `ct2_output` and prints the decoded vector.

[tests/backend_tests/test1.cpp](../tests/backend_tests/test1.cpp) additionally
contains a **hand-written SEAL reference** (`seal_version_test1()`) that performs
the same computation directly with the SEAL API, alongside the `ufhe` path — the
two can be compared, and each is timed (`ufhe time` vs `seal time`) for a rough
performance check. The harness
([backend_tester.cpp](../tests/backend_tests/backend_tester.cpp)) currently
`main()`-calls only `test12_backend()`; `test1`/`test2`/`test13` exist as sources
but are not all wired into the active driver or CMake source list
([backend_tests/CMakeLists.txt](../tests/backend_tests/CMakeLists.txt) compiles
only `backend_tester.cpp` + `test12.cpp`).

### 2.3 Build / run flow

Build both suites with [tests/build_tests.sh](../tests/build_tests.sh):

```bash
cd tests
./build_tests.sh
# == mkdir build; cd build; cmake -S ..; (cd frontend_tests && make && mkdir out);
#    (cd ../backend_tests && make)
```

The `frontend_tests/out/` directory must exist *before* the frontend binary runs,
because `compile()` writes the generated `.hpp` files there (and the backend tests
later include them from `build/frontend_tests/out/`). Run with
[tests/run_tests.sh](../tests/run_tests.sh):

```bash
cd tests
./run_tests.sh
# == cd build/frontend_tests && ./frontendtests; cd ../backend_tests && ./backendtests
```

CMake wiring: the top-level [tests/CMakeLists.txt](../tests/CMakeLists.txt)
(C++17) adds both subdirectories.
[frontend_tests/CMakeLists.txt](../tests/frontend_tests/CMakeLists.txt) builds the
`frontendtests` executable from `frontend_tester.cpp` plus `test1..test22.cpp`
and links `fhecompiler` (headers from `/usr/local/include`).
[backend_tests/CMakeLists.txt](../tests/backend_tests/CMakeLists.txt) builds
`backendtests`, requires `SEAL 4.0.0 EXACT`, and links `ufhe` + `SEAL::seal`.
The ordering matters: frontend must build and run first to populate `out/`, then
the backend tests compile against those generated headers.

---

## 3. Correctness verification inside the LLM solutions

The LLM optimisation approaches do not "test" in the xUnit sense; they **prove
each candidate equivalent to the seed before accepting it**. This is the real
correctness guarantee behind every optimisation result, and it differs per
approach. The table links to the authoritative per-solution docs.

| Solution | What guarantees correctness | Where |
|----------|-----------------------------|-------|
| **FHE-Evolve** (v1/v2) | The **equivalence cascade** is Phase 4 of the evaluator: random differential testing → symbolic polynomial comparison → SMT (Z3, optional cvc5 corroboration). Fail-fast on disproof, fail-soft on inconclusive. No candidate enters the archive without it. | [fhe-evolve.md](fhe-evolve.md) §5 |
| **FHE-Agentic** | **Loop 2 correctness gate**: every LLM-proposed candidate runs `parse + random testing (32 trials) + optional SMT` and is rejected unless `parse_ok and random_testing_ok and smt_ok is not False`; only verified candidates reach measurement and the selector. | [fhe-agentic.md](fhe-agentic.md) §8, [fhe-assistant.md](fhe-assistant.md) |
| **MCP server** | Provides the *authoritative* substrate the gate relies on: a pure-Python VecLang parse/arity check (`chehab.veclang_parse_check`) plus the real CHEHAB compile + SEAL execution tools (`chehab.run_veclang_expression*`). The Rust egraph parser is the ultimate syntactic authority. | [mcp-server.md](mcp-server.md) §5.5, §11 |
| **SFT-GRPO** | **Structural soundness — no verifier needed.** Every action the policy can emit is a rule application from the CHEHAB compiler's rule grammar, and every such rule is a *proven equational identity*. The rewritten expression is therefore equivalent to the original *by construction*; the reward scores cost only, not correctness. | [sft-grpo.md](sft-grpo.md) §1 |

### 3.1 The equivalence cascade (FHE-Evolve / FHE-Agentic)

Three stages of increasing strength and cost, used to admit a rewrite:

1. **Random testing** — deterministic edge cases plus PRNG samples evaluated on
   both expressions under the equivalence contract (which lanes are observable). A
   single mismatch is a **disproof** and short-circuits. Cheap; catches obvious
   bugs.
2. **Symbolic** — encode both expressions as multivariate polynomials and compare
   canonical digests. **Sound but partial**; skips gracefully on large/unsupported
   inputs.
3. **SMT** — Z3 as the complete arbitrator (optional cvc5 corroboration): assert
   *some* observable lane differs; `unsat` proves equivalence, `sat` disproves it
   (with a counter-model), `unknown`/timeout is inconclusive. If the two solvers
   disagree, the result is **downgraded to inconclusive** rather than guessed.

This logic lives in `veclang_tools/verify.py` and `veclang_tools/smt.py` in each
FHE-Evolve tree, and in the agent's `veclang/` + `tools/verify_tools.py` modules.

---

## 4. Test coverage by subsystem

Beyond the compiler's C++ tests, several subsystems carry their own `pytest`
suites. The table summarises *what kind* of testing exists, what it covers, and
where it lives. The final row is the honest "no tests" entry.

| Subsystem | Test type | What is covered | Where |
|-----------|-----------|-----------------|-------|
| **CHEHAB compiler — frontend** | C++ integration (no framework) | DSL build, operator surface, IR construction, SEAL codegen via `compile()`; CSE case | [tests/frontend_tests/](../tests/frontend_tests) — `test1..test22.cpp`, [frontend_tester.cpp](../tests/frontend_tests/frontend_tester.cpp) |
| **CHEHAB compiler — backend** | C++ end-to-end execution | Generated code + SEAL/`ufhe` BFV: encrypt → run generated fn → decrypt; SEAL reference comparison; timing | [tests/backend_tests/](../tests/backend_tests) — `test12.cpp`, [backend_tester.cpp](../tests/backend_tests/backend_tester.cpp) |
| **MCP server** | `pytest` (7 files, `conftest.py` fake workspace) | JSON-RPC dispatch & handshake, tools/list+call, stdio/HTTP transports, framing, runner workflows, metric parsing, gap tools (`veclang_parse_check`, `list_optimization_options`, `read_repo_file`, `grep`), process-group spawn | [mcp/tests/](../mcp/tests) |
| **FHE-Agentic (agent)** | `pytest` (~23 files; `pyproject.toml` `asyncio_mode=auto`, `testpaths=["tests"]`) | SMT equivalence, config-grid enumeration, DSL/VecLang parse + verify, random testing, Pareto/objective, LLM proposer/selector, full Loop 2 e2e, MCP client smoke, prompts/providers/settings | [chehab-llm/agent/tests/](../chehab-llm/agent/tests) |
| **FHE-Evolve v1** | `pytest` (~52 unit + 6 integration + `test_run/`) | Cascade validation, checkpoint resume, island/MAP-Elites isolation & migration, prompt sampling, database persistence/cleanup, early stopping, process-parallel, VecLang runner inference, config/CLI validation | [chehab-llm/fhe-evolve-v1/tests/](../chehab-llm/fhe-evolve-v1/tests), [test_run/test_evaluator.py](../chehab-llm/fhe-evolve-v1/test_run/test_evaluator.py) |
| **FHE-Evolve v2** | `pytest` (~54 unit + 3 integration + `test_run/`) | Superset of v1 plus skill-memory integration, crossover-mode dispatch, stagnation diagnosis, structural-distance / quality-diverse weighting, failed-children slots | [chehab-llm/fhe-evolve-v2/tests/](../chehab-llm/fhe-evolve-v2/tests) |
| **Agentic skills** (Codex) | `pytest` (6 files × 2 skills) | Equivalence contracts (round-trip), proof artifacts, results-JSON schema, SMT solver modes + corroboration/fallback, verify/replay edge cases | [chehab-llm/agentic-approach/.codex/skills/fhe-optimizer/tests/](../chehab-llm/agentic-approach/.codex/skills/fhe-optimizer/tests), [fhe-data-layout-optimizer/tests/](../chehab-llm/agentic-approach/.codex/skills/fhe-data-layout-optimizer/tests) |
| **SFT-GRPO** | `pytest` (5 files; no `conftest`/`ini`) | Environment/trace parsing from egraph benchmarks, reward-trace processing, pipeline imports, GRPO model + opt-loop, SFT model | [chehab-llm/sft-grpo/training/grpo/tests/](../chehab-llm/sft-grpo/training/grpo/tests), [test_grpo_opt_loop.py](../chehab-llm/sft-grpo/training/grpo/test_grpo_opt_loop.py), [sft/test_sft_model.py](../chehab-llm/sft-grpo/training/sft/test_sft_model.py) |
| **Web application** | `pytest` + `Vitest` + `Playwright` (4 layers) | Backend API: all ~49 FastAPI endpoints (reads, SSE replay, error/validation) + 3 live tests; Frontend unit: `format`/`veclang`/`api` helpers + a component render; E2E: home + 7 routes + 404 in a real browser; live integration: classify/predict/evolve. ~89 tests. | [web/server/tests/](../web/server/tests), [web/lib/](../web/lib), [web/e2e/](../web/e2e), [web/TESTING.md](../web/TESTING.md) |

### 4.1 Running the Python suites

- **MCP server:** `cd mcp && uv sync --extra dev && uv run pytest tests -q`.
- **Agent:** `cd chehab-llm/agent && pytest` (config in its `pyproject.toml`).
- **FHE-Evolve v1/v2:** `cd chehab-llm/fhe-evolve-v{1,2} && pytest tests`. The
  `tests/integration/` cases use a session-scoped fixture that manages an
  optillm server; the fast unit suites do not require an LLM or the FHE
  toolchain.
- **SFT-GRPO / Codex skills:** `pytest` from the respective package root (default
  discovery; no dedicated pytest config).

---

## 5. Benchmarks and result validation

The reported experimental numbers are produced by **actually compiling and
executing** each benchmark under real homomorphic encryption — not estimated from
a cost model. The cost model is only a search heuristic; the *validation* numbers
come from execution.

**The benchmark set** lives under [benchmarks/](../benchmarks): real FHE kernels
such as `box_blur`, `dot_product`, `l2_distance`, `lin_reg`, `poly_reg`,
`hamming_dist`, `matrix_mul`, `gx_kernel`/`gy_kernel`/`sobel`/`roberts_cross`
(image stencils), `cryptonets`, `single_conv_layer`, `max`, `sort`,
`polynomials_coyote`, and others, plus the shared `veclang_runtime/` codegen
template.

**The harness** [run_benchmarks.py](../run_benchmarks.py):

1. Configures and builds the whole project (`cmake -S . -B build` then
   `cmake --build build`).
2. For each benchmark and each `slot_count`, generates IO fixtures
   (`generate_<bench>.py --slot_count N`) and runs the benchmark executable with
   the optimisation flags `./<bench> <vectorize> <slot> <method> <window>
   <quantifier> <cse> <const>` (where `method` is `0=egraph`, `1=RL`).
3. Parses **compile time** (`<n> ms`), **depth / multiplicative depth** (regex
   `max:\s*\((\d+),\s*(\d+)\)`) from stdout.
4. Builds the generated HE program in the benchmark's `he/` dir
   (`cmake -S . -B build && cmake --build build`) and runs `./main` repeatedly,
   parsing **execution_time_(ms)** and **Remaining_noise_budget**.
5. Counts homomorphic operations (`add`, `sub`, `multiply_plain`, `rotate_rows`,
   `negate`, `multiply`) by regex over the generated `_gen_he_fhe.cpp`.
6. Reduces repeated iterations with **`statistics.median`** and writes one row per
   `benchmark_slot` to `results_<RL|EGraph>.csv`. It also has a
   `polynomials_coyote` sweep over depth × regime tree configurations, and a
   per-benchmark compile-time timeout (default 7200 s) that records a timed-out
   benchmark rather than failing the whole run.

**The captured results** are under [results/](../results) (and the top-level
`results_EGraph*.csv`). Examples: per-approach raw captures
(`fhe_evolve_optimizer_results.json`, `agentic_fhe_optimizer_results.json`,
`codex_fhe_optimizer_symbolic_results.json`, the `grpo/` and `fhe-agentic*/`
subfolders), and the consolidated comparison CSVs
(`full_comparison_2026-05-12.csv`, `new_benchmarks_comparison.csv`,
`fhe_evolve_v2_mcr_vs_egraph.csv`). The comparison CSVs carry the same metric
columns as the harness output plus provenance columns —
`compile_samples`/`execution_samples`/`noise_samples`, `timed_out`, and `error` —
so each cell is traceable to a number of measured runs.

The `results_EGraph.csv` header shows the schema directly:

```
benchmark,add,sub,multiply_plain,rotate_rows,negate,multiply,
Depth,Multplicative Depth,compile_time (s),execution_time (s),Remaining_noise_budget
```

**Figures.** [generate_statistics_graphs/](../generate_statistics_graphs) holds
the analysis notebook [generate_graphs.ipynb](../generate_statistics_graphs/generate_graphs.ipynb)
together with the frozen CSVs it plots (`coyote_results.csv`,
`egraph_based_greedy_trs.csv`, `dynamic_tok_agent_results.csv`,
`scalar_code_results.csv`, `with_rewrite_rules_combined.csv`, etc.). These are the
inputs that become the thesis/report charts.

The MCP server exposes the same pipeline programmatically
(`chehab.compile_benchmark`, `chehab.build_he`, `chehab.run_he`,
`chehab.run_veclang_expression_repeated`), so an agent or external caller can
reproduce any single benchmark measurement on demand — see
[mcp-server.md](mcp-server.md) §4–§5.

---

## Gaps and caveats

Honest limits of the testing/validation story:

- **The web application suite tests the web layer, not the algorithms or the
  pixels.** It now has backend API (pytest), frontend unit (Vitest), E2E
  (Playwright), and live-integration coverage (see
  [web/TESTING.md](../web/TESTING.md)), but it does not deep-test interactive
  flows (driving a full replay or a live evolution run to completion) or
  visual/CSS correctness, and it does not re-verify the LLM algorithms (those
  carry their own equivalence/soundness guarantees). The backend and E2E layers
  require the Docker stack to be running.
- **The compiler tests are smoke/acceptance tests, not assertions.** Frontend
  tests catch and *print* compiler errors rather than failing the process, and
  success is "ran to completion + emitted a header". They do not assert specific
  IR shapes or numeric outputs; backend tests print decrypted values for human
  inspection rather than `assert`-ing them against an expected vector.
- **The compiler driver is partial.** The frontend driver invokes through
  `test21` while `test22.cpp` is compiled but uncalled; the backend driver runs
  only `test12_backend()` and the backend CMake compiles only
  `backend_tester.cpp` + `test12.cpp`, so `test1`/`test2`/`test13` are not all
  exercised by default.
- **No CI configuration is checked in for the C++ suites.** Building/running them
  is manual (`build_tests.sh` / `run_tests.sh`) and depends on a system-installed
  `fhecompiler`, `ufhe`, and `SEAL 4.0.0 EXACT` under `/usr/local`.
- **Benchmark validation is not an automated test.** [run_benchmarks.py](../run_benchmarks.py)
  produces CSVs for human/notebook analysis; it has no pass/fail oracle and no
  regression gate. Reproducibility relies on a built FHE toolchain.
- **No end-to-end test of the full demo flow** (web UI → MCP server → CHEHAB
  compile/run) exists; each layer is tested in isolation (or, for the web layer,
  not at all).
- **SMT/symbolic checks degrade to inconclusive** on large or unsupported
  expressions; in those cases correctness rests on random differential testing,
  which is strong but not a proof. (SFT-GRPO sidesteps this entirely via
  structural soundness.)
