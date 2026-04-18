# Chehab C++ DSL surface (fheco)

The source-level DSL is a thin C++ EDSL on top of the `fheco` library.
Benchmarks live under [benchmarks/](../../../../../benchmarks/) and
follow one file per kernel: `benchmark_name.cpp` plus a generator
(`benchmark_name_io.py` or similar) for reference IO.

## Required imports and top-level structure

A benchmark source file must compile as a standalone fheco program. It
typically follows this shape:

```cpp
#include "fheco/fheco.hpp"
#include <cstdint>

using namespace std;
using namespace fheco;

void <benchmark_name>(<params...>) {
    // 1. Declare inputs (Ciphertext / Plaintext) with shape.
    // 2. Declare outputs.
    // 3. Body: a pure expression over fheco operator overloads.
    // 4. Assign to output ciphertexts.
}
```

The exact signatures and supported helpers are **in the existing
benchmarks**. Treat [benchmarks/](../../../../../benchmarks/) as the
authoritative reference - read a working kernel with
`chehab.get_benchmark_source` before generating a new one.

## Required tokens / structural invariants

- The word `fheco` must appear (namespace or include).
- Braces, parens, and brackets must balance across the full file,
  ignoring quoted strings / char literals / `//` and `/* */` comments.
- Every declared input must be used; every declared output must be
  assigned.
- The generator (`*_io.py`) and the C++ source must agree on
  `slot_count` and input shapes. If you change one, you change both.

## What NOT to do when generating DSL

- Do not invent fheco APIs. If a helper is not present in an existing
  benchmark, it does not exist.
- Do not mix VecLang S-expression syntax into the C++ source. The DSL
  is C++ + operator overloads only.
- Do not call SEAL APIs directly; the C++ source emits a higher-level
  program that the compiler lowers to SEAL.
- Do not add templates, macros, or meta-programming. Keep the source
  flat and imperative - one function body, straight-line code.
- Do not introduce global state. All inputs/outputs are function
  parameters.
- Do not add fallbacks for "in case fheco is missing". The build
  environment always has fheco; any missing header is a real error.

## Verification path

1. Structural pre-check (`chehab_agent.dsl.parser.precheck_dsl`) -
   microseconds; balanced brackets + required token.
2. `chehab.compile_benchmark` - authoritative. Zero exit means the
   DSL compiles end-to-end. Any non-zero exit returns the real
   compiler `stderr`; surface it verbatim into the repair loop.
3. `chehab.build_he` + `chehab.run_he` - runtime verification.
   Compile success without runtime verification is not a full pass.
