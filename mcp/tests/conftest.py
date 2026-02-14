from __future__ import annotations

from pathlib import Path
import sys

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


@pytest.fixture()
def fake_workspace(tmp_path: Path) -> Path:
    root = tmp_path

    (root / "benchmarks" / "box_blur").mkdir(parents=True)
    (root / "build" / "benchmarks" / "box_blur" / "he" / "build").mkdir(parents=True)
    (root / "egraphs").mkdir(parents=True)

    (root / "CMakeLists.txt").write_text(
        """
cmake_minimum_required(VERSION 3.13)
project(FHECo LANGUAGES CXX)
add_subdirectory(benchmarks/box_blur)
""".strip()
        + "\n",
        encoding="utf-8",
    )

    (root / "benchmarks" / "box_blur" / "CMakeLists.txt").write_text(
        "add_executable(box_blur box_blur.cpp)\n", encoding="utf-8"
    )

    (root / "build" / "benchmarks" / "box_blur" / "generate_box_blur.py").write_text(
        """
import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--slot_count', type=int)
args = parser.parse_args()
print(f'generated {args.slot_count}')
""".strip()
        + "\n",
        encoding="utf-8",
    )

    compile_script = root / "build" / "benchmarks" / "box_blur" / "box_blur"
    compile_script.write_text(
        """
#!/usr/bin/env bash
set -euo pipefail
echo "150.5 ms"
echo "max: (8, 3)"
""".strip()
        + "\n",
        encoding="utf-8",
    )
    compile_script.chmod(0o755)

    he_main = root / "build" / "benchmarks" / "box_blur" / "he" / "build" / "main"
    he_main.write_text(
        """
#!/usr/bin/env bash
set -euo pipefail
echo "execution_time_(ms): 52.7"
echo "output ciphertexts info (L=7)" >&2
echo "id: level, remaining_noise_budget, actual_noise_upper_bound" >&2
echo "c19: 7, 34, 10" >&2
""".strip()
        + "\n",
        encoding="utf-8",
    )
    he_main.chmod(0o755)

    he_cpp = root / "build" / "benchmarks" / "box_blur" / "he" / "_gen_he_fhe.cpp"
    he_cpp.write_text("int main() { return 0; }\n", encoding="utf-8")

    he_hpp = root / "build" / "benchmarks" / "box_blur" / "he" / "_gen_he_fhe.hpp"
    he_hpp.write_text("#pragma once\n", encoding="utf-8")

    return root
