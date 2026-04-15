import pytest

from chehab_agent.dsl.parser import precheck_dsl

SAMPLE_OK = """
#include "fheco/fheco.hpp"
using namespace fheco;

void fhe(int w) {
  Ciphertext x("x");
  x.set_output("r");
}
"""


def test_accepts_sample_dsl() -> None:
    assert precheck_dsl(SAMPLE_OK).ok


@pytest.mark.parametrize(
    "src,needle",
    [
        ("", "Empty"),
        ("void f() { fheco }", None),  # balanced, has token -> ok
        ("void f() { fheco ", "Unbalanced brackets"),
        ("void f() { fheco \"oops }", "string literal"),
        ("void f() { fheco /* oops }", "block comment"),
        ("void f() { fheco 'a }", "char literal"),
        ("int main() { return 0; }", "Missing required token"),
        ("void f() { fheco )}", "Unbalanced"),
    ],
)
def test_flags_issues(src: str, needle: str | None) -> None:
    r = precheck_dsl(src)
    if needle is None:
        assert r.ok
    else:
        assert not r.ok
        assert needle in (r.error or "")


def test_brackets_inside_strings_do_not_count() -> None:
    src = 'void f() { fheco; const char* s = "((("; }'
    assert precheck_dsl(src).ok
