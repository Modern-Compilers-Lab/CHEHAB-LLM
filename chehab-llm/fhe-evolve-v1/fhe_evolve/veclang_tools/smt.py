from __future__ import annotations

from dataclasses import dataclass, field
import logging
import shutil
import subprocess
from typing import Any, Dict, List, Literal, Optional, Sequence

from .ast import Const, Expr, Op, Var
from .contracts import (
    ContractError,
    EquivalenceContract,
    apply_adapter_generic,
    input_projection_contract,
    strict_contract,
)
from .semantics import TypeInfo, ValidationError, validate_chehab

logger = logging.getLogger(__name__)


class SmtError(RuntimeError):
    pass


def _require_z3():
    try:
        import z3  # type: ignore
    except Exception as exc:  # pragma: no cover - environment-dependent
        raise SmtError("z3-solver is required for SMT verification") from exc
    return z3


def _format_type(t: TypeInfo) -> str:
    if t.kind == "scalar":
        return "scalar"
    return f"vector[{t.vec_len}]"


def _type_width(t: TypeInfo) -> int:
    if t.kind == "scalar":
        return 1
    assert t.vec_len is not None
    return t.vec_len


def _as_vector(value: Any) -> List[Any]:
    if isinstance(value, list):
        return value
    return [value]


def encode_expr(expr: Expr, env: Dict[str, Any], z3: Any) -> Any:
    if isinstance(expr, Const):
        return z3.IntVal(expr.value)
    if isinstance(expr, Var):
        if expr.name not in env:
            env[expr.name] = z3.Int(expr.name)
        return env[expr.name]
    if not isinstance(expr, Op):
        raise SmtError(f"Unknown Expr node {expr}")

    op = expr.op
    args = expr.args

    if op == "+":
        if len(args) != 2:
            raise SmtError("operator '+' needs exactly 2 operands")
        a = encode_expr(args[0], env, z3)
        b = encode_expr(args[1], env, z3)
        if isinstance(a, list) or isinstance(b, list):
            raise SmtError("scalar operator '+' received vector operand; use VecAdd instead")
        return a + b

    if op == "*":
        if len(args) != 2:
            raise SmtError("operator '*' needs exactly 2 operands")
        a = encode_expr(args[0], env, z3)
        b = encode_expr(args[1], env, z3)
        if isinstance(a, list) or isinstance(b, list):
            raise SmtError("scalar operator '*' received vector operand; use VecMul instead")
        return a * b

    if op == "-":
        if len(args) == 1:
            a = encode_expr(args[0], env, z3)
            if isinstance(a, list):
                raise SmtError("scalar operator '-' (unary) received vector operand; use VecNeg instead")
            return -a
        if len(args) == 2:
            a = encode_expr(args[0], env, z3)
            b = encode_expr(args[1], env, z3)
            if isinstance(a, list) or isinstance(b, list):
                raise SmtError("scalar operator '-' received vector operand; use VecMinus instead")
            return a - b
        raise SmtError("operator '-' needs 1 or 2 operands")

    if op == "Vec":
        return [encode_expr(a, env, z3) for a in args]

    if op in {"VecAdd", "VecMinus", "VecMul"}:
        if len(args) != 2:
            raise SmtError(f"{op} expects 2 operands")
        a = encode_expr(args[0], env, z3)
        b = encode_expr(args[1], env, z3)
        if not (isinstance(a, list) and isinstance(b, list) and len(a) == len(b)):
            raise SmtError(f"{op} operands must be equal-length vectors")
        if op == "VecAdd":
            return [x + y for x, y in zip(a, b)]
        if op == "VecMinus":
            return [x - y for x, y in zip(a, b)]
        return [x * y for x, y in zip(a, b)]

    if op == "VecNeg":
        if len(args) != 1:
            raise SmtError("VecNeg expects 1 operand")
        v = encode_expr(args[0], env, z3)
        if not isinstance(v, list):
            raise SmtError("VecNeg operand must be vector")
        return [-x for x in v]

    if op in {"<<", "VecAddRot", "VecMinusRot", "VecMulRot"}:
        if len(args) != 2:
            raise SmtError(f"{op} expects 2 operands (vector, shift)")
        v = encode_expr(args[0], env, z3)
        k = args[1]
        if not isinstance(v, list):
            raise SmtError(f"{op} first operand must be vector")
        if not isinstance(k, Const):
            raise SmtError(f"{op} shift must be Const int")
        if len(v) == 0:
            raise SmtError(f"{op} vector operand cannot be empty")
        k_norm = k.value % len(v)
        rot = v[k_norm:] + v[:k_norm]
        if op == "<<":
            return rot
        if op == "VecAddRot":
            return [x + y for x, y in zip(v, rot)]
        if op == "VecMinusRot":
            return [x - y for x, y in zip(v, rot)]
        if op == "VecMulRot":
            return [x * y for x, y in zip(v, rot)]

    raise SmtError(f"Unsupported operator '{op}'")


def _extract_counterexample(solver: Any, env: Dict[str, Any]) -> Dict[str, Any]:
    try:
        model = solver.model()
        cex: Dict[str, Any] = {}
        for name, sym in env.items():
            val = model.evaluate(sym, model_completion=True)
            try:
                cex[name] = val.as_long()
            except Exception:
                cex[name] = str(val)
        return cex
    except Exception:
        return {}


SmtStatus = Literal["proved", "disproved", "inconclusive", "invalid"]


ExternalSolverStatus = Literal["sat", "unsat", "unknown", "unavailable", "timeout", "error"]


@dataclass(frozen=True)
class ExternalSolverResult:
    solver: str
    status: ExternalSolverStatus
    raw_output: Optional[str] = None
    error: Optional[str] = None
    version: Optional[str] = None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "solver": self.solver,
            "status": self.status,
            "raw_output": self.raw_output,
            "error": self.error,
            "version": self.version,
        }


@dataclass(frozen=True)
class SmtResult:
    status: SmtStatus
    message: str
    counterexample: Optional[Dict[str, Any]] = field(default=None)
    reason_unknown: Optional[str] = field(default=None)
    smt2_query: Optional[str] = field(default=None)
    corroboration: Optional[List[ExternalSolverResult]] = field(default=None)
    backend: str = "z3"

    @property
    def equivalent(self) -> bool:
        return self.status == "proved"


def _solver_command(solver: str) -> Optional[List[str]]:
    if solver == "cvc5":
        return ["cvc5", "--lang=smt2", "--produce-models"]
    if solver == "z3":
        return ["z3", "-smt2", "-in"]
    return None


def _parse_solver_output(text: str) -> Optional[str]:
    for line in text.splitlines():
        token = line.strip().lower()
        if token in {"sat", "unsat", "unknown"}:
            return token
    return None


def _solver_version(solver: str) -> Optional[str]:
    cmd = _solver_command(solver)
    if cmd is None:
        return None
    binary = cmd[0]
    if shutil.which(binary) is None:
        return None
    try:
        proc = subprocess.run(
            [binary, "--version"],
            text=True,
            capture_output=True,
            timeout=2.0,
            check=False,
        )
    except Exception:
        return None
    combined = "\n".join(part for part in [proc.stdout, proc.stderr] if part).strip()
    if len(combined) == 0:
        return None
    first_line = combined.splitlines()[0].strip()
    return first_line[:200] if len(first_line) > 200 else first_line


def _run_external_solver(solver: str, smt2_query: str, timeout_ms: int) -> ExternalSolverResult:
    logger.debug(
        "Running external solver corroboration | solver=%s timeout_ms=%d query_chars=%d",
        solver,
        timeout_ms,
        len(smt2_query),
    )
    cmd = _solver_command(solver)
    version = _solver_version(solver)
    if cmd is None:
        logger.warning("Unsupported external solver requested | solver=%s", solver)
        return ExternalSolverResult(
            solver=solver,
            status="error",
            error="unsupported solver",
            version=version,
        )
    if shutil.which(cmd[0]) is None:
        logger.info("External solver unavailable | solver=%s binary=%s", solver, cmd[0])
        return ExternalSolverResult(
            solver=solver,
            status="unavailable",
            error=f"solver binary '{cmd[0]}' not found",
            version=version,
        )

    timeout_s: Optional[float] = None if timeout_ms <= 0 else max(timeout_ms / 1000.0, 0.001)
    try:
        proc = subprocess.run(
            cmd,
            input=smt2_query,
            text=True,
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        logger.warning("External solver timed out | solver=%s timeout_ms=%d", solver, timeout_ms)
        return ExternalSolverResult(solver=solver, status="timeout", error="timeout", version=version)
    except Exception as exc:
        logger.warning("External solver invocation failed | solver=%s error=%s", solver, exc)
        return ExternalSolverResult(solver=solver, status="error", error=str(exc), version=version)

    combined = "\n".join(part for part in [proc.stdout, proc.stderr] if part).strip()
    parsed = _parse_solver_output(combined)
    if parsed in {"sat", "unsat", "unknown"}:
        logger.debug("External solver completed | solver=%s status=%s", solver, parsed)
        return ExternalSolverResult(
            solver=solver,
            status=parsed,
            raw_output=combined[:4000] if combined else None,
            version=version,
        )

    status: ExternalSolverStatus = "error" if proc.returncode != 0 else "unknown"
    logger.warning(
        "External solver returned unrecognized output | solver=%s exit=%d status=%s",
        solver,
        proc.returncode,
        status,
    )
    return ExternalSolverResult(
        solver=solver,
        status=status,
        raw_output=combined[:4000] if combined else None,
        error=f"unrecognized solver output (exit={proc.returncode})",
        version=version,
    )


def _run_corroboration(
    solvers: Sequence[str],
    smt2_query: Optional[str],
    timeout_ms: int,
) -> List[ExternalSolverResult]:
    if smt2_query is None or len(solvers) == 0:
        return []
    return [_run_external_solver(solver, smt2_query, timeout_ms) for solver in solvers]


def _has_corroboration_conflict(primary_status: SmtStatus, corroboration: Sequence[ExternalSolverResult]) -> bool:
    expected: Optional[str] = None
    if primary_status == "proved":
        expected = "unsat"
    elif primary_status == "disproved":
        expected = "sat"
    if expected is None:
        return False

    for result in corroboration:
        if result.status in {"sat", "unsat"} and result.status != expected:
            return True
    return False


def _format_corroboration(corroboration: Sequence[ExternalSolverResult]) -> str:
    if len(corroboration) == 0:
        return ""
    pieces = [f"{r.solver}={r.status}" for r in corroboration]
    return ", ".join(pieces)


def check_equivalence(
    expr_a: Expr,
    expr_b: Expr,
    contract: Optional[EquivalenceContract] = None,
    timeout_ms: int = 5000,
    corroborate_with: Optional[Sequence[str]] = ("cvc5",),
) -> SmtResult:
    logger.info(
        "SMT check start | timeout_ms=%d corroborate_with=%s",
        timeout_ms,
        list(corroborate_with) if corroborate_with is not None else [],
    )
    if contract is None:
        contract = input_projection_contract()
    if not isinstance(contract, EquivalenceContract):
        logger.warning("SMT check invalid contract type=%s", type(contract).__name__)
        return SmtResult("invalid", "contract must be an EquivalenceContract")
    if not isinstance(timeout_ms, int) or timeout_ms < 0:
        logger.warning("SMT check invalid timeout_ms=%r", timeout_ms)
        return SmtResult("invalid", f"timeout_ms must be a non-negative int, got {timeout_ms!r}")
    if corroborate_with is None:
        corroborate_with = ()
    if isinstance(corroborate_with, (str, bytes)) or not isinstance(corroborate_with, Sequence):
        logger.warning("SMT check invalid corroborate_with type=%s", type(corroborate_with).__name__)
        return SmtResult("invalid", "corroborate_with must be a sequence of solver names")
    if not all(isinstance(name, str) for name in corroborate_with):
        logger.warning("SMT check invalid corroborate_with entries")
        return SmtResult("invalid", "corroborate_with entries must be strings")

    try:
        type_a = validate_chehab(expr_a)
        type_b = validate_chehab(expr_b)
    except ValidationError as exc:
        logger.warning("SMT check type validation failed: %s", exc)
        return SmtResult("invalid", f"Validation failed: {exc}")

    width_a = _type_width(type_a)
    width_b = _type_width(type_b)
    try:
        resolved = contract.resolve(width_a, width_b)
    except ContractError as exc:
        logger.warning("SMT check contract resolution failed: %s", exc)
        return SmtResult(
            "invalid",
            (
                "Contract resolution failed: "
                f"{exc} (left={_format_type(type_a)}, right={_format_type(type_b)})"
            ),
        )

    try:
        z3 = _require_z3()
    except SmtError as exc:
        logger.warning("SMT check unavailable: %s", exc)
        return SmtResult("inconclusive", f"SMT unavailable: {exc}")

    env: Dict[str, Any] = {}
    try:
        a_enc = encode_expr(expr_a, env, z3)
        b_enc = encode_expr(expr_b, env, z3)
    except SmtError as exc:
        logger.warning("SMT encoding error: %s", exc)
        return SmtResult("invalid", f"Encoding error: {exc}")

    try:
        a_obs = apply_adapter_generic(
            resolved.left,
            _as_vector(a_enc),
            add_fn=lambda x, y: x + y,
            mul_const_fn=lambda c, v: z3.IntVal(c) * v,
            zero_fn=lambda: z3.IntVal(0),
        )
        b_obs = apply_adapter_generic(
            resolved.right,
            _as_vector(b_enc),
            add_fn=lambda x, y: x + y,
            mul_const_fn=lambda c, v: z3.IntVal(c) * v,
            zero_fn=lambda: z3.IntVal(0),
        )
    except ContractError as exc:
        logger.warning("SMT adapter application error: %s", exc)
        return SmtResult("invalid", f"Adapter application error: {exc}")

    if len(a_obs) != len(b_obs):
        logger.warning("SMT internal adapter output mismatch | left=%d right=%d", len(a_obs), len(b_obs))
        return SmtResult(
            "invalid",
            f"Internal error: adapter output width mismatch ({len(a_obs)} vs {len(b_obs)})",
        )

    neq_lanes = [x != y for x, y in zip(a_obs, b_obs)]
    neq_constraint = z3.BoolVal(False) if len(neq_lanes) == 0 else z3.Or(neq_lanes)

    solver = z3.Solver()
    solver.set("timeout", timeout_ms)
    solver.add(neq_constraint)
    try:
        smt2_query = solver.to_smt2()
    except Exception:
        smt2_query = None

    res = solver.check()
    corroboration = _run_corroboration(corroborate_with, smt2_query, timeout_ms)
    logger.info(
        "SMT solver finished | z3_result=%s corroboration_count=%d",
        res,
        len(corroboration),
    )
    corroboration_msg = _format_corroboration(corroboration)
    corroboration_suffix = f"; corroboration: {corroboration_msg}" if corroboration_msg else ""

    if res == z3.unsat:
        if _has_corroboration_conflict("proved", corroboration):
            logger.warning("SMT corroboration conflict for proved result")
            return SmtResult(
                "inconclusive",
                (
                    f"SMT backend disagreement under contract '{contract.name}'"
                    f"{corroboration_suffix}"
                ),
                smt2_query=smt2_query,
                corroboration=corroboration,
            )
        return SmtResult(
            "proved",
            (
                f"SMT proved equivalence under contract '{contract.name}'"
                f"{corroboration_suffix}"
            ),
            smt2_query=smt2_query,
            corroboration=corroboration,
        )
    if res == z3.sat:
        cex = _extract_counterexample(solver, env)
        if _has_corroboration_conflict("disproved", corroboration):
            logger.warning("SMT corroboration conflict for disproved result")
            return SmtResult(
                "inconclusive",
                (
                    f"SMT backend disagreement under contract '{contract.name}'"
                    f"{corroboration_suffix}"
                ),
                counterexample=cex,
                smt2_query=smt2_query,
                corroboration=corroboration,
            )
        return SmtResult(
            "disproved",
            (
                f"SMT found a counterexample under contract '{contract.name}'"
                f"{corroboration_suffix}"
            ),
            counterexample=cex,
            smt2_query=smt2_query,
            corroboration=corroboration,
        )

    reason: Optional[str] = None
    try:
        reason = solver.reason_unknown()
    except Exception:
        reason = None
    if reason:
        logger.info("SMT returned unknown with reason | reason=%s", reason)
        return SmtResult(
            "inconclusive",
            (
                f"SMT returned unknown under contract '{contract.name}' (reason: {reason})"
                f"{corroboration_suffix}"
            ),
            reason_unknown=reason,
            smt2_query=smt2_query,
            corroboration=corroboration,
        )
    logger.info("SMT returned unknown without reason")
    return SmtResult(
        "inconclusive",
        f"SMT returned unknown under contract '{contract.name}'{corroboration_suffix}",
        smt2_query=smt2_query,
        corroboration=corroboration,
    )
