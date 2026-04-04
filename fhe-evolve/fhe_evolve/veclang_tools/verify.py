from __future__ import annotations

from dataclasses import dataclass, replace
import json
import logging
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple
import random

from .ast import Expr, to_sexpr
from .contracts import (
    ContractError,
    EquivalenceContract,
    ResolvedContract,
    apply_adapter_generic,
    apply_adapter_values,
    input_projection_contract,
)
from .normal_form import (
    SymbolicComplexityError,
    SymbolicError,
    SymbolicLimits,
    encode_polynomial_expr,
    poly_add,
    poly_is_equal,
    poly_scale,
    poly_to_string,
)
from .parser import ParseError, parse_sexpr
from .proof_artifacts import sha256_text, write_artifacts
from .semantics import ValidationError, collect_variables, evaluate_expr, validate_chehab
from .smt import SmtResult, check_equivalence

logger = logging.getLogger(__name__)


VerifyStatus = Literal["proved", "disproved", "inconclusive", "invalid"]


@dataclass(frozen=True)
class VerifyResult:
    status: VerifyStatus
    message: str
    counterexample: Optional[Dict[str, Any]] = None
    smt_result: Optional[SmtResult] = None
    proof_artifact_dir: Optional[str] = None
    proof_manifest_path: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.status == "proved"


def _as_value_vector(value) -> List[int]:
    if isinstance(value, list):
        out: List[int] = []
        for item in value:
            if not isinstance(item, int):
                raise ValueError(f"Expected integer lane value, got {item!r}")
            out.append(item)
        return out
    if not isinstance(value, int):
        raise ValueError(f"Expected integer scalar value, got {value!r}")
    return [value]


def _resolve_contract(a: Expr, b: Expr, contract: EquivalenceContract) -> ResolvedContract:
    type_a = validate_chehab(a)
    type_b = validate_chehab(b)
    width_a = 1 if type_a.kind == "scalar" else int(type_a.vec_len or 0)
    width_b = 1 if type_b.kind == "scalar" else int(type_b.vec_len or 0)
    if width_a <= 0 or width_b <= 0:
        raise ContractError(f"Invalid inferred widths: left={width_a}, right={width_b}")
    return contract.resolve(width_a, width_b)


def _poly_digest(poly: Dict[Tuple[Tuple[str, int], ...], int]) -> str:
    rows: List[List[Any]] = []
    for mon, coeff in sorted(poly.items(), key=lambda item: item[0]):
        rows.append([[[var, exp] for var, exp in mon], coeff])
    blob = json.dumps(rows, sort_keys=True, separators=(",", ":"))
    return sha256_text(blob)


def _symbolic_certificate(
    left_obs: Sequence[Dict[Tuple[Tuple[str, int], ...], int]],
    right_obs: Sequence[Dict[Tuple[Tuple[str, int], ...], int]],
) -> Dict[str, Any]:
    lanes: List[Dict[str, Any]] = []
    all_equal = True
    for idx, (lp, rp) in enumerate(zip(left_obs, right_obs)):
        lane_equal = poly_is_equal(lp, rp)
        if not lane_equal:
            all_equal = False
        lanes.append(
            {
                "lane": idx,
                "equal": lane_equal,
                "left_sha256": _poly_digest(lp),
                "right_sha256": _poly_digest(rp),
                "left_preview": poly_to_string(lp),
                "right_preview": poly_to_string(rp),
            }
        )
    return {
        "kind": "symbolic_polynomial_certificate",
        "lane_count": len(lanes),
        "all_lanes_equal": all_equal,
        "lanes": lanes,
    }


def _symbolic_check(
    a: Expr,
    b: Expr,
    resolved: ResolvedContract,
    limits: SymbolicLimits,
) -> Tuple[VerifyResult, Dict[str, Any]]:
    left_poly = encode_polynomial_expr(a, limits)
    right_poly = encode_polynomial_expr(b, limits)

    left_obs = apply_adapter_generic(
        resolved.left,
        left_poly,
        add_fn=lambda x, y: poly_add(x, y, limits),
        mul_const_fn=lambda c, v: poly_scale(c, v),
        zero_fn=lambda: {},
    )
    right_obs = apply_adapter_generic(
        resolved.right,
        right_poly,
        add_fn=lambda x, y: poly_add(x, y, limits),
        mul_const_fn=lambda c, v: poly_scale(c, v),
        zero_fn=lambda: {},
    )

    if len(left_obs) != len(right_obs):
        return (
            VerifyResult(
                "invalid",
                f"Internal symbolic mismatch after adapter application: {len(left_obs)} vs {len(right_obs)}",
            ),
            {
                "kind": "symbolic_polynomial_certificate",
                "lane_count": min(len(left_obs), len(right_obs)),
                "all_lanes_equal": False,
                "lanes": [],
            },
        )

    certificate = _symbolic_certificate(left_obs, right_obs)

    for i, (lp, rp) in enumerate(zip(left_obs, right_obs)):
        if not poly_is_equal(lp, rp):
            return (
                VerifyResult(
                    "disproved",
                    (
                        f"Symbolic proof found mismatch at lane {i}: "
                        f"left={poly_to_string(lp)} vs right={poly_to_string(rp)}"
                    ),
                ),
                certificate,
            )

    return VerifyResult("proved", "Symbolic normalization proved contract equivalence"), certificate


def _attach_artifacts(
    result: VerifyResult,
    *,
    proof_output_dir: Optional[str],
    expr_a_text: str,
    expr_b_text: str,
    contract: EquivalenceContract,
    config: Dict[str, Any],
    random_stage: Dict[str, Any],
    symbolic_stage: Dict[str, Any],
    smt_stage: Dict[str, Any],
    smt2_query: Optional[str],
    symbolic_certificate: Optional[Dict[str, Any]],
) -> VerifyResult:
    if proof_output_dir is None:
        return result
    try:
        paths = write_artifacts(
            proof_output_dir,
            expr_a_text=expr_a_text,
            expr_b_text=expr_b_text,
            contract=contract,
            verify_status=result.status,
            verify_message=result.message,
            config=config,
            random_stage=random_stage,
            symbolic_stage=symbolic_stage,
            smt_stage=smt_stage,
            smt2_query=smt2_query,
            symbolic_certificate=symbolic_certificate,
            counterexample=result.counterexample,
        )
        return replace(
            result,
            proof_artifact_dir=paths["artifact_dir"],
            proof_manifest_path=paths["manifest_path"],
        )
    except Exception as exc:
        logger.warning("Proof artifact emission failed | output_dir=%s error=%s", proof_output_dir, exc)
        return replace(
            result,
            message=f"{result.message}; proof artifact emission failed: {exc}",
        )


def verify_equivalence(
    expr_a: str | Expr,
    expr_b: str | Expr,
    contract: Optional[EquivalenceContract] = None,
    trials: int = 50,
    seed: int = 0,
    smt_timeout_ms: int = 5000,
    symbolic_limits: SymbolicLimits = SymbolicLimits(),
    smt_corroborate_with: Optional[Sequence[str]] = ("cvc5",),
    proof_output_dir: Optional[str] = None,
) -> VerifyResult:
    logger.info(
        "verify_equivalence start | trials=%d seed=%d smt_timeout_ms=%d proof_output_dir=%s",
        trials,
        seed,
        smt_timeout_ms,
        proof_output_dir,
    )
    if contract is None:
        contract = input_projection_contract()
    if not isinstance(contract, EquivalenceContract):
        logger.warning("verify_equivalence invalid contract type=%s", type(contract).__name__)
        return VerifyResult("invalid", "contract must be an EquivalenceContract")
    if not isinstance(trials, int) or trials < 0:
        logger.warning("verify_equivalence invalid trials=%r", trials)
        return VerifyResult("invalid", f"trials must be a non-negative int, got {trials!r}")
    if not isinstance(seed, int):
        logger.warning("verify_equivalence invalid seed=%r", seed)
        return VerifyResult("invalid", f"seed must be an int, got {seed!r}")
    if not isinstance(smt_timeout_ms, int) or smt_timeout_ms < 0:
        logger.warning("verify_equivalence invalid smt_timeout_ms=%r", smt_timeout_ms)
        return VerifyResult("invalid", f"smt_timeout_ms must be a non-negative int, got {smt_timeout_ms!r}")
    if smt_corroborate_with is not None:
        if isinstance(smt_corroborate_with, (str, bytes)) or not isinstance(
            smt_corroborate_with, Sequence
        ):
            logger.warning(
                "verify_equivalence invalid smt_corroborate_with type=%s",
                type(smt_corroborate_with).__name__,
            )
            return VerifyResult("invalid", "smt_corroborate_with must be a sequence of solver names")
        if not all(isinstance(name, str) for name in smt_corroborate_with):
            logger.warning("verify_equivalence invalid smt_corroborate_with entries")
            return VerifyResult("invalid", "smt_corroborate_with entries must be strings")

    try:
        a = parse_sexpr(expr_a) if isinstance(expr_a, str) else expr_a
        b = parse_sexpr(expr_b) if isinstance(expr_b, str) else expr_b
    except ParseError as exc:
        logger.warning("verify_equivalence parse error: %s", exc)
        return VerifyResult("invalid", f"Parse error: {exc}")

    expr_a_text = to_sexpr(a)
    expr_b_text = to_sexpr(b)
    config = {
        "trials": trials,
        "seed": seed,
        "smt_timeout_ms": smt_timeout_ms,
        "symbolic_limits": {
            "max_terms_per_poly": symbolic_limits.max_terms_per_poly,
            "max_total_terms": symbolic_limits.max_total_terms,
        },
        "smt_corroborate_with": list(smt_corroborate_with) if smt_corroborate_with is not None else [],
    }
    random_stage: Dict[str, Any] = {
        "status": "not_run",
        "executed_trials": 0,
    }
    symbolic_stage: Dict[str, Any] = {
        "status": "not_run",
    }
    smt_stage: Dict[str, Any] = {
        "status": "not_run",
    }
    symbolic_certificate: Optional[Dict[str, Any]] = None
    smt2_query: Optional[str] = None

    try:
        resolved = _resolve_contract(a, b, contract)
    except (ValidationError, ContractError) as exc:
        logger.warning("verify_equivalence contract/type validation failed: %s", exc)
        result = VerifyResult("invalid", f"Contract/type validation failed: {exc}")
        return _attach_artifacts(
            result,
            proof_output_dir=proof_output_dir,
            expr_a_text=expr_a_text,
            expr_b_text=expr_b_text,
            contract=contract,
            config=config,
            random_stage=random_stage,
            symbolic_stage=symbolic_stage,
            smt_stage=smt_stage,
            smt2_query=smt2_query,
            symbolic_certificate=symbolic_certificate,
        )

    vars_all: List[str] = sorted(collect_variables(a) | collect_variables(b))
    rng = random.Random(seed)
    edge_values = [0, 1, -1, 2, -2]
    random_stage["status"] = "running"
    for i in range(trials):
        if i < len(edge_values):
            # Deterministic mixed edge assignments improve bug-finding compared to all-vars-equal.
            env = {
                v: edge_values[(i + idx) % len(edge_values)]
                for idx, v in enumerate(vars_all)
            }
        else:
            env = {v: rng.randint(-10000, 10000) for v in vars_all}
        try:
            va = _as_value_vector(evaluate_expr(a, env))
            vb = _as_value_vector(evaluate_expr(b, env))
            left_obs = apply_adapter_values(resolved.left, va)
            right_obs = apply_adapter_values(resolved.right, vb)
        except Exception as exc:
            logger.warning("verify_equivalence random stage failed | trial=%d error=%s", i + 1, exc)
            random_stage.update({"status": "invalid", "executed_trials": i + 1})
            result = VerifyResult("invalid", f"Evaluation failed on trial {i + 1}: {exc}")
            return _attach_artifacts(
                result,
                proof_output_dir=proof_output_dir,
                expr_a_text=expr_a_text,
                expr_b_text=expr_b_text,
                contract=contract,
                config=config,
                random_stage=random_stage,
                symbolic_stage=symbolic_stage,
                smt_stage=smt_stage,
                smt2_query=smt2_query,
                symbolic_certificate=symbolic_certificate,
            )
        if left_obs != right_obs:
            logger.info("verify_equivalence disproved in random stage | trial=%d", i + 1)
            random_stage.update(
                {
                    "status": "disproved",
                    "executed_trials": i + 1,
                    "failed_trial": i + 1,
                    "observed_left": left_obs,
                    "observed_right": right_obs,
                }
            )
            result = VerifyResult(
                "disproved",
                (
                    f"Random contract check failed at trial {i + 1} with assignments {env}: "
                    f"observed {left_obs} vs {right_obs}"
                ),
                counterexample=env,
            )
            return _attach_artifacts(
                result,
                proof_output_dir=proof_output_dir,
                expr_a_text=expr_a_text,
                expr_b_text=expr_b_text,
                contract=contract,
                config=config,
                random_stage=random_stage,
                symbolic_stage=symbolic_stage,
                smt_stage=smt_stage,
                smt2_query=smt2_query,
                symbolic_certificate=symbolic_certificate,
            )

    random_stage.update({"status": "passed", "executed_trials": trials})

    symbolic_skip_reason: Optional[str] = None
    try:
        symbolic_stage["status"] = "running"
        symbolic_res, symbolic_certificate = _symbolic_check(a, b, resolved, symbolic_limits)
        symbolic_stage.update({"status": symbolic_res.status, "message": symbolic_res.message})
        logger.info("verify_equivalence symbolic stage result | status=%s", symbolic_res.status)
        if symbolic_res.status in {"proved", "disproved", "invalid"}:
            return _attach_artifacts(
                symbolic_res,
                proof_output_dir=proof_output_dir,
                expr_a_text=expr_a_text,
                expr_b_text=expr_b_text,
                contract=contract,
                config=config,
                random_stage=random_stage,
                symbolic_stage=symbolic_stage,
                smt_stage=smt_stage,
                smt2_query=smt2_query,
                symbolic_certificate=symbolic_certificate,
            )
    except SymbolicComplexityError as exc:
        symbolic_skip_reason = f"symbolic path skipped due to complexity: {exc}"
        symbolic_stage.update({"status": "skipped", "reason": symbolic_skip_reason})
        logger.info("verify_equivalence symbolic stage skipped due to complexity: %s", exc)
    except SymbolicError as exc:
        symbolic_skip_reason = f"symbolic path skipped: {exc}"
        symbolic_stage.update({"status": "skipped", "reason": symbolic_skip_reason})
        logger.info("verify_equivalence symbolic stage skipped: %s", exc)

    smt_res = check_equivalence(
        a,
        b,
        contract=contract,
        timeout_ms=smt_timeout_ms,
        corroborate_with=smt_corroborate_with,
    )
    logger.info(
        "verify_equivalence SMT stage result | status=%s backend=%s reason_unknown=%s",
        smt_res.status,
        smt_res.backend,
        smt_res.reason_unknown,
    )
    smt2_query = smt_res.smt2_query
    smt_stage = {
        "status": smt_res.status,
        "message": smt_res.message,
        "backend": smt_res.backend,
        "reason_unknown": smt_res.reason_unknown,
        "corroboration": (
            [entry.as_dict() for entry in smt_res.corroboration]
            if smt_res.corroboration is not None
            else []
        ),
    }
    base_msg = smt_res.message
    if symbolic_skip_reason is not None:
        base_msg = f"{symbolic_skip_reason}; {base_msg}"

    if smt_res.status == "proved":
        result = VerifyResult("proved", base_msg, smt_result=smt_res)
    elif smt_res.status == "disproved":
        result = VerifyResult(
            "disproved",
            base_msg,
            counterexample=smt_res.counterexample,
            smt_result=smt_res,
        )
    elif smt_res.status == "invalid":
        result = VerifyResult("invalid", base_msg, smt_result=smt_res)
    else:
        result = VerifyResult(
            "inconclusive",
            f"{base_msg} (note: {trials} random contract checks passed)",
            smt_result=smt_res,
        )

    logger.info("verify_equivalence completed | final_status=%s", result.status)
    return _attach_artifacts(
        result,
        proof_output_dir=proof_output_dir,
        expr_a_text=expr_a_text,
        expr_b_text=expr_b_text,
        contract=contract,
        config=config,
        random_stage=random_stage,
        symbolic_stage=symbolic_stage,
        smt_stage=smt_stage,
        smt2_query=smt2_query,
        symbolic_certificate=symbolic_certificate,
    )
