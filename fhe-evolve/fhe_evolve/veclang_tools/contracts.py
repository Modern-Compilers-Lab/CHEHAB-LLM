from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Literal, Mapping, Optional, Sequence, Tuple


class ContractError(ValueError):
    pass


AdapterKind = Literal["identity", "lane", "broadcast", "sum", "permute"]


@dataclass(frozen=True)
class OutputAdapter:
    kind: AdapterKind
    lane: Optional[int] = None
    width: Optional[int] = None
    coeffs: Optional[Tuple[int, ...]] = None
    perm: Optional[Tuple[int, ...]] = None

    def output_width(self, input_width: int) -> int:
        if input_width <= 0:
            raise ContractError(f"Input width must be positive, got {input_width}")

        if self.kind == "identity":
            return input_width

        if self.kind == "lane":
            if self.lane is None:
                raise ContractError("lane adapter requires 'lane'")
            if self.lane < 0 or self.lane >= input_width:
                raise ContractError(f"lane index {self.lane} out of range for width {input_width}")
            return 1

        if self.kind == "broadcast":
            if input_width != 1:
                raise ContractError(f"broadcast adapter requires singleton input, got width {input_width}")
            if self.width is None or self.width <= 0:
                raise ContractError("broadcast adapter requires positive 'width'")
            return self.width

        if self.kind == "sum":
            if self.coeffs is None:
                return 1
            if len(self.coeffs) != input_width:
                raise ContractError(
                    f"sum adapter coeffs length mismatch: expected {input_width}, got {len(self.coeffs)}"
                )
            return 1

        if self.kind == "permute":
            if self.perm is None or len(self.perm) == 0:
                raise ContractError("permute adapter requires non-empty 'perm'")
            for idx in self.perm:
                if idx < 0 or idx >= input_width:
                    raise ContractError(f"permute index {idx} out of range for width {input_width}")
            return len(self.perm)

        raise ContractError(f"Unknown adapter kind '{self.kind}'")

    def with_width(self, width: int) -> "OutputAdapter":
        return OutputAdapter(
            kind=self.kind,
            lane=self.lane,
            width=width,
            coeffs=self.coeffs,
            perm=self.perm,
        )


@dataclass(frozen=True)
class ResolvedContract:
    left: OutputAdapter
    right: OutputAdapter
    output_width: int


@dataclass(frozen=True)
class EquivalenceContract:
    left: OutputAdapter
    right: OutputAdapter
    name: str = "custom"

    def resolve(self, left_width: int, right_width: int) -> ResolvedContract:
        if left_width <= 0 or right_width <= 0:
            raise ContractError(f"Widths must be positive, got {left_width} and {right_width}")

        left = self.left
        right = self.right

        left_static = _static_output_width(left, left_width)
        right_static = _static_output_width(right, right_width)

        if left.kind == "broadcast" and left.width is None:
            if left_width != 1:
                raise ContractError(
                    f"Left broadcast adapter requires singleton input, got width {left_width}"
                )
            if right_static is None:
                raise ContractError(
                    "Cannot infer broadcast width: right adapter output width is not statically known"
                )
            left = left.with_width(right_static)

        if right.kind == "broadcast" and right.width is None:
            if right_width != 1:
                raise ContractError(
                    f"Right broadcast adapter requires singleton input, got width {right_width}"
                )
            if left_static is None:
                left_static = left.output_width(left_width)
            right = right.with_width(left_static)

        left_out = left.output_width(left_width)
        right_out = right.output_width(right_width)
        if left_out != right_out:
            raise ContractError(
                f"Contract output width mismatch after adapters: left={left_out}, right={right_out}"
            )
        return ResolvedContract(left=left, right=right, output_width=left_out)


def _static_output_width(adapter: OutputAdapter, input_width: int) -> Optional[int]:
    if adapter.kind == "broadcast" and adapter.width is None:
        return None
    return adapter.output_width(input_width)


def strict_contract() -> EquivalenceContract:
    return EquivalenceContract(
        left=OutputAdapter("identity"),
        right=OutputAdapter("identity"),
        name="strict",
    )


def lane_contract(lane: int = 0) -> EquivalenceContract:
    return EquivalenceContract(
        left=OutputAdapter("lane", lane=lane),
        right=OutputAdapter("lane", lane=lane),
        name=f"lane[{lane}]",
    )


def singleton_broadcast_contract(singleton_side: Literal["left", "right"]) -> EquivalenceContract:
    if singleton_side == "left":
        return EquivalenceContract(
            left=OutputAdapter("broadcast", width=None),
            right=OutputAdapter("identity"),
            name="singleton_broadcast_left",
        )
    return EquivalenceContract(
        left=OutputAdapter("identity"),
        right=OutputAdapter("broadcast", width=None),
        name="singleton_broadcast_right",
    )


def contract_from_dict(raw: Mapping[str, Any]) -> EquivalenceContract:
    if not isinstance(raw, Mapping):
        raise ContractError("Contract must be a mapping")
    if "left" not in raw or "right" not in raw:
        raise ContractError("Contract must contain 'left' and 'right' adapters")
    return EquivalenceContract(
        left=adapter_from_dict(raw["left"]),
        right=adapter_from_dict(raw["right"]),
        name=str(raw.get("name", "custom")),
    )


def adapter_to_dict(adapter: OutputAdapter) -> Dict[str, Any]:
    out: Dict[str, Any] = {"kind": adapter.kind}
    if adapter.lane is not None:
        out["lane"] = adapter.lane
    if adapter.width is not None:
        out["width"] = adapter.width
    if adapter.coeffs is not None:
        out["coeffs"] = list(adapter.coeffs)
    if adapter.perm is not None:
        out["perm"] = list(adapter.perm)
    return out


def contract_to_dict(contract: EquivalenceContract) -> Dict[str, Any]:
    return {
        "name": contract.name,
        "left": adapter_to_dict(contract.left),
        "right": adapter_to_dict(contract.right),
    }


def adapter_from_dict(raw: Mapping[str, Any]) -> OutputAdapter:
    if not isinstance(raw, Mapping):
        raise ContractError("Adapter must be a mapping")
    kind = raw.get("kind")
    if not isinstance(kind, str):
        raise ContractError("Adapter requires string field 'kind'")

    lane = raw.get("lane")
    width = raw.get("width")
    coeffs = raw.get("coeffs")
    perm = raw.get("perm")

    if lane is not None and not isinstance(lane, int):
        raise ContractError("Adapter field 'lane' must be int")
    if width is not None and not isinstance(width, int):
        raise ContractError("Adapter field 'width' must be int")
    if coeffs is not None:
        if not isinstance(coeffs, (list, tuple)) or not all(isinstance(c, int) for c in coeffs):
            raise ContractError("Adapter field 'coeffs' must be list[int]")
        coeffs = tuple(coeffs)
    if perm is not None:
        if not isinstance(perm, (list, tuple)) or not all(isinstance(i, int) for i in perm):
            raise ContractError("Adapter field 'perm' must be list[int]")
        perm = tuple(perm)

    return OutputAdapter(
        kind=kind,  # type: ignore[arg-type]
        lane=lane,
        width=width,
        coeffs=coeffs,
        perm=perm,
    )


def apply_adapter_generic(
    adapter: OutputAdapter,
    values: Sequence[Any],
    *,
    add_fn: Callable[[Any, Any], Any],
    mul_const_fn: Callable[[int, Any], Any],
    zero_fn: Callable[[], Any],
) -> List[Any]:
    width = len(values)
    adapter.output_width(width)

    if adapter.kind == "identity":
        return list(values)

    if adapter.kind == "lane":
        assert adapter.lane is not None
        return [values[adapter.lane]]

    if adapter.kind == "broadcast":
        assert adapter.width is not None
        return [values[0] for _ in range(adapter.width)]

    if adapter.kind == "sum":
        coeffs = adapter.coeffs
        if coeffs is None:
            coeffs = tuple(1 for _ in range(width))
        acc = zero_fn()
        for c, v in zip(coeffs, values):
            acc = add_fn(acc, mul_const_fn(c, v))
        return [acc]

    if adapter.kind == "permute":
        assert adapter.perm is not None
        return [values[i] for i in adapter.perm]

    raise ContractError(f"Unhandled adapter kind '{adapter.kind}'")


def apply_adapter_values(adapter: OutputAdapter, values: Sequence[int]) -> List[int]:
    return apply_adapter_generic(
        adapter,
        values,
        add_fn=lambda a, b: a + b,
        mul_const_fn=lambda c, v: c * v,
        zero_fn=lambda: 0,
    )
