from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Literal, Mapping, Optional, Sequence


class ContractError(ValueError):
    pass


AdapterKind = Literal["identity", "input_projection"]


@dataclass(frozen=True)
class OutputAdapter:
    kind: AdapterKind
    width: Optional[int] = None

    def output_width(self, input_width: int) -> int:
        if input_width <= 0:
            raise ContractError(f"Input width must be positive, got {input_width}")

        if self.kind == "identity":
            if self.width is not None:
                raise ContractError("identity adapter does not accept 'width'")
            return input_width

        if self.kind == "input_projection":
            if self.width is None or self.width <= 0:
                raise ContractError("input_projection adapter requires positive 'width'")
            if self.width > input_width:
                raise ContractError(
                    f"input_projection width {self.width} exceeds input width {input_width}"
                )
            return self.width

        raise ContractError(f"Unknown adapter kind '{self.kind}'")

    def with_width(self, width: int) -> "OutputAdapter":
        return OutputAdapter(kind=self.kind, width=width)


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
        if left_width > right_width:
            raise ContractError(
                f"input projection requires left_width <= right_width, got {left_width} > {right_width}"
            )

        left = self.left
        right = self.right
        projected_width = left_width

        if left.kind == "input_projection" and left.width is None:
            left = left.with_width(projected_width)

        if right.kind == "input_projection" and right.width is None:
            right = right.with_width(projected_width)

        left_out = left.output_width(left_width)
        right_out = right.output_width(right_width)
        if left_out != right_out:
            raise ContractError(
                f"Contract output width mismatch after adapters: left={left_out}, right={right_out}"
            )
        return ResolvedContract(left=left, right=right, output_width=left_out)


def strict_contract() -> EquivalenceContract:
    return EquivalenceContract(
        left=OutputAdapter("identity"),
        right=OutputAdapter("identity"),
        name="strict",
    )


def input_projection_contract() -> EquivalenceContract:
    return EquivalenceContract(
        left=OutputAdapter("identity"),
        right=OutputAdapter("input_projection", width=None),
        name="input_projection",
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
    if adapter.width is not None:
        out["width"] = adapter.width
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
    if kind not in {"identity", "input_projection"}:
        raise ContractError(f"Unknown adapter kind '{kind}'")

    extra_fields = set(raw.keys()) - {"kind", "width"}
    if extra_fields:
        extras = ", ".join(sorted(extra_fields))
        raise ContractError(f"Unknown adapter fields: {extras}")

    width = raw.get("width")
    if width is not None and not isinstance(width, int):
        raise ContractError("Adapter field 'width' must be int")

    return OutputAdapter(
        kind=kind,  # type: ignore[arg-type]
        width=width,
    )


def apply_adapter_generic(
    adapter: OutputAdapter,
    values: Sequence[Any],
    *,
    add_fn: Callable[[Any, Any], Any],
    mul_const_fn: Callable[[int, Any], Any],
    zero_fn: Callable[[], Any],
) -> List[Any]:
    del add_fn, mul_const_fn, zero_fn

    width = len(values)
    adapter.output_width(width)

    if adapter.kind == "identity":
        return list(values)

    if adapter.kind == "input_projection":
        assert adapter.width is not None
        return list(values[: adapter.width])

    raise ContractError(f"Unhandled adapter kind '{adapter.kind}'")


def apply_adapter_values(adapter: OutputAdapter, values: Sequence[int]) -> List[int]:
    return apply_adapter_generic(
        adapter,
        values,
        add_fn=lambda a, b: a + b,
        mul_const_fn=lambda c, v: c * v,
        zero_fn=lambda: 0,
    )
