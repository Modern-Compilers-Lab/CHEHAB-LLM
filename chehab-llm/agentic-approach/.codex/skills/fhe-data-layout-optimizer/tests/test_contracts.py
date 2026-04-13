from __future__ import annotations

import unittest

from tools.contracts import (
    ContractError,
    EquivalenceContract,
    OutputAdapter,
    adapter_from_dict,
    adapter_to_dict,
    apply_adapter_values,
    contract_from_dict,
    contract_to_dict,
    input_projection_contract,
)


class ContractTests(unittest.TestCase):
    def test_adapter_roundtrip_dict(self) -> None:
        adapters = [
            OutputAdapter("identity"),
            OutputAdapter("input_projection", width=4),
        ]
        for adapter in adapters:
            with self.subTest(kind=adapter.kind):
                restored = adapter_from_dict(adapter_to_dict(adapter))
                self.assertEqual(restored, adapter)

    def test_contract_roundtrip_dict(self) -> None:
        contract = EquivalenceContract(
            left=OutputAdapter("identity"),
            right=OutputAdapter("input_projection", width=1),
            name="scalar_prefix",
        )
        restored = contract_from_dict(contract_to_dict(contract))
        self.assertEqual(restored, contract)

    def test_resolve_infers_projection_width_to_smaller_side(self) -> None:
        resolved = input_projection_contract().resolve(4, 6)
        self.assertIsNone(resolved.left.width)
        self.assertEqual(resolved.right.width, 4)
        self.assertEqual(resolved.output_width, 4)

    def test_resolve_infers_projection_width_for_single_projected_side(self) -> None:
        contract = EquivalenceContract(
            left=OutputAdapter("identity"),
            right=OutputAdapter("input_projection", width=None),
            name="infer_right_prefix",
        )
        resolved = contract.resolve(1, 5)
        self.assertEqual(resolved.right.width, 1)
        self.assertEqual(resolved.output_width, 1)

    def test_resolve_rejects_output_width_mismatch(self) -> None:
        contract = EquivalenceContract(
            left=OutputAdapter("identity"),
            right=OutputAdapter("input_projection", width=2),
            name="mismatch",
        )
        with self.assertRaises(ContractError):
            contract.resolve(3, 5)

    def test_resolve_rejects_left_width_greater_than_right_width(self) -> None:
        with self.assertRaises(ContractError):
            input_projection_contract().resolve(5, 3)

    def test_input_projection_width_larger_than_input_is_rejected(self) -> None:
        adapter = OutputAdapter("input_projection", width=4)
        with self.assertRaises(ContractError):
            adapter.output_width(3)

    def test_apply_adapter_values_input_projection_keeps_prefix(self) -> None:
        adapter = OutputAdapter("input_projection", width=2)
        self.assertEqual(apply_adapter_values(adapter, [2, 3, 4]), [2, 3])

    def test_contract_from_dict_rejects_invalid_shape(self) -> None:
        with self.assertRaises(ContractError):
            contract_from_dict({"name": "bad"})  # missing left/right

        with self.assertRaises(ContractError):
            adapter_from_dict({"kind": "input_projection", "width": "2"})  # wrong width type

        with self.assertRaises(ContractError):
            adapter_from_dict({"kind": "lane", "lane": 0})  # removed adapter kind


if __name__ == "__main__":
    unittest.main()
