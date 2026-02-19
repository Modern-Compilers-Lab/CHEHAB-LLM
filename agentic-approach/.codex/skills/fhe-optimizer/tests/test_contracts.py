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
)


class ContractTests(unittest.TestCase):
    def test_adapter_roundtrip_dict(self) -> None:
        adapters = [
            OutputAdapter("identity"),
            OutputAdapter("lane", lane=0),
            OutputAdapter("broadcast", width=4),
            OutputAdapter("sum", coeffs=(1, -2, 3)),
            OutputAdapter("permute", perm=(2, 0, 1)),
        ]
        for adapter in adapters:
            with self.subTest(kind=adapter.kind):
                restored = adapter_from_dict(adapter_to_dict(adapter))
                self.assertEqual(restored, adapter)

    def test_contract_roundtrip_dict(self) -> None:
        contract = EquivalenceContract(
            left=OutputAdapter("sum", coeffs=(1, 2, 3)),
            right=OutputAdapter("lane", lane=1),
            name="sum_vs_lane",
        )
        restored = contract_from_dict(contract_to_dict(contract))
        self.assertEqual(restored, contract)

    def test_resolve_infers_broadcast_width_left(self) -> None:
        contract = EquivalenceContract(
            left=OutputAdapter("broadcast", width=None),
            right=OutputAdapter("identity"),
            name="infer_left",
        )
        resolved = contract.resolve(1, 4)
        self.assertEqual(resolved.left.width, 4)
        self.assertEqual(resolved.output_width, 4)

    def test_resolve_infers_broadcast_width_right(self) -> None:
        contract = EquivalenceContract(
            left=OutputAdapter("identity"),
            right=OutputAdapter("broadcast", width=None),
            name="infer_right",
        )
        resolved = contract.resolve(5, 1)
        self.assertEqual(resolved.right.width, 5)
        self.assertEqual(resolved.output_width, 5)

    def test_resolve_rejects_uninferrable_broadcast_pair(self) -> None:
        contract = EquivalenceContract(
            left=OutputAdapter("broadcast", width=None),
            right=OutputAdapter("broadcast", width=None),
            name="both_dynamic",
        )
        with self.assertRaises(ContractError):
            contract.resolve(1, 1)

    def test_sum_coeff_length_mismatch_is_rejected(self) -> None:
        adapter = OutputAdapter("sum", coeffs=(1, 2))
        with self.assertRaises(ContractError):
            adapter.output_width(3)

    def test_permute_out_of_range_is_rejected(self) -> None:
        adapter = OutputAdapter("permute", perm=(0, 3))
        with self.assertRaises(ContractError):
            adapter.output_width(3)

    def test_apply_adapter_values_default_sum_uses_all_ones(self) -> None:
        adapter = OutputAdapter("sum", coeffs=None)
        self.assertEqual(apply_adapter_values(adapter, [2, 3, 4]), [9])

    def test_contract_from_dict_rejects_invalid_shape(self) -> None:
        with self.assertRaises(ContractError):
            contract_from_dict({"name": "bad"})  # missing left/right

        with self.assertRaises(ContractError):
            adapter_from_dict({"kind": "lane", "lane": "0"})  # wrong lane type

        with self.assertRaises(ContractError):
            adapter_from_dict({"kind": "sum", "coeffs": [1, "x"]})  # wrong coeff type


if __name__ == "__main__":
    unittest.main()

