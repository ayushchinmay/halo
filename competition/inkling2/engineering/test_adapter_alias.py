"""Negative controls for the adapter-only Mini alias proof."""

import unittest

from engineering.probe_adapter_alias import Factor, delta, factor_shapes, rekey, sparse


class AliasTests(unittest.TestCase):
    def setUp(self):
        self.stem = "base_model.model.model.language_model.layers.0.self_attn.relative_position_bias.linear"
        self.a, self.b = (f"{self.stem}.lora_{side}.weight" for side in "AB")
        self.shapes = {self.a: (16, 3), self.b: (5, 16)}
        self.factors = {self.a: sparse((16, 3), 14, 2, 3.0), self.b: sparse((5, 16), 4, 14, -2.0)}

    def test_exact_alias_keeps_oriented_nonzero_delta(self):
        renamed = rekey(self.factors, self.shapes)
        a, b = [renamed[k.replace(".relative_position_bias.", ".r_proj.")] for k in (self.a, self.b)]
        self.assertEqual((delta(a, b, 4, 2), delta(a, b, 3, 2)), (-12.0, 0.0))
        self.assertEqual((a.payload, b.payload), tuple(v.payload for v in self.factors.values()))

    def test_refuses_missing_unexpected_and_prealiased_rosters(self):
        for factors in ({self.a: self.factors[self.a]}, dict(self.factors, unexpected=self.factors[self.a]),
                        {k.replace(".relative_position_bias.", ".r_proj."): v for k, v in self.factors.items()}):
            with self.subTest(keys=list(factors)), self.assertRaisesRegex(ValueError, "roster"):
                rekey(factors, self.shapes)

    def test_refuses_transpose_or_truncated_factor(self):
        for value in (Factor((3, 16), self.factors[self.a].payload), Factor((16, 3), b"\x00")):
            with self.subTest(shape=value.shape), self.assertRaisesRegex(ValueError, "shape or F32 extent"):
                rekey({**self.factors, self.a: value}, self.shapes)

    def test_refuses_unpinned_stock_header(self):
        with self.assertRaisesRegex(ValueError, "exact pinned"):
            factor_shapes(b"{}")


if __name__ == "__main__":
    unittest.main()
