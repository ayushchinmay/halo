"""Exercise paired accounting with inert development outcomes only."""

import unittest

from pilot.paired_panel import summarize


def row(case, arm, outcome, seed=37):
    return {"case_id": case, "arm": arm, "outcome": outcome, "decode_seed": seed}


class PanelTests(unittest.TestCase):
    def setUp(self):
        self.cases = {"a": "math", "b": "math", "c": "tools"}
        self.rows = [row("a", "stock", "timeout"), row("a", "challenger", "success"),
                     row("b", "stock", "failure"), row("b", "challenger", "failure"),
                     row("c", "stock", "success"), row("c", "challenger", "timeout")]

    def test_timeout_counts_as_loss_and_family_macro_is_unweighted(self):
        result = summarize(self.cases, (37,), self.rows)
        self.assertEqual(result["pairs"], 3)
        self.assertEqual(result["by_family"]["math"]["stock_timeout"], 1)
        self.assertEqual(result["by_family"]["tools"]["paired_losses"], 1)
        self.assertEqual(result["macro_paired_delta"], -0.25)

    def test_missing_pairs_even_if_symmetric_refused(self):
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            summarize(self.cases, (37,), self.rows[:-2])

    def test_duplicate_and_unknown_seed_refused(self):
        for extra in (self.rows[0], row("a", "stock", "success", seed=99)):
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, "Unexpected or duplicate"):
                summarize(self.cases, (37,), [*self.rows, extra])

    def test_infrastructure_error_not_scored_as_failure(self):
        with self.assertRaisesRegex(ValueError, "Unresolved"):
            summarize(self.cases, (37,), [row("a", "stock", "infra_error"), *self.rows[1:]])


if __name__ == "__main__":
    unittest.main()
