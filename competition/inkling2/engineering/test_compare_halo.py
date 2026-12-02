import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import torch

from engineering import compare_halo as compare

VOCAB = 200058  # what the Mini head actually emits; the tokenizer declares 199998


def logits_row(values):
    """A [1, 2, vocab] logit tensor whose final position equals `values`."""
    tensor = torch.zeros(1, 2, VOCAB)
    tensor[0, -1] = torch.tensor(values, dtype=torch.float32)
    return tensor


def row(values):
    return torch.tensor(values, dtype=torch.float32)


class RowRecordTests(unittest.TestCase):
    def test_record_is_deterministic_and_reports_argmax(self):
        values = [0.0] * VOCAB
        values[7] = 5.0
        values[9] = 4.0
        first = compare.row_record(row(values))
        second = compare.row_record(row(values))
        self.assertEqual(first["sha256"], second["sha256"])
        self.assertEqual(first["argmax"], 7)
        self.assertEqual(first["vocab_size"], VOCAB)
        self.assertAlmostEqual(first["max"], 5.0)

    def test_scored_row_skips_zero_rows_at_the_end(self):
        # The model emits zero rows at its final positions; the scan must not be fooled by them.
        logits = torch.zeros(1, 5, VOCAB)
        logits[0, 0, 3] = 2.0  # only the first position computed something
        picked, offset = compare.scored_row(logits)
        self.assertEqual(offset, 5)
        self.assertAlmostEqual(float(picked.max()), 2.0)
        self.assertEqual(int(picked.argmax()), 3)

    def test_degenerate_zero_rows_are_refused_not_reported_as_no_change(self):
        with self.assertRaisesRegex(ValueError, "whole row is zero"):
            compare.row_record(torch.zeros(VOCAB))
        # And a batch of nothing but zero rows is refused by the scan.
        with self.assertRaisesRegex(ValueError, "No non-zero logit row"):
            compare.scored_row(torch.zeros(1, 4, VOCAB))

    def test_records_the_head_width_and_rejects_a_truncated_one(self):
        record = compare.row_record(row([0.5] * VOCAB))
        self.assertEqual(record["vocab_size"], VOCAB)
        with self.assertRaisesRegex(ValueError, "below the release"):
            compare.row_record(row([0.5] * 1000))

    def test_records_differ_when_logits_differ(self):
        values = [0.5] * VOCAB
        other = list(values)
        other[3] = 1.0
        self.assertNotEqual(compare.row_record(row(values))["sha256"],
                            compare.row_record(row(other))["sha256"])


class CompareRowsTests(unittest.TestCase):
    def test_identical_rows_are_reported_as_no_change(self):
        row = torch.arange(VOCAB, dtype=torch.float32)
        result = compare.compare_rows(row, row.clone())
        self.assertTrue(result["identical"])
        self.assertFalse(result["argmax_changed"])
        self.assertEqual(result["max_abs_delta"], 0.0)

    def test_a_moved_argmax_is_detected_with_its_magnitude(self):
        base = torch.zeros(VOCAB)
        base[5] = 2.0
        adapted = torch.zeros(VOCAB)
        adapted[6] = 2.5
        result = compare.compare_rows(base, adapted)
        self.assertFalse(result["identical"])
        self.assertTrue(result["argmax_changed"])
        self.assertEqual((result["base_argmax"], result["adapted_argmax"]), (5, 6))
        self.assertAlmostEqual(result["max_abs_delta"], 2.5)

    def test_mismatched_shapes_are_refused(self):
        with self.assertRaises(ValueError):
            compare.compare_rows(torch.zeros(4), torch.zeros(5))


class BatchFingerprintTests(unittest.TestCase):
    def test_same_batch_hashes_equally_and_a_changed_token_does_not(self):
        batch = {"input_ids": torch.tensor([[1, 2, 3]]), "labels": torch.tensor([[2, 3, 4]])}
        self.assertEqual(compare.batch_fingerprint(batch), compare.batch_fingerprint(dict(batch)))
        changed = {"input_ids": torch.tensor([[1, 2, 9]]), "labels": batch["labels"]}
        self.assertNotEqual(compare.batch_fingerprint(batch), compare.batch_fingerprint(changed))

    def test_non_tensor_entries_are_ignored(self):
        batch = {"input_ids": torch.tensor([[1, 2, 3]]), "meta": "ignored"}
        self.assertEqual(compare.batch_fingerprint(batch),
                         compare.batch_fingerprint({"input_ids": torch.tensor([[1, 2, 3]])}))


class VerifyTests(unittest.TestCase):
    def record(self, rank, adapted="aa", base="bb", deterministic=True, delta=0.5, changed=True,
               width=VOCAB):
        return {"adapter_model_sha256": "9cdc", "batches": 1, "rank": rank, "results": [{
            "batch_index": 0, "batch_sha256": "b0",
            "adapted": {"sha256": adapted, "vocab_size": width},
            "base": {"sha256": base, "vocab_size": width},
            "adapted_repeat_sha256": adapted if deterministic else "zz",
            "base_repeat_sha256": base, "adapted_deterministic": deterministic,
            "base_deterministic": True, "max_abs_delta": delta, "mean_abs_delta": delta / 4,
            "argmax_changed": changed, "base_argmax": 1, "adapted_argmax": 2 if changed else 1,
            "identical": not changed}]}

    def write(self, directory, first, second):
        for rank, record in ((0, first), (1, second)):
            (Path(directory) / f"compare-rank{rank}.json").write_text(json.dumps(record))

    def test_agreement_across_ranks_verifies_and_summarises(self):
        with tempfile.TemporaryDirectory() as directory:
            self.write(directory, self.record(0), self.record(1))
            result = compare.verify(directory)
        self.assertTrue(result["verified"])
        self.assertEqual(result["vocab_size"], VOCAB)
        self.assertTrue(result["any_change"])
        self.assertTrue(result["any_argmax_changed"])
        self.assertEqual(result["batches"][0]["max_abs_delta"], 0.5)

    def test_rank_disagreement_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            self.write(directory, self.record(0), self.record(1, adapted="cc"))
            with self.assertRaisesRegex(ValueError, "disagree on the logits"):
                compare.verify(directory)

    def test_non_deterministic_forward_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            self.write(directory, self.record(0), self.record(1, deterministic=False))
            with self.assertRaisesRegex(ValueError, "changed its own logits"):
                compare.verify(directory)

    def test_missing_rank_record_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "compare-rank0.json").write_text(json.dumps(self.record(0)))
            with self.assertRaisesRegex(ValueError, "rank 1"):
                compare.verify(directory)

    def test_ranks_disagreeing_on_the_logit_width_are_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            self.write(directory, self.record(0), self.record(1, width=200000))
            with self.assertRaisesRegex(ValueError, "disagree on the logit width"):
                compare.verify(directory)

    def test_disjoint_shards_are_allowed_and_counted(self):
        # Data-parallel ranks see different rows; that is normal, not a mismatch.
        with tempfile.TemporaryDirectory() as directory:
            second = self.record(1)
            second["results"][0]["batch_sha256"] = "other"
            self.write(directory, self.record(0), second)
            result = compare.verify(directory)
        self.assertTrue(result["verified"])
        self.assertEqual(result["shared_batches"], 0)
        self.assertEqual(result["rank_batch_counts"], [1, 1])
        self.assertEqual(len(result["batches"]), 2)

    def test_shared_input_with_different_logits_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            self.write(directory, self.record(0), self.record(1, base="dd"))
            with self.assertRaisesRegex(ValueError, "disagree on the logits"):
                compare.verify(directory)


if __name__ == "__main__":
    unittest.main()
