import json
import math
import tempfile
import unittest
from pathlib import Path

import torch

from engineering import compare_halo as compare

VOCAB = 200058  # what the Mini head emits; the tokenizer declares 199998
PAD = -100


def row(values):
    return torch.tensor(values, dtype=torch.float32)


class TargetStatsTests(unittest.TestCase):
    def test_target_logprob_matches_hand_computation(self):
        values = row([0.0, 1.0, 2.0])
        stats = compare.target_stats(values, 2)
        expected = 2.0 - math.log(sum(math.exp(v) for v in (0.0, 1.0, 2.0)))
        self.assertAlmostEqual(stats["target_logprob"], expected, places=5)
        self.assertEqual(stats["top1"], 2)
        self.assertTrue(stats["top1_is_target"])

    def test_a_non_top1_target_reports_a_lower_logprob_and_no_match(self):
        stats = compare.target_stats(row([5.0, 0.0, 0.0]), 1)
        self.assertEqual(stats["top1"], 0)
        self.assertFalse(stats["top1_is_target"])
        self.assertLess(stats["target_logprob"], 0.0)

    def test_record_is_deterministic(self):
        values = row([0.5, 0.25, 0.75])
        self.assertEqual(compare.target_stats(values, 0)["sha256"],
                         compare.target_stats(values.clone(), 0)["sha256"])

    def test_zero_rows_are_refused_not_reported_as_no_change(self):
        # Two all-zero rows compare bit-identical, so accepting one would fake a "no effect" result.
        with self.assertRaisesRegex(ValueError, "whole row is zero"):
            compare.target_stats(torch.zeros(8), 0)

    def test_out_of_range_targets_are_refused(self):
        with self.assertRaisesRegex(ValueError, "outside the"):
            compare.target_stats(row([1.0, 1.0]), 2)


class AnswerTargetTests(unittest.TestCase):
    def test_first_supervised_token_after_the_prompt_is_chosen(self):
        labels = torch.tensor([[PAD, PAD, PAD, 7, 8, 9]])
        index, token = compare.answer_target({"labels": labels})
        self.assertEqual((index, token), (3, 7))

    def test_supervision_starting_at_position_zero_is_skipped(self):
        # Position 0 has no predicting position, so the next supervised token is used.
        labels = torch.tensor([[11, PAD, 12]])
        self.assertEqual(compare.answer_target({"labels": labels}), (2, 12))

    def test_prompt_only_batches_have_no_target(self):
        with self.assertRaisesRegex(ValueError, "nothing to score"):
            compare.answer_target({"labels": torch.full((1, 5), PAD)})
        # Supervision only at position 0 cannot be scored: nothing predicts it.
        with self.assertRaisesRegex(ValueError, "index >= 1"):
            compare.answer_target({"labels": torch.tensor([[3, PAD]])})

    def test_batches_without_labels_are_refused(self):
        with self.assertRaisesRegex(ValueError, "no labels"):
            compare.answer_target({"input_ids": torch.tensor([[1, 2]])})

    def test_multi_sequence_batches_are_refused(self):
        labels = torch.tensor([[PAD, 4], [PAD, 5]])
        with self.assertRaisesRegex(ValueError, "one sequence per batch"):
            compare.answer_target({"labels": labels})


class CompareRowsTests(unittest.TestCase):
    def test_identical_rows_report_no_change(self):
        values = torch.arange(16, dtype=torch.float32)
        result = compare.compare_rows(base=values, adapted=values.clone())
        self.assertTrue(result["identical"])
        self.assertFalse(result["argmax_changed"])

    def test_a_moved_argmax_is_detected(self):
        base = torch.zeros(8); base[5] = 2.0
        adapted = torch.zeros(8); adapted[6] = 2.5
        result = compare.compare_rows(base=base, adapted=adapted)
        self.assertTrue(result["argmax_changed"])
        self.assertEqual((result["base_argmax"], result["adapted_argmax"]), (5, 6))

    def test_arguments_are_keyword_only_so_they_cannot_be_reversed(self):
        # The first published artifact passed these positionally and swapped base with adapted.
        with self.assertRaises(TypeError):
            compare.compare_rows(torch.zeros(4), torch.zeros(4))

    def test_shape_mismatch_is_refused(self):
        with self.assertRaises(ValueError):
            compare.compare_rows(base=torch.zeros(4), adapted=torch.zeros(5))


class BatchFingerprintTests(unittest.TestCase):
    def test_same_batch_hashes_equally_and_a_changed_token_does_not(self):
        batch = {"input_ids": torch.tensor([[1, 2, 3]]), "labels": torch.tensor([[PAD, 2, 3]])}
        self.assertEqual(compare.batch_fingerprint(batch), compare.batch_fingerprint(dict(batch)))
        changed = {"input_ids": torch.tensor([[1, 2, 9]]), "labels": batch["labels"]}
        self.assertNotEqual(compare.batch_fingerprint(batch), compare.batch_fingerprint(changed))

    def test_non_tensor_entries_are_ignored(self):
        batch = {"input_ids": torch.tensor([[1, 2, 3]]), "meta": "ignored"}
        self.assertEqual(compare.batch_fingerprint(batch),
                         compare.batch_fingerprint({"input_ids": torch.tensor([[1, 2, 3]])}))


class VerifyTests(unittest.TestCase):
    def result(self, base_logprob=-4.0, adapted_logprob=-3.0, deterministic=True,
               target=7, base_top1=7, adapted_top1=7):
        return {
            "batch_index": 0, "batch_sha256": "b0", "target_index": 3, "target_token": target,
            "base": {"sha256": "base", "vocab_size": VOCAB, "target_logprob": base_logprob,
                     "top1": base_top1, "top1_is_target": base_top1 == target},
            "adapted": {"sha256": "adapt", "vocab_size": VOCAB, "target_logprob": adapted_logprob,
                        "top1": adapted_top1, "top1_is_target": adapted_top1 == target},
            "base_repeat_sha256": "base" if deterministic else "other",
            "adapted_repeat_sha256": "adapt",
            "base_deterministic": deterministic, "adapted_deterministic": True,
            "target_logprob_gain": adapted_logprob - base_logprob,
            "max_abs_delta": 0.5, "mean_abs_delta": 0.1, "argmax_changed": base_top1 != adapted_top1,
            "base_argmax": base_top1, "adapted_argmax": adapted_top1,
            "identical": False,
        }

    def record(self, rank, results=None, adapter="9cdc"):
        return {"adapter_model_sha256": adapter, "batches": 1, "rank": rank,
                "results": results if results is not None else [self.result()]}

    def write(self, directory, first, second):
        for rank, record in ((0, first), (1, second)):
            (Path(directory) / f"compare-rank{rank}.json").write_text(json.dumps(record))

    def test_gains_are_aggregated_across_ranks(self):
        with tempfile.TemporaryDirectory() as directory:
            self.write(directory, self.record(0, [self.result(-4.0, -3.0)]),
                       self.record(1, [self.result(-2.0, -2.5)]))
            result = compare.verify(directory)
        self.assertTrue(result["verified"])
        self.assertAlmostEqual(result["mean_target_logprob_gain"], 0.25)  # (+1.0 + -0.5) / 2
        self.assertEqual((result["batches_improved"], result["batches_total"]), (1, 2))
        self.assertEqual(result["distinct_targets"], [7])

    def test_nondeterministic_forward_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            self.write(directory, self.record(0), self.record(1, [self.result(deterministic=False)]))
            with self.assertRaisesRegex(ValueError, "changed its own logits"):
                compare.verify(directory)

    def test_different_adapters_are_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            self.write(directory, self.record(0), self.record(1, adapter="ffff"))
            with self.assertRaisesRegex(ValueError, "different adapters"):
                compare.verify(directory)

    def test_missing_rank_record_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "compare-rank0.json").write_text(json.dumps(self.record(0)))
            with self.assertRaisesRegex(ValueError, "rank 1"):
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

    def test_shared_input_with_different_logits_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            second = self.record(1)
            second["results"][0]["base"]["sha256"] = "different"
            self.write(directory, self.record(0), second)
            with self.assertRaisesRegex(ValueError, "disagree on the logits"):
                compare.verify(directory)


if __name__ == "__main__":
    unittest.main()
