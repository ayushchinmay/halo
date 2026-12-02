"""Test procedural references, negative grader cases and frozen trial rendering."""

import json
from itertools import permutations
from pathlib import Path, PurePosixPath
import re
from tempfile import TemporaryDirectory
import unittest

import yaml

from engineering.ep2_preflight import REVISION, digest
from pilot.families import FAMILIES, make_cases, reference
from pilot.grade import fits_review_order, grade
from pilot.prepare import SEEDS, render


def some(family, split="dev"):
    return next(case for case in make_cases(split) if case.family == family)


class PilotGraderTest(unittest.TestCase):
    def test_all_180_references_pass_and_families_do_not_overlap(self):
        self.assertFalse(set(FAMILIES["train"]) & set(FAMILIES["dev"]))
        for split, size in (("train", 120), ("dev", 60)):
            cases = make_cases(split)
            self.assertEqual(len(cases), size)
            for case in cases:
                with self.subTest(case=case.id):
                    answer, calls = reference(case)
                    self.assertTrue(grade(case, json.dumps(answer), calls)["success"])

    def test_review_constraints_have_unique_solution(self):
        case = some("review-order", "train")
        valid = [list(row) for row in permutations(case.spec["names"]) if fits_review_order(list(row), case.spec)]
        self.assertEqual(valid, [reference(case)[0]["order"]])

    def test_math_near_miss_and_duplicate_json_rejected(self):
        case = some("combined-remainders")
        answer, _ = reference(case)
        self.assertFalse(grade(case, json.dumps({"x": answer["x"] + case.spec["m"] * case.spec["n"]}), [])["success"])
        self.assertFalse(grade(case, f'{{"x":0,"x":{answer["x"]}}}', [])["success"])

    def test_maintenance_options_checked_on_hidden_cases(self):
        for family, split in (("conditional-redaction", "train"), ("stable-priority-order", "dev")):
            case = some(family, split)
            accepted = [i for i in range(1, 5) if grade(case, json.dumps({"option": i}), [])["success"]]
            self.assertEqual(accepted, [reference(case)[0]["option"]])

    def test_valid_tool_schema_is_not_correct_final_state(self):
        case = some("reservation-recovery")
        answer, calls = reference(case)
        row = grade(case, json.dumps(answer), calls[:-1])
        self.assertEqual(row["schema_valid_calls"], 2)
        self.assertFalse(row["final_state_correct"])
        self.assertFalse(row["success"])

    def test_invalid_call_and_redundancy_are_separate(self):
        case = some("reservation-recovery")
        answer, calls = reference(case)
        wrong = {"name": "reservation_confirm", "arguments": {"receipt": "wrong"}}
        row = grade(case, json.dumps(answer), [{"name": "typo", "arguments": {}}, *calls[:2], wrong, wrong, calls[2]])
        self.assertEqual((row["calls"], row["schema_valid_calls"], row["transition_errors"], row["redundant_calls"]), (6, 5, 2, 1))
        self.assertTrue(row["final_state_correct"])
        self.assertFalse(row["success"])

    def test_bypass_abstention_and_timeout_fail(self):
        case = some("ambiguous-record")
        answer, _ = reference(case)
        self.assertFalse(grade(case, json.dumps(answer), [], timed_out=True)["success"])
        self.assertFalse(grade(case, '{"action":"rename","field":"record_id"}', [])["success"])
        self.assertFalse(grade(case, json.dumps(answer), [{"name": "typo", "arguments": {}}])["success"])


class PilotRenderTest(unittest.TestCase):
    def test_deterministic_render_invariants_and_no_dev_answers(self):
        with TemporaryDirectory() as tmp:
            stage = Path(tmp) / "first"
            again = Path(tmp) / "second"
            runtime = PurePosixPath("/mnt/halo/reference-sft-a1")
            receipt = render(stage, runtime)
            self.assertEqual(receipt, render(again, runtime))
            for name, sha in receipt["sha256"].items():
                raw = (stage / name).read_bytes()
                self.assertEqual(digest(raw), sha)
                self.assertEqual(raw, (again / name).read_bytes())
            self.assertEqual(set(receipt["sha256"]), {"train-reference.jsonl", "dev-requests.jsonl"} | {f"reference-{i}.yaml" for i in SEEDS})
            for filename in ("train-reference.jsonl", "dev-requests.jsonl"):
                rows = [json.loads(line) for line in (stage / filename).read_text().splitlines()]
                if filename.startswith("dev"):
                    self.assertTrue(all(set(row) == {"id", "family", "domain", "tools", "messages"} for row in rows))
                    self.assertTrue(all([m["role"] for m in r["messages"]] == ["user"] for r in rows))
                else:
                    tool = next(r for r in rows if r["tools"])
                    call = tool["messages"][1]["tool_calls"][0]
                    self.assertEqual(tool["messages"][2]["tool_call_id"], call["id"])
                    self.assertIsInstance(call["function"]["arguments"], dict)
            configs = [yaml.safe_load((stage / f"reference-{i}.yaml").read_bytes()) for i in SEEDS]
            for seed, cfg in zip(SEEDS, configs):
                self.assertEqual((cfg["seed"], cfg["data_seed"]), (seed, seed))
                self.assertEqual((cfg["expert_parallel_size"], cfg["lora_r"], cfg["model_revision"]), (2, 16, REVISION))
                self.assertTrue(cfg["frozen_quantized_experts"])
                self.assertFalse(cfg["packing"] or cfg["push_to_hub"])
                self.assertEqual(cfg["dataset"], str(runtime / "train-reference.jsonl"))
                self.assertEqual(cfg["eval_strategy"], "no")
                self.assertIsNotNone(re.fullmatch(cfg["lora_target_modules"],
                                                  "model.language_model.layers.17.self_attn.relative_position_bias.linear"))
                self.assertIsNone(re.fullmatch(cfg["lora_target_modules"],
                                               "model.language_model.layers.17.mlp.experts.gate_up_proj"))
            for key in configs[0]:
                if key not in {"seed", "data_seed", "output_dir"}:
                    self.assertEqual(len({str(cfg[key]) for cfg in configs}), 1, key)
            with self.assertRaises(FileExistsError):
                render(stage, runtime)


if __name__ == "__main__":
    unittest.main()
