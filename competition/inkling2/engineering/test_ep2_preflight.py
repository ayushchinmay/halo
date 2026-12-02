"""CPU-only regression checks for the EP2 recipe renderer and packed-fold audit."""

import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import struct
import tempfile
import unittest

import yaml

from engineering.audit_packed_fold import ATTENTION, INDEX, compare, inventory
from engineering.ep2_preflight import CONFIG, DATASET, RECIPE, RECIPE_SHA256, TARGET_MODULES, render, validate_rendered_targets

RUNTIME = PurePosixPath("/mnt/halo/smoke-ep2-a1")
EXPERT_SCALE = "model.llm.layers.0.mlp.experts.w13_weight_scale"


class PreflightTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.stage = self.root / "stage"

    def test_render_preserves_training_contract(self):
        receipt = render(RECIPE, self.stage, RUNTIME)
        config = yaml.safe_load((self.stage / CONFIG).read_bytes())
        raw = yaml.safe_load(RECIPE.read_bytes())
        for key in raw.keys() - {"dataset", "output_dir", "max_length"}:
            self.assertEqual(config[key], raw[key], key)
        for key in ("allow_optimizer_warm_restart", "save_only_model", "ignore_data_skip", "push_to_hub",
                    "logging_nan_inf_filter", "packing", "padding_free"):
            self.assertIs(config[key], False, key)
        self.assertEqual(config["gradient_checkpointing_plan"], "off")
        self.assertEqual(config["max_consecutive_nonfinite_steps"], 1)
        self.assertEqual(config["dataset"], [str(RUNTIME / DATASET)])
        self.assertEqual(config["output_dir"], str(RUNTIME / "continuous"))
        self.assertEqual(config["max_steps"], 2)
        self.assertEqual(config["max_length"], 512)
        self.assertEqual(receipt["recipe_sha256_lf"], RECIPE_SHA256)
        for name, sha in receipt["sha256"].items():
            self.assertEqual(hashlib.sha256((self.stage / name).read_bytes()).hexdigest(), sha)
        rows = [json.loads(line)["messages"] for line in (self.stage / DATASET).read_bytes().splitlines()]
        self.assertEqual(len(rows), 8)
        self.assertEqual(len({row[1]["content"] for row in rows}), 8)
        self.assertTrue(all([msg["role"] for msg in row] == ["user", "assistant"] for row in rows))
        self.assertEqual(receipt, json.loads((self.stage / "receipt.json").read_bytes()))

    def test_regex_escaping_and_rendered_target_match_only_attention(self):
        raw = yaml.safe_load(RECIPE.read_bytes())
        raw["lora_target_modules"] = raw["lora_target_modules"].replace("\\", "\\\\")
        escaped = yaml.safe_dump(raw).encode()
        with self.assertRaisesRegex(ValueError, "attention target contract"):
            validate_rendered_targets(escaped)
        render(RECIPE, self.stage, RUNTIME)
        after = re.compile(yaml.safe_load((self.stage / CONFIG).read_bytes())["lora_target_modules"])
        self.assertEqual(len(TARGET_MODULES), 120)
        self.assertTrue(all(after.fullmatch(name) for name in TARGET_MODULES))
        for name in (
            "model.language_model.layers.6.mlp.experts.q_proj.linear",
            "model.language_model.layers.6.self_attn.o_proj.gate_proj",
            "model.language_model.layers.6.self_attn.q_proj.linear.bias",
            "model.visual.layers.6.self_attn.q_proj.linear",
            "model.language_model.layers.6.q_message_gate.down_proj",
            "model.language_model.layers.six.self_attn.q_proj.linear",
        ):
            self.assertIsNone(after.fullmatch(name), name)

    def test_crlf_source_is_same_and_render_is_deterministic(self):
        rewritten = self.root / "copy.yaml"
        rewritten.write_bytes(RECIPE.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
        a = render(RECIPE, self.stage, RUNTIME)
        b = render(rewritten, self.root / "stage2", RUNTIME)
        self.assertEqual(a, b)

    def test_refuses_recipe_drift_before_writing(self):
        modified = self.root / "modified.yaml"
        modified.write_bytes(RECIPE.read_bytes().replace(b"frozen_quantized_experts: true", b"frozen_quantized_experts: false"))
        with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
            render(modified, self.stage, RUNTIME)
        self.assertFalse(self.stage.exists())

    def test_refuses_bad_paths_and_existing_stage(self):
        for bad in ("relative", "/", "/mnt/../stage"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                render(RECIPE, self.stage, PurePosixPath(bad))
        render(RECIPE, self.stage, RUNTIME)
        with self.assertRaises(FileExistsError):
            render(RECIPE, self.stage, RUNTIME)


def tiny_shard(directory, *, change_attention=False, change_expert=False, bad_index=False, filename="tiny.safetensors"):
    directory.mkdir()
    keys = sorted(ATTENTION | {EXPERT_SCALE})
    payload = bytearray(len(keys))
    if change_attention:
        payload[keys.index(min(ATTENTION))] = 1
    if change_expert:
        payload[keys.index(EXPERT_SCALE)] = 1
    header = json.dumps({key: {"dtype": "U8", "shape": [1], "data_offsets": [i, i + 1]}
                         for i, key in enumerate(keys)}).encode()
    (directory / filename).write_bytes(struct.pack("<Q", len(header)) + header + payload)
    (directory / INDEX).write_text(json.dumps({"weight_map": {key: filename if not bad_index else "../missing.safetensors"
                                                             for key in keys}}), encoding="utf-8")
    return directory


class PackedFoldTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.base = inventory(tiny_shard(self.root / "base"))

    def test_accepts_attention_only_delta_with_repacked_files(self):
        folded = inventory(tiny_shard(self.root / "candidate", change_attention=True, filename="renamed.safetensors"))
        receipt = compare(self.base, folded)
        self.assertEqual(receipt["changed_attention_keys"], [min(ATTENTION)])
        self.assertEqual(receipt["unchanged_expert_sha256"][EXPERT_SCALE], hashlib.sha256(b"\0").hexdigest())

    def test_rejects_expert_mutation_and_noop(self):
        for change_expert, error in ((True, "Unexpected tensor mutation"), (False, "No attention delta")):
            folded = inventory(tiny_shard(self.root / str(change_expert), change_expert=change_expert))
            with self.subTest(change_expert=change_expert), self.assertRaisesRegex(ValueError, error):
                compare(self.base, folded)

    def test_rejects_bad_index_and_truncated_shard(self):
        with self.assertRaisesRegex(ValueError, "shard path"):
            inventory(tiny_shard(self.root / "bad-index", bad_index=True))
        path = tiny_shard(self.root / "truncated")
        shard = path / "tiny.safetensors"
        shard.write_bytes(shard.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, "length"):
            inventory(path)


if __name__ == "__main__":
    unittest.main()
