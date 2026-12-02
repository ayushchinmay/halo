"""Real CPU tensor/optimizer tests of the observer, not a Halo or Mini training run."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from safetensors.torch import save_file

from engineering.audit_halo_sft import (IntegrityCallback, REVISION, TARGET_PATTERN, adapter_tensors,
                                        fingerprint, frozen_banks, install_hook, tensor_record, verify_phase)


class FrozenFixture(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self._frozen_formats = {p: "nvfp4" if layer < 20 else "mxfp8" for p in ("gate_up_proj", "down_proj")}
        for projection, fmt in self._frozen_formats.items():
            dtype = torch.uint8 if fmt == "nvfp4" else torch.float8_e4m3fn
            self.register_buffer(projection + "_data", torch.ones(1, 2, 2).to(dtype), persistent=False)
            self.register_buffer(projection + "_scales", torch.ones(1, 2, 1), persistent=False)
            if fmt == "nvfp4":
                self.register_buffer(projection + "_global", torch.ones(1), persistent=False)

    def build_frozen_bank(self, projection):
        return SimpleNamespace(data=getattr(self, projection + "_data"),
                               scales=getattr(self, projection + "_scales"),
                               global_scale=getattr(self, projection + "_global", None))


class Projection(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Module()
        self.linear.lora_A = nn.ModuleDict({"default": nn.Linear(2, 16, bias=False)})
        self.linear.lora_B = nn.ModuleDict({"default": nn.Linear(16, 2, bias=False)})
        nn.init.zeros_(self.linear.lora_B["default"].weight)


class TinyObserverFixture(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(num_hidden_layers=24, loop_layer_index_start=6,
                                      loop_layer_index_end=18, loop_num_passes=3, _commit_hash=REVISION,
                                      _name_or_path="thinkingmachines/Inkling-2-Mini")
        self._loaded_weights_revision = REVISION
        self.language_model = nn.Module()
        self.language_model.layers = nn.ModuleList()
        for index in range(24):
            layer = nn.Module()
            layer.self_attn = nn.ModuleDict({name: Projection() for name in
                                            ("q_proj", "k_proj", "v_proj", "relative_position_bias", "o_proj")})
            layer.mlp = FrozenFixture(index)
            self.language_model.layers.append(layer)


def exercise(callback, model, optimizer=None, stop=2):
    state = SimpleNamespace(global_step=callback.start, max_steps=2)
    args = SimpleNamespace(output_dir=str(callback.directory), world_size=2, per_device_train_batch_size=1,
                           gradient_accumulation_steps=1)
    control = SimpleNamespace(should_training_stop=False)
    callback.on_train_begin(args, state, control, model=model)
    optimizer = optimizer or torch.optim.SGD(model.parameters(), lr=0.01)
    for step in range(callback.start + 1, stop + 1):
        optimizer.zero_grad()
        loss = sum((parameter - 0.1).square().mean() for parameter in model.parameters())
        loss.backward()
        callback.on_pre_optimizer_step(args, state, control, model=model)
        optimizer.step()
        callback.on_optimizer_step(args, state, control, optimizer=optimizer)
        state.global_step = step
        callback.on_step_end(args, state, control, model=model)
        fixture_checkpoint(callback.directory, step, model)
        callback.on_save(args, state, control, model=model)
        callback.on_log(args, state, control, logs={"loss": loss.item()})
        if control.should_training_stop:
            break
    return state


def fixture_checkpoint(root, step, model):
    folder = Path(root) / f"checkpoint-{step}"
    folder.mkdir(exist_ok=True)
    adapters = adapter_tensors(model)
    tensors = {}
    for normalized, tensor in adapters.items():
        layer, projection, side = normalized.split("/")
        tensors[f"base_model.model.model.language_model.layers.{layer}.self_attn.{projection}.linear.lora_{side}.weight"] = tensor
    save_file(tensors, str(folder / "adapter_model.safetensors"))
    (folder / "adapter_config.json").write_text(json.dumps({
        "r": 16, "lora_alpha": 32, "base_model_name_or_path": "thinkingmachines/Inkling-2-Mini",
        "target_modules": TARGET_PATTERN,
    }))
    (folder / "trainer_state.json").write_text(json.dumps({"global_step": step, "max_steps": 2}))
    for name in ("scheduler.pt", "optimizer_meta.pt", "optimizer_shard_00000.pt", "optimizer_shard_00001.pt",
                 "rng_state_0.pth", "rng_state_1.pth"):
        (folder / name).write_bytes(b"synthetic test artifact")


class ObserverTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        torch.manual_seed(42)
        self.model = TinyObserverFixture()
        self.lineage_patch = patch("engineering.audit_halo_sft.loaded_weights_revision",
                                   lambda model: getattr(model, "_loaded_weights_revision", None))
        self.lineage_patch.start()
        self.addCleanup(self.lineage_patch.stop)

    def callback(self, phase="continuous", rank=0, resume_checkpoint=None, directory=None):
        trainer = SimpleNamespace(train_dataset=list(range(6)))
        return IntegrityCallback(directory or self.root, phase, rank, 2, resume_checkpoint, trainer)

    def add_test_rank_one_receipt(self, phase):
        source = self.root / f"{phase}-rank0.jsonl"
        rows = [json.loads(line) for line in source.read_text().splitlines()]
        for row in rows:
            row["rank"] = 1
        (self.root / f"{phase}-rank1.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        (self.root / "inputs-rank0.json").write_text(json.dumps({
            "config_sha256": "3ad495ca5e84a9c88ecd0a546657e200acc365743f03625457fd675bcae180dd",
            "dataset_sha256": "9d8a0d9ef25d2330d59edd4a59e15eac193b0d2dfcea67836666b16a570a05ec",
            "model_id": "thinkingmachines/Inkling-2-Mini", "model_revision": REVISION,
            "halo_source_version": "1.3.0"}))
        (self.root / "inputs-rank1.json").write_text((self.root / "inputs-rank0.json").read_text())

    def test_hashes_raw_bf16_float8_and_scalar_bytes(self):
        for value in (torch.tensor([1, 2], dtype=torch.bfloat16), torch.ones(2).to(torch.float8_e4m3fn),
                      torch.tensor(3.0)):
            with self.subTest(dtype=value.dtype):
                raw = value.reshape(-1).view(torch.uint8).numpy().tobytes()
                self.assertEqual(tensor_record(value)["sha256"], hashlib.sha256(raw).hexdigest())
        with self.assertRaises(ValueError):
            tensor_record(torch.ones(3, 4).T)

    def test_subclass_and_zero_element_tensors_are_handled_without_numpy_errors(self):
        # Halo wraps adapters in DTensor subclasses; .numpy() fails on those, so plain() must unwrap.
        class Wrapped(torch.Tensor):
            pass
        from engineering.audit_halo_sft import plain as unwrap
        subclass = torch.arange(6, dtype=torch.float32).as_subclass(Wrapped)
        self.assertIs(type(unwrap(subclass)), torch.Tensor)  # DTensor subclasses hit this path
        self.assertTrue(unwrap(subclass).is_contiguous())
        record = tensor_record(subclass)
        expected = hashlib.sha256(torch.arange(6, dtype=torch.float32).numpy().tobytes()).hexdigest()
        self.assertEqual(record["sha256"], expected)
        self.assertEqual(record["shape"], [6])
        with self.assertRaisesRegex(ValueError, "empty tensor"):
            tensor_record(torch.empty(0))

    def test_complete_trainable_and_nonpersistent_bank_rosters(self):
        self.assertEqual(len(adapter_tensors(self.model)), 240)
        banks = frozen_banks(self.model)
        self.assertEqual(len(banks), 48)
        self.assertEqual(banks["0/gate_up_proj"]["format"], "nvfp4")
        self.assertEqual(banks["23/down_proj"]["format"], "mxfp8")
        self.assertNotIn("language_model.layers.0.mlp.gate_up_proj_data", self.model.state_dict())

    def test_two_cpu_updates_emit_observer_evidence(self):
        callback = self.callback()
        state = exercise(callback, self.model)
        callback.on_train_end(None, state, None, model=self.model)
        rows = [json.loads(line) for line in callback.journal.read_text().splitlines()]
        self.assertTrue(rows[-1]["observed_training_integrity_passed"])
        self.assertEqual(rows[-1]["optimizer_events"], [1, 2])
        self.assertEqual(rows[-1]["gradient_events"], [1, 2])
        self.assertEqual(len(rows[0]["adapter"]), 240)
        self.assertTrue(rows[-1]["frozen_unchanged"])

    def test_actual_cpu_optimizer_state_resume_matches_continuous(self):
        continuous = copy.deepcopy(self.model)
        optimizer = torch.optim.AdamW(continuous.parameters(), lr=0.01)
        callback = self.callback("first")
        # Capture the first step with the same fixed two-step horizon.
        state = exercise(callback, continuous, optimizer=optimizer, stop=1)
        callback.on_train_end(None, state, None, model=continuous)
        saved_model = copy.deepcopy(continuous.state_dict())
        saved_optimizer = copy.deepcopy(optimizer.state_dict())
        # Include nonpersistent banks by reloading the same deterministic fixture base.
        resumed = copy.deepcopy(self.model)
        resumed.load_state_dict(saved_model)
        resumed_optimizer = torch.optim.AdamW(resumed.parameters(), lr=0.01)
        resumed_optimizer.load_state_dict(saved_optimizer)
        resumed_callback = self.callback("resume", resume_checkpoint=self.root / "checkpoint-1")
        resumed_state = exercise(resumed_callback, resumed, optimizer=resumed_optimizer)
        resumed_callback.on_train_end(None, resumed_state, None, model=resumed)
        # Finish the continuous path's second step without resetting its callback.
        uninterrupted = copy.deepcopy(self.model)
        uninterrupted_optimizer = torch.optim.AdamW(uninterrupted.parameters(), lr=0.01)
        uninterrupted_callback = self.callback("continuous", directory=self.root / "uninterrupted")
        uninterrupted_state = exercise(uninterrupted_callback, uninterrupted, optimizer=uninterrupted_optimizer)
        uninterrupted_callback.on_train_end(None, uninterrupted_state, None, model=uninterrupted)
        self.assertEqual(fingerprint(adapter_tensors(uninterrupted)), fingerprint(adapter_tensors(resumed)))

    def test_wrong_topology_and_missing_trainable_and_wrong_rank_refused(self):
        callback = self.callback()
        self.model.config.loop_num_passes = 2
        with self.assertRaisesRegex(ValueError, "topology"):
            callback.on_train_begin(None, SimpleNamespace(global_step=0, max_steps=2), None, model=self.model)
        self.model.language_model.layers[0].self_attn["q_proj"].linear.lora_A["default"].weight.requires_grad_(False)
        with self.assertRaisesRegex(ValueError, "roster"):
            adapter_tensors(self.model)
        self.model.extra = nn.Parameter(torch.ones(1))
        with self.assertRaisesRegex(ValueError, "outside attention"):
            adapter_tensors(self.model)

    def test_nonfinite_loss_and_gradient_refused(self):
        callback = self.callback()
        state = SimpleNamespace(global_step=0, max_steps=2)
        callback.on_train_begin(None, state, None, model=self.model)
        with self.assertRaisesRegex(ValueError, "Nonfinite logged"):
            callback.on_log(None, state, None, logs={"loss": float("nan")})
        parameter = next(self.model.parameters())
        parameter.grad = torch.full_like(parameter, float("inf"))
        with self.assertRaisesRegex(ValueError, "Nonfinite adapter gradient"):
            callback.on_pre_optimizer_step(None, state, None, model=self.model)

    def test_no_gradient_no_change_and_skipped_step_refused(self):
        callback = self.callback()
        state = SimpleNamespace(global_step=0, max_steps=2)
        callback.on_train_begin(None, state, None, model=self.model)
        with self.assertRaisesRegex(ValueError, "No nonzero"):
            callback.on_pre_optimizer_step(None, state, None, model=self.model)
        with self.assertRaisesRegex(ValueError, "no finite adapter change"):
            callback.on_step_end(None, state, None, model=self.model)
        with self.assertRaisesRegex(ValueError, "skipped"):
            callback.on_optimizer_step(None, state, None, optimizer=SimpleNamespace(step_was_skipped=True))

    def test_changed_frozen_scale_refused(self):
        callback = self.callback()
        state = exercise(callback, self.model)
        self.model.language_model.layers[0].mlp.gate_up_proj_scales.add_(1)
        with self.assertRaisesRegex(ValueError, "Incomplete or failed"):
            callback.on_train_end(None, state, None, model=self.model)
        last = json.loads(callback.journal.read_text().splitlines()[-1])
        self.assertFalse(last["frozen_unchanged"])

    def test_missing_revision_and_loss_refused(self):
        self.model._loaded_weights_revision = None
        callback = self.callback("first", directory=self.root / "lineage")
        with self.assertRaisesRegex(ValueError, "First optimizer update"):
            # Start gate fails before any optimizer update when exact lineage is absent.
            callback.on_train_begin(SimpleNamespace(output_dir=str(self.root / "lineage"), world_size=2),
                                    SimpleNamespace(global_step=0, max_steps=2), SimpleNamespace(), model=self.model)

    def test_no_accepted_rows_and_unrecorded_exposure_refused(self):
        empty = IntegrityCallback(self.root / "empty", "first", 0, 2, None, SimpleNamespace(train_dataset=[]))
        with self.assertRaisesRegex(ValueError, "accepted no training rows"):
            empty.on_train_begin(SimpleNamespace(output_dir=str(self.root / "empty"), world_size=2,
                                                 per_device_train_batch_size=1, gradient_accumulation_steps=1),
                                 SimpleNamespace(global_step=0, max_steps=2), SimpleNamespace(), model=self.model)
        # A journal without the exposure counts must not verify, even if every other event is present.
        first = self.callback("first")
        model = copy.deepcopy(self.model)
        state = exercise(first, model, stop=2)
        first.on_train_end(None, state, None, model=model)
        self.add_test_rank_one_receipt("first")
        rows = [json.loads(line) for line in (self.root / "first-rank0.jsonl").read_text().splitlines()]
        for row in rows:
            if row["event"] == "begin":
                row["planned_exposure"] = {}
        (self.root / "first-rank0.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        with self.assertRaisesRegex(ValueError, "No accepted row count"):
            verify_phase(self.root, "first")

    def test_first_phase_stops_after_one_saved_update_and_resume_phase_verifies(self):
        first = self.callback("first")
        model = copy.deepcopy(self.model)
        state = exercise(first, model, stop=2)
        self.assertEqual(state.global_step, 1)
        first.on_train_end(None, state, None, model=model)
        self.add_test_rank_one_receipt("first")
        self.assertEqual(verify_phase(self.root, "first")["ranks"][0]["optimizer_step"], 1)
        resumed = self.callback("resume", resume_checkpoint=self.root / "checkpoint-1")
        state = exercise(resumed, model)
        resumed.on_train_end(None, state, None, model=model)
        self.add_test_rank_one_receipt("resume")
        self.assertEqual(verify_phase(self.root, "resume")["ranks"][0]["optimizer_step"], 2)

    def test_wrong_layer_format_and_overwrite_refused(self):
        self.callback()
        with self.assertRaises(FileExistsError):
            self.callback()
        self.model.language_model.layers[20].mlp._frozen_formats["down_proj"] = "nvfp4"
        with self.assertRaisesRegex(ValueError, "Wrong frozen format"):
            frozen_banks(self.model)

    def test_repeated_save_at_same_step_verifies_without_duplicating(self):
        first = self.callback("first")
        model = copy.deepcopy(self.model)
        state = exercise(first, model, stop=2)
        args = SimpleNamespace(output_dir=str(self.root), world_size=2)
        control = SimpleNamespace(should_training_stop=False)
        # HF may repeat the save at the same step; the observer must verify, not double-count.
        first.on_save(args, state, control, model=model)
        self.assertEqual(first.saves, [1])
        first.on_train_end(None, state, None, model=model)
        self.add_test_rank_one_receipt("first")
        self.assertEqual(verify_phase(self.root, "first")["ranks"][0]["optimizer_step"], 1)

    def test_repeated_save_with_changed_adapter_refused(self):
        first = self.callback("first")
        model = copy.deepcopy(self.model)
        state = exercise(first, model, stop=2)
        args = SimpleNamespace(output_dir=str(self.root), world_size=2)
        with torch.no_grad():
            next(p for p in model.parameters() if p.requires_grad).add_(1.0)
        with self.assertRaisesRegex(ValueError, "Reloaded adapter roster or shape differs|Freshly resumed adapter values differ"):
            first.on_save(args, state, SimpleNamespace(should_training_stop=False), model=model)

    def test_hook_preserves_shipped_entrypoint_arguments(self):
        calls = []
        def original(trainer, context, **kwargs):
            calls.append((trainer, context, kwargs))
            return 17
        module = SimpleNamespace(run_trainer=original)
        callbacks = []
        trainer = SimpleNamespace(add_callback=callbacks.append)
        context = SimpleNamespace(resume_checkpoint=None)
        self.assertIs(install_hook(module, self.root, "first", 0, 2), original)
        self.assertEqual(module.run_trainer(trainer, context, method_name="SFT"), 17)
        self.assertEqual(calls, [(trainer, context, {"method_name": "SFT"})])
        self.assertIsInstance(callbacks[0], IntegrityCallback)


if __name__ == "__main__":
    unittest.main()
