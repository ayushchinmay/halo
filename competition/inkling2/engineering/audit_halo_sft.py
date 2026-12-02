"""Audit the shipped Halo SFT trainer via callbacks; no alternate training implementation.

Run under torchrun inside the admitted Halo image. CPU fixtures test this observer,
not Halo's EP runtime. Evidence is per rank; never infer a capability score here.
"""
import argparse
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import re
import runpy
import sys

import torch
from transformers import TrainerCallback

REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
MODEL_ID = "thinkingmachines/Inkling-2-Mini"
CONFIG_SHA256 = "3ad495ca5e84a9c88ecd0a546657e200acc365743f03625457fd675bcae180dd"
DATA_SHA256 = "9d8a0d9ef25d2330d59edd4a59e15eac193b0d2dfcea67836666b16a570a05ec"
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "relative_position_bias", "o_proj")
TARGET_PATTERN = (r".*language_model\.layers\.\d+\.self_attn\."
                  r"(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear")
FACTOR = re.compile(r"(?:^|\.)language_model\.layers\.(\d+)\.self_attn\."
                    r"(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear\."
                    r"lora_([AB])(?:\.[^.]+)?\.weight$")
LAYER = re.compile(r"(?:^|\.)language_model\.layers\.(\d+)\.mlp$")


def plain(tensor):
    """Materialise a tensor subclass (Halo wraps adapters in DTensor) as a plain dense CPU tensor."""
    tensor = tensor.detach()
    if hasattr(tensor, "full_tensor"):          # torch.distributed DTensor
        tensor = tensor.full_tensor()
    elif type(tensor) is not torch.Tensor and hasattr(tensor, "as_subclass"):
        tensor = tensor.as_subclass(torch.Tensor)
    return tensor.to("cpu").contiguous()


def tensor_record(tensor):
    # Refuse rather than silently copy: a transposed frozen bank would materialise gigabytes.
    if type(tensor) is torch.Tensor and not tensor.is_contiguous():
        raise ValueError("Audit refuses a noncontiguous tensor rather than copying an entire bank")
    tensor = plain(tensor)
    if tensor.numel() == 0:
        raise ValueError("Audit refuses an empty tensor")
    raw = tensor.reshape(-1).view(torch.uint8)
    digest = hashlib.sha256()
    for offset in range(0, raw.numel(), 16 * 1024 * 1024):
        digest.update(raw[offset:offset + 16 * 1024 * 1024].cpu().numpy().tobytes())
    return {"shape": list(tensor.shape), "dtype": str(tensor.dtype), "sha256": digest.hexdigest()}


def adapter_tensors(model):
    tensors = {}
    slots = set()
    expected = {(layer, projection, side) for layer in range(24) for projection in PROJECTIONS for side in "AB"}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        match = FACTOR.search(name)
        if match is None:
            raise ValueError(f"Unexpected trainable outside attention LoRA: {name}")
        layer, projection, side = match.groups()
        slot = (int(layer), projection, side)
        if slot in slots or parameter.ndim != 2 or parameter.shape[0 if side == "A" else 1] != 16:
            raise ValueError(f"Invalid or duplicate rank-16 adapter: {name}")
        slots.add(slot)
        if not torch.isfinite(parameter).all().item():
            raise ValueError(f"Nonfinite adapter: {name}")
        tensors[f"{layer}/{projection}/{side}"] = plain(parameter).clone()
    if slots != expected:
        raise ValueError("Trainable attention factor roster differs from 24 layers x 5 projections x A/B")
    return tensors


def frozen_banks(model):
    result, seen = {}, set()
    for name, module in model.named_modules():
        # Direct __dict__ membership avoids duplicate matches through forwarding PEFT wrappers.
        if "_frozen_formats" not in vars(module):
            continue
        match = LAYER.search(name)
        if match is None or set(module._frozen_formats) != {"gate_up_proj", "down_proj"}:
            raise ValueError(f"Unexpected frozen expert module: {name}")
        layer = int(match.group(1))
        if layer in seen:
            raise ValueError("Duplicate physical expert layer")
        seen.add(layer)
        expected_format = "nvfp4" if layer < 20 else "mxfp8"
        for projection, quant_format in sorted(module._frozen_formats.items()):
            if quant_format != expected_format:
                raise ValueError(f"Wrong frozen format at layer {layer}: {quant_format}")
            bank = module.build_frozen_bank(projection)
            parts = {}
            for part in ("data", "scales", "global_scale"):
                tensor = getattr(bank, part)
                if tensor is not None:
                    if tensor.requires_grad:
                        raise ValueError(f"Frozen bank tensor requires grad: {name}/{part}")
                    parts[part] = tensor_record(tensor)
            if "data" not in parts or "scales" not in parts or ("global_scale" in parts) != (layer < 20):
                raise ValueError("Incomplete frozen expert bank")
            result[f"{layer}/{projection}"] = {"format": quant_format, "parts": parts}
    if seen != set(range(24)):
        raise ValueError("Expected frozen expert banks on all 24 physical layers")
    return result


def fingerprint(tensors):
    return {name: tensor_record(value) for name, value in sorted(tensors.items())}


def changed(before, after):
    if before.keys() != after.keys():
        raise ValueError("Adapter roster changed during the run")
    maximum = 0.0
    for name in before:
        if before[name].shape != after[name].shape or before[name].dtype != after[name].dtype:
            raise ValueError("Adapter shape/dtype changed during the run")
        maximum = max(maximum, (after[name].float() - before[name].float()).abs().max().item())
    return maximum


def loaded_weights_revision(model):
    try:
        from halo.checkpoint.weights_source import weights_read_at
    except (ImportError, AttributeError):
        return None
    return weights_read_at(model)


def validate_smoke_inputs(config_path, phase):
    config_path = Path(config_path)
    if hashlib.sha256(config_path.read_bytes()).hexdigest() != CONFIG_SHA256:
        raise ValueError("EP2 config fingerprint mismatch")
    config = _load_yaml(config_path.read_bytes())
    required = {
        "model_name_or_path": MODEL_ID,
        "model_revision": REVISION,
        "expert_parallel_size": 2,
        "expert_tensor_parallel_size": 1,
        "ep_lazy_loading": True,
        "frozen_quantized_experts": True,
        "lowp_precision": "bf16",
        "merge_expert_lora_on_save": False,
        "save_sharded_ep": False,
        "use_peft": True,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_target_modules": TARGET_PATTERN,
        "conversation_field": "messages",
        "assistant_message_template": "<|message_model|>",
        "train_on_completions_only": True,
        "max_steps": 2,
        "seed": 42,
        "data_seed": 42,
        "save_strategy": "steps",
        "save_steps": 1,
        "save_total_limit": 2,
        "eval_strategy": "no",
        "report_to": "none",
        "push_to_hub": False,
    }
    for key, expected in required.items():
        if config.get(key) != expected:
            raise ValueError(f"Unexpected smoke config field {key}")
    datasets = config.get("dataset")
    if not isinstance(datasets, list) or len(datasets) != 1:
        raise ValueError("Smoke must use the single pinned serialization-only dataset")
    data_path = Path(datasets[0])
    if hashlib.sha256(data_path.read_bytes()).hexdigest() != DATA_SHA256:
        raise ValueError("Serialization-only data fingerprint mismatch")
    if config.get("save_only_model") is not False or config.get("allow_optimizer_warm_restart") is not False:
        raise ValueError("Smoke must retain exact optimizer-resume state")
    return {"config_sha256": CONFIG_SHA256, "dataset_sha256": DATA_SHA256,
            "model_id": MODEL_ID, "model_revision": REVISION, "phase": phase}


def _load_yaml(raw: bytes):
    """PyYAML may be absent in the training image; Halo pins ruamel.yaml, so fall back to it."""
    try:
        import yaml
        return yaml.safe_load(raw)
    except ImportError:
        from io import StringIO
        from ruamel.yaml import YAML
        return YAML(typ="safe").load(StringIO(raw.decode("utf-8")))


def checkpoint_adapter(checkpoint, live=None):
    """Check a saved checkpoint's full adapter roster and values without writing tensor contents to logs."""
    import json
    from safetensors import safe_open

    checkpoint = Path(checkpoint)
    adapter_path = checkpoint / "adapter_model.safetensors"
    config_path = checkpoint / "adapter_config.json"
    cfg = json.loads(config_path.read_text())
    if cfg.get("r") != 16 or cfg.get("lora_alpha") != 32:
        raise ValueError("Saved adapter config differs from pinned Mini rank/scale/base")
    if "Inkling-2-Mini" not in str(cfg.get("base_model_name_or_path", "")):
        raise ValueError("Saved adapter config names a different base model")
    if not _targets_cover_attention(cfg.get("target_modules")):
        raise ValueError("Saved adapter target pattern differs from the pinned attention-only recipe")
    expected = {(layer, projection, side) for layer in range(24)
                for projection in PROJECTIONS for side in "AB"}
    observed = {}
    with safe_open(str(adapter_path), framework="pt", device="cpu") as f:
        keys = f.keys()
        if len(keys) != 240:
            raise ValueError("Saved adapter file does not contain exactly 240 attention factors")
        for key in keys:
            match = FACTOR.search(key)
            if match is None:
                raise ValueError(f"Unexpected saved adapter tensor key: {key}")
            layer, projection, side = match.groups()
            slot = (int(layer), projection, side)
            if slot in observed:
                raise ValueError("Duplicate saved adapter factor")
            shape = tuple(f.get_slice(key).get_shape())
            if len(shape) != 2 or shape[0 if side == "A" else 1] != 16:
                raise ValueError("Saved adapter tensor has wrong rank dimension")
            tensor = f.get_tensor(key)
            if not torch.isfinite(tensor).all().item():
                raise ValueError("Saved adapter contains a nonfinite tensor")
            normalized = f"{layer}/{projection}/{side}"
            if live is not None:
                if normalized not in live or tuple(live[normalized].shape) != shape:
                    raise ValueError("Reloaded adapter roster or shape differs from checkpoint")
                if not torch.equal(tensor.to(live[normalized].dtype), live[normalized].cpu()):
                    raise ValueError("Freshly resumed adapter values differ from checkpoint bytes")
            observed[slot] = {"shape": list(shape), "dtype": str(tensor.dtype),
                              "sha256": hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()}
    if set(observed) != expected:
        raise ValueError("Saved adapter factor roster is incomplete")
    digest = hashlib.sha256(adapter_path.read_bytes()).hexdigest()
    return {"adapter_file_sha256": digest, "factor_count": len(observed),
            "adapter_config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest()}


def _targets_cover_attention(targets) -> bool:
    """PEFT may store the regex verbatim or expand it to module names; both must cover exactly the five
    attention projections. The 240-tensor roster below is the real guard either way."""
    if isinstance(targets, str):
        return targets == TARGET_PATTERN
    entries = [str(entry) for entry in (targets or ())]
    return bool(entries) and all(any(projection in entry for entry in entries) for projection in PROJECTIONS)


def verify_checkpoint(checkpoint, rank, world_size, expected_step, live=None):
    checkpoint = Path(checkpoint)
    if not checkpoint.is_dir():
        raise ValueError(f"Missing checkpoint directory: checkpoint-{expected_step}")
    required = {"trainer_state.json", "scheduler.pt", "optimizer_meta.pt",
                *(f"optimizer_shard_{r:05d}.pt" for r in range(world_size)),
                *(f"rng_state_{r}.pth" for r in range(world_size))}
    missing = sorted(name for name in required if not (checkpoint / name).is_file())
    if missing:
        raise ValueError(f"Incomplete exact-resume checkpoint artifacts: {missing}")
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    if state.get("global_step") != expected_step or state.get("max_steps") != 2:
        raise ValueError("Saved trainer state has unexpected optimizer step horizon")
    adapter = checkpoint_adapter(checkpoint, live)
    return {"checkpoint": str(checkpoint), "global_step": expected_step,
            "world_size": world_size, "resume_files": sorted(required), **adapter}


def verify_phase(directory, phase):
    directory = Path(directory)
    expected_step = 1 if phase == "first" else 2
    records = []
    for rank in range(2):
        inputs = json.loads((directory / f"inputs-rank{rank}.json").read_text())
        if (inputs.get("config_sha256") != CONFIG_SHA256 or inputs.get("dataset_sha256") != DATA_SHA256
                or inputs.get("model_id") != MODEL_ID or inputs.get("model_revision") != REVISION
                or inputs.get("halo_source_version") != "1.3.0"):
            raise ValueError("Per-rank input/source manifest differs from pinned smoke")
        rows = [json.loads(line) for line in (directory / f"{phase}-rank{rank}.jsonl").read_text().splitlines()]
        if any(row.get("rank") != rank or row.get("phase") != phase for row in rows):
            raise ValueError("Rank/phase label mismatch in observer journal")
        events = {event: [row for row in rows if row["event"] == event]
                  for event in ("begin", "gradient", "step", "loss", "checkpoint", "end")}
        if any(len(events[event]) != 1 for event in ("begin", "end")):
            raise ValueError("Missing or duplicate phase boundary events")
        if any(len(events[event]) != 1 for event in ("gradient", "step", "loss", "checkpoint")):
            raise ValueError("Expected one gradient, optimizer update, finite loss and checkpoint per phase")
        repeats = [row for row in rows if row["event"] == "checkpoint_repeat"]
        for row in repeats:
            if row.get("global_step") != expected_step or row.get("adapter_file_sha256") != events["checkpoint"][0].get("adapter_file_sha256"):
                raise ValueError("A repeated save at the same step produced a different checkpoint")
        begin, end = events["begin"][0], events["end"][0]
        exposure = begin.get("planned_exposure") or {}
        if not exposure.get("accepted_train_rows_this_rank"):
            raise ValueError("No accepted row count recorded for this rank")
        if not exposure.get("rows_per_optimizer_step_world"):
            raise ValueError("No rows-per-optimizer-step count recorded")
        if not begin.get("loaded_base_revision_verified") or not end.get("observed_training_integrity_passed"):
            raise ValueError("Rank did not verify pinned loaded base or training integrity")
        if events["gradient"][0].get("global_step") != expected_step:
            raise ValueError("Gradient event step mismatch")
        if events["step"][0].get("global_step") != expected_step:
            raise ValueError("Optimizer update event step mismatch")
        if events["loss"][0].get("global_step") != expected_step:
            raise ValueError("Finite loss event step mismatch")
        if events["checkpoint"][0].get("global_step") != expected_step:
            raise ValueError("Saved checkpoint event step mismatch")
        if not events["checkpoint"][0].get("adapter_file_sha256"):
            raise ValueError("Checkpoint adapter file fingerprint absent")
        records.append({"rank": rank, "loaded_base_revision_verified": True,
                        "accepted_train_rows_this_rank": exposure["accepted_train_rows_this_rank"],
                        "rows_per_optimizer_step_world": exposure["rows_per_optimizer_step_world"],
                        "optimizer_step": expected_step, "adapter_file_sha256": events["checkpoint"][0]["adapter_file_sha256"],
                        "frozen_unchanged": end.get("frozen_unchanged")})
    return {"phase": phase, "ranks": records, "training_score": None,
            "scope": "per-rank integrity observer only; no capability evaluation"}


class IntegrityCallback(TrainerCallback):
    def __init__(self, directory, phase, rank, world_size, resume_checkpoint=None, trainer=None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        if phase not in ("first", "resume", "continuous"):
            raise ValueError(f"Unknown audit phase: {phase}")
        self.phase, self.rank, self.world_size = phase, rank, world_size
        self.resume_checkpoint = Path(resume_checkpoint) if resume_checkpoint else None
        self.trainer = trainer
        self.start = 0 if phase in ("first", "continuous") else 1
        self.final = 1 if phase == "first" else 2
        self.steps, self.losses, self.optimizer_events, self.gradient_events, self.saves = [], {}, [], [], []
        self.journal = self.directory / f"{phase}-rank{rank}.jsonl"
        self.journal.open("x").close()

    def emit(self, event, **data):
        with self.journal.open("a") as handle:
            handle.write(json.dumps(dict(event=event, phase=self.phase, rank=self.rank, **data), allow_nan=False) + "\n")

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        if state.global_step != self.start or state.max_steps != 2:
            raise ValueError("Unexpected initial/resume optimizer horizon")
        config = model.config
        text = config.get_text_config() if callable(getattr(config, "get_text_config", None)) else config
        loops = {name: getattr(text, name, None) for name in
                 ("num_hidden_layers", "loop_layer_index_start", "loop_layer_index_end", "loop_num_passes")}
        if tuple(loops.values()) != (24, 6, 18, 3):
            raise ValueError(f"Stock three-pass topology changed: {loops}")
        exposure = self.planned_exposure(args)
        revisions = [getattr(level, "_commit_hash", None) for level in (config, text)]
        loaded_revision = loaded_weights_revision(model)
        self.lineage_verified = loaded_revision == REVISION
        self.initial = adapter_tensors(model)
        self.previous = self.initial
        self.bank_before = frozen_banks(model)
        if self.phase == "resume":
            if self.resume_checkpoint is None or self.resume_checkpoint.name != "checkpoint-1":
                raise ValueError("Resume must target the exact step-one checkpoint")
            first_path = self.directory / f"first-rank{self.rank}.jsonl"
            first_rows = [json.loads(line) for line in first_path.read_text().splitlines()]
            begin = next((row for row in first_rows if row["event"] == "begin"), None)
            end = next((row for row in first_rows if row["event"] == "end"), None)
            if (begin is None or end is None or not begin.get("loaded_base_revision_verified")
                    or not end.get("observed_training_integrity_passed")):
                raise ValueError("Fresh resume lacks a passing prior step-one run on the pinned base")
            self.resume_artifacts = verify_checkpoint(self.resume_checkpoint, self.rank, self.world_size, 1,
                                                      live=self.initial)
        else:
            if self.resume_checkpoint is not None or not self.lineage_verified:
                raise ValueError("First optimizer update must load the exact pinned official base revision")
            self.resume_artifacts = None
        self.emit("begin", global_step=state.global_step, loops=loops, config_revisions=revisions,
                  configured_base_revision=REVISION, loaded_weights_revision=loaded_revision,
                  loaded_config_revisions=revisions, loaded_base_revision_verified=self.lineage_verified,
                  frozen_banks=self.bank_before, adapter=fingerprint(self.initial),
                  resume_checkpoint_artifacts=self.resume_artifacts, planned_exposure=exposure)

    def planned_exposure(self, args):
        """Accepted rows this rank will read and the rows each optimizer step consumes, as the trainer holds them."""
        dataset = getattr(self.trainer, "train_dataset", None)
        rows = len(dataset) if dataset is not None and hasattr(dataset, "__len__") else None
        if rows is not None and rows <= 0:
            raise ValueError("Trainer accepted no training rows")
        per_step = None
        try:
            per_step = (int(args.per_device_train_batch_size) * int(args.gradient_accumulation_steps)
                        * int(args.world_size))
        except (AttributeError, TypeError, ValueError):
            pass
        if per_step is not None and per_step <= 0:
            raise ValueError("Optimizer step would consume no rows")
        return {"accepted_train_rows_this_rank": rows, "rows_per_optimizer_step_world": per_step,
                "note": "counts only; supervised token exposure needs the rendered masks and is not recorded here"}

    def on_optimizer_step(self, args, state, control, optimizer=None, **kwargs):
        if bool(getattr(optimizer, "step_was_skipped", False)):
            raise ValueError("Optimizer step skipped")
        self.optimizer_events.append(state.global_step + 1)

    def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
        maximum = 0.0
        for name, parameter in model.named_parameters():
            if parameter.requires_grad and parameter.grad is not None:
                gradient = parameter.grad.detach()
                if not torch.isfinite(gradient).all().item():
                    raise ValueError(f"Nonfinite adapter gradient: {name}")
                maximum = max(maximum, gradient.abs().max().item())
        if maximum <= 0:
            raise ValueError("No nonzero attention adapter gradient")
        self.gradient_events.append(state.global_step + 1)
        self.emit("gradient", global_step=state.global_step + 1, maximum_absolute_gradient=maximum)

    def on_step_end(self, args, state, control, model=None, **kwargs):
        current = adapter_tensors(model)
        delta = changed(self.previous, current)
        if not math.isfinite(delta) or delta <= 0:
            raise ValueError("Optimizer step produced no finite adapter change")
        self.steps.append(state.global_step)
        self.emit("step", global_step=state.global_step, maximum_adapter_delta=delta, adapter=fingerprint(current))
        self.previous = current

    def on_save(self, args, state, control, model=None, **kwargs):
        step = state.global_step
        if step not in (1, 2) or (self.phase == "first" and step != 1):
            raise ValueError("Unexpected checkpoint save step")
        path = Path(args.output_dir) / f"checkpoint-{step}"
        record = verify_checkpoint(path, self.rank, self.world_size, step, live=adapter_tensors(model))
        # HF may save again at the same step (its end-of-training save); verify every write, record each step once.
        repeated = step in self.saves
        if not repeated:
            self.saves.append(step)
        self.emit("checkpoint_repeat" if repeated else "checkpoint", **record)
        if self.phase == "first":
            control.should_training_stop = True
        return control

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is not None and "loss" in logs:
            loss = float(logs["loss"])
            if not math.isfinite(loss):
                raise ValueError("Nonfinite logged training loss")
            if state.global_step in self.losses:
                raise ValueError("Duplicate step loss evidence")
            self.losses[state.global_step] = loss
            self.emit("loss", global_step=state.global_step, loss=loss)

    def on_train_end(self, args, state, control, model=None, **kwargs):
        after = frozen_banks(model)
        final = adapter_tensors(model)
        expected = list(range(self.start + 1, self.final + 1))
        passed = (state.global_step == self.final and self.steps == expected and self.saves == expected
                  and self.optimizer_events == expected
                  and self.gradient_events == expected
                  and sorted(self.losses) == expected and after == self.bank_before
                  and changed(self.initial, final) > 0 and self.lineage_verified)
        self.emit("end", final_step=state.global_step, steps=self.steps, optimizer_events=self.optimizer_events,
                  gradient_events=self.gradient_events, saves=self.saves,
                  losses=self.losses, frozen_unchanged=after == self.bank_before,
                  adapter=fingerprint(final), loaded_base_revision_verified=self.lineage_verified,
                  observed_training_integrity_passed=passed,
                  scope="observer evidence only; full save/reload/resume audit and capability evaluation are separate")
        if not passed:
            raise ValueError("Incomplete or failed per-rank training integrity evidence; inspect journal")


def install_hook(entrypoint, directory, phase, rank, world_size):
    original = entrypoint.run_trainer

    @functools.wraps(original)
    def audited(trainer, context, *args, **kwargs):
        resume = context.resume_checkpoint
        if phase == "first" and resume is not None:
            raise ValueError("First phase unexpectedly resolved a resume checkpoint")
        if phase == "resume" and (resume is None or Path(resume).name != "checkpoint-1"):
            raise ValueError("Resume phase requires explicit step-one checkpoint")
        trainer.add_callback(IntegrityCallback(directory, phase, rank, world_size, resume, trainer))
        return original(trainer, context, *args, **kwargs)

    entrypoint.run_trainer = audited
    return original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--phase", choices=("first", "resume"))
    group.add_argument("--verify-phase", choices=("first", "resume"))
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("trainer_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.verify_phase:
        print(json.dumps(verify_phase(args.audit_dir, args.verify_phase), indent=2, sort_keys=True))
        return
    forwarded = args.trainer_args[1:] if args.trainer_args[:1] == ["--"] else args.trainer_args
    if not forwarded:
        parser.error("Missing shipped SFT config")
    workspace = Path("/workspace")
    if not (workspace / "scripts/training/sft.py").is_file():
        parser.error("Run only inside the pinned Halo image")
    config = Path(forwarded[0])
    if not config.is_absolute():
        config = workspace / config
    input_record = validate_smoke_inputs(config, args.phase)
    sys.path.insert(0, str(workspace))
    import halo.entrypoints.script as entrypoint
    rank, world_size = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    if world_size != 2:
        parser.error("The frozen-bank EP2 observer requires exactly two ranks")
    if args.phase == "resume" and "--resume_from_checkpoint=true" not in forwarded:
        parser.error("Resume phase must explicitly request exact checkpoint resume")
    original = install_hook(entrypoint, args.audit_dir, args.phase, rank, world_size)
    input_record["sft_script_sha256"] = hashlib.sha256((workspace / "scripts/training/sft.py").read_bytes()).hexdigest()
    input_record["halo_source_version"] = __import__("tomllib").loads((workspace / "pyproject.toml").read_text())["project"]["version"]
    input_record["halo_source_commit"] = "14a6ce3199ce22005bd683e8f60c67391637b4bc"
    if input_record["halo_source_version"] != "1.3.0":
        parser.error("Halo source version is not 1.3.0")
    args.audit_dir.mkdir(parents=True, exist_ok=True)
    (args.audit_dir / f"inputs-rank{rank}.json").write_text(json.dumps(input_record, indent=2) + "\n")
    sys.argv = [str(workspace / "scripts/training/sft.py"), *forwarded]
    try:
        runpy.run_path(sys.argv[0], run_name="__main__")
    finally:
        entrypoint.run_trainer = original


if __name__ == "__main__":
    main()
