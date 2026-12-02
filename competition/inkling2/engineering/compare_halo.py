"""Base-versus-adapted prediction comparison on fixed inputs, inside the pinned Halo image.

Wraps the shipped trainer exactly as ``audit_halo_sft.py`` does: Halo builds the model, the trainer
restores the adapter from a saved checkpoint, and this callback reads predictions before any
optimizer step runs. It then sets ``should_training_stop`` so the loop performs zero steps.

Fixed inputs are the pinned dataset's first batches as the run's own collator builds them — not
hand-written prompts, because the release is multimodal and a guessed input shape would test the
guess rather than the model. Every batch is identified by a SHA-256 of its inputs.

What this measures: whether the saved adapter loads onto the same base, whether it changes
predictions deterministically, and by how much. What it does not measure: whether those
predictions are good. No grader runs here.
"""

import argparse
import functools
import hashlib
import json
import os
from pathlib import Path
import sys

import torch
from transformers import TrainerCallback

try:  # flat inside the container (both files sit in the stage dir), a package locally
    import audit_halo_sft as audit
except ImportError:
    from engineering import audit_halo_sft as audit

BATCHES = 4


class ComparisonComplete(Exception):
    """Raised only if the trainer would take a step; the comparison must not train."""


def row_record(row, offset=None):
    """Record one materialised logit row. A row of exact zeros is refused: uniform-zero logits compare
    equal no matter what the adapter does, which would report "no effect" for a pass that computed nothing.
    """
    if float(row.abs().max()) == 0.0:
        raise ValueError("Degenerate logits: the whole row is zero")
    size = int(row.numel())
    if size < 199998:
        raise ValueError(f"Logit width {size} is below the release's 199998-token vocabulary")
    record = {"sha256": hashlib.sha256(row.numpy().tobytes()).hexdigest(), "vocab_size": size,
              "argmax": int(row.argmax()), "max": float(row.max()),
              "logsumexp": float(torch.logsumexp(row, dim=-1))}
    if offset is not None:
        record["scored_from_end"] = offset
    return record


def compare_rows(base, adapted):
    """Pure comparison of two 1-D logit rows of identical length."""
    if base.shape != adapted.shape:
        raise ValueError("Cannot compare logit rows of different shapes")
    delta = (adapted - base).abs()
    return {"max_abs_delta": float(delta.max()), "mean_abs_delta": float(delta.mean()),
            "argmax_changed": int(base.argmax()) != int(adapted.argmax()),
            "base_argmax": int(base.argmax()), "adapted_argmax": int(adapted.argmax()),
            "identical": bool(delta.max() == 0)}


def batch_fingerprint(batch):
    """Identify the fixed input by its token ids, without writing model inputs to the journal."""
    digest = hashlib.sha256()
    for key in sorted(batch):
        value = batch[key]
        if isinstance(value, torch.Tensor):
            digest.update(key.encode())
            digest.update(audit.plain(value).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def scored_row(logits, max_scan=8):
    """The last row that actually computed something, scanning back from the end.

    The final positions of a batch are zero rows on this model (pads, and the last real token, which has
    no next-token target), so a fixed index scores nothing. The chosen offset is recorded, not assumed.
    """
    total = int(logits.shape[1])
    for offset in range(1, min(max_scan, total) + 1):
        row = audit.plain(logits[0, total - offset].float()).contiguous()
        if float(row.abs().max()) > 0.0:
            return row, offset
    raise ValueError(f"No non-zero logit row in the last {max_scan} positions of a {total}-token batch")


def forward_row(model, batch):
    """One forward through the trainer's own model object, keeping the trainer's input contract.

    Scores the last real (unpadded) token: a right-padded batch would otherwise be scored at a pad
    position, which this model emits as a row of zeros.
    """
    inputs = {key: value for key, value in batch.items() if key != "num_items_in_batch"}
    with torch.no_grad():
        output = model(**inputs)
    row, offset = scored_row(output.logits)
    return row_record(row, offset), row


class CompareCallback(TrainerCallback):
    def __init__(self, directory, checkpoint, expected_adapter_sha256, rank):
        super().__init__()
        self.directory = Path(directory)
        self.checkpoint = Path(checkpoint)
        self.expected_adapter_sha256 = expected_adapter_sha256
        self.rank = rank
        self.trainer = None

    def on_step_begin(self, args, state, control, **kwargs):
        raise ComparisonComplete("The comparison must never take an optimizer step")

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        from peft import PeftModel

        if model is None:
            raise ValueError("Trainer supplied no model to compare")
        adapter_file = self.checkpoint / "adapter_model.safetensors"
        digest = hashlib.sha256(adapter_file.read_bytes()).hexdigest()
        if digest != self.expected_adapter_sha256:
            raise ValueError(f"Loaded adapter {digest} is not the expected trained adapter")

        peft_model = model if isinstance(model, PeftModel) else next(
            (module for module in model.modules() if isinstance(module, PeftModel)), None)
        if peft_model is None or not hasattr(peft_model, "disable_adapter"):
            raise ValueError("No PeftModel with disable_adapter(); cannot produce a base reference")

        data = self.trainer.get_train_dataloader()
        rows = []
        was_training = model.training
        model.eval()
        try:
            for index, batch in enumerate(data):
                if index >= BATCHES:
                    break
                baseline, base_row = forward_row(model, batch)
                baseline_again, _ = forward_row(model, batch)
                with peft_model.disable_adapter():
                    plain, plain_row = forward_row(model, batch)
                    plain_again, _ = forward_row(model, batch)
                rows.append({
                    "batch_index": index, "batch_sha256": batch_fingerprint(batch),
                    "adapted": baseline, "adapted_repeat_sha256": baseline_again["sha256"],
                    "base": plain, "base_repeat_sha256": plain_again["sha256"],
                    "adapted_deterministic": baseline["sha256"] == baseline_again["sha256"],
                    "base_deterministic": plain["sha256"] == plain_again["sha256"],
                    **compare_rows(base_row, plain_row),
                })
        finally:
            if was_training:
                model.train()

        record = {
            "scope": "prediction comparison only; no grader, no capability score",
            "checkpoint": str(self.checkpoint),
            "adapter_model_sha256": digest,
            "global_step_at_restore": int(state.global_step),
            "batches": len(rows), "rank": self.rank, "results": rows,
        }
        out = self.directory / f"compare-rank{self.rank}.json"
        with out.open("x") as handle:
            json.dump(record, handle, indent=2)
        print(json.dumps({key: value for key, value in record.items() if key != "results"}),
              flush=True)
        # `should_training_stop` does not prevent the loop from entering its first step (observed), and
        # this job must never train. Leaving here is the only guarantee: the record is on disk and both
        # ranks exit 0, so torchrun reports success.
        os._exit(0)


def install_hook(entrypoint, directory, checkpoint, expected_adapter_sha256, rank):
    original = entrypoint.run_trainer

    @functools.wraps(original)
    def compared(trainer, context, *args, **kwargs):
        if context.resume_checkpoint is None:
            raise ValueError("The comparison requires the adapter restored from a checkpoint")
        callback = CompareCallback(directory, checkpoint, expected_adapter_sha256, rank)
        callback.trainer = trainer
        trainer.add_callback(callback)
        try:
            return original(trainer, context, *args, **kwargs)
        except ComparisonComplete:
            raise

    entrypoint.run_trainer = compared
    return original


def verify(directory):
    """Join both ranks: the adapter must move predictions identically on each, or this proves nothing."""
    records = []
    for rank in (0, 1):
        path = Path(directory) / f"compare-rank{rank}.json"
        if not path.is_file():
            raise ValueError(f"Missing comparison record for rank {rank}")
        records.append(json.loads(path.read_text()))
    first, second = records
    widths = {row["adapted"]["vocab_size"] for record in records for row in record["results"]} | \
             {row["base"]["vocab_size"] for record in records for row in record["results"]}
    if len(widths) != 1:
        raise ValueError(f"Ranks or passes disagree on the logit width: {sorted(widths)}")
    if first["adapter_model_sha256"] != second["adapter_model_sha256"]:
        raise ValueError("Ranks loaded different adapters")
    by_rank = [{row["batch_sha256"]: row for row in record["results"]} for record in records]
    for rank, rows in enumerate(by_rank):
        if not rows:
            raise ValueError(f"Rank {rank} compared no batches")
        for row in rows.values():
            if not row["adapted_deterministic"] or not row["base_deterministic"]:
                raise ValueError("A repeated forward pass changed its own logits")
    # Data-parallel ranks see disjoint shards, so only inputs present on both ranks can be compared
    # across them; every batch is still compared base-versus-adapted within its own rank.
    shared = set(by_rank[0]) & set(by_rank[1])
    for key in shared:
        one, two = by_rank[0][key], by_rank[1][key]
        if (one["adapted"]["sha256"], one["base"]["sha256"]) != (two["adapted"]["sha256"], two["base"]["sha256"]):
            raise ValueError("Ranks disagree on the logits for the same input")
    summary = []
    for rank, rows in enumerate(by_rank):
        for key, row in sorted(rows.items()):
            summary.append({
                "rank": rank, "batch_sha256": key[:16], "max_abs_delta": row["max_abs_delta"],
                "mean_abs_delta": row["mean_abs_delta"], "argmax_changed": row["argmax_changed"],
                "identical": row["identical"], "base_argmax": row["base_argmax"],
                "adapted_argmax": row["adapted_argmax"],
            })
    return {"scope": "prediction comparison only; no capability score",
            "adapter_model_sha256": first["adapter_model_sha256"], "vocab_size": sorted(widths)[0],
            "batches": summary, "shared_batches": len(shared),
            "rank_batch_counts": [len(rows) for rows in by_rank],
            "any_change": any(not row["identical"] for row in summary),
            "any_argmax_changed": any(row["argmax_changed"] for row in summary),
            "verified": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    # Mutually exclusive: --verify alone must parse, which a required --compare broke.
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--compare", action="store_true")
    mode.add_argument("--verify", action="store_true")
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--expect-adapter-sha256", type=str)
    parser.add_argument("trainer_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(verify(args.audit_dir), indent=2, sort_keys=True))
        return
    if args.checkpoint is None or not args.expect_adapter_sha256:
        parser.error("Comparison needs --checkpoint and --expect-adapter-sha256")
    forwarded = args.trainer_args[1:] if args.trainer_args[:1] == ["--"] else args.trainer_args
    if not forwarded:
        parser.error("Missing shipped SFT config")
    workspace = Path("/workspace")
    if not (workspace / "scripts/training/sft.py").is_file():
        parser.error("Run only inside the pinned Halo image")
    config = Path(forwarded[0])
    if not config.is_absolute():
        config = workspace / config
    audit.validate_smoke_inputs(config, "compare")
    sys.path.insert(0, str(workspace))
    import halo.entrypoints.script as entrypoint
    rank = int(os.environ["RANK"])
    if int(os.environ["WORLD_SIZE"]) != 2:
        parser.error("The frozen-bank EP2 comparison requires exactly two ranks")
    if "--resume_from_checkpoint=true" not in forwarded:
        parser.error("The comparison must resume from the saved checkpoint")
    original = install_hook(entrypoint, args.audit_dir, args.checkpoint, args.expect_adapter_sha256, rank)
    sys.argv = [str(workspace / "scripts/training/sft.py"), *forwarded]
    try:
        import runpy
        runpy.run_path(sys.argv[0], run_name="__main__")
    finally:
        entrypoint.run_trainer = original


if __name__ == "__main__":
    main()
