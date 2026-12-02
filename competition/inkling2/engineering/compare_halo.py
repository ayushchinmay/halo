"""Base-versus-adapted prediction comparison on fixed inputs, inside the pinned Halo image.

Wraps the shipped trainer exactly as ``audit_halo_sft.py`` does: Halo builds the model, the trainer
restores the adapter from a saved checkpoint, and this callback reads predictions before any
optimizer step runs, then leaves the process so the loop cannot step.

Fixed inputs are the pinned dataset's first batches as the run's own collator builds them — not
hand-written prompts, because the release is multimodal and a guessed input shape would test the
guess rather than the model. Every batch is identified by a SHA-256 of its inputs.

The diagnostic target is the **first supervised answer token**, selected from ``labels``: the run
trains with ``train_on_completions_only``, so prompt positions are -100. An earlier revision scored a
fixed position near the end of the batch and therefore measured a structural role token
(200001, ``<|message_model|>``), which says nothing about answer quality. This scores the token the
loss actually trains on and reports its log-probability under base and adapted.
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

BATCHES = int(os.environ.get("HALO_COMPARE_BATCHES", "4"))
PAD_LABEL = -100


class ComparisonComplete(Exception):
    """Raised only if the trainer would take a step; the comparison must not train."""


def answer_target(batch):
    """Index and id of the first supervised answer token.

    ``labels`` marks prompt positions -100 (``train_on_completions_only``), so the first non-(-100)
    position at index >= 1 is the first token the loss trains on. The logits at ``index - 1`` are the
    ones that predict it.
    """
    labels = batch.get("labels")
    if labels is None:
        raise ValueError("Batch carries no labels; an answer target cannot be selected")
    plain = audit.plain(labels)
    if plain.ndim != 2 or plain.shape[0] != 1:
        raise ValueError(f"Expected one sequence per batch, got shape {tuple(plain.shape)}")
    positions = (plain[0] != PAD_LABEL).nonzero().flatten().tolist()
    for index in positions:
        if index >= 1:
            return index, int(plain[0, index])
    raise ValueError("No supervised token at index >= 1; there is nothing to score")


def target_stats(row, target):
    """Top-1 and the target token's log-probability for one materialised logit row.

    A row of exact zeros is refused. Two all-zero rows compare bit-identical, so accepting one would
    report "the adapter changes nothing" for a forward pass that computed nothing.
    """
    if float(row.abs().max()) == 0.0:
        raise ValueError("Degenerate logits: the whole row is zero")
    size = int(row.numel())
    if not 0 <= target < size:
        raise ValueError(f"Target {target} is outside the {size}-token head")
    logprobs = torch.log_softmax(row, dim=-1)
    top1 = int(row.argmax())
    return {"sha256": hashlib.sha256(row.numpy().tobytes()).hexdigest(), "vocab_size": size,
            "top1": top1, "top1_is_target": top1 == target,
            "target_logprob": float(logprobs[target])}


def compare_rows(*, base, adapted):
    """Pure comparison of two 1-D logit rows of identical length.

    Keyword-only on purpose: the first version of this comparison passed these positionally and
    reversed them, which mislabelled base and adapted throughout the published artifact.
    """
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


def score_at(model, batch, position, target):
    """One forward through the trainer's own model object, scoring `position` for `target`."""
    inputs = {key: value for key, value in batch.items() if key != "num_items_in_batch"}
    with torch.no_grad():
        logits = model(**inputs).logits
    depth = int(logits.shape[1])
    if not 0 <= position < depth:
        raise ValueError(f"Position {position} is outside the batch's {depth} positions")
    row = audit.plain(logits[0, position].float()).contiguous()
    return target_stats(row, target), row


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
            for batch_index, batch in enumerate(data):
                if batch_index >= BATCHES:
                    break
                index, target = answer_target(batch)
                position = index - 1  # logits here predict the token at `index`
                adapted, adapted_row = score_at(model, batch, position, target)
                adapted_again, _ = score_at(model, batch, position, target)
                with peft_model.disable_adapter():
                    base, base_row = score_at(model, batch, position, target)
                    base_again, _ = score_at(model, batch, position, target)
                rows.append({
                    "batch_index": batch_index, "batch_sha256": batch_fingerprint(batch),
                    "target_index": index, "target_token": target,
                    "adapted": adapted, "adapted_repeat_sha256": adapted_again["sha256"],
                    "base": base, "base_repeat_sha256": base_again["sha256"],
                    "adapted_deterministic": adapted["sha256"] == adapted_again["sha256"],
                    "base_deterministic": base["sha256"] == base_again["sha256"],
                    "target_logprob_gain": adapted["target_logprob"] - base["target_logprob"],
                    **compare_rows(base=base_row, adapted=adapted_row),
                })
        finally:
            if was_training:
                model.train()

        record = {
            "scope": "answer-token prediction comparison only; no grader, no capability score",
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
    """Join both ranks over the answer-token diagnostic for the same adapter."""
    records = []
    for rank in (0, 1):
        path = Path(directory) / f"compare-rank{rank}.json"
        if not path.is_file():
            raise ValueError(f"Missing comparison record for rank {rank}")
        records.append(json.loads(path.read_text()))
    first, second = records
    widths = {row[side]["vocab_size"] for record in records
              for row in record["results"] for side in ("base", "adapted")}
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
                "rank": rank, "batch_sha256": key[:16],
                "target_index": row["target_index"], "target_token": row["target_token"],
                "base_target_logprob": row["base"]["target_logprob"],
                "adapted_target_logprob": row["adapted"]["target_logprob"],
                "target_logprob_gain": row["target_logprob_gain"],
                "base_top1_is_target": row["base"]["top1_is_target"],
                "adapted_top1_is_target": row["adapted"]["top1_is_target"],
                "max_abs_delta": row["max_abs_delta"], "mean_abs_delta": row["mean_abs_delta"],
                "identical": row["identical"],
            })
    gains = [row["target_logprob_gain"] for row in summary]
    improved = sum(1 for gain in gains if gain > 0)
    return {"scope": "answer-token prediction diagnostic only; no capability score",
            "adapter_model_sha256": first["adapter_model_sha256"], "vocab_size": sorted(widths)[0],
            "batches": summary, "shared_batches": len(shared),
            "rank_batch_counts": [len(rows) for rows in by_rank],
            "mean_target_logprob_gain": sum(gains) / len(gains),
            "batches_improved": improved, "batches_total": len(gains),
            "any_change": any(not row["identical"] for row in summary),
            "distinct_targets": sorted({row["target_token"] for row in summary}),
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
