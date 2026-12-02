# Base-versus-adapted prediction comparison — 2026-12-02

Does the adapter this run saved actually load onto the same base, and does it change predictions? Yes to both, on six fixed batches. **This is not a capability measurement**: no grader runs, and the training data was synthetic serialization-only material, so nothing here says the model improved.

## What ran

Forward-only, on the same `B200:2` EP2 allocation, with the release's frozen NVFP4/MXFP8 banks. Halo built the model and the trainer restored `checkpoint-2`; the callback read predictions and exited **before any optimizer step**. Four forwards per batch: adapted twice, base twice (with `PeftModel.disable_adapter()`), so every number below is reproducible within the run.

| Property | Value |
|---|---|
| Adapter loaded | `9cdc1ee6e279881d58cb2fe99b082b0661f8ca578d90da821b1b8f22063b2bce` — the digest `checkpoint-2` saved |
| Restored at | global step 2 |
| Batches compared | 6 (3 per rank; the two ranks see disjoint data-parallel shards) |
| Logit width | 200058 (the head is wider than the tokenizer's 199998 special tokens) |
| Scored position | 2 from the end on every batch — the model emits zero rows at its final positions |
| Determinism | every repeated forward reproduced its own SHA-256 exactly |

## Result

| Rank | Batch (sha prefix) | mean abs Δ | max abs Δ | base top-1 | adapted top-1 |
|---|---|---|---|---|---|
| 0 | `257ffef9541e4c19` | 0.351 | 1.944 | 200001 | 200001 |
| 0 | `d672972c11a98a3d` | 0.139 | 1.048 | 200001 | 200001 |
| 0 | `f3d360c3929cee59` | 0.639 | 2.644 | 200001 | 200001 |
| 1 | `13c92d18c6c1348f` | 0.113 | 0.752 | 200001 | 200001 |
| 1 | `5cc5d5cf71772cfb` | 0.157 | 0.992 | 200001 | 200001 |
| 1 | `dce7fc7b41d8f296` | 0.084 | 0.655 | 200001 | 200001 |

**The adapter changes the distribution but not the decision.** Logits move by 0.08–0.64 on average and up to 2.64 at the peak, yet the argmax is the same token on all six batches.

That is a weaker result than it looks, and the reason matters: the model is extremely peaked here (`max` equals `logsumexp` to three decimals on every batch — essentially all mass on token 200001), so a top-1 flip would need a much larger perturbation than two optimizer steps at default LR can produce. Two steps on synthetic data were never going to move a decision. The right reading is "the adapter is live and materially changes the logit field", not "the adapter has no effect" and certainly not "the adapter is good".

## Provenance and one honest wrinkle

The six records were written by the container (`compare-5/compare-rank{0,1}.json`, adapter digest and per-batch hashes recorded). The in-container verification step then failed on an argument-parsing bug of mine (`--compare` was `required=True`, so `--verify` alone could not parse), so verification ran **locally** over those unmodified records with the same `verify()` function, and its output is `compare-verification-local.json` beside this file. A re-run would produce a self-contained receipt; the evidence is unchanged, but this is why the receipt for that attempt says `comparison_verified: false`.

## Defects found and fixed during this exercise (all mine, none in Halo)

| Defect | Symptom | Fix |
|---|---|---|
| `@modal.method` on a standalone function | `TypeError: unexpected keyword argument 'image'` | `@app.function` inside the App |
| payload read from one directory | `FileNotFoundError: engineering/smoke.yaml` | code from `engineering/`, pinned inputs from the run directory |
| no `volume.commit()` | logs vanished with the container | commit after the subprocess |
| `should_training_stop` in `on_train_begin` | loop still entered its first step | exit from the callback before the loop |
| hard-coded vocab 199998 | `ValueError: Unexpected vocabulary size 200058` | record the width; refuse only below 199998 |
| scoring the final position | all-zero logits that compared "identical" | scan back for the last non-zero row, record the offset |
| cross-rank equality of batches | failed: ranks legitimately see different shards | compare only overlapping inputs |
| `--compare` required | `--verify` unparseable | mutually exclusive required group |

The zero-row defect is the one worth remembering: two all-zero logit rows compare bit-identical, so a broken forward would have been reported as "the adapter changes nothing". `row_record()` now refuses a zero row outright.

## Reproduction

```bash
python -m engineering.modal_compare --run-compare --attempt <n> --gpu-seconds 600 \
  --authorized-ceiling-usd 3.00 --receipt <new-receipt>.json
```

## What this does not show

- No grader, no panel row, no stock-versus-adapted score, no claim about reasoning, math, coding or tool use.
- No served endpoint: this is Halo's own training-side forward, not vLLM or the Hermes tool loop. The documented serving path (`export-engine-adapter` → vLLM `load_lora_adapter`) was not exercised.
- Six batches of synthetic serialization data are not a development set.
