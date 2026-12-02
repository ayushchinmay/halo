# Base-versus-adapted prediction comparison — 2026-12-02 (corrected 2026-12-02)

**Status: the six-record artifact below is superseded as an answer-quality diagnostic.** It measured a structural role token, not an answer token. The raw records are unchanged and still valid as evidence that the adapter loads and moves logits; the interpretation drawn from them in the first version of this note was wrong on three counts, listed under "Corrections".

## What actually ran

Forward-only, on the same `B200:2` EP2 allocation, with the release's frozen NVFP4/MXFP8 banks. Halo built the model, the trainer restored `checkpoint-2`, the callback read predictions and left the process **before any optimizer step**.

| Property | Value |
|---|---|
| Adapter loaded | `9cdc1ee6e279881d58cb2fe99b082b0661f8ca578d90da821b1b8f22063b2bce` — the digest `checkpoint-2` saved |
| Restored at | global step 2 |
| Batches | 6 (3 per rank; ranks see disjoint data-parallel shards) |
| Logit width | 200058 |
| Scored position | 2 from the end on every batch |
| Determinism | every repeated forward reproduced its own SHA-256 |

| Rank | Batch | mean abs Δ | max abs Δ | top-1 base | top-1 adapted |
|---|---|---|---|---|---|
| 0 | `257ffef9…` | 0.351 | 1.944 | 200001 | 200001 |
| 0 | `d672972c…` | 0.139 | 1.048 | 200001 | 200001 |
| 0 | `f3d360c3…` | 0.639 | 2.644 | 200001 | 200001 |
| 1 | `13c92d18…` | 0.113 | 0.752 | 200001 | 200001 |
| 1 | `5cc5d5cf…` | 0.157 | 0.992 | 200001 | 200001 |
| 1 | `dce7fc7b…` | 0.084 | 0.655 | 200001 | 200001 |

Token **200001 is `<|message_model|>`**, the assistant-role marker. The scored position sat at a message boundary, so the diagnostic measured how strongly the model emits a structural token — not whether it produces the right answer. What these six rows support is narrow and worth having: the saved adapter loads onto the same base, applies deterministically, and moves the logit field by 0.08–0.64 on average and up to 2.64 at the peak.

## Corrections to the first version of this note

1. **"The adapter changes the distribution but not the decision."** Not supportable from these inputs. Both base and adapted were deciding between structural tokens, so the unchanged top-1 carries no information about behaviour on tasks. The only defensible claim is that the adapter changes the logit field.
2. **"The model is extremely peaked here, so two steps had no path to a flip."** This reasoned from `max == logsumexp` on a role token to a conclusion about what two training steps could achieve. It is unsupported: `max == logsumexp` describes this one position's near-deterministic role token, and says nothing about answer positions or about training capacity. The claim is withdrawn.
3. **`base_argmax` / `adapted_argmax` were mislabelled.** The callback named the adapter-enabled pass `base_row` and the adapter-disabled pass `plain_row`, then passed them positionally to `compare_rows(base, adapted)` — reversed. Magnitudes were symmetric so they are unaffected, and both argmax values were equal so no conclusion rested on the labels, but the artifact's labelling is wrong. `compare_rows` is now keyword-only, so this cannot recur silently.

The zero-row defect found during this work is the one worth keeping in mind: two all-zero logit rows compare bit-identical, so a broken forward would have been reported as "the adapter changes nothing". `target_stats()` now refuses a zero row.

## What the corrected diagnostic measures

The run trains with `train_on_completions_only`, so prompt positions are `-100` in `labels`. The corrected version selects the **first supervised answer token** from `labels` and scores the logits one position earlier — the position that actually predicts that token — reporting:

- the target token id and its index,
- its log-probability under base and under adapted, and the gain,
- whether the top-1 equals the target under each.

That is a real pre/post diagnostic on the token the loss trains, though still not a capability measure: it needs a re-run to produce, and it covers only the first answer token of each batch.

## Provenance

The six records were written by the container (`compare-5/compare-rank{0,1}.json`). The in-container verification step then failed on an argument-parsing bug (`--compare` was `required=True`), so verification re-ran **locally** over those unmodified records with the same `verify()` function: `compare-verification-local.json`. That is why the receipt for that attempt reads `comparison_verified: false` while the data verifies true.

## Defects found and fixed (all ours, none in Halo)

`@modal.method` on a standalone function; payload read from the wrong directory; missing `volume.commit()`; `should_training_stop` not preventing the first step; hard-coded vocab 199998 vs 200058; scoring a zero row; wrong cross-rank equality for disjoint shards; `--compare` required breaking `--verify`; hard-coded 900/840 deadlines that ignored `--gpu-seconds`; and the reversed base/adapted arguments corrected above.

## Reproduction

```bash
python -m engineering.modal_compare --run-compare --attempt <n> \
  --gpu-seconds 600 --startup-seconds 600 --authorized-ceiling-usd 5.30 --receipt <new>.json
```

`--gpu-seconds` is now the function timeout and the inner subprocess deadline (minus 60 s for teardown); `--startup-seconds` prices the image-pull window separately. Volume storage is disclosed separately: 18.8 GiB at $0.09/GiB-month is $1.69/month gross, **$0 effective** under the included 1 TiB.

## What this does not show

No grader, no panel row, no stock-versus-adapted score. No served endpoint, no Hermes tool loop, no `export-engine-adapter` → vLLM path. Six batches of synthetic serialization data are not a development set.
