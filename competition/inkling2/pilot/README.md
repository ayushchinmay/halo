# Reference SFT development pilot

This local screening kit does not launch model jobs. It renders 120 executable-reference train conversations and 60 developer-only requests. Five train and five dev families are disjoint by solution mechanism. Neither the generator nor the grader takes a final split. The graders test in-memory state transitions, mathematical conditions and declarative maintenance choices; candidate code is never executed. These are not final benchmark families or general coding/defensive-capability results.

## Reproduce the staged input

From the Halo experiment workspace, use the engineering CPU environment built from `engineering/requirements-cpu.txt`:

```sh
PY=runs/engineering-ep2-env/bin/python
"$PY" -B -m unittest -v pilot.test_pilot engineering.test_ep2_preflight test_diagnostics test_audit_stock_release
"$PY" -B -m pilot.prepare --stage runs/reference-sft-a2-repro --runtime-stage /mnt/halo/reference-sft-a2
```

The stage must be new. At the specified runtime mount path the prospective `reference-{42,123,456}.yaml`, `train-reference.jsonl`, `dev-requests.jsonl` and receipt are deterministic. The renderer checks the parsed LoRA regex against 120 expected text-attention module names; this does not replace a live trainable-parameter inventory. Source hashes normalize CRLF. Dev requests contain no answers, reference tool results or tools beyond the case's allowed declarations. The trainer config points only at train and disables its evaluation; any Halo placeholder split is not this development panel. Generated reference examples contain no teacher API data. Keep generated outputs and private traces out of Git.

`python -B -m pilot.grade --case <dev-id> --episode <path>` accepts one JSON file with `final_text` (the model's original text), `calls` (ordered canonical `{name,arguments}` entries), and optional `timed_out` (runner-derived boolean). The CLI returns 0 on success or 1 for a graded failure; malformed episode envelopes are errors. A correct final string is insufficient for a tool case: the replayed final state must match. Schema validity, transition errors, and repetition are reported separately. In live grading the runner must record its own timing and actual calls, and pass verified tool observations on every turn. Never trust a model's account of its own tool use or elapsed time.

`"$PY" -B -m pilot.paired_panel --rows <verified-outcomes.json>` reduces a complete stock/challenger development panel to paired wins/losses and timeout counts by family. Rows retain `case_id`, `decode_seed`, `arm`, and `outcome`; store lineage, raw grader outputs, training seed, deadline, and episode receipts separately before allowing the reducer to run. A missing pair or infrastructure failure prevents a score; a true timeout counts as unsuccessful. The macro-family difference is descriptive, not an uncertainty interval. Run per matched checkpoint comparison; do not pool multiple training seeds as if they were independent tasks.

### Direct API preflight before a Hermes baseline

On the approved local host, verify the exact stock artifact/revision, runtime, native parser and no remote fallback before connecting. Expose the endpoint to the preflight's own namespace at a literal loopback address. For example, on Linux use `timeout 50s python -B -m pilot.probe_stock_endpoint --endpoint http://127.0.0.1:9931/v1 --timeout 45 --output runs/stock-api-preflight.json`. The probe checks the actual advertised and completion IDs, a native benign tool call, and round-trip consumption of the matching result. It refuses redirects, aliases, remote targets and existing receipts. The outer deadline is a process bound; the internal socket timeout alone is not. The probe is intentionally direct HTTP: it neither verifies the serving files' lineage nor tests Hermes or scores tasks. The trusted loopback-service test is `python -B -m unittest -q pilot.test_stock_endpoint`.

## Admission and decision

The generator stages a single-change trial: rank-16 attention reference SFT versus untouched stock at fixed three passes, model revision and mixed expert weights/scales. Stock has no training seed. Training seeds 42/123/456 pair with separately listed decoding repeats under a common harness; a first-seed screen does not authorize the confirmation seeds. The template/collator must first verify untruncated supervised spans for text and structured tool calls, with tool observations masked. Log observed exposure and time; 60 planned steps and fixed caps are not measurements. A real two-step EP2 save/resume and local same-quantization adapter parity are preconditions, as are verified spend controls and hardware. Freeze practical paired gain/regression margins on development calibration before seeing adapted results. Do not promote failures or inconclusive results, and do not use this kit to open the final split.
