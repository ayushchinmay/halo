# Evaluation protocol — frozen before any model was scored

Written 2026-12-02, **before** any stock or adapted model has been served. Everything here is
precommitted: if a later change is needed, it is recorded as an amendment with its reason, not edited
in place.

## Panel

| Property | Value |
|---|---|
| Cases | 60, all from `pilot.families.make_cases("dev")` |
| `panel_sha256` | `0e159705e8c7069615a53e096c57e429a1db73652ca69c85506c63680dd5985f` |
| Composition | 12 each: `combined-remainders` (math), `budgeted-kit` (constraints), `stable-priority-order` (maintenance), `reservation-recovery` (tools), `ambiguous-record` (abstention) |
| Split provenance | Dev split only. The train split (`ticket-equations`, `review-order`, `conditional-redaction`, `catalog-fallback`, `missing-approval`) is disjoint by mechanism and is the only source of SFT data. |
| Final holdout | **Sealed and not present in this repository.** No holdout case has been generated, stored or inspected. |

The fingerprint covers id, family, prompt, spec and tool schemas. Regenerating the panel from
`families.py` at this commit reproduces the hash or the panel is not the one being reported on.

## Inference settings (frozen)

| Setting | Value | Source |
|---|---|---|
| Temperature | 0 (greedy) | `pilot/run_panel.py` request body |
| `max_tokens` | 1024 | `run_panel.MAX_TOKENS` |
| Max tool calls / episode | 12 | `run_panel.MAX_CALLS`, enforced by `grade.grade` |
| Max turns | 6 | `--max-turns` |
| Per-episode deadline | 90 s | `--deadline` |
| Decoding seeds | 37, 107, 271 (`prepare.DECODE_SEEDS`) | recorded, **not** varied — see below |
| Prompting | each arm gets identical messages, tools and temperature | `run_panel` |

**One pass per arm, not three.** At temperature 0 the decode seed does not change a greedy decode, so
replicating over the three seeds would triple cost for no variation. The seeds are retained in the
harness and three-seed replication is reserved for *confirming a positive result* on fresh tasks,
where sampling must actually differ.

## Grading

`pilot/grade.py`, deterministic, no code execution. An episode succeeds only if: the final answer
parses as a JSON object, satisfies the family's checker, the tool-state replay completed, every call
was schema-valid, and no call was an invalid transition. Reported per episode: success, answer
correctness, final-state correctness, call count, schema-valid calls, transition errors, redundant
calls, timeout.

The grader contract is established in `pilot/test_grader_contract.py` (12 tests): all 60 reference
episodes grade successful, and wrong answers, omitted tool calls, schema-invalid calls, malformed
JSON, oversized envelopes and timeouts are all rejected for the stated reason.

**Known limitation, recorded before use:** `redundant_calls` is phase-scoped. A successful call
advances the phase, so a re-issued successful call can never match its own fingerprint — it is counted
as a transition error instead. The metric flags stuck agents, not wasteful ones. It is reported but is
not part of the pass criterion.

## Scope honesty

These five families are **limited proxies**. They test single-file reasoning, constraint satisfaction,
tool recovery and abstention with procedural prompts. Nothing here executes generated code, so the
panel cannot support claims about coding or defensive-security capability. Such claims would need
executable tests on generated patches in an isolated, credential-free workspace, which this protocol
does not include.

## Predeclared decision criteria

Evaluated per arm against stock on the same 60 cases, paired by case id:

| Criterion | Threshold |
|---|---|
| Improvement (continue the line of work) | ≥ 6 newly solved cases net of regressions, and a paired sign-test p < 0.10 on discordant pairs |
| Clear regression (reject the checkpoint) | ≥ 5 net regressions, or ≥ 3 cases that stock solved and the arm fails in *all* attempts |
| Inconclusive | anything else — recorded as inconclusive, not as a null or a win |
| Broken evaluation | any infrastructure failure, model-ID mismatch, or partial panel → **no score is written** |
| Stop rule | abort on exhausted budget, or on a stock score below 8/60 (panel too hard to be informative) |

Latency and token counts are reported as secondary diagnostics, not as success criteria. Training loss
and the answer-token log-probability diagnostic are supporting evidence only; neither is a score.

## Cost ceilings (priced, not estimated from intuition)

Rate card read from `https://modal.com/pricing` on 2026-12-02: B200 $0.002081/s, CPU $0.0000131/core/s,
memory $0.00000222/GiB/s, volumes $0.09/GiB-month with 1 TiB included. One B200 with 8 cores and
64 GiB is **$0.00232788/s ≈ $8.38/h**.

| Step | Allocation | Ceiling | Bound |
|---|---|---|---|
| Stock panel (serve + 60 episodes) | 1×B200, 8 cores, 64 GiB | 2100 s | **$4.89** |
| Full four-arm panel (stock + 3 checkpoints, one server, LoRA hot-swap) | 1×B200 | 6000 s | **$13.97** |
| Reference SFT, 60 steps | 2×B200 (EP2, frozen banks) | 900 s | **$3.97** |

The stock row and the four-arm row are **alternatives, not additive** — the four-arm session includes a
stock pass. So:

| Path | Includes | Bound |
|---|---|---|
| A: stock baseline only | serve + 60 episodes | **$4.89** |
| B: full programme | 4 arms in one session + 60-step SFT | **$17.94** |

Volume storage is $1.69/month gross for the 18.8 GiB checkpoint and **$0 effective** under the included
1 TiB.

## Serving contract (verified against the repo, not yet executed)

Image `public.ecr.aws/whitecircle/halo:vllm-0.1.dev25249` — 9.31 GiB compressed, 63 layers, the only
image that serves Inkling 2. Flags are the ones `docker-compose.vllm.yml` pins for this family:

```
vllm serve thinkingmachines/Inkling-2-Mini --port 8000 --tensor-parallel-size 1 \
  --moe-backend triton --enable-prefix-caching \
  --enable-auto-tool-choice --tool-call-parser inkling --reasoning-parser inkling \
  --gpu-memory-utilization 0.85
```

`--tool-call-parser inkling` is the load-bearing flag: it means tool calls are parsed by the engine
rather than by a parser written here, which is what makes the tool families' scores meaningful.

Adapters for the checkpoint arms require `halo run export-engine-adapter` in the training image first,
then `POST /v1/load_lora_adapter` with `--enable-lora --max-lora-rank 16 --lora-target-modules qkvr wo_ud`.
Stock needs none of that.

## What is still missing

No model has been served, so there is **no baseline score yet**. The serving session has not been
launched because the stock-only bound ($4.89) sits close to the remaining authorization and the
four-arm programme ($22.83) exceeds it. The next step is approval, not code.

## Amendment 2026-12-02 — executable coding suite (added before any score)

**Reason.** The five family panel is a limited proxy and, as recorded above, cannot support claims
about coding or tool use. Step 1 therefore adds a separate executable suite rather than widening the
panel's claims.

| Property | Value |
|---|---|
| Suite | `coding_eval/`, 24 tasks: 6 fix, 6 feature, 4 multi-file, 4 recovery, 2 abstention, 2 long |
| Task fingerprint | `tasks.py` SHA-256 `0065cbea739a8124363542804051c810a4f5831c40fac40aeb6799326cb48767` |
| Tools | `list_dir`, `read_file`, `write_file`, `edit_file`, `make_dir`, `delete_file`, `run_tests`, `finish` — JSON Schemas, sandboxed to the task root |
| Grading | hidden `unittest` files are injected only after the episode and run in a copied workspace; success requires exit code 0 |
| Visible signal | `tests/` public tests only; hidden tests are never present during the episode |
| Inference | temperature 0, seed 37, `max_tokens` 1024, 10 turns, 120 s per task, 1500 s per suite |
| Discrimination | `test_coding_suite.py` proves every non-abstention task fails before its reference solution and passes after it; the two abstention tasks pass only when the workspace is untouched |
| Disjointness | no prompt, fixture, repository or hidden test is derived from `pilot.families` train or dev, and none may be used as SFT data |

The suite tests executable edits, not prose. It is a development screen, like the panel, and not a
final holdout.

**Predeclared coding decision rule** (paired by task id, same seed):

| Criterion | Threshold |
|---|---|
| Continue the line of work | adapted solves at least 5 more tasks than stock, with no category losing more than one task |
| Clear regression | adapted solves at least 4 fewer tasks than stock |
| Inconclusive | anything else |

Tool errors, turns, completion tokens and latency are secondary diagnostics, not pass criteria. An
infrastructure failure or a partial suite writes no score.

## Result 2026-12-02 — recorded after the paired run

Stock: `ap-3yyqPbCtRwQOsngStmNVLV`; adapted: `ap-UJBhUflrdJmmNcp1ZYhgNZ` (merged
`checkpoint-27`, served full-weight).

| Metric | Stock | Adapted |
|---|---|---|
| Panel | 60/60 | 56/60 |
| Coding suite | 9/24 | 20/24 |
| Coding tool errors | 21 | 8 |
| Coding completion tokens | 34,873 | 14,287 |
| Coding episode time | 172.0 s | 74.4 s |

Coding paired: 12 wins, 1 loss (`recover-syntax`), net **+11**. Every category is flat or better;
`fix` 1→5, `feature` 1→6, `multi` 2→3, `long` 0→1, `recovery` 3→3, `abstention` 2→2. The coding
decision rule **passes**.

Panel paired: 0 wins, 4 losses (`budgeted-kit-002/003/005/009`), net **−4**. The clear-regression
threshold (≥5 net) is not met, but the four losses are recorded. The panel is saturated at stock, so
it can only show this regression; it cannot show improvement. Proceed to Step 4 with the trade
documented. A lower-LR or replay run is the next mitigation if budget remains.


## Result 2026-12-03 — v2 champion

v2b (SFT-v1 base + one low-LR epoch on 510 v2 trajectories) is the champion: coding **21/24**,
panel **59/60**, one tool error, 7,824 completion tokens. v2 SFT alone scored 18/24 and 58/60; the
SMPO final-turn stage scored 16/24 and 58/60 and was rejected. Deep suite, stock → champion:
HumanEval+ 48.78% → 35.98%; held-out multi-file repo 22.0% → 70.0%; multi-harness tools 7.14% →
61.90%; IFEval-style 55.0% → 80.0%. The HumanEval+ regression is recorded, not averaged away.
