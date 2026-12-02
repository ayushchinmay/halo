# Inkling-2-Mini experiment protocol

## Objective and controls

For ft-inkling, maximize the fraction of fresh Hermes tasks correctly completed within a fixed wall-clock budget on the local deployment. Include reasoning, mathematics, tool recovery and abstention, coding, and defensive security maintenance. Record solution time, tokens, tool errors, per-domain success, peak memory and GPU-seconds. Rank optimizations by quality at matched inference budget and by training cost at matched quality. This is a planned protocol. No empirical gain is claimed.

Use the official release at fcd43a4241eb71e9f56f5f4d4bb125438cc613d9, its stock three passes and its mixed NVFP4/MXFP8 expert banks. Pin evaluator, splits, template, runtime and decoding. Split by task family before trace generation. Keep a development set for repeated screening and seal the final test until the candidate and selection rule are locked. Treat timeouts as failures. Stock, champion and challenger must see the same tasks. Record per-domain denominators and paired uncertainty by family.

## Ordered experiments

1. Prepare Halo 1.3.0 immediately, then run a bounded two-step EP2 attention-LoRA feasibility smoke after verified credit-only admission. Require finite optimizer updates, a changed adapter, unchanged packed experts/scales and same-base save/reload/resume before declaring acceptance. Check assigned topology and peer access inside the bounded allocation before loading the model. A separate local GGUF cache discrepancy remains a deployment and final-scaling risk, not a prerequisite for this cloud feasibility run. Initial stock-versus-adapted development evaluation may use matched cloud conditions. Use [the supported Modal launcher and consolidated admission checklist](inkling2/engineering/MODAL_EP2_SETUP.md). Runtime execution and integrity instrumentation remain unverified until a real admitted run; static setup is not training.
2. Establish rank-16 attention SFT on executable reference demonstrations. Tune learning rate on development data before interpreting a rank sweep. Vary rank or update scale separately with batch and effective token exposure recorded. Distinguish loss from downstream completion.
3. Test verified teacher SFT on the same prompt families and token budget if provider and output rights permit. Compare against the reference-data arm. Include costs for generating and filtering traces.
4. If failures concentrate in a domain, compare targeted review of earlier skills against uniform replay using identical token budgets. For tools, verify final state, correct abstention and recovery. Report cross-domain regressions. Keep training examples disjoint from the development probes used to detect forgetting.
5. Explore attention plus selected expert adapters only after verifying a deployable save/reload path. Compare the extra capacity against an attention-only arm under a disclosed parameter or compute budget. Record which layers and experts receive tokens on each pass. Treat offline preference or reward optimization as a later candidate when verifiable rewards discriminate among samples.
6. For an efficiency challenger, compare one supported change such as packing with the same documents, supervised tokens, optimizer schedule and GPU type. Measure steady-state tokens/s, peak VRAM and time to the quality target. Recheck document isolation and local quality. Distinguish a speed improvement from a capability improvement.

## Selection and stopping

Before each trial, record its parent, source, hypothesis, config and data hashes, single intended change, budget, minimum practically useful improvement and allowed per-domain regression. Set these thresholds from the baseline variability and the application requirement before inspecting challenger scores. Screen cheaply on development data; confirm promising candidates with three matched seeds and paired family-level uncertainty. Retain the previous champion for failed, regressing or inconclusive candidates; a speed-only candidate can qualify if quality meets its predeclared equivalence margin. Retain compact negative results, errors, costs and exact reproduction metadata. Never count mock fixtures or a configuration parse as training.

Log every attempted trial with its ID, status, parent, git SHA, data and checkpoint hashes, seeds, hardware, credits used and remaining, raw-result locations, metrics, decision and next hypothesis. Keep raw or large artifacts outside Git. Stop at the verified credit cap, competition cutoff, exhausted feasible hypotheses, or a hard dependency. Preserve time and credits for final local validation. Public submission is a separate release decision.

## Worker routing and objective discipline

- Verify current ai-research provider/model settings, credential availability (never values), fallback behavior, active claims and per-card overrides before dispatch. A completed card's override is historical, not the current API configuration. Do not launch through an unverified inherited or fallback route.
- Use the least expensive authorized capable route for bounded inventories, established checks, extraction and routine documentation. Execute trivial deterministic work directly. Reserve stronger routes for difficult design/debugging or consequential independent review. Start with at most two independent children.
- Each assignment names its current milestone, concise evidence paths, permitted actions, acceptance criteria and a turn cap. Require a structured result/evidence/commands/failures/next-action handoff; detailed logs stay in files. Reuse completed research rather than repeating it.
- Retry a failed cheap route only within a bounded approved policy. Configure only approved inexpensive fallback routes; surface any substantial price escalation. Never turn an unavailable cheap route into implicit paid-model approval. Record actual resolved provider/model and observable tokens/cost; leave unobservable usage unknown.
- Supervisor owns launches, spending, decisions and integration. Review model cost at milestones. After two turns without setup, launch-dependency, optimizer, checkpoint or paired-evaluation progress, reassess the shortest path instead of creating more supporting work. Keep one owner-labelled blocker list. Public release and submission remain operator decisions.

## Starting sources

- Thinking Machines Lab, [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/). Rank, batch, learning rate and target coverage motivate controlled transfer experiments on Mini.
- TiGa-RCE, [Training a Looped Transformer](https://huggingface.co/blog/TiGa-RCE/training-looped-transformers). The small symbolic study motivates an equal-budget retention control. Its results do not establish an optimum for Mini.
- Unsloth, [Inkling-2-Mini fine-tuning guide](https://unsloth.ai/docs/models/inkling-2-mini/fine-tuning). Architecture-specific gate precision and routed-expert treatment are relevant checks. Its QLoRA measurements use a different training stack and representation.
- [HELLoRA](https://arxiv.org/abs/2605.18795) studies activation-aware expert adapter placement on other MoE backbones. Its transfer to Mini requires a deployment and matched-budget test.
- [DeepSeek-R1](https://arxiv.org/abs/2501.12948), [APIGen](https://arxiv.org/abs/2406.18518), and [τ-bench](https://arxiv.org/abs/2406.12045) motivate verified teacher data, executable tool traces and repeated final-state evaluation.
