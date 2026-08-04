# Post-training and RL interview guide

Strong answers move between equations, data, system behavior and measurement. State assumptions before choosing an algorithm.

## Core questions

### What does post-training add after pretraining?

Pretraining learns a broad next-token distribution. Post-training changes behavior toward instructions, preferences, tasks, tool policies and safety constraints using demonstrations, comparisons, rewards, verifiers or teachers. It can improve elicitation and reasoning strategy, but cannot guarantee new factual knowledge, truthfulness or alignment.

### Explain RLHF end to end

Describe prompt/data collection, SFT, response sampling, preference labels, reward-model likelihood, on-policy actor rollouts, reference KL, advantage estimation, PPO updates and held-out capability/safety evaluation. Mention data/version lineage and reward hacking.

### DPO versus PPO?

DPO is normally offline, uses preference pairs and avoids online rollouts, explicit RM and critic. PPO handles general online scalar/step reward and exploration but is much more operationally expensive. The right answer depends on feedback type and distribution shift, not on a universal ranking.

### Why does GRPO avoid a critic?

It uses multiple samples for the same prompt and a group-relative reward baseline. This saves critic parameters/optimizer memory but spends rollout compute and can have no signal when group rewards are identical. Normalization and token aggregation change behavior.

### What makes agentic RL different?

The model interacts with a partially observed, versioned environment over long trajectories. Tool latency/failure, context management, sparse credit, policy staleness, sandbox safety, contamination and reproducibility become first-class.

## Whiteboard derivations

- REINFORCE with log-derivative trick.
- Why a state-only baseline does not bias policy gradient.
- GAE and its $\lambda$ bias–variance trade-off.
- PPO clipped loss for positive and negative advantages.
- KL-regularized optimum and DPO loss.
- Bradley–Terry reward-model likelihood.
- RLOO/GRPO group baselines.
- Importance sampling under stale rollouts.

Solutions are developed in [math-primer.md](math-primer.md).

## System-design prompt

> Design RL post-training for a 70B tool-using model on code-repair tasks.

A good structure:

1. **Objective:** success definition, unit-test verifier, safety and cost constraints.
2. **Data:** repositories, task split, contamination prevention, environment snapshots.
3. **Baseline:** SFT and best-of-N before RL.
4. **Algorithm:** group-relative or REINFORCE-style update; justify group size and KL/reference.
5. **Architecture:** training shards, rollout pool, sandbox service, reward workers, trajectory store, weight sync.
6. **Long tail:** asynchronous generation with explicit policy version/staleness handling.
7. **Reliability:** idempotent tasks, timeouts, retries, deterministic tests and checkpoint recovery.
8. **Metrics:** resolved rate, pass@1/pass@k, unsafe actions, tokens/cost/latency, KL/entropy, reward hacking audits.
9. **Evaluation:** held-out repositories and time split; human review of plausible patches.
10. **Rollout:** shadow/canary deployment and feedback flywheel.

## Debugging scenarios

**Train reward rises but benchmark falls.** Check reward-model overoptimization, verifier loopholes, contamination, response length/style bias, KL and absolute chosen likelihood. Inspect samples by reward decile.

**KL jumps after enabling async rollout.** Verify stored old logprobs, policy version skew, weight-update atomicity, tokenizer/template and training-vs-inference logits.

**GRPO loss is near zero.** Inspect all-correct/all-wrong groups, reward parsing, standard deviation epsilon, masks and curriculum difficulty.

**GPU utilization is low.** Break down rollout/reward/train/sync time; examine length imbalance, queue backpressure, sandbox latency and parallelism.

**Results differ across seeds.** Quantify between-seed variance; fix data order, sampling, environment revisions and nondeterministic kernels; report confidence intervals rather than choosing the best seed.

## Math quick checks

1. Why can a sampled KL term be negative while true KL is nonnegative?
2. What happens to PPO clipping when $\hat A<0$?
3. Does subtracting the group mean make every sample independent?
4. How does sequence-length normalization change optimization pressure?
5. Why can product importance ratios fail on long trajectories?
6. What is the difference between sampling temperature and entropy regularization?

## Coding exercises

- Implement masked sequence log-probabilities and test prompt/padding masks.
- Implement Bradley–Terry RM loss with ties.
- Implement DPO loss from chosen/rejected logprobs.
- Implement GAE and verify terminal/truncation cases.
- Implement RLOO and standardized group advantages, including constant rewards.
- Build a deterministic arithmetic/code verifier with adversarial tests.
- Aggregate pass@k with bootstrap confidence intervals.
- Design an immutable trajectory schema and validate policy-version lineage.

## Questions to ask the interviewer

- Is feedback human, learned, verifiable or environmental?
- Is the bottleneck data quality, rollout tokens, reward latency or training FLOPs?
- How are reward changes versioned and audited?
- What is the allowed policy staleness and how is it corrected?
- Which metric has disagreed most often with human evaluation?
- How are tool environments snapshotted and secured?

## One-week review plan

| Day | Focus |
|---|---|
| 1 | MDP/POMDP, policy gradients, advantage and GAE |
| 2 | RLHF pipeline, reward models, KL and PPO |
| 3 | DPO derivation and preference-method trade-offs |
| 4 | GRPO/RLOO, reasoning rewards and failure cases |
| 5 | distributed training, rollout engines, weight sync |
| 6 | evaluation, reward hacking, safety and experiment design |
| 7 | mock system design plus two coding exercises |
