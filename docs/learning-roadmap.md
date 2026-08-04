# Learning roadmap

## Phase 0 — prerequisites (1–2 weeks)

Review probability, maximum likelihood, KL divergence, importance sampling, gradients, transformers and distributed-training basics. Read the first sections of [math-primer.md](math-primer.md).

Deliverable: derive cross-entropy, Bradley–Terry likelihood and REINFORCE without notes.

## Phase 1 — one-GPU objectives (2 weeks)

1. SFT a sub-billion or small model on several hundred examples.
2. Implement masked sequence log-probability from token logits.
3. Train a tiny reward model or deterministic verifier.
4. Implement DPO loss and compare with a framework implementation.

Deliverable: a notebook/report explaining every tensor shape, mask and metric.

## Phase 2 — online RL mechanics (2–3 weeks)

1. Sample $K$ responses per prompt.
2. Implement REINFORCE with a batch baseline, then RLOO/group normalization.
3. Add reference KL and PPO-style clipping.
4. Test constant rewards, one outlier, truncation and empty/invalid outputs.

Deliverable: a tiny synchronous GRPO/RLOO run with raw trajectories and held-out evaluation.

## Phase 3 — systems (2–4 weeks)

Use TRL for accessibility or verl/OpenRLHF/NeMo RL/slime for distributed study. Profile rollout, reward, training and synchronization independently. Compare colocated and disaggregated layouts if hardware permits.

Deliverable: throughput/cost model, traces and bottleneck analysis—not merely a final score.

## Phase 4 — reasoning and agents (3–4 weeks)

Build a versioned environment: arithmetic first, then code or tool use. Compare SFT, best-of-N and online RL at matched sampling compute. Add multi-turn trajectories, timeout semantics and a context-window policy.

Deliverable: task success, safety, pass@k, tokens, latency and failure taxonomy across at least three seeds.

## Phase 5 — research literacy (ongoing)

For one new paper per week, write a reproducibility card from [papers.md](papers.md), locate official code, reproduce a small ablation and state what evidence would falsify the main claim.

## Suggested capstone

Train a small model to repair constrained Python functions:

- frozen train/dev/test tasks with contamination checks;
- SFT demonstrations and unit-test verifier;
- best-of-N baseline;
- DPO from generated pairs;
- RLOO/GRPO online run;
- synchronous then intentionally stale asynchronous rollout;
- dashboard plus immutable trajectory logs;
- human audit for reward hacking and unsafe code.

The final report should answer: which improvement came from better data, more inference compute, the optimizer, or the system?
