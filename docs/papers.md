# Paper trail and reading order

Read primary papers in dependency order. “Frontier” entries are useful hypotheses and engineering reports, not settled consensus.

## 1. Reinforcement-learning foundations

1. Williams (1992), [REINFORCE](https://doi.org/10.1007/BF00992696) — score-function policy gradient.
2. Schulman et al. (2015), [TRPO](https://arxiv.org/abs/1502.05477) — trust-region motivation.
3. Schulman et al. (2015), [GAE](https://arxiv.org/abs/1506.02438) — practical advantage estimation.
4. Schulman et al. (2017), [PPO](https://arxiv.org/abs/1707.06347) — clipped surrogate optimization.

## 2. Human feedback becomes a model-training pipeline

1. Christiano et al. (2017), [Deep RL from Human Preferences](https://arxiv.org/abs/1706.03741).
2. Stiennon et al. (2020), [Learning to Summarize from Human Feedback](https://arxiv.org/abs/2009.01325).
3. Nakano et al. (2021), [WebGPT](https://arxiv.org/abs/2112.09332).
4. Ouyang et al. (2022), [InstructGPT](https://arxiv.org/abs/2203.02155).
5. Bai et al. (2022), [Constitutional AI](https://arxiv.org/abs/2212.08073).
6. Touvron et al. (2023), [Llama 2](https://arxiv.org/abs/2307.09288) — extensive open description of SFT/RLHF and safety evaluation.

## 3. Preferences without the full online-RL stack

1. Rafailov et al. (2023), [DPO](https://arxiv.org/abs/2305.18290).
2. Azar et al. (2023), [IPO / A General Theoretical Paradigm to Understand Learning from Human Preferences](https://arxiv.org/abs/2310.12036).
3. Ethayarajh et al. (2024), [KTO](https://arxiv.org/abs/2402.01306).
4. Hong et al. (2024), [ORPO](https://arxiv.org/abs/2403.07691).
5. Meng et al. (2024), [SimPO](https://arxiv.org/abs/2405.14734).
6. Guo et al. (2024), [Online DPO](https://arxiv.org/abs/2402.04792).

## 4. REINFORCE-style and group-relative optimization

1. Ahmadian et al. (2024), [Back to Basics: REINFORCE Leave-One-Out](https://arxiv.org/abs/2402.14740).
2. Li et al. (2023), [ReMax](https://arxiv.org/abs/2310.10505).
3. Shao et al. (2024), [DeepSeekMath / GRPO](https://arxiv.org/abs/2402.03300).
4. DeepSeek-AI (2025), [DeepSeek-R1](https://arxiv.org/abs/2501.12948).
5. Yu et al. (2025), [DAPO](https://arxiv.org/abs/2503.14476) — documents stabilizing choices for large-scale reasoning RL.
6. Ramasubramanian et al. (2026), [TailRL / Tail-Likelihood Reinforcement Learning](https://arxiv.org/abs/2609.02987) — drop-in replacement for the RLOO/GRPO advantage that optimizes the upper tail of the reward distribution (best-of-k) rather than the mean.

Whenever a derivative algorithm changes clipping, normalization, sampling or token aggregation, compare equations and code rather than relying on the acronym.

## 5. Rewards, process supervision and judges

- Gao et al. (2022), [Scaling Laws for Reward Model Overoptimization](https://arxiv.org/abs/2210.10760).
- Lightman et al. (2023), [Let’s Verify Step by Step](https://arxiv.org/abs/2305.20050) and PRM800K.
- Wang et al. (2024), [RewardBench](https://arxiv.org/abs/2403.13787).
- Lambert et al. (2024), [RewardBench 2](https://arxiv.org/abs/2506.01937) — newer, harder RM evaluation; verify latest benchmark status before use.
- Zheng et al. (2023), [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685).
- OpenAI (2024), [CriticGPT](https://arxiv.org/abs/2407.00215).
- Yuan et al. (2024), [Self-Rewarding Language Models](https://arxiv.org/abs/2401.10020).

## 6. Open instruction and post-training recipes

- Ivison et al. (2023), [Camels in a Changing Climate: Tulu 2](https://arxiv.org/abs/2311.10702).
- Lambert et al. (2024), [Tülu 3](https://arxiv.org/abs/2411.15124) — open data, code and staged post-training.
- Qwen Team (2024), [Qwen2.5-Math](https://arxiv.org/abs/2409.12122).
- Team et al. (2025), [Kimi k1.5](https://arxiv.org/abs/2501.12599).

## 7. Surveys and critical reading

- Casper et al. (2023), [Open Problems and Fundamental Limitations of RLHF](https://arxiv.org/abs/2307.15217).
- Kaufmann et al. (2023), [A Survey of Reinforcement Learning from Human Feedback](https://arxiv.org/abs/2312.14925).
- Weng (2024), [Reward Hacking in Reinforcement Learning](https://lilianweng.github.io/posts/2024-11-28-reward-hacking/) — a readable synthesis; follow citations to primary work.

## How to read an RL post-training paper

Extract a reproducibility card:

- base and reference checkpoints, tokenizer and template;
- prompt distribution and contamination controls;
- rollout temperature, group size and maximum length;
- exact reward/verifier code and normalization;
- exact policy loss, denominator, clipping and KL;
- training/rollout backend and weight-sync frequency;
- total prompts, generated tokens, GPU type/hours and failed rollouts;
- evaluation sampling and judge versions;
- ablations and number of seeds.

If several are missing, treat causal claims cautiously.
