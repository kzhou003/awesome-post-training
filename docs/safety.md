# Safety, governance and responsible experimentation

Post-training amplifies whatever signal is easiest to optimize. A reward is a proxy, not a guarantee of helpfulness, truthfulness or safety.

## Threat model

- reward/verifier exploitation;
- hidden benchmark or answer leakage;
- private data memorization and secret exposure in tools;
- unsafe code execution or network access;
- biased preference labels and judge models;
- over-refusal caused by one-dimensional safety rewards;
- deceptive or strategically compliant behavior under evaluation;
- checkpoint, dataset and dependency supply-chain risks.

## Minimum controls

1. Version data, policies, environments, graders and reward composition.
2. Sandbox executable rewards with least privilege, resource limits and no secrets.
3. Keep held-out adversarial audits outside the optimization loop.
4. Evaluate helpfulness and over-refusal alongside harmful compliance.
5. Manually inspect high-reward, high-KL and disagreement samples.
6. Use canary deployment and rollback for updated policies.
7. Document intended use, excluded tasks and known reward loopholes.

## Reporting

Report raw reward components, reward-model/judge identity, sampling compute, safety metrics and failure examples. Do not publish weights, data or instructions that materially enable harm merely because a benchmark improved. Follow dataset/model licenses and organizational review requirements.

Useful evaluation starting points include [HarmBench](https://github.com/centerforaisafety/HarmBench), [StrongREJECT](https://github.com/dsbowen/strong_reject), [JailbreakBench](https://github.com/JailbreakBench/jailbreakbench), [Inspect AI](https://github.com/UKGovernmentBEIS/inspect_ai), and the [NIST AI Risk Management Framework](https://www.nist.gov/itl/ai-risk-management-framework).
