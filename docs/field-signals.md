# Field signals to track

This is a watchlist, not a prediction.

## Algorithmic

- Does online RL consistently beat strong SFT/best-of-N/offline-preference baselines at matched generated-token compute?
- Which GRPO corrections survive controlled ablations across domains?
- Can process reward and search improve credit assignment without teaching one preferred reasoning style?
- How robust are learned rewards under longer optimization and distribution shift?
- When does on-policy distillation outperform reward optimization?

## Systems

- train–inference log-probability consistency across optimized runtimes;
- asynchronous RL with measured staleness/importance correction;
- fast atomic weight synchronization for dense and MoE models;
- rollout scheduling for long-tail multi-turn agents;
- prefix/KV reuse without leaking state between trajectories;
- reproducible open recipes reporting total generated tokens and failures.

## Data and evaluation

- fresh, contamination-resistant and executable evaluations;
- provenance and consent for preference/interaction data;
- judge calibration, uncertainty and multi-judge robustness;
- environment/version standards for agentic RL;
- evaluation of cost, latency, safety and reliability—not only accuracy.

## Maintenance cadence

- Monthly: external link and framework-release check.
- Quarterly: product availability and catalog review dates.
- For major papers: add only after primary paper/code is available and the contribution can be stated without marketing language.
