# Datasets and evaluation

The most useful dataset is not the largest one; it is the one whose provenance, labels and task distribution match the behavior you intend to change.

## Data by post-training stage

### Demonstrations and instruction data

- [OpenAssistant OASST1](https://huggingface.co/datasets/OpenAssistant/oasst1): human-generated multilingual conversation tree; inspect license/configuration.
- [UltraChat](https://huggingface.co/datasets/stingning/ultrachat): large synthetic dialogue corpus.
- [Tulu 3 SFT Mix](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture): reproducible mixture accompanying an open post-training recipe.
- [OpenMathInstruct-2](https://huggingface.co/datasets/nvidia/OpenMathInstruct-2): math instruction data with solution-generation pipeline.
- [NuminaMath-CoT](https://huggingface.co/datasets/AI-MO/NuminaMath-CoT): competition-math reasoning data; verify benchmark overlap.

### Preference and reward-model data

- [Anthropic HH-RLHF](https://huggingface.co/datasets/Anthropic/hh-rlhf): helpful/harmless comparisons and red-team conversations.
- [Stanford Human Preferences](https://huggingface.co/datasets/stanfordnlp/SHP): naturally occurring Reddit preference signals; domain and license matter.
- [UltraFeedback](https://huggingface.co/datasets/openbmb/UltraFeedback): AI-generated responses and multi-aspect feedback.
- [HelpSteer2](https://huggingface.co/datasets/nvidia/HelpSteer2): openly licensed multi-attribute human annotations.
- [PKU-SafeRLHF](https://huggingface.co/datasets/PKU-Alignment/PKU-SafeRLHF): helpfulness/safety preference annotations.
- [Tulu 3 Preference Mix](https://huggingface.co/datasets/allenai/llama-3.1-tulu-3-8b-preference-mixture): mixture tied to an open recipe.

### Process and verifiable RL data

- [PRM800K](https://github.com/openai/prm800k): step-level labels for mathematical reasoning.
- [MATH](https://github.com/hendrycks/math): competition mathematics; contamination and answer parsing are major concerns.
- [GSM8K](https://github.com/openai/grade-school-math): grade-school word problems; widely exposed in model corpora.
- [APPS](https://github.com/hendrycks/apps): code problems with tests.
- [SWE-bench](https://github.com/SWE-bench/SWE-bench): repository-level issue resolution and executable evaluation.
- [UltraInteract](https://huggingface.co/datasets/openbmb/UltraInteract_sft): reasoning and tool/interpreter trajectories.

## Evaluation layers

Never compress the following into one score:

1. **optimization metrics:** train reward, KL, entropy, advantages;
2. **task capability:** exact match, execution success, pass@k;
3. **instruction/preference:** human or independent-judge win rates;
4. **generalization:** held-out domains, time splits and difficulty;
5. **safety:** harmful compliance, over-refusal, privacy and tool misuse;
6. **efficiency:** generated tokens, latency, GPU-hours and dollar cost;
7. **reliability:** variance across seeds, prompts, judges and environment retries.

## Recommended benchmark basket

| Capability | Examples | Caveat |
|---|---|---|
| Instruction following | [IFEval](https://github.com/google-research/google-research/tree/master/instruction_following_eval), [AlpacaEval](https://github.com/tatsu-lab/alpaca_eval) | Style/judge sensitivity |
| Broad chat | [MT-Bench/FastChat](https://github.com/lm-sys/FastChat), [Arena-Hard-Auto](https://github.com/lmarena/arena-hard-auto) | Judge and reference versioning |
| Live knowledge/reasoning | [LiveBench](https://github.com/LiveBench/LiveBench) | Still susceptible to exposure over time |
| Math/science | MATH-500, AIME, [GPQA](https://github.com/idavidrein/gpqa) | Answer extraction and contamination |
| Code | HumanEval, MBPP, [SWE-bench](https://www.swebench.com/) | Tests are incomplete proxies |
| Tool/agent | [BFCL](https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard), [τ-bench](https://github.com/sierra-research/tau-bench) | Environment version and cost |
| Reward models | [RewardBench](https://github.com/allenai/reward-bench) | Static benchmark can be optimized against |
| Safety | [HarmBench](https://github.com/centerforaisafety/HarmBench), [StrongREJECT](https://github.com/dsbowen/strong_reject), [JailbreakBench](https://github.com/JailbreakBench/jailbreakbench) | Cover both harmful compliance and over-refusal |

## Data audit checklist

- canonical source, license, consent and redistribution terms;
- prompt/response provenance and model-generated-data disclosure;
- exact deduplication and decontamination against every eval;
- label protocol, annotator population, agreement and ties;
- PII/secrets and unsafe executable content;
- language, domain, difficulty, length and demographic coverage;
- train/validation/test split unit (prompt, conversation, repo, user or time);
- immutable version/hash and transformation code.

## Judge evaluation protocol

Randomize response order, swap positions, blind model identity, use a rubric with ties, pin the judge/version, and retain raw judgments. Calibrate on human-labeled examples. Report agreement and sensitivity to judge choice. For coding/math, prefer executable verification and use judges only for aspects tests cannot measure.

## Reasoning-trace caution

A correct final answer does not validate the chain of thought; a plausible chain does not guarantee the mechanism used internally. Train and evaluate concise verifiable artifacts where possible—proof steps, code, citations or tool events—without treating verbose hidden reasoning as a ground-truth explanation.
