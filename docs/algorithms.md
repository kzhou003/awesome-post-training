# Algorithms: objectives, data, and trade-offs

Algorithm names are less useful than four questions: where samples came from, what feedback exists, how credit is assigned, and what constrains policy drift.

## Taxonomy

| Family | Data distribution | Feedback | Extra learned model | Representative methods |
|---|---|---|---|---|
| Imitation | Static demonstrations | Target tokens | None | SFT |
| Selection + imitation | Model/teacher candidates | Rank or verifier | Optional | rejection sampling, best-of-N, RAFT |
| Reward-model RL | Current/recent policy | Scalar RM/human reward | RM; often critic | PPO |
| REINFORCE-style RL | Current/recent policy | Scalar reward | Usually no critic | RLOO, ReMax |
| Group-relative RL | Multiple responses per prompt | Verifiable/RM reward | No critic | GRPO, DAPO-style variants |
| Direct preferences | Static or refreshed pairs | Chosen/rejected | Frozen reference optional | DPO, IPO, KTO, ORPO, SimPO |
| Process optimization | Steps/trajectories | Step verifiers or outcomes | PRM/search optional | process supervision, search distillation |
| Distillation | Teacher responses/logits | Teacher distribution | Teacher | offline/on-policy distillation |

## SFT and continued post-training

Use SFT to establish formatting, tool schemas and basic task behavior. Data quality and mixture weights usually dominate exotic losses. Track exact provenance, license, deduplication, contamination, language/domain balance and response length. A curriculum can move from broad instruction following to task-specific trajectories.

Common bugs: training on padding or prompt tokens, inconsistent chat templates, EOS truncation, packed-sample attention leakage, and evaluating with a different template.

## Rejection sampling and best-of-N

Sample $N$ candidates, score them, then imitate selected responses. This converts inference compute into cleaner supervised data and is an excellent baseline. It is not equivalent to online RL: selected examples ignore how probability mass should move among all non-selected trajectories and can narrow diversity.

## PPO-based RLHF

A canonical pipeline keeps actor, frozen reference, reward model and critic/value model. It generates on-policy responses, computes reward plus KL shaping, estimates advantages, and runs several minibatch epochs. PPO handles general scalar feedback and per-step reward, but operational complexity is real.

Diagnostic order:

1. Verify token masks, old log-probabilities and reference log-probabilities on a tiny batch.
2. Inspect raw reward, KL, shaped return and advantage distributions separately.
3. Check clip fraction, approximate KL, entropy, value loss and explained variance.
4. Confirm rollout and training tokenization/logits match within expected numerical error.
5. Evaluate held-out quality before trusting rising train reward.

## RLOO and ReMax

REINFORCE-style approaches remove the critic and use alternative baselines. RLOO compares each sample with other samples for the same prompt. ReMax uses a greedy response baseline. Both can simplify memory and reduce critic-induced error, but rollout variance and baseline design become more visible.

## GRPO and the reasoning-RL family

GRPO samples a group per prompt, normalizes rewards within the group and uses a clipped policy update. It became prominent for mathematical reasoning because answer checking is cheap and objective. Variants address known implementation choices:

- token versus sequence loss aggregation;
- group standard-deviation normalization;
- asymmetric clipping and high-ratio tokens;
- overlong response handling;
- dynamic sampling that avoids all-correct/all-wrong groups;
- stale generation policies and importance correction.

Do not treat every “GRPO” implementation as identical. Record the exact loss denominator, reward normalization, KL term, clipping bounds, sampling temperature, group size and maximum length.

## DPO and direct preference methods

DPO uses preference pairs and a reference-relative log-ratio. It is usually simpler and more reproducible than online RL. Related methods change assumptions:

- **IPO** replaces the logistic construction with an identity/preference objective designed to control overfitting.
- **KTO** learns from desirable/undesirable examples without strict pairs, motivated by prospect theory.
- **ORPO** combines SFT and an odds-ratio penalty without a separate reference model.
- **SimPO** uses length-normalized log probabilities and a target reward margin.
- **Online DPO** refreshes comparisons from the current policy, reducing static distribution mismatch at added sampling cost.

Compare them with matched data, templates, length handling and compute. Preference losses can increase chosen-vs-rejected margins while decreasing likelihood of both responses; monitor absolute log probabilities and downstream quality.

## Reward models and verifiers

An outcome reward model scores the whole response. A process reward model scores intermediate steps. A verifier can be deterministic (unit tests, exact math answer, compiler), learned, or an LLM judge.

| Signal | Strength | Failure mode |
|---|---|---|
| Exact answer | Cheap, objective | Correct guess with invalid reasoning |
| Unit tests | Executable and dense across cases | Weak tests invite hacks |
| Learned RM | Captures subjective quality | Proxy overoptimization and OOD error |
| LLM judge | Flexible rubric | Position/style/self-preference bias |
| Human preference | Best direct intent signal | Cost, disagreement and slow feedback |
| Process labels | Better credit assignment | Expensive and labels may encode one valid path |

Reward ensembles, uncertainty penalties, adversarial data and held-out audits help, but no scalar reward proves broad alignment.

## RLAIF and constitutional methods

AI feedback can apply written principles consistently and scale comparison generation. Humans still choose the constitution, audit edge cases and define acceptable trade-offs. Separate the critique/revision data-generation stage from the preference or RL optimization stage.

## Distillation

Offline distillation trains on fixed teacher outputs. On-policy distillation lets the student generate states and asks a teacher to provide logits, corrections or hindsight, reducing distribution mismatch. Sequence-level distillation is easier across different tokenizers; logit distillation preserves richer dark knowledge but requires alignment of vocabularies or distributions.

## Agentic and multi-turn RL

Here a trajectory contains model messages, tool calls, environment observations and possibly other agents. Important design choices include:

- which observations are visible and whether secrets leak into training;
- terminal versus per-tool rewards;
- retry, timeout and failure semantics;
- deterministic sandbox snapshots;
- trajectory truncation and context-window policy;
- credit assignment across dozens of tool steps;
- environment versioning and reproducible evaluation.

Treat tools and sandboxes as a versioned environment API. A model can exploit flaky tests, cached answers, timing or evaluator bugs just as a game agent exploits simulator bugs.

## Recommended experiment ladder

1. SFT a small open model on a tiny, inspectable dataset.
2. Build a deterministic verifier and best-of-N baseline.
3. Train DPO on fixed pairs and inspect log-ratio changes.
4. Run RLOO/GRPO with 4–8 samples per prompt; manually verify every reward edge case.
5. Add asynchronous rollouts only after a synchronous run is reproducible.
6. Introduce tools/multi-turn environments and measure success, cost and failure taxonomy.

For implementation details continue with [systems.md](systems.md); for the original sources see [papers.md](papers.md).
