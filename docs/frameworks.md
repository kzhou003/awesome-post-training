# Framework and tool landscape

Treat this as a decision guide, not a permanent feature matrix. Check the linked official documentation before committing a cluster.

## End-to-end post-training

| Project | Sweet spot | Architecture signals | First experiment |
|---|---|---|---|
| [Hugging Face TRL](https://github.com/huggingface/trl) | Learning, research, Transformers ecosystem | Trainer APIs for SFT/preferences/RL; integrates PEFT and distributed stacks | SFT → DPO/GRPO on one small model |
| [verl](https://github.com/verl-project/verl) | Flexible distributed RL | Ray controller; pluggable FSDP/Megatron and vLLM/SGLang | Reproduce an official GRPO recipe |
| [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF) | Distributed RLHF/GRPO | Ray-based orchestration with optimized training and inference | Small PPO/GRPO recipe, then scale |
| [NVIDIA NeMo RL](https://github.com/NVIDIA-NeMo/RL) | Large NVIDIA clusters, LLM/VLM | Ray; DTensor or Megatron; multiple rollout backends | Official container and release recipe |
| [slime](https://github.com/THUDM/slime) | High-throughput/agentic RL | Training, SGLang rollout and data buffer; custom generation/reward | Official quick start before customization |
| [SkyRL](https://github.com/NovaSky-AI/SkyRL) | Agent environments and long horizons | Training plus environment/generator layers | Math/code environment recipe |
| [ART](https://github.com/OpenPipe/ART) | Add RL to application agents | Application-facing trajectory and reward integration | Instrument a toy tool-using agent |
| [TRLX](https://github.com/CarperAI/trlx) | Historical/reference RLHF implementation | Accelerate/NeMo paths | Read architecture; prefer active options for new work |
| [DeepSpeed-Chat](https://github.com/deepspeedai/DeepSpeedExamples/tree/master/applications/DeepSpeed-Chat) | Reference three-stage RLHF | DeepSpeed Hybrid Engine | Study actor/reference/RM/critic placement |

## Hosted training and feedback products

- [OpenAI reinforcement fine-tuning](https://platform.openai.com/docs/guides/reinforcement-fine-tuning) exposes rollout, grader and update workflows for supported reasoning models.
- [Tinker](https://thinkingmachines.ai/tinker/) exposes lower-level remote sampling and forward/backward primitives; its [cookbook](https://github.com/thinking-machines-lab/tinker-cookbook) covers SFT, RL, preference methods and distillation.
- Cloud/vendor offerings in [companies-products.md](companies-products.md) trade infrastructure control for faster experiments. Verify model availability, data retention, evaluation and export terms.

## SFT and preference-focused tooling

- [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory): broad model and tuning-method coverage with UI/CLI workflows.
- [Axolotl](https://github.com/axolotl-ai-cloud/axolotl): configuration-driven fine-tuning and preference recipes.
- [Unsloth](https://github.com/unslothai/unsloth): memory/performance-oriented local fine-tuning and RL recipes.
- [PEFT](https://github.com/huggingface/peft): LoRA and other parameter-efficient adapters used underneath many stacks.
- [Alignment Handbook](https://github.com/huggingface/alignment-handbook): reproducible alignment recipes and educational reference.

## Distributed training layers

- [PyTorch FSDP](https://pytorch.org/docs/stable/fsdp.html) and [DTensor](https://pytorch.org/docs/stable/distributed.tensor.html).
- [DeepSpeed](https://github.com/deepspeedai/DeepSpeed), especially ZeRO.
- [Megatron-LM](https://github.com/NVIDIA/Megatron-LM) and Megatron Core.
- [Ray](https://github.com/ray-project/ray) for heterogeneous actor scheduling and service orchestration.

## Rollout and environment layers

- [vLLM](https://github.com/vllm-project/vllm): high-throughput serving and common RL rollout backend.
- [SGLang](https://github.com/sgl-project/sglang): serving/runtime with strong integration in modern RL stacks.
- [NVIDIA NeMo Gym](https://github.com/NVIDIA-NeMo/Gym): environments and verifiers for agent/model RL.
- [OpenAI Gymnasium](https://github.com/Farama-Foundation/Gymnasium): standard environment API for conventional RL concepts.
- [PettingZoo](https://github.com/Farama-Foundation/PettingZoo): multi-agent environment API.

## Evaluation and experiment infrastructure

- [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness): broad academic task evaluation.
- [LightEval](https://github.com/huggingface/lighteval): configurable LLM evaluation.
- [OpenAI Evals](https://github.com/openai/evals): eval registry and framework.
- [Inspect AI](https://github.com/UKGovernmentBEIS/inspect_ai): safety-oriented agent/model evaluation.
- [Weights & Biases](https://docs.wandb.ai/guides/integrations/openrlhf/), [MLflow](https://mlflow.org/docs/latest/ml/deep-learning/) and TensorBoard: metrics and artifacts; do not let them replace immutable run data.

## Selection scorecard

Score a candidate 0–2 on each dimension:

1. exact algorithm semantics and tests;
2. model/architecture support;
3. training and rollout backends;
4. colocated/disaggregated and sync/async modes;
5. multi-turn environment support;
6. observability and sample artifacts;
7. checkpoint/weight-sync reliability;
8. reproducible release recipes;
9. hardware/topology support;
10. license, governance and maintenance.

Start with the smallest framework that exposes the layer you want to learn. A one-GPU DPO or tiny GRPO run teaches objective semantics better than beginning with an eight-node deployment.
