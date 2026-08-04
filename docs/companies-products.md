# Companies and products

This page maps first-party products to the layer they expose. Availability, supported models, pricing and data policies change; confirm official documentation before purchasing or designing around an API.

## Hosted post-training APIs and platforms

| Organization / product | Layer exposed | Why it matters | Official source |
|---|---|---|---|
| OpenAI Reinforcement Fine-Tuning | Hosted rollouts, graders and RL updates for supported reasoning models | Productized verifier/reward-driven post-training | [RFT guide](https://platform.openai.com/docs/guides/reinforcement-fine-tuning), [graders API](https://platform.openai.com/docs/api-reference/graders) |
| Thinking Machines Lab Tinker | Sampling and forward/backward primitives over remote model training | Research-friendly low-level API without operating the cluster | [Tinker](https://thinkingmachines.ai/tinker/), [cookbook](https://github.com/thinking-machines-lab/tinker-cookbook) |
| Hugging Face | TRL, AutoTrain, datasets/models and managed compute | Broad open ecosystem spanning local and hosted workflows | [TRL docs](https://huggingface.co/docs/trl/) |
| NVIDIA NeMo RL | Open post-training library plus NVIDIA infrastructure ecosystem | Scaled LLM/VLM RL and reproducible recipes | [NeMo RL](https://github.com/NVIDIA-NeMo/RL) |
| Databricks Mosaic AI Model Training | Managed continued pretraining/fine-tuning and enterprise data plane | Governance and data integration | [Model training](https://docs.databricks.com/aws/en/machine-learning/train-model/foundation-model-training/) |
| Google Cloud Vertex AI | Managed tuning/evaluation for supported foundation models | Integrated cloud data and serving | [Model tuning](https://cloud.google.com/vertex-ai/generative-ai/docs/models/tune-models) |
| AWS SageMaker / Bedrock | Training infrastructure and managed model customization | Cloud-native fine-tuning options; method support varies by model | [Bedrock customization](https://docs.aws.amazon.com/bedrock/latest/userguide/custom-models.html) |
| Together AI | Hosted fine-tuning and inference | Open-model deployment workflow | [Fine-tuning docs](https://docs.together.ai/docs/fine-tuning-overview) |
| Fireworks AI | Hosted fine-tuning and inference | Serverless/dedicated open-model serving integration | [Fine-tuning](https://docs.fireworks.ai/fine-tuning/fine-tuning-models) |
| Anyscale | Ray-based cloud infrastructure | Natural fit for heterogeneous RL workers and services | [Anyscale platform](https://docs.anyscale.com/) |

## Data, feedback and evaluation layer

- [Scale AI](https://scale.com/generative-ai-data-engine) offers data/feedback infrastructure; scrutinize annotation protocol and ownership rather than treating labels as interchangeable.
- [Surge AI](https://www.surgehq.ai/) focuses on human data and evaluation.
- [Weights & Biases](https://wandb.ai/site/) and [MLflow](https://mlflow.org/) manage experiments and artifacts; the training framework still owns mathematical correctness.
- [LMSYS Chatbot Arena](https://lmarena.ai/) provides large-scale pairwise preference evaluation, not a complete replacement for task-specific human studies.

## Open-source organizations worth tracking

- Hugging Face: TRL, Transformers, PEFT, Accelerate, datasets and evaluation.
- ByteDance Seed: verl and open RL research.
- NVIDIA: NeMo RL/Gym, Megatron Core and reproducible post-training recipes.
- THUDM/Z.ai ecosystem: slime and scaled agentic RL work.
- OpenRLHF community: distributed RLHF stack.
- Allen Institute for AI: Tulu recipes, preference data and RewardBench.
- LMSYS: serving, arena-style evaluation and open research.
- Berkeley/Stanford/CMU/Princeton groups: DPO, agent evaluation, open alignment and systems research.

## Procurement questions

1. Which models and algorithms are actually supported today?
2. Can raw prompts, rollouts, rewards, gradients/adapters and checkpoints be exported?
3. Is training isolated, and are customer data retained or used for provider training?
4. Can custom executable graders run in a secure sandbox?
5. How are failed rollouts, retries and billing counted?
6. Are model, tokenizer, grader and infrastructure versions pinned?
7. What observability exists below a single reward curve?
8. Can an experiment be reproduced after the underlying hosted model changes?

Hosted APIs are excellent for learning objective design and reward engineering. Open frameworks are better when research requires custom losses, exact model weights, systems measurements or unusual environments. Many teams use both.
