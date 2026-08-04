# Mathematical primer for post-training

This chapter develops the equations in the order they appear in a real system. The key modeling move is to treat a language model as a stochastic policy over tokens or complete responses.

## 1. Notation and the LM-as-policy view

- $x$: prompt or initial context.
- $y=(y_1,\ldots,y_T)$: generated response or trajectory.
- $s_t=(x,y_{<t})$: state at token $t$.
- $a_t=y_t$: token action.
- $\pi_\theta(a_t\mid s_t)$: actor policy.
- $\pi_{\mathrm{ref}}$: frozen reference policy.
- $r(x,y)$: scalar outcome reward; $r_t$ is a step reward.
- $V_\psi(s_t)$: learned value baseline.

Autoregressive factorization gives

$$\pi_\theta(y\mid x)=\prod_{t=1}^{T}\pi_\theta(y_t\mid x,y_{<t}),\qquad
\log\pi_\theta(y\mid x)=\sum_{t=1}^{T}\log\pi_\theta(y_t\mid x,y_{<t}).$$

An episodic MDP is $(\mathcal S,\mathcal A,P,r,\gamma)$. For ordinary text generation, transition $s_{t+1}=(s_t,a_t)$ is deterministic; uncertainty comes from policy sampling. Tool-using agents add external state and stochastic transitions. If observations hide the true environment state, the cleaner model is a POMDP with belief $b_t(z)=P(z_t=z\mid h_t)$.

## 2. Supervised fine-tuning

Teacher forcing minimizes token cross-entropy:

$$\mathcal L_{\mathrm{SFT}}=-\frac{1}{|D|}\sum_{(x,y)\in D}\sum_{t=1}^{T}\log\pi_\theta(y_t\mid x,y_{<t}).$$

The target tokens come from a dataset, not the policy. This makes SFT low variance and easy to debug, but creates exposure bias: at inference the model conditions on its own earlier samples. Mask prompt tokens unless learning to reproduce the prompt is intentional. Sequence packing improves utilization but requires correct attention and loss masks.

## 3. Preferences and reward models

For a chosen response $y_w$ and rejected response $y_l$, the Bradley–Terry model assumes

$$P_\phi(y_w\succ y_l\mid x)=\sigma(r_\phi(x,y_w)-r_\phi(x,y_l)).$$

The negative log-likelihood is

$$\mathcal L_{\mathrm{RM}}=-\mathbb E\left[\log\sigma(r_\phi(x,y_w)-r_\phi(x,y_l))\right].$$

Only reward differences are identified: adding a constant to all rewards changes nothing. Label noise, position bias, verbosity preference and annotator disagreement therefore belong in the model and evaluation—not just in data cleaning. A tie-aware or probabilistic label model can be more honest than forcing every comparison to be binary.

## 4. Policy gradient from first principles

Let $J(\theta)=\mathbb E_{\tau\sim\pi_\theta}[R(\tau)]$. The log-derivative trick gives

$$\nabla_\theta J=\mathbb E_{\tau}\left[R(\tau)\nabla_\theta\log p_\theta(\tau)\right]
=\mathbb E_{\tau}\left[\sum_t G_t\nabla_\theta\log\pi_\theta(a_t\mid s_t)\right].$$

Subtracting a baseline independent of $a_t$ leaves the expectation unchanged:

$$\mathbb E[(G_t-b(s_t))\nabla\log\pi_\theta(a_t\mid s_t)].$$

This is the reason critics and group-relative baselines reduce variance. They do not create reward; they estimate what was already expected so the update focuses on relative surprise.

## 5. Returns, advantage and GAE

$$G_t=\sum_{k=t}^{T}\gamma^{k-t}r_k,\qquad A_t=Q(s_t,a_t)-V(s_t).$$

Generalized Advantage Estimation uses TD residuals

$$\delta_t=r_t+\gamma V(s_{t+1})-V(s_t),$$

and

$$\hat A_t^{\mathrm{GAE}(\gamma,\lambda)}=\sum_{l=0}^{T-t-1}(\gamma\lambda)^l\delta_{t+l}.$$

$\lambda\to0$ has more bootstrap bias and lower variance; $\lambda\to1$ approaches Monte Carlo returns. In sequence-level RLHF, reward is often terminal while per-token KL penalties provide dense shaping.

## 6. KL-regularized RLHF

A common objective is

$$J(\pi)=\mathbb E_{x\sim D,y\sim\pi}[r(x,y)]-\beta\,\mathbb E_xD_{\mathrm{KL}}(\pi(\cdot\mid x)\|\pi_{\mathrm{ref}}(\cdot\mid x)).$$

At token level, a sampled estimate uses

$$\widehat{\mathrm{KL}}_t=\log\pi_\theta(a_t\mid s_t)-\log\pi_{\mathrm{ref}}(a_t\mid s_t),$$

and shaped reward $r'_t=r_t-\beta\widehat{\mathrm{KL}}_t$. This sample can be negative even though the exact KL is nonnegative. Monitor exact or better-behaved estimators separately from the quantity used for shaping.

For an unconstrained distribution, the optimum has Boltzmann form

$$\pi^*(y\mid x)=\frac{1}{Z(x)}\pi_{\mathrm{ref}}(y\mid x)\exp\left(\frac{r(x,y)}{\beta}\right).$$

Rearranging,

$$r(x,y)=\beta\log\frac{\pi^*(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}+\beta\log Z(x).$$

This identity is the bridge to DPO.

## 7. PPO

Given samples from old policy $\pi_{\theta_{\mathrm{old}}}$, define

$$\rho_t(\theta)=\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\theta_{\mathrm{old}}}(a_t\mid s_t)}.$$

The clipped surrogate is

$$L^{\mathrm{CLIP}}=\mathbb E_t\left[\min\left(\rho_t\hat A_t,
\operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)\hat A_t\right)\right].$$

The full implementation usually combines actor loss, value loss, entropy bonus, and reference-policy KL. Clipping is not a proof of a trust region: large KL, stale rollouts, bad value estimates, or token/sequence aggregation can still destabilize training.

Memory often includes actor parameters/gradients/optimizer, critic, reference model, reward model and rollout KV cache. Sharding and colocating components change this footprint but do not remove the logical roles.

## 8. DPO derivation

Insert the optimal-policy reward expression into Bradley–Terry. The prompt-dependent $\log Z(x)$ cancels:

$$P(y_w\succ y_l\mid x)=\sigma\left(\beta\left[
\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}-
\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}
\right]\right).$$

Thus

$$\mathcal L_{\mathrm{DPO}}=-\mathbb E\log\sigma\left(\beta\left[
\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}-
\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}
\right]\right).$$

DPO is not “RL without rewards” in a magical sense. It uses a preference likelihood and the structure of a KL-regularized RL optimum. It is offline unless pairs are repeatedly sampled from the current policy. Dataset support and distribution shift remain central.

## 9. RLOO and group-relative advantage

For $K$ returns $R_1,\ldots,R_K$ from one prompt, leave-one-out REINFORCE uses

$$\hat A_i=R_i-\frac{1}{K-1}\sum_{j\ne i}R_j.$$

GRPO commonly standardizes within the group:

$$\hat A_i=\frac{R_i-\bar R}{s_R+\varepsilon},\qquad
\bar R=\frac1K\sum_iR_i.$$

The same response advantage may be assigned to every generated token, followed by PPO-like ratios and clipping. Removing a learned critic saves memory, but group sampling costs more rollouts. If all rewards in a group are equal, the standardized learning signal vanishes. Difficulty-dependent reward variance, response length, per-token versus per-sequence normalization, and clipping details materially alter the estimator.

## 10. Importance sampling and policy staleness

If data were generated by behavior policy $\mu$ but trained under $\pi_\theta$:

$$\mathbb E_{a\sim\pi}[f(a)]=\mathbb E_{a\sim\mu}\left[\frac{\pi(a)}{\mu(a)}f(a)\right].$$

For long sequences, the product of token ratios can explode or vanish. Practical systems clip ratios, constrain staleness, update weights frequently, or use token-level corrections. Training logits may also differ from rollout-engine logits because of precision, kernels, quantization, tokenizer settings or routing; “same checkpoint” does not guarantee exactly on-policy data.

## 11. Entropy, exploration and mode collapse

$$H(\pi(\cdot\mid s))=-\sum_a\pi(a\mid s)\log\pi(a\mid s).$$

Low temperature or overly aggressive rewards can collapse exploration; excess entropy wastes verifier calls. Sampling temperature is part of the behavior policy, while an entropy bonus changes the optimization objective. Do not conflate them.

## 12. Estimation and evaluation

For $n$ independent Bernoulli tasks with success rate $\hat p$, an approximate standard error is

$$\mathrm{SE}(\hat p)=\sqrt{\frac{\hat p(1-\hat p)}{n}}.$$

Use Wilson or bootstrap intervals for small or clustered samples. If each prompt receives $k$ attempts,

$$\operatorname{pass@}k=\mathbb E\left[1-\frac{\binom{n-c}{k}}{\binom nk}\right]$$

when $n$ samples contain $c$ correct solutions. Report pass@1 and sampling settings alongside pass@k; otherwise inference compute is hidden.

A win rate against a baseline is not transitive, judge-independent, or immune to style bias. Separate train reward, held-out verifier reward, external benchmarks, human preference, safety and calibration.

## 13. Compute and memory mental models

For a dense transformer, training compute scales roughly with tokens times parameter count; the exact coefficient depends on forward/backward and architecture. Post-training wall time often splits into

$$T_{\mathrm{step}}\approx\max(T_{\mathrm{rollout}},T_{\mathrm{train}})+T_{\mathrm{sync}}+T_{\mathrm{reward}}$$

when phases overlap, and becomes their sum when sequential. Rollout cost grows with generated tokens and KV cache. Padding waste can be measured as

$$1-\frac{\sum_i L_i}{B\max_iL_i}.$$

Packing and length-aware batching reduce waste but complicate masks and credit assignment.

## 14. What to derive on a whiteboard

1. Log-derivative policy gradient and why a state-only baseline is unbiased.
2. GAE as discounted TD residuals.
3. PPO clipping for positive versus negative advantage.
4. Boltzmann optimum of KL-regularized reward maximization.
5. DPO loss from that optimum plus Bradley–Terry.
6. RLOO/group baselines and the zero-variance-group edge case.
7. Why asynchronous rollouts introduce off-policy bias.

## Primary reading

- Sutton and Barto, [Reinforcement Learning: An Introduction](https://incompleteideas.net/book/the-book-2nd.html).
- Williams, [Simple statistical gradient-following algorithms for connectionist reinforcement learning](https://doi.org/10.1007/BF00992696).
- Schulman et al., [Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438) and [PPO](https://arxiv.org/abs/1707.06347).
- Ouyang et al., [InstructGPT](https://arxiv.org/abs/2203.02155).
- Rafailov et al., [DPO](https://arxiv.org/abs/2305.18290).
- Shao et al., [DeepSeekMath / GRPO](https://arxiv.org/abs/2402.03300).
