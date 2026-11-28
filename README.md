# Thinking Switches

[![arXiv: coming soon](pictures/badge_arxiv.svg)](#community)
[![Hugging Face: coming soon](pictures/badge_huggingface.svg)](#community)
[![WeChat: coming soon](pictures/badge_wechat.svg)](#wechat-group)
[![GitHub Discussions: coming soon](pictures/badge_discussions.svg)](#community)

**Privileged Teachers Were Never About Teaching Knowledge: They Were Thinking Switches All Along**

QiangQiang He\*, Jin Li\*, Mingxuan Du, Benfeng Xu

\* Equal contribution.

**English** | [简体中文](readme_cn.md)

Official implementation of **Teacher Reversal Alignment (TRA)**, with privileged **Forward KL (FKL)** as an alignment baseline. The repository supports LoRA training and offline evaluation.

**LoRA is the default and only supported training method. Base-model parameters remain frozen; only adapters are updated. Full-parameter fine-tuning is not supported.**

![Privileged teachers regulate reasoning: moving toward a solution-privileged teacher reduces thinking, while moving away increases it.](pictures/thinking_switches.svg)

## Why thinking switches?

On-Policy Self-Distillation (OPSD) is often understood as transferring knowledge from a teacher that sees a solution to a student that sees only the problem. The teacher and student share the same base model; their different contexts produce different next-token distributions along student-generated trajectories. Our central claim is that, in this setting, **privileged teachers act as thinking switches: they regulate how much students think**.

- **A distillation objective can conceal a different optimization direction.** Direct forward KL brings students closer to solution-privileged teachers, but shortens reasoning and degrades performance in our experiments. Clipped OPSD improves performance while student–teacher KL increases. Our gradient analysis shows that clipping changes the effective target distribution, so its gains cannot simply be interpreted as better imitation of the original teacher.
- **Reversing alignment activates reasoning.** TRA explicitly constructs a target that favors tokens preferred by the student over the privileged teacher. Moving away from solution-privileged teachers increases reasoning length and improves reasoning performance across Qwen3-1.7B, Qwen3-4B, and Qwen3-8B. This intervention directly tests the thinking-control mechanism.
- **Relevant solution knowledge is unnecessary for this effect.** Solutions sampled from unrelated training problems still produce reasoning expansion and performance gains. Relevant and irrelevant solutions also induce highly consistent token-level likelihood shifts, particularly for exploratory and reflective expressions. These observations connect the gains to changes in reasoning behavior rather than the transfer of problem-specific solution knowledge.
- **Answer privilege controls thinking through answer consistency.** When a privileged answer matches the student's generated answer, moving away from the teacher increases thinking; when it mismatches, moving away reduces thinking. Matching is independent of correctness. This explains why answer-only privilege can have different effects from solution privilege.
- **More thinking is not always better.** Reversal strength controls reasoning expansion. Excessive expansion can exhaust a fixed generation budget and truncate the final answer, so effective thinking control must account for both reasoning performance and response length.

Both student and teacher use **non-thinking mode** in the paper. Longer reasoning emerges through training; the model's explicit thinking mode is not enabled.

### AIME24 results

![AIME24 Avg@16 and average response length for Qwen3-1.7B, Qwen3-4B, and Qwen3-8B.](pictures/aime24_results.svg)

On AIME24, TRA achieves Avg@16 scores of **39.6%, 65.8%, and 73.3%** on Qwen3-1.7B, Qwen3-4B, and Qwen3-8B, respectively, improving over the base models by **25.8, 42.7, and 46.8 percentage points**. Evaluation uses 16 responses per question and a **32,768-token response limit**. These gains are accompanied by substantial increases in reasoning length, as shown above.

## Method

For a student-generated trajectory, let $p_t$ be the student's next-token distribution and $q_t$ the frozen teacher's distribution with privileged context. TRA constructs a detached reversed target:

$$
r_{t,n}(v) = \frac{p_t(v)\left(p_t(v)/q_t(v)\right)^n}{\sum_u p_t(u)\left(p_t(u)/q_t(u)\right)^n}.
$$

$$
\mathcal{L}_{\mathrm{TRA}} = \mathbb{E}\left[\frac{1}{T}\sum_{t=1}^{T}D_{\mathrm{KL}}\left(\mathrm{sg}(r_{t,n})\,\|\,p_t\right)\right].
$$

Here $\mathrm{sg}$ denotes stop-gradient. At $n=1$, the target is proportional to $p_t^2/q_t$. FKL instead minimizes $D_{\mathrm{KL}}(\mathrm{sg}(q_t)\,\|\,p_t)$ directly. Both algorithms use a **frozen privileged base model as teacher** and update only the student's LoRA adapter.

Student and teacher distributions are computed on the student's top-k vocabulary support (`algorithm.kl_top_k: 512` by default). TRA normalizes its reversed target over this entire support, with no additional probability threshold.

![TRA training dynamics: reversal strengths n=1 and n=0.1, including KL, response length, Avg@16, and Pass@16.](pictures/tra_training_dynamics.svg)

The paper studies both $n=1$ and $n=0.1$; shipped TRA profiles default to `1.0`. Use `tra_ratio_power: 0.1` for weaker reversal.

**TRA's reasoning length expands very rapidly. In practice, training can be limited to just 30 optimization steps by setting `controller.max_steps: 30`.** Excessive reasoning can exhaust the generation budget and truncate answers, so compare checkpoints using accuracy, response length, and truncation rate together.

### Privileged contexts

Set `algorithm.privilege` to any of the following for **either TRA or FKL**. Both require `algorithm.privileged: true`.

| Value | Teacher's extra context |
| --- | --- |
| `solution` | The current problem's reference solution |
| `mismatched_solution` | A question–solution pair sampled from a different training problem |
| `answer` | The current problem's reference answer |
| `matched_answer` | The final answer extracted from the current student response |
| `mismatched_answer` | An answer selected to differ from the current student response's answer |

Solution contexts are supplied as a question–solution conversation example followed by the target question. Answer contexts are appended to the question prompt. The student always generates from the question alone.

![Answer-only privilege: matching and mismatching the student's answer can reverse the direction of thinking control.](pictures/answer_consistency.svg)

Matching refers to the **student's generated answer**, independently of its correctness. In the paper's answer-only experiments, moving away from a matched-answer teacher increases thinking, while moving away from a mismatched-answer teacher reduces it.

Token-level analysis distinguishes two mechanisms. Privileged solutions suppress reasoning-control expressions such as “wait” and “check”; TRA counteracts these shortcuts and encourages more extensive reasoning. Privileged answers act more strongly on termination: matched answers increase EOS likelihood, while mismatched answers decrease it. Reversing these signals changes when students stop, which helps explain why similar increases in response length need not yield similar reasoning improvements.

## Quick start

Use Linux, Python **3.11**, a CUDA-compatible NVIDIA driver, and `tmux`. Install the pinned dependencies with:

```bash
git clone https://github.com/qiangqiang-he/thinking-switches.git
cd thinking-switches
bash scripts/setup_env.sh
source .venv/bin/activate
```

With LoRA, **Qwen3-1.7B and Qwen3-4B can be trained effectively on two RTX 4090 GPUs**, and **Qwen3-8B on two RTX 5090 GPUs**.

Prepare local model files and JSON/JSONL datasets using [data/sample.json](data/sample.json) as the schema reference. The repository includes only five synthetic examples. Set your model and data paths in YAML before launching.

### Training

[TRA profiles](configs/tra) and [FKL profiles](configs/fkl) cover 2, 4, and 8 GPUs. Asynchronous mode separates Actor and Learner GPUs with four batches in flight; colocated mode alternates on shared GPUs with one batch in flight. For example:

```bash
bash scripts/start_train.sh configs/tra/2gpu_colocated.yaml
```

### Offline evaluation

In [configs/eval.yaml](configs/eval.yaml), set the dataset name and path, `k` (responses per question), `model.base_model_path`, and optional `model.lora_path` (`null` for the base model).

```bash
bash scripts/start_eval.sh configs/eval.yaml
```

Both launchers use detached **tmux** sessions by default; add `--no-tmux` for foreground execution. Default response limits are **8,192 tokens for training** and **32,768 for evaluation**.

The [experiment guide](docs/experiments.md) is reserved for detailed settings and reproduction instructions; its contents will be added separately.

## Code structure

```text
algorithm_plugins/   TRA, FKL, and privileged-context construction
engine/              Controller, Actor, Learner, and offline Evaluator
utils/               Configuration, losses, prompts, checkpoints, and scoring
configs/             Training profiles and offline evaluation configuration
docs/                Reserved experiment documentation
scripts/             Environment setup and Bash launchers
data/                Five-record sample dataset
pictures/            Figures used in the documentation
```

The Controller schedules batches and adapter versions. Actors generate student trajectories with vLLM. Learners compute privileged-teacher distributions and optimize LoRA adapters with PyTorch.

## Authors and license

Paper authors: **QiangQiang He**, **Jin Li**, **Mingxuan Du**, and **Benfeng Xu**. QiangQiang He and Jin Li contributed equally.

Code author and maintainer: **QiangQiang He** · [qqh@smail.nju.edu.cn](mailto:qqh@smail.nju.edu.cn).

The training runtime is adapted from FrugalOPL. Code is released under the [Apache License 2.0](LICENSE); see [AUTHORS](AUTHORS) and [NOTICE](NOTICE).

## Community

The arXiv, Hugging Face, and GitHub Discussions links will be added here. Discussions will cover the method, experiments, and reproduction.

### WeChat group

![WeChat group QR code placeholder](pictures/wechat_qr_placeholder.svg)

*QR code placeholder; the group code will be added here.*
