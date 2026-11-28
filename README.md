# Thinking Switches

[![arXiv: submitted](pictures/badge_arxiv.svg)](#paper)
[![Hugging Face: coming soon](pictures/badge_huggingface.svg)](#community)
[![WeChat: join group](pictures/badge_wechat.svg)](#wechat-group)
[![GitHub Discussions](pictures/badge_discussions.svg)](https://github.com/qiangqiang-he/thinking-switches/discussions)

**Privileged Teachers Were Never About Teaching Knowledge: They Were Thinking Switches All Along**

Qiangqiang He\*, Jin Li\*, Mingxuan Du, Benfeng Xu

\* Equal contribution.

**English** | [简体中文](readme_cn.md)

Official implementation of **Teacher Reversal Alignment (TRA)**, with privileged **Forward KL (FKL)** as an alignment baseline. The repository supports LoRA training and offline evaluation.

**LoRA is the default and only supported training method. Base-model parameters remain frozen; only adapters are updated. Full-parameter fine-tuning is not supported.**

![Privileged teachers are thinking switches, not knowledge providers: aligning with a solution-privileged teacher suppresses reasoning; moving away activates it.](pictures/thinking_switches.svg)

## Core claim

> [!IMPORTANT]
> **Privileged teachers were never knowledge providers; they were thinking switches all along.**
>
> **In On-Policy Self-Distillation (OPSD), privileged teachers do not possess additional knowledge for the student to distill. Providing a reference solution instead produces a weaker teacher that reasons less.**
>
> **Aligning with this teacher suppresses student thinking and weakens reasoning; moving away activates thinking and improves reasoning. TRA's gains come from reversing this thinking-control signal, not from transferring solution knowledge.**

OPSD is commonly interpreted as knowledge transfer from a teacher that sees an extra solution to a student that sees only the problem. We challenge that interpretation. The teacher and student share the same base model; privileged context changes the teacher's next-token distribution along student-generated trajectories. The role of this distributional change is to control how the student thinks.

- **A distillation objective can conceal a different optimization direction.** Direct forward KL brings students closer to solution-privileged teachers, but shortens reasoning and degrades performance in our experiments. Clipped OPSD improves performance while student–teacher KL increases. Our gradient analysis shows that clipping changes the effective target distribution, so its gains cannot simply be interpreted as better imitation of the original teacher.
- **Reversing alignment activates reasoning.** TRA explicitly constructs a target that favors tokens preferred by the student over the privileged teacher. Moving away from solution-privileged teachers increases reasoning length and improves reasoning performance across Qwen3-1.7B, Qwen3-4B, and Qwen3-8B. This intervention directly tests the thinking-control mechanism.
- **Relevant solution knowledge is unnecessary for this effect.** Solutions sampled from unrelated training problems still produce reasoning expansion and performance gains. Relevant and irrelevant solutions also induce highly consistent token-level likelihood shifts, particularly for exploratory and reflective expressions. These observations connect the gains to changes in reasoning behavior rather than the transfer of problem-specific solution knowledge.
- **Answer privilege controls thinking through answer consistency.** When a privileged answer matches the student's generated answer, moving away from the teacher increases thinking; when it mismatches, moving away reduces thinking. Matching is independent of correctness. This explains why answer-only privilege can have different effects from solution privilege.
- **Stronger teachers are also affected.** With Qwen3-4B-Instruct-2507 teaching Qwen3-1.7B, adding privileged solutions reduces mean Avg@16 across seven benchmarks from 53.6% to 51.2%. Privileged information suppresses reasoning even when the teacher is substantially stronger than the student.
- **More thinking is not always better.** Reversal strength controls reasoning expansion. Excessive expansion can exhaust a fixed generation budget and truncate the final answer, so effective thinking control must account for both reasoning performance and response length.

Both student and teacher use **non-thinking mode** in the paper. Longer reasoning emerges through training; the model's explicit thinking mode is not enabled.

## Results

### AIME24 performance and reasoning length

<p align="center">
  <img src="pictures/aime24_results.svg" width="62%" alt="AIME24 Avg@16 comparison with Base, OPSD, RLCSD, RLSD, PreSO, and DualOPSD.">
  <img src="pictures/aime24_reasoning_length.svg" width="36%" alt="Average inference length on AIME24 for Base, OPSD, and TRA.">
</p>

Figure 1 of the arXiv submission. TRA reaches AIME24 Avg@16 scores of **41.0%, 67.1%, and 73.8%** on Qwen3-1.7B, Qwen3-4B, and Qwen3-8B, respectively, outperforming all compared methods. Average inference length increases to **5.58×, 3.75×, and 3.80×** that of the base models under a **32,768-token response limit**.

### Avg@16 across seven reasoning benchmarks

The following reproduces **Table 4 of the arXiv submission**. Scores are Avg@16 (%); **bold** indicates the best result within each model size, and subscripts give gains over Base in percentage points. Scores and gains are rounded independently, as in the paper.

| Model | Method | AMC23 | AIME24 | AIME25 | AIME26 | MATH-500 | SciBench | LogiQA2.0 | Mean |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-1.7B | Base | 46.7 | 14.4 | 6.9 | 8.8 | 76.6 | 37.5 | 58.5 | 35.6 |
| Qwen3-1.7B | OPSD | 49.8 | 18.3 | 15.6 | 16.9 | 78.6 | 20.6 | 57.2 | 36.7 |
| Qwen3-1.7B | TRA | **70.6**<sub>+23.9</sub> | **41.0**<sub>+26.7</sub> | **31.3**<sub>+24.4</sub> | **31.3**<sub>+22.5</sub> | **90.1**<sub>+13.5</sub> | **48.6**<sub>+11.0</sub> | **60.4**<sub>+1.8</sub> | **53.3**<sub>+17.7</sub> |
| Qwen3-4B | Base | 66.6 | 23.1 | 19.2 | 17.3 | 86.9 | 51.6 | 68.6 | 47.6 |
| Qwen3-4B | OPSD | 72.7 | 27.5 | 25.8 | 24.0 | 88.8 | 52.4 | 70.5 | 51.7 |
| Qwen3-4B | TRA | **95.0**<sub>+28.4</sub> | **67.1**<sub>+44.0</sub> | **61.0**<sub>+41.9</sub> | **61.7**<sub>+44.4</sub> | **95.8**<sub>+8.9</sub> | **67.0**<sub>+15.4</sub> | **75.0**<sub>+6.4</sub> | **74.7**<sub>+27.0</sub> |
| Qwen3-8B | Base | 69.7 | 27.1 | 19.4 | 15.0 | 87.3 | 55.8 | 73.9 | 49.7 |
| Qwen3-8B | OPSD | 82.5 | 48.5 | 37.9 | 37.9 | 92.6 | 59.2 | 76.5 | 62.2 |
| Qwen3-8B | TRA | **95.3**<sub>+25.6</sub> | **73.8**<sub>+46.7</sub> | **60.4**<sub>+41.0</sub> | **63.1**<sub>+48.1</sub> | **96.1**<sub>+8.7</sub> | **66.6**<sub>+10.9</sub> | **79.4**<sub>+5.5</sub> | **76.4**<sub>+26.7</sub> |

TRA outperforms Base and OPSD in **all 21 model–benchmark comparisons**. Its mean Avg@16 exceeds OPSD by **16.6, 23.0, and 14.2 percentage points** for the three model sizes. Although trained only on mathematical problems from OpenThoughts-114k, TRA also improves scientific and logical reasoning.

**Evaluation protocol.** We evaluate the selected best-performing checkpoints of OPSD and TRA using question-only prompts. Both student and teacher operate in **non-thinking mode** throughout training and evaluation. Each problem receives **16 sampled responses**, using `temperature: 0.6`, `top_p: 0.95`, and a maximum response length of **32,768 tokens**. Avg@16 is the mean accuracy over these responses; Pass@16 instead counts a problem as solved if at least one response is correct. For benchmarks with more than 200 examples, 200 are sampled uniformly at random. Mean is the unweighted average across the seven benchmarks.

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

Paper authors: **Qiangqiang He**, **Jin Li**, **Mingxuan Du**, and **Benfeng Xu**. Qiangqiang He and Jin Li contributed equally.

Code author and maintainer: **Qiangqiang He** · [qqh@smail.nju.edu.cn](mailto:qqh@smail.nju.edu.cn).

The training runtime is adapted from FrugalOPL. Code is released under the [Apache License 2.0](LICENSE); see [AUTHORS](AUTHORS) and [NOTICE](NOTICE).

## Paper

The paper has been **submitted to arXiv**. The public paper link and citation will be added once the arXiv identifier is available. The results and figures above follow the submitted version.

## Community

Discuss the method, experiments, and reproduction in [GitHub Discussions](https://github.com/qiangqiang-he/thinking-switches/discussions) or the WeChat group below. The Hugging Face link will be added when available.

### WeChat group

Scan the code to join **TRA | 后训练交流群** for discussion of TRA and post-training research.

<p align="center">
  <img src="pictures/wechat_group_qr.jpg" width="420" alt="WeChat QR code for the TRA post-training discussion group.">
</p>

The supplied QR code is valid **before December 6, 2026**. If it expires, please contact [Qiangqiang He](mailto:qqh@smail.nju.edu.cn) for an updated invitation.
