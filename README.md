# Thinking Switches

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

The implementation computes student and teacher distributions on the student's top-k vocabulary support (`algorithm.kl_top_k: 512` by default). TRA normalizes the reversed target over this entire support, with no additional probability threshold. The main settings are:

| Configuration key | Default | Meaning |
| --- | --- | --- |
| `algorithm.kl_top_k` | `512` | Student-selected vocabulary support size for TRA and FKL |
| `algorithm.tra_ratio_power` | `1.0` | Reversal strength $n$ |
| `algorithm.tra_loss_alpha` | `1.0` | Loss multiplier |

![TRA training dynamics: reversal strengths n=1 and n=0.1, including KL, response length, Avg@16, and Pass@16.](pictures/tra_training_dynamics.svg)

The paper studies both $n=1$ and $n=0.1$; shipped TRA profiles default to `1.0`. Use `tra_ratio_power: 0.1` for weaker reversal.

**TRA's reasoning length expands very rapidly. In practice, training can be limited to just 30 optimization steps by setting `controller.max_steps: 30`.** Excessive reasoning can exhaust the generation budget and truncate answers, so compare checkpoints using accuracy, response length, and truncation rate together.

## Installation

Use a **Linux NVIDIA GPU environment**, Python **3.11**, and `tmux`. Each Actor or Learner worker holds a full model replica on one GPU; the supplied configurations use data parallelism with `tensor_parallel_size: 1`.

```bash
git clone https://github.com/qiangqiang-he/thinking-switches.git
cd thinking-switches
bash scripts/setup_env.sh
source .venv/bin/activate
```

The setup script installs the pinned stack in [requirements.txt](requirements.txt), including PyTorch `2.10.0+cu129`, vLLM `0.19.1`, Transformers `5.9.0`, and PEFT `0.21.0`. Use a driver compatible with the CUDA 12.9 wheels. A Conda specification is also provided in [environment.yaml](environment.yaml).

Prepare the base model and datasets locally before running. Set paths in YAML; `THINKING_SWITCHES_MODEL_PATH` can override the base model path for training or evaluation. `THINKING_SWITCHES_PYTHON` selects an existing Python interpreter instead of the repository's `.venv/bin/python`.

## Data

The repository includes only [data/sample.json](data/sample.json), with **five synthetic examples** illustrating the schema. Experimental datasets are obtained separately. The paper trains on the mathematical subset of OpenThoughts-114k.

Training data is a JSON array or JSONL file with records such as:

```json
{
  "question": "What is 2 + 3?",
  "solution": "Adding 2 and 3 gives 5. The answer is \\boxed{5}.",
  "answer": "5"
}
```

Evaluation requires `question` and `answer`; `solution` is used for solution-based training privilege. Paths in YAML are relative to the repository root unless absolute. The `extends` path is relative to its own YAML file.

## Training

### GPU profiles

With LoRA, **Qwen3-1.7B and Qwen3-4B can be trained effectively on two NVIDIA RTX 4090 GPUs**, and **Qwen3-8B can be trained effectively on two NVIDIA RTX 5090 GPUs**. Use a 2-GPU profile and set `run.policy.model_name_or_path` to the desired model.

Both algorithms have 2-, 4-, and 8-GPU configurations, inheriting shared settings from [configs/base.yaml](configs/base.yaml).

| GPUs | Example model | Asynchronous | Colocated |
| --- | --- | --- | --- |
| 2 | Qwen3-1.7B | [TRA](configs/tra/2gpu_async.yaml) / [FKL](configs/fkl/2gpu_async.yaml) | [TRA](configs/tra/2gpu_colocated.yaml) / [FKL](configs/fkl/2gpu_colocated.yaml) |
| 4 | Qwen3-4B | [TRA](configs/tra/4gpu_async.yaml) / [FKL](configs/fkl/4gpu_async.yaml) | [TRA](configs/tra/4gpu_colocated.yaml) / [FKL](configs/fkl/4gpu_colocated.yaml) |
| 8 | Qwen3-8B | [TRA](configs/tra/8gpu_async.yaml) / [FKL](configs/fkl/8gpu_async.yaml) | [TRA](configs/tra/8gpu_colocated.yaml) / [FKL](configs/fkl/8gpu_colocated.yaml) |

- **Asynchronous:** separate Actor and Learner GPUs, with **four global batches in flight**. Half the GPUs serve Actors and half serve Learners. This separates their GPU memory use for deployments with less memory per GPU.
- **Colocated:** Actors and Learners share all configured GPUs and run in alternating phases, with **one global batch in flight**: rollout → optimization → adapter publication and loading. This mode targets GPUs with more memory; 8-GPU profiles target 80 GB per GPU.

Model paths and memory budgets are deployment settings. Adjust them for your hardware, particularly when using long contexts. vLLM uses **CUDA Graph** throughout; keep `enforce_eager: false`.

### Configure and launch

Create `configs/my_train.yaml`, adapting the paths and GPU profile:

```yaml
extends: tra/2gpu_colocated.yaml
run:
  name: tra_example
  policy:
    model_name_or_path: /path/to/base_model
controller:
  max_steps: 30
  data:
    train:
      name: train
      path: data/train.json
    eval:
      - name: aime24
        path: data/aime24.json
actor:
  evaluation:
    rollouts_per_prompt: 16
algorithm:
  privilege: solution
  tra_ratio_power: 0.1
```

```bash
bash scripts/start_train.sh configs/my_train.yaml
```

To run FKL, inherit the corresponding `fkl/` profile and omit the TRA-specific setting. The shipped configurations can also be launched directly after editing their model and data paths:

```bash
bash scripts/start_train.sh configs/tra/8gpu_colocated.yaml
bash scripts/start_train.sh configs/fkl/2gpu_async.yaml
```

Launchers use a detached **tmux** session by default and print the session name and log path. For foreground execution:

```bash
bash scripts/start_train.sh --no-tmux configs/my_train.yaml
```

### Five privileged contexts

Set `algorithm.privilege` to any of the following for **either TRA or FKL**. Both require `algorithm.privileged: true`.

| Value | Teacher's extra context |
| --- | --- |
| `solution` | The current problem's reference solution |
| `mismatched_solution` | A question–solution pair sampled from a different training problem |
| `answer` | The current problem's reference answer |
| `matched_answer` | The final answer extracted from the current student response |
| `mismatched_answer` | An answer selected to differ from the current student response's answer |

Solution contexts are supplied as a question–solution conversation example followed by the target question. Answer contexts are appended to the question prompt. The student always generates from the question alone. `matched_answer` falls back to the reference answer if extraction fails; `mismatched_answer` uses a conflicting answer from another response to the same question, with an answer-perturbation fallback when needed.

![Answer-only privilege: matching and mismatching the student's answer can reverse the direction of thinking control.](pictures/answer_consistency.svg)

Matching refers to the **student's generated answer**, independently of its correctness. In the paper's answer-only experiments, moving away from a matched-answer teacher increases thinking, while moving away from a mismatched-answer teacher reduces it.

Token-level analysis distinguishes two mechanisms. Privileged solutions suppress reasoning-control expressions such as “wait” and “check”; TRA counteracts these shortcuts and encourages more extensive reasoning. Privileged answers act more strongly on termination: matched answers increase EOS likelihood, while mismatched answers decrease it. Reversing these signals changes when students stop, which helps explain why similar increases in response length need not yield similar reasoning improvements.

### Shared defaults and checkpoints

| Setting | Training | Evaluation |
| --- | --- | --- |
| Maximum generated response | 8,192 tokens | 32,768 tokens |
| Temperature / top-p | `1.0` / `1.0` | `0.6` / `0.95` |
| Responses per question | 8 | 8 by default; use 16 for Avg@16 |
| Explicit thinking mode | Disabled | Disabled |

Training defaults to **32 questions × 8 responses = 256 rollouts per global batch**, BF16, learning rate `5e-6`, and LoRA **rank 64 / alpha 128**. The shared configuration sets a limit of 100 optimization steps; the practical TRA example above overrides it to **30 steps**. Base-model parameters stay frozen. The teacher remains fixed throughout training. Training-time evaluation runs before training and every 10 steps by default.

The training prompt budget is 8,192 tokens, including privileged context for the teacher; Learner sequence length is 16,384. Actor context length is 40,960 to accommodate the evaluation prompt plus a 32,768-token response. These response limits exclude prompt tokens.

Training outputs are under `outputs/<run.name>/`. Published adapters are stored at:

```text
outputs/<run.name>/tmp/_tmp_lora/step_<N>/adapter_lora/
```

Relaunching a compatible configuration with the same run name and output root resumes the latest completed checkpoint, including optimizer state. For a new experiment, choose a new run name. The default checkpoint retention is two; increase `learner.checkpoint.max_keep` if you need more adapters for later comparison. Optional SwanLab logging is controlled by `run.swanlab`; supply credentials through the environment.

## Offline evaluation

Use [configs/eval.yaml](configs/eval.yaml) to evaluate a **local base model**, optionally with a **local LoRA adapter**. Evaluation workers use offline mode and load model files from disk.

Create `configs/my_eval.yaml`:

```yaml
extends: eval.yaml
run:
  output_dir: outputs/eval_tra
model:
  base_model_path: /path/to/base_model
  lora_path: /path/to/adapter_lora  # null for the base model
datasets:
  - name: aime24
    path: data/aime24.json
    k: 16
    max_examples: null
engine:
  gpu_ids: [0, 1]
```

```bash
bash scripts/start_eval.sh configs/my_eval.yaml
```

`k` is the number of responses generated for **each question**. Multiple dataset entries may use different `k` values. Each generation call contains at most **64 rollouts**; larger `k` values and final partial batches are split automatically. Multiple GPU IDs create independent data-parallel evaluation replicas. `--no-tmux` is also supported.

Prompts contain only the question. Reference answers are used for scoring. Default sampling and context settings are listed above; change them under `generation`, `prompt`, and `engine` in the evaluation YAML.

The output directory contains:

| File | Contents |
| --- | --- |
| `config.json` | Resolved evaluation configuration |
| `<dataset_name>.jsonl` | Each response, correctness, response length, and truncation flag |
| `summary.json` | Per-dataset metrics and counts |

`avg_at_k` is the mean correct-response fraction per question. `pass_at_k` is the fraction of questions with at least one correct response among the `k` samples. Summaries also report `avg_response_length` and `truncation_rate`. Accuracy and truncation rates are stored as fractions. Use a fresh `run.output_dir` for each evaluation.

## Code structure

```text
algorithm_plugins/   TRA, FKL, and privileged-context construction
engine/              Controller, Actor, Learner, and offline Evaluator
utils/               Configuration, losses, prompts, checkpoints, and scoring
configs/             Training profiles and offline evaluation configuration
scripts/             Environment setup and Bash launchers
data/                Five-record sample dataset
pictures/            Figures used in the documentation
```

The Controller schedules batches and adapter versions. Actors generate student trajectories with vLLM. Learners compute privileged-teacher distributions and optimize LoRA adapters with PyTorch.

## Authors and license

Paper authors: **QiangQiang He**, **Jin Li**, **Mingxuan Du**, and **Benfeng Xu**. QiangQiang He and Jin Li contributed equally.

Code author and maintainer: **QiangQiang He** · [qqh@smail.nju.edu.cn](mailto:qqh@smail.nju.edu.cn).

The training runtime is adapted from FrugalOPL. Code is released under the [Apache License 2.0](LICENSE); see [AUTHORS](AUTHORS) and [NOTICE](NOTICE).
