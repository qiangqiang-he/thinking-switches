# Running experiments

[中文版](experiments_cn.md)

This guide covers data preparation, GPU placement, training, and evaluation for TRA and FKL. Run the commands from the repository root on a Linux GPU machine. Training uses **LoRA only**; the base model and privileged Teacher remain frozen.

## 1. Prepare the environment and model

```bash
git clone https://github.com/qiangqiang-he/thinking-switches.git
cd thinking-switches
bash scripts/setup_env.sh
source .venv/bin/activate
```

Use Python 3.11, `tmux`, and an NVIDIA driver compatible with the CUDA 12.9 packages pinned in [requirements.txt](../requirements.txt). The launchers prefer `.venv/bin/python`; set `THINKING_SWITCHES_PYTHON` to an absolute interpreter path to use an existing environment.

Download a complete model directory, including its tokenizer and chat template, before training. Use [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B), [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B), or [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B). For example:

```bash
hf download Qwen/Qwen3-1.7B --local-dir models/Qwen3-1.7B
```

Set `run.policy.model_name_or_path` to this local directory. Evaluation uses the same directory through `model.base_model_path`. Download models and datasets on the execution machine; inference runs offline.

## 2. Download and format the data

| Use | Download | Conversion |
| --- | --- | --- |
| Training: OpenThoughts Math 30K | [siyanzhao/Openthoughts_math_30k_opsd](https://huggingface.co/datasets/siyanzhao/Openthoughts_math_30k_opsd) | `problem` → `question`; retain `solution`; extract the final answer from `solution`, falling back to `Answer` |
| Evaluation: AIME24 | [project-numina/aimo-validation-aime](https://huggingface.co/datasets/project-numina/aimo-validation-aime), formerly `AI-MO/aimo-validation-aime` | Select the 2024 AIME I and II questions; `problem` → `question`, `answer` → `answer` |
| Optional evaluation: MATH-500 | [HuggingFaceH4/MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500), `test` split | `problem` → `question`, `answer` → `answer` |

The loader accepts a UTF-8 `.json` array or `.jsonl` with one record per line. Fields are case-sensitive and must already have the following names:

| Field | Required for | Content |
| --- | --- | --- |
| `question` | All training and evaluation data | A non-empty question string |
| `answer` | All training and evaluation data | A non-empty final reference answer; strings are recommended, and numeric `0` is valid |
| `solution` | Training with `solution` or `mismatched_solution` privilege | A non-empty reference solution string; every candidate in a mismatched-solution pool needs it |

```json
[
  {
    "question": "What is 2 + 3?",
    "answer": "5",
    "solution": "Adding 2 and 3 gives \\boxed{5}."
  }
]
```

`answer` contains the final value or mathematical expression, not the full reasoning trace. Evaluation needs only `question` and `answer`. Keep questions as plain text; the code builds chat prompts. The five records in [data/sample.json](../data/sample.json) illustrate the format and are not a training benchmark.

The following conversion downloads the training split at a fixed [revision](https://huggingface.co/datasets/siyanzhao/Openthoughts_math_30k_opsd/commit/1f33e9dc2e8a1c639ca74f8024ad4a9f1f5eae62) and prepares AIME24. `datasets` is only needed for this preparation step.

```bash
python -m pip install datasets
python - <<'PY'
import json
from pathlib import Path
from datasets import load_dataset
from utils.answer_verifier import extract_final_answer

out = Path("data")
out.mkdir(exist_ok=True)
source = load_dataset(
    "siyanzhao/Openthoughts_math_30k_opsd", split="train",
    revision="1f33e9dc2e8a1c639ca74f8024ad4a9f1f5eae62",
)
train = []
for row in source:
    question = (row.get("problem") or "").strip()
    solution = (row.get("solution") or "").strip()
    answer, valid = extract_final_answer(solution)
    if not valid:
        answer = str(row.get("Answer") or "").strip()
    if question and solution and answer:
        train.append(dict(question=question, answer=answer, solution=solution))
(out / "openthoughts_math30k.json").write_text(
    json.dumps(train, ensure_ascii=False, indent=2), encoding="utf-8"
)

source = load_dataset("project-numina/aimo-validation-aime", split="train")
aime = [dict(question=row["problem"].strip(), answer=str(row["answer"]).strip())
        for row in source if "/2024_AIME_" in row["url"]]
assert len(aime) == 30 and len({row["question"] for row in aime}) == 30
(out / "AIME-2024.json").write_text(
    json.dumps(aime, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(f"Training: {len(train)} records; AIME24: {len(aime)} questions")
PY
```

The completed two-4090 runs used 29,427 valid records from a 29,434-record local conversion; seven records with empty answers were excluded. Inspect the conversion count and missing fields before launching. For `solution` privilege use the reference `solution`, rather than substituting `COT_Reason`. Keep downloaded data outside version control.

## 3. Choose a 2-, 4-, or 8-GPU profile

**Use colocated mode when per-GPU memory is sufficient; use async mode when separating Actor and Learner helps with a smaller memory budget.** Both [TRA](../configs/tra) and [FKL](../configs/fkl) provide the profiles below. Replace `<algo>` with `tra` or `fkl`.

| GPUs | Colocated profile and placement | Async profile and placement |
| --- | --- | --- |
| 2 | `configs/<algo>/2gpu_colocated.yaml`: Actor and Learner both `[0,1]` | `configs/<algo>/2gpu_async.yaml`: Actor `[0]`, Learner `[1]` |
| 4 | `configs/<algo>/4gpu_colocated.yaml`: both `[0,1,2,3]` | `configs/<algo>/4gpu_async.yaml`: Actor `[0,1]`, Learner `[2,3]` |
| 8 | `configs/<algo>/8gpu_colocated.yaml`: both `[0,1,2,3,4,5,6,7]` | `configs/<algo>/8gpu_async.yaml`: Actor `[0,1,2,3]`, Learner `[4,5,6,7]` |

Colocated mode generates **one global batch**, releases Actor memory, optimizes that batch, and publishes/loads the new LoRA before the next rollout. It requires `controller.max_inflight_batches: 1`. Async mode uses disjoint GPU sets and generates a wave of **four global batches**, with `max_inflight_batches: 4`; some trajectories therefore use older adapter versions. Do not change this value independently of placement.

The default global batch is **32 questions × 8 responses = 256 trajectories**, divided across Actor GPUs. It is not 32 questions per GPU. Each Actor holds a full model replica (`tensor_parallel_size: 1`); adding GPUs does not shard a model that cannot fit on one card. The model names in the profiles are examples: set the actual model path independently of GPU count. Eight 80-GB GPUs normally use the colocated profile; verify the chosen model and context budget on the target hardware.

### Settings used on two RTX 4090 GPUs (24 GB each)

All three models completed 30 training steps in colocated mode with LoRA rank 64 / alpha 128. Apply these overrides to the two-GPU profile:

| Model | Actor `gpu_memory_utilization` | Actor `max_num_seqs` / `max_num_batched_tokens` | `cudagraph_capture_sizes` | Learner `activation_offload` / `optimizer_state_offload` |
| --- | --- | --- | --- | --- |
| Qwen3-1.7B | `0.75` | `16` / `4096` | `[1,2,4,8,16]` | `false` / `false` |
| Qwen3-4B | `0.75` | `16` / `4096` | `[1,2,4,8,16]` | `false` / `false` |
| Qwen3-8B | `0.85` | `4` / `1024` | `[1,2,4]` | `true` / `true` |

For these training-only phases, set Actor `max_model_len: 16384` and disable in-training evaluation as below. The 8B settings use host RAM for saved activations and optimizer state; provision sufficient CPU memory. CUDA Graph stays enabled in every case. These are measured configurations, not universal memory guarantees.

## 4. Start a 30-step run

Create `configs/tra/run_2gpu.yaml` with the following content. Paths are relative to the repository root unless absolute. `extends` paths are relative to the YAML file itself.

```yaml
extends: 2gpu_colocated.yaml
eval_interval: 0
run:
  name: tra_qwen3_1p7b_solution_n01_a05_30steps
  policy:
    model_name_or_path: models/Qwen3-1.7B
  swanlab:
    enabled: false
controller:
  max_steps: 30
  data:
    train:
      name: openthoughts_math30k
      path: data/openthoughts_math30k.json
    eval:
    - name: AIME24
      path: data/AIME-2024.json
actor:
  engine:
    max_model_len: 16384
  evaluation:
    enabled: false
    before_training: false
algorithm:
  privilege: solution
  tra_ratio_power: 0.1
  tra_loss_alpha: 0.5
```

```bash
bash scripts/start_train.sh configs/tra/run_2gpu.yaml
```

For 4 or 8 GPUs, inherit the matching profile instead. For FKL, place the file under `configs/fkl/`, inherit an FKL profile, and omit the two `tra_*` parameters. Both algorithms accept `algorithm.privilege: solution | mismatched_solution | answer | matched_answer | mismatched_answer`. Answer privileges need no extra dataset fields; matching is computed against each student's generated answer. `mismatched_solution` needs at least two different questions in the reference pool.

**TRA's exponent `n` is `tra_ratio_power`; the sampling count `algorithm.training_sampling.n` is a different parameter.** This run uses exponent `0.1`, loss coefficient `0.5`, and eight sampled responses per question. LoRA's `alpha: 128` is separate from `tra_loss_alpha: 0.5`.

## 5. Evaluate only step 30

Wait for `outputs/tra_qwen3_1p7b_solution_n01_a05_30steps/run_complete.json` to confirm 30 completed steps and for training to release the GPUs. The training configuration above disables baseline and intermediate evaluation. Offline evaluation is a separate launch.

Create `configs/eval_step30.yaml`:

```yaml
extends: eval.yaml
run:
  output_dir: outputs/eval_qwen3_1p7b_step30_aime24
model:
  base_model_path: models/Qwen3-1.7B
  lora_path: outputs/tra_qwen3_1p7b_solution_n01_a05_30steps/tmp/_tmp_lora/step_30/adapter_lora
datasets:
- name: AIME24
  path: data/AIME-2024.json
  k: 16
engine:
  gpu_ids: [0, 1]
  gpu_memory_utilization: 0.85
  max_num_seqs: 4
  max_num_batched_tokens: 4096
  compilation_config:
    cudagraph_capture_sizes: [1, 2, 4]
```

```bash
bash scripts/start_eval.sh configs/eval_step30.yaml
```

`k: 16` produces **30 × 16 = 480 replies** on AIME24. The inherited evaluation settings are a 32,768-token response limit, temperature `0.6`, top-p `0.95`, a 40,960-token context, and non-thinking mode. `engine.gpu_ids` selects independent inference replicas; use all available GPUs for evaluation. Each worker receives at most 64 rollouts per call, including any smaller tail batch. Results appear after a whole call completes, so no new JSONL rows does not by itself indicate a stalled worker.

For the completed 4B evaluation on two 4090s, use `gpu_memory_utilization: 0.95`, `max_num_seqs: 4`, and `max_num_batched_tokens: 1024`. The 8B evaluation used `0.97`, `1`, and `1024`, with capture sizes `[1]`; it was cancelled because it was too slow and has no complete evaluation timing. Long-context evaluation requires a separate memory budget from 8K training. Use a fresh `run.output_dir` for each evaluation; the evaluator does not resume partially written output. Read metrics from `summary.json` and per-response results from `AIME24.jsonl` in that directory.

## 6. Training notes and measured time

- **Keep LoRA enabled and `enforce_eager: false`.** On memory pressure, adjust Actor concurrency, prefill tokens, GPU memory utilization, placement, or the two Learner offload flags. Keep capture sizes within the configured concurrency. Do not switch to full fine-tuning or Eager mode.
- **Keep token budgets consistent.** Training defaults to 8,192 response tokens. If changing it, update both `controller.data.max_response_length` and `algorithm.training_sampling.max_tokens`. Learner `max_sequence_length` and Actor `max_model_len` must cover the prompt plus response. Privileged context also consumes prompt space.
- **TRA can lengthen responses rapidly; start with 30 steps.** Watch response length and truncation alongside accuracy. Keep `algorithm.enable_thinking: false` and evaluation `prompt.enable_thinking: false` for the non-thinking setting used here.
- **Set evaluation frequency explicitly.** [base.yaml](../configs/base.yaml) otherwise evaluates before training and every ten steps, and uses 100 training steps. For final-checkpoint-only evaluation use all three settings shown above: `eval_interval: 0`, `actor.evaluation.enabled: false`, and `before_training: false`.
- **Use a unique `run.name` for a new experiment.** Relaunching the same run automatically restores its latest compatible adapter and optimizer checkpoint. Keep the base model, data, optimizer, and algorithm settings consistent when resuming. The default retains the latest two checkpoints; step-30 adapters are under `outputs/<run.name>/tmp/_tmp_lora/step_30/adapter_lora/`.
- **Use the launchers' tmux sessions.** They print the session, log, and exit-status paths. Training logs are under `outputs/.logs/`; `training_summary.json` and `run_complete.json` are under the run directory. Attach with the printed command and detach with `Ctrl-b`, then `d`.

**Budget for expensive evaluation: with 32K responses and multiple samples per question, it can take much longer than the entire 30-step training run.** The following wall-clock measurements are from this two-RTX-4090 experiment, not projected throughput:

| Model | 30-step training | Step-30 AIME24 evaluation, k=16 | Evaluation / training |
| --- | --- | --- | --- |
| Qwen3-1.7B | About **3 h 05 min** | About **6 h 51 min** | **2.2×** |
| Qwen3-4B | About **6 h 27 min** | About **9 h 34 min** | **1.5×** |
| Qwen3-8B | About **14 h 53 min** | Cancelled after about **4 h 56 min**; incomplete | Not available |

All three used TRA `solution`, exponent `0.1`, loss coefficient `0.5`, LoRA rank 64 / alpha 128, 32 questions × 8 responses per batch, an 8,192-token training response limit, and no SwanLab or intermediate evaluation. Timings exclude downloads and time queued behind another run. The 8B training duration includes memory tuning and checkpoint restarts; its final uninterrupted **25 steps took about 12 h 25 min**, so the table is not a clean 30-step speed benchmark. Completed evaluations used both GPUs, 32,768 response tokens, and 16 samples per question. Their actual durations were approximately 2.2× and 1.5× their training durations; no complete 8B evaluation duration is claimed. Schedule evaluation separately instead of multiplying the training step time, and evaluate only the checkpoints needed.
