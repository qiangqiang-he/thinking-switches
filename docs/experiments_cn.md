# 实验运行指南

[English](experiments.md)

本文说明 TRA 和 FKL 的数据准备、GPU 分配、训练与评估。所有命令均在 Linux GPU 机器的仓库根目录执行。训练**仅支持 LoRA**，基础模型和特权 Teacher 始终冻结。

## 1. 准备环境和模型

```bash
git clone https://github.com/qiangqiang-he/thinking-switches.git
cd thinking-switches
bash scripts/setup_env.sh
source .venv/bin/activate
```

使用 Python 3.11、`tmux`，以及兼容 [requirements.txt](../requirements.txt) 所锁定 CUDA 12.9 软件包的 NVIDIA 驱动。启动脚本优先使用 `.venv/bin/python`；复用已有环境时，将 `THINKING_SWITCHES_PYTHON` 设为解释器的绝对路径。

训练前下载完整模型目录，包含 tokenizer 和 chat template。模型可选 [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B)、[Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) 或 [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B)。例如：

```bash
hf download Qwen/Qwen3-1.7B --local-dir models/Qwen3-1.7B
```

将 `run.policy.model_name_or_path` 指向这个本地目录；评估中的 `model.base_model_path` 指向同一目录。模型和数据均在实际运行机器上下载，推理阶段离线运行。

## 2. 下载与整理数据

| 用途 | 下载来源 | 转换方式 |
| --- | --- | --- |
| 训练：OpenThoughts Math 30K | [siyanzhao/Openthoughts_math_30k_opsd](https://huggingface.co/datasets/siyanzhao/Openthoughts_math_30k_opsd) | `problem` → `question`；保留 `solution`；优先从 `solution` 提取最终答案，提取失败时使用 `Answer` |
| 评估：AIME24 | [project-numina/aimo-validation-aime](https://huggingface.co/datasets/project-numina/aimo-validation-aime)，原名 `AI-MO/aimo-validation-aime` | 仅取 2024 年 AIME I 和 II；`problem` → `question`，`answer` → `answer` |
| 可选评估：MATH-500 | [HuggingFaceH4/MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) 的 `test` split | `problem` → `question`，`answer` → `answer` |

加载器接受 UTF-8 编码的 `.json` 数组，或每行一条记录的 `.jsonl` 文件。字段名区分大小写，必须事先转换成以下名称：

| 字段 | 何时必须提供 | 内容 |
| --- | --- | --- |
| `question` | 所有训练集与评估集 | 非空的问题字符串 |
| `answer` | 所有训练集与评估集 | 非空的最终参考答案；建议使用字符串，数值 `0` 也是合法答案 |
| `solution` | 使用 `solution` 或 `mismatched_solution` 特权训练时 | 非空的参考解答字符串；不匹配解答候选池中的每条数据都需要提供 |

```json
[
  {
    "question": "What is 2 + 3?",
    "answer": "5",
    "solution": "Adding 2 and 3 gives \\boxed{5}."
  }
]
```

`answer` 只放最终数值或数学表达式，不放完整推理。评估数据只需 `question` 和 `answer`。问题保留为普通文本，由代码构建 chat prompt。[data/sample.json](../data/sample.json) 中的五条数据只用于展示格式，不是正式训练集。

下面的转换命令会下载[固定版本](https://huggingface.co/datasets/siyanzhao/Openthoughts_math_30k_opsd/commit/1f33e9dc2e8a1c639ca74f8024ad4a9f1f5eae62)的训练集并整理 AIME24。`datasets` 仅在这一步数据准备时需要。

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

本次双卡 4090 实跑使用的本地转换文件原有 29,434 条记录，剔除七条答案为空的数据后，实际训练池为 29,427 条。启动前核对转换条数和缺失字段。使用 `solution` 特权时，读取参考 `solution`，不要替换成 `COT_Reason`。下载的数据不提交到仓库。

## 3. 选择双卡、四卡或八卡配置

**单卡显存充裕时选共置（共卡）模式；显存较小时选异步模式，将 Actor 和 Learner 分配到不同 GPU。** [TRA](../configs/tra) 和 [FKL](../configs/fkl) 都提供以下配置，将 `<algo>` 替换为 `tra` 或 `fkl` 即可。

| GPU 数量 | 共置配置及卡位 | 异步配置及卡位 |
| --- | --- | --- |
| 2 | `configs/<algo>/2gpu_colocated.yaml`：Actor、Learner 均为 `[0,1]` | `configs/<algo>/2gpu_async.yaml`：Actor `[0]`，Learner `[1]` |
| 4 | `configs/<algo>/4gpu_colocated.yaml`：两者均为 `[0,1,2,3]` | `configs/<algo>/4gpu_async.yaml`：Actor `[0,1]`，Learner `[2,3]` |
| 8 | `configs/<algo>/8gpu_colocated.yaml`：两者均为 `[0,1,2,3,4,5,6,7]` | `configs/<algo>/8gpu_async.yaml`：Actor `[0,1,2,3]`，Learner `[4,5,6,7]` |

共置模式每次生成**一个全局 batch**，Actor 释放显存后由 Learner 优化，再发布并加载新 LoRA，随后开始下一批，对应 `controller.max_inflight_batches: 1`。异步模式使用互不重叠的卡位，每轮生成**四个全局 batch**，对应 `max_inflight_batches: 4`，部分轨迹因此会使用较早的 adapter 版本。不要脱离卡位分配单独修改这个值。

默认全局 batch 是 **32 道题 × 每题 8 条回复 = 256 条轨迹**，在 Actor GPU 之间分配，不是每卡 32 道题。每个 Actor 持有完整模型副本（`tensor_parallel_size: 1`），增加 GPU 数量不会将单个模型切片。配置中的模型名只是示例，应根据实际模型另行设置路径。八张 80-GB GPU 通常选共置配置，具体模型及上下文预算仍需在目标设备核对。

### 本次双卡 RTX 4090（每卡 24 GB）的实跑设置

三个模型均以共置模式完成了 30 步训练，LoRA rank 为 64、alpha 为 128。在双卡配置上覆盖以下参数：

| 模型 | Actor `gpu_memory_utilization` | Actor `max_num_seqs` / `max_num_batched_tokens` | `cudagraph_capture_sizes` | Learner `activation_offload` / `optimizer_state_offload` |
| --- | --- | --- | --- | --- |
| Qwen3-1.7B | `0.75` | `16` / `4096` | `[1,2,4,8,16]` | `false` / `false` |
| Qwen3-4B | `0.75` | `16` / `4096` | `[1,2,4,8,16]` | `false` / `false` |
| Qwen3-8B | `0.85` | `4` / `1024` | `[1,2,4]` | `true` / `true` |

这些纯训练阶段将 Actor 的 `max_model_len` 设为 `16384`，并按下文关闭训练期间的评估。8B 将保存的激活和优化器状态卸载到主机内存，需要为 CPU 内存预留足够空间。所有配置均保留 CUDA Graph。上述参数来自实跑，不代表所有环境都具有相同的显存占用。

## 4. 启动 30 步训练

新建 `configs/tra/run_2gpu.yaml`，内容如下。除绝对路径外，模型和数据路径均相对于仓库根目录；`extends` 路径则相对于 YAML 所在目录。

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

四卡或八卡时改为继承对应配置。使用 FKL 时，将文件放到 `configs/fkl/`，继承 FKL 配置，并去掉两个 `tra_*` 参数。两种算法均支持 `algorithm.privilege: solution | mismatched_solution | answer | matched_answer | mismatched_answer`。答案类特权不需要额外数据字段，匹配关系由代码根据学生生成的答案计算；`mismatched_solution` 的参考池至少需要两道不同的问题。

**TRA 的指数 n 对应 `tra_ratio_power`，与采样数量 `algorithm.training_sampling.n` 是两个参数。** 本例指数为 `0.1`、损失系数为 `0.5`，每题采样 8 条回复。LoRA 的 `alpha: 128` 也与 `tra_loss_alpha: 0.5` 分开设置。

## 5. 只评估 step 30

等待 `outputs/tra_qwen3_1p7b_solution_n01_a05_30steps/run_complete.json` 确认完成 30 步，并等待训练释放 GPU。上述训练配置关闭了基线和中间评估，离线评估需要另行启动。

新建 `configs/eval_step30.yaml`：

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

AIME24 设置 `k: 16` 后共生成 **30 × 16 = 480 条回复**。继承的评估设置为：回复上限 32,768 tokens、temperature `0.6`、top-p `0.95`、上下文长度 40,960 tokens，以及 non-thinking 模式。`engine.gpu_ids` 指定独立推理副本，评估时使用可用的全部 GPU。每个 worker 单次调用最多 64 条 rollout，最后不足 64 条时按实际数量处理；整次调用结束后才写出结果，因此 JSONL 暂未新增记录不等于 worker 停滞。

本次双卡 4090 的 4B 完整评估设置为 `gpu_memory_utilization: 0.95`、`max_num_seqs: 4`、`max_num_batched_tokens: 1024`。8B 评估分别使用 `0.97`、`1`、`1024`，capture sizes 为 `[1]`，但因耗时过长取消，没有完整评估耗时。32K 长上下文评估需要独立于 8K 训练设置显存预算。每次评估使用新的 `run.output_dir`，评估器不支持从已写入的部分结果续跑。汇总指标在该目录的 `summary.json`，逐回复结果在 `AIME24.jsonl`。

## 6. 训练注意事项与实测耗时

- **保持 LoRA 开启，保持 `enforce_eager: false`。** 显存紧张时调整 Actor 并发数、prefill tokens、显存比例、卡位分配或 Learner 的两个 offload 开关，并让 capture sizes 不超过配置的并发上限。不要切换全参数微调或 Eager 模式。
- **长度预算保持一致。** 训练默认最大回复长度为 8,192 tokens，修改时同时调整 `controller.data.max_response_length` 和 `algorithm.training_sampling.max_tokens`。Learner 的 `max_sequence_length` 和 Actor 的 `max_model_len` 要容纳 prompt 加回复，特权上下文也占用 prompt 预算。
- **TRA 会快速增加回复长度，建议先训练 30 步。** 准确率之外，同时观察回复长度与截断率。本例保持 `algorithm.enable_thinking: false` 和评估 `prompt.enable_thinking: false`。
- **显式设置评估频率。** [base.yaml](../configs/base.yaml) 默认训练 100 步，并在训练前及每十步评估。只评估最终检查点时，使用前文的三个设置：`eval_interval: 0`、`actor.evaluation.enabled: false`、`before_training: false`。
- **新实验使用新的 `run.name`。** 同名任务重新启动时会自动恢复最新兼容的 adapter 与优化器检查点。续训时保持基础模型、数据、优化器和算法设置一致。默认保留最新两个检查点；step 30 的 adapter 位于 `outputs/<run.name>/tmp/_tmp_lora/step_30/adapter_lora/`。
- **使用启动脚本创建的 tmux 会话。** 脚本会输出会话名、日志及退出状态文件路径。训练日志在 `outputs/.logs/`，`training_summary.json` 和 `run_complete.json` 在对应 run 目录。按脚本打印的命令进入会话，使用 `Ctrl-b` 再按 `d` 退出查看而不终止任务。

**评估非常费时间：32K 长回复配合每题多次采样，可能远超过整个 30 步训练的耗时，应单独安排评估预算。** 下表为本次双卡 RTX 4090 的实际墙钟时间，不是吞吐推算：

| 模型 | 30 步训练 | step 30 的 AIME24 评估，k=16 | 评估 / 训练 |
| --- | --- | --- | --- |
| Qwen3-1.7B | 约 **3 小时 05 分** | 约 **6 小时 51 分** | **2.2 倍** |
| Qwen3-4B | 约 **6 小时 27 分** | 约 **9 小时 34 分** | **1.5 倍** |
| Qwen3-8B | 约 **14 小时 53 分** | 运行约 **4 小时 56 分**后取消，未完成 | 无完整统计 |

三个模型均使用 TRA `solution`、指数 `0.1`、损失系数 `0.5`、LoRA rank 64 / alpha 128、每 batch 32 题 × 每题 8 条回复、8,192-token 训练回复上限，关闭 SwanLab 和中间评估。耗时不包含下载及等待前序任务的排队时间。8B 训练耗时包含显存调优和断点重启，其最后连续完成的 **25 步耗时约 12 小时 25 分**，因此本表不是一次全新启动 30 步的标准速度对比。完整评估均使用双卡、32,768-token 回复上限和每题 16 次采样，实测分别为训练时间的约 2.2 倍和 1.5 倍；8B 没有完整评估耗时。不要按训练单步时间估算评估时间，只评估确实需要的检查点。
