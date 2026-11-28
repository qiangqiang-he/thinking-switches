# Thinking Switches

**Privileged Teachers Were Never About Teaching Knowledge: They Were Thinking Switches All Along**

**特权教师从来不是在传授知识：它们一直都是思考开关**

QiangQiang He\*、Jin Li\*、Mingxuan Du、Benfeng Xu

\* 同等贡献。

[English](README.md) | **简体中文**

本项目是 **Teacher Reversal Alignment（TRA，教师反向对齐）** 的官方实现，同时提供特权 **Forward KL（FKL，前向 KL）** 作为对齐基线，支持 LoRA 训练与离线评测。

**本项目默认且仅支持 LoRA 训练，冻结基础模型参数，只更新 adapter；不支持全参数微调。**

![特权教师调节推理行为：靠近拥有解答的教师减少思考，远离教师增加思考。](pictures/thinking_switches.svg)

## 为什么是“思考开关”？

On-Policy Self-Distillation（OPSD）通常被理解为：教师看到额外解答，再把知识传给只看到题目的学生。教师与学生共享同一个基础模型，上下文的差异使二者在学生生成的轨迹上给出不同的下一 token 分布。本文的核心主张是：在这一设置下，**特权教师发挥着“思考开关”的作用，调节学生思考的程度**。

- **蒸馏目标的形式可能掩盖实际的优化方向。** 在我们的实验中，直接最小化前向 KL 会让学生更接近拥有解答的教师，却同时缩短推理、降低性能；裁剪 OPSD 则在提升性能的同时，增大学生与教师之间的 KL。梯度分析表明，裁剪改变了有效目标分布，因此不能简单地把性能收益解释为对原始教师模仿得更好。
- **反转对齐可以激活推理。** TRA 显式构造反向目标，提高学生相对教师更偏好的 token 的目标概率。在 Qwen3-1.7B、Qwen3-4B 和 Qwen3-8B 上，远离拥有解答的教师会增加推理长度并提升推理性能。这一干预直接验证了思考调节机制。
- **这一现象不依赖相关解答知识。** 从不相关训练题目采样的解答同样可以带来推理扩展和性能收益。相关与不相关解答引起的 token 似然变化方向也高度一致，尤其体现在探索、反思类表达上。这些观察将收益与推理行为的改变联系起来，而非目标题目解答知识的传递。
- **答案特权通过答案一致性调节思考。** 特权答案与学生生成的答案匹配时，远离教师会增加思考；不匹配时，远离教师则会减少思考。“匹配”与“正确”是不同概念。这解释了为何答案特权与解答特权可能产生不同效果。
- **思考更多并不总是更好。** 反转强度控制推理扩展的程度。过度扩展可能耗尽固定生成预算、截断最终答案，因此有效的思考调节需要同时考虑推理性能与回复长度。

论文中的学生和教师均使用 **non-thinking 模式**。更长的推理通过训练产生，实验全程没有开启模型显式的 thinking 模式。

### AIME24 实验结果

![Qwen3-1.7B、Qwen3-4B 和 Qwen3-8B 在 AIME24 上的 Avg@16 与平均回复长度。](pictures/aime24_results.svg)

在 AIME24 上，TRA 在 Qwen3-1.7B、Qwen3-4B 和 Qwen3-8B 上的 Avg@16 分别达到 **39.6%、65.8% 和 73.3%**，较基础模型分别提升 **25.8、42.7 和 46.8 个百分点**。评测每题采样 16 个回复，**最大回复长度为 32,768 tokens**。如上图所示，推理性能提升的同时，推理长度也显著增长。

## 方法

对于学生生成的轨迹，记学生在第 $t$ 个位置的下一 token 分布为 $p_t$，拥有特权上下文的冻结教师分布为 $q_t$。TRA 构造停止梯度的反向目标：

$$
r_{t,n}(v) = \frac{p_t(v)\left(p_t(v)/q_t(v)\right)^n}{\sum_u p_t(u)\left(p_t(u)/q_t(u)\right)^n}.
$$

$$
\mathcal{L}_{\mathrm{TRA}} = \mathbb{E}\left[\frac{1}{T}\sum_{t=1}^{T}D_{\mathrm{KL}}\left(\mathrm{sg}(r_{t,n})\,\|\,p_t\right)\right].
$$

其中 $\mathrm{sg}$ 表示停止梯度。当 $n=1$ 时，目标分布正比于 $p_t^2/q_t$。FKL 则直接最小化 $D_{\mathrm{KL}}(\mathrm{sg}(q_t)\,\|\,p_t)$。两种算法都使用**带特权上下文的冻结基础模型作为教师**，只更新学生的 LoRA adapter。

实现中，学生与教师分布均在学生选出的 top-k 词表支持集上计算，默认 `algorithm.kl_top_k: 512`。TRA 在整个支持集上归一化反向目标，不进行额外的概率阈值筛选。主要参数如下：

| 配置项 | 默认值 | 含义 |
| --- | --- | --- |
| `algorithm.kl_top_k` | `512` | TRA 和 FKL 使用的学生词表支持集大小 |
| `algorithm.tra_ratio_power` | `1.0` | 反转强度 $n$ |
| `algorithm.tra_loss_alpha` | `1.0` | 损失系数 |

![反转强度 n=1 与 n=0.1 时 TRA 的训练动态，包括 KL、回复长度、Avg@16 和 Pass@16。](pictures/tra_training_dynamics.svg)

论文研究了 $n=1$ 和 $n=0.1$ 两种设置；仓库中的 TRA 配置默认使用 `1.0`。需要减弱反转强度时，可设为 `tra_ratio_power: 0.1`。

**TRA 的推理长度膨胀极快，实际训练可以只运行 30 个优化步，设置 `controller.max_steps: 30` 即可。** 过度推理可能耗尽生成预算、截断最终答案，因此比较检查点时应同时观察准确率、回复长度和截断率。

## 环境安装

使用 **Linux NVIDIA GPU 环境**，准备 Python **3.11** 和 `tmux`。每个 Actor 或 Learner worker 在单张 GPU 上持有完整模型副本；提供的配置采用数据并行，`tensor_parallel_size: 1`。

```bash
git clone https://github.com/qiangqiang-he/thinking-switches.git
cd thinking-switches
bash scripts/setup_env.sh
source .venv/bin/activate
```

安装脚本使用 [requirements.txt](requirements.txt) 中锁定的依赖，包括 PyTorch `2.10.0+cu129`、vLLM `0.19.1`、Transformers `5.9.0` 和 PEFT `0.21.0`。显卡驱动需兼容 CUDA 12.9 wheel。也可参考 [environment.yaml](environment.yaml) 中的 Conda 环境定义。

运行前在本地准备好基础模型和数据集，并在 YAML 中填写路径。`THINKING_SWITCHES_MODEL_PATH` 可覆盖训练或评测的基础模型路径；`THINKING_SWITCHES_PYTHON` 可指定已有 Python 解释器，替代仓库的 `.venv/bin/python`。

## 数据格式

仓库只提供 [data/sample.json](data/sample.json)，包含 **5 条人工构造的格式样例**。实验数据集需自行获取。论文使用 OpenThoughts-114k 的数学子集进行训练。

训练数据支持 JSON 数组或 JSONL，每条记录示例如下：

```json
{
  "question": "What is 2 + 3?",
  "solution": "Adding 2 and 3 gives 5. The answer is \\boxed{5}.",
  "answer": "5"
}
```

评测需要 `question` 和 `answer` 字段；基于解答的特权训练还会使用 `solution`。YAML 中的路径默认相对于仓库根目录，也可填写绝对路径。`extends` 的路径相对于当前 YAML 文件。

## 训练

### GPU 配置

采用 LoRA 时，**Qwen3-1.7B 和 Qwen3-4B 均可在双卡 NVIDIA RTX 4090 上有效训练**，**Qwen3-8B 可在双卡 NVIDIA RTX 5090 上有效训练**。选择双卡配置，并通过 `run.policy.model_name_or_path` 指定相应模型即可。

两种算法均提供双卡、四卡和八卡配置，共享设置继承自 [configs/base.yaml](configs/base.yaml)。

| GPU 数量 | 示例模型 | 异步模式 | 共卡模式 |
| --- | --- | --- | --- |
| 2 | Qwen3-1.7B | [TRA](configs/tra/2gpu_async.yaml) / [FKL](configs/fkl/2gpu_async.yaml) | [TRA](configs/tra/2gpu_colocated.yaml) / [FKL](configs/fkl/2gpu_colocated.yaml) |
| 4 | Qwen3-4B | [TRA](configs/tra/4gpu_async.yaml) / [FKL](configs/fkl/4gpu_async.yaml) | [TRA](configs/tra/4gpu_colocated.yaml) / [FKL](configs/fkl/4gpu_colocated.yaml) |
| 8 | Qwen3-8B | [TRA](configs/tra/8gpu_async.yaml) / [FKL](configs/fkl/8gpu_async.yaml) | [TRA](configs/tra/8gpu_colocated.yaml) / [FKL](configs/fkl/8gpu_colocated.yaml) |

- **异步模式：** Actor 与 Learner 使用不同 GPU，**最多 4 个全局 batch 在途**。一半 GPU 用于 Actor，另一半用于 Learner，分离二者的显存占用，面向单卡显存较小的部署。
- **共卡模式：** Actor 与 Learner 共用配置中的全部 GPU，分阶段执行，**仅 1 个全局 batch 在途**，按 rollout → 优化 → adapter 发布与加载的顺序推进。此模式面向显存较大的 GPU，八卡配置以每卡 80 GB 为目标。

模型路径与显存预算需要按实际机器调整，长上下文尤其需要核对显存。vLLM 全程使用 **CUDA Graph**，请保持 `enforce_eager: false`。

### 配置并启动

创建 `configs/my_train.yaml`，按实际路径和 GPU 规模调整：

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

运行 FKL 时，继承对应的 `fkl/` 配置，并去掉 TRA 专属参数。也可修改已有配置中的模型和数据路径后直接启动：

```bash
bash scripts/start_train.sh configs/tra/8gpu_colocated.yaml
bash scripts/start_train.sh configs/fkl/2gpu_async.yaml
```

启动脚本默认创建后台 **tmux** 会话，并打印会话名称和日志路径。如需前台运行：

```bash
bash scripts/start_train.sh --no-tmux configs/my_train.yaml
```

### 五种特权形式

**TRA 和 FKL 均支持**通过 `algorithm.privilege` 选择下列任意一种形式，并要求 `algorithm.privileged: true`。

| 配置值 | 教师获得的额外上下文 |
| --- | --- |
| `solution` | 当前题目的参考解答 |
| `mismatched_solution` | 从其他训练题目采样的题目与解答对 |
| `answer` | 当前题目的参考答案 |
| `matched_answer` | 从当前学生回复中提取的最终答案 |
| `mismatched_answer` | 选择一个与当前学生回复的答案不匹配的答案 |

解答通过题目与解答构成的对话示例提供，随后接目标题目；答案直接附加到题目 prompt 中。学生始终只根据题目生成回复。`matched_answer` 提取失败时回退到参考答案；`mismatched_answer` 优先使用同一道题其他回复中的冲突答案，必要时通过扰动答案构造。

![只提供答案时，特权答案与学生答案是否匹配，会改变思考调节的方向。](pictures/answer_consistency.svg)

这里的“匹配”针对**学生生成的答案**，与该答案本身是否正确无关。在论文的答案特权实验中，远离匹配答案的教师会增加思考，而远离不匹配答案的教师会减少思考。

Token 层面的分析进一步区分了两种机制：特权解答会抑制 “wait”“check” 等推理控制表达，TRA 通过抵消这类捷径来鼓励更充分的推理；特权答案则更明显地影响终止行为，匹配答案提高 EOS 的似然，不匹配答案降低 EOS 的似然。反转这些信号会改变学生何时停止生成，这也解释了为何相似的回复长度增长未必带来相似的推理收益。

### 共享默认值与检查点

| 设置 | 训练 | 评测 |
| --- | --- | --- |
| 最大生成回复长度 | 8,192 tokens | 32,768 tokens |
| Temperature / top-p | `1.0` / `1.0` | `0.6` / `0.95` |
| 每题回复数量 | 8 | 默认 8；Avg@16 使用 16 |
| 显式 thinking 模式 | 关闭 | 关闭 |

训练默认每个全局 batch 为 **32 道题 × 每题 8 个回复 = 256 条 rollout**，使用 BF16、`5e-6` 学习率及 **rank 64 / alpha 128** 的 LoRA。共享配置的优化步数上限为 100；上面的 TRA 实用配置示例将其覆盖为 **30 步**。基础模型参数保持冻结，教师在训练过程中固定不更新。默认在训练前和每 10 步执行一次训练内评测。

训练 prompt 预算为 8,192 tokens，教师侧包括特权上下文；Learner 总序列长度为 16,384。Actor 上下文长度为 40,960，可容纳评测 prompt 和 32,768-token 回复。上述最大回复长度均不包含 prompt tokens。

训练产物位于 `outputs/<run.name>/`，发布的 adapter 路径为：

```text
outputs/<run.name>/tmp/_tmp_lora/step_<N>/adapter_lora/
```

使用相同运行名称和输出根目录重新启动兼容配置时，会恢复最新完成的检查点及优化器状态。新实验请使用新的运行名称。默认保留两个检查点；需要比较更多 adapter 时，可增加 `learner.checkpoint.max_keep`。可通过 `run.swanlab` 开启可选的 SwanLab 记录，凭据通过环境变量提供。

## 离线评测

通过 [configs/eval.yaml](configs/eval.yaml) 评测**本地基础模型**，也可加载**本地 LoRA adapter**。评测 worker 使用离线模式，从磁盘读取模型文件。

创建 `configs/my_eval.yaml`：

```yaml
extends: eval.yaml
run:
  output_dir: outputs/eval_tra
model:
  base_model_path: /path/to/base_model
  lora_path: /path/to/adapter_lora  # 设为 null 则评测基础模型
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

`k` 表示**每个问题生成的回复数量**，不同评测集可以设置不同的 `k`。每次生成调用最多包含 **64 条 rollout**；较大的 `k` 和最后不足一批的任务会自动拆分。配置多个 GPU ID 时，各卡作为独立的数据并行评测副本运行。评测启动同样支持 `--no-tmux`。

评测 prompt 只包含题目，参考答案仅用于判分。默认采样与上下文设置见上表，可通过评测 YAML 中的 `generation`、`prompt` 和 `engine` 调整。

输出目录包含：

| 文件 | 内容 |
| --- | --- |
| `config.json` | 合并解析后的评测配置 |
| `<dataset_name>.jsonl` | 每条回复及其正确性、回复长度和截断标记 |
| `summary.json` | 各评测集的汇总指标与数量 |

`avg_at_k` 为每题正确回复比例的平均值；`pass_at_k` 为 `k` 次采样中至少答对一次的题目比例。汇总还包含 `avg_response_length` 和 `truncation_rate`。比例指标以小数保存。每次评测请设置新的 `run.output_dir`。

## 代码结构

```text
algorithm_plugins/   TRA、FKL 与特权上下文构造
engine/              Controller、Actor、Learner 与离线 Evaluator
utils/               配置、损失、prompt、检查点与判分工具
configs/             各卡数训练配置与离线评测配置
scripts/             环境安装和 Bash 启动脚本
data/                五条格式样例
pictures/            文档使用的图片
```

Controller 管理 batch 调度和 adapter 版本；Actor 使用 vLLM 生成学生轨迹；Learner 计算特权教师分布，并使用 PyTorch 优化 LoRA adapter。

## 作者与许可

论文作者：**QiangQiang He**、**Jin Li**、**Mingxuan Du** 和 **Benfeng Xu**。QiangQiang He 与 Jin Li 为共同第一作者。

代码作者与维护者：**QiangQiang He** · [qqh@smail.nju.edu.cn](mailto:qqh@smail.nju.edu.cn)。

训练运行框架改编自 FrugalOPL。代码采用 [Apache License 2.0](LICENSE)，作者与声明见 [AUTHORS](AUTHORS) 和 [NOTICE](NOTICE)。
