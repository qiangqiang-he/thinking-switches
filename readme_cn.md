# Thinking Switches

[![arXiv: 已投稿](pictures/badge_arxiv.svg)](#论文)
[![Hugging Face: coming soon](pictures/badge_huggingface.svg)](#交流讨论)
[![WeChat: 加入群聊](pictures/badge_wechat.svg)](#微信群)
[![GitHub Discussions](pictures/badge_discussions.svg)](https://github.com/qiangqiang-he/thinking-switches/discussions)

**Privileged Teachers Were Never About Teaching Knowledge: They Were Thinking Switches All Along**

**特权教师从来不是在传授知识：它们一直都是思考开关**

Qiangqiang He\*、Jin Li\*、Mingxuan Du、Benfeng Xu

\* 同等贡献。

[English](README.md) | **简体中文**

本项目是 **Teacher Reversal Alignment（TRA，教师反向对齐）** 的官方实现，同时提供特权 **Forward KL（FKL，前向 KL）** 作为对齐基线，支持 LoRA 训练与离线评测。

**本项目默认且仅支持 LoRA 训练，冻结基础模型参数，只更新 adapter；不支持全参数微调。**

![特权教师是思考开关，不是知识提供者：向拥有解答的教师对齐会抑制推理，远离它则会激活推理。](pictures/thinking_switches.svg)

## 核心主张

> [!IMPORTANT]
> **特权教师从来不是知识提供者，它们一直都是思考开关。**
>
> **在 On-Policy Self-Distillation（OPSD）中，特权教师没有可供学生蒸馏的额外知识。提供参考解答，反而使它成为一个更弱、思考更少的教师。**
>
> **向这样的教师对齐，会抑制学生思考、削弱推理；远离它，则会激活学生思考、提升推理。TRA 的收益来自反转这一思考控制信号，而非从教师那里学到解答知识。**

OPSD 通常被解释为：教师看到额外解答，再把知识传给只看到题目的学生。本文直接挑战这一解释。教师与学生共享同一个基础模型，特权上下文改变的是教师在学生生成轨迹上的下一 token 分布；这种分布变化的作用是控制学生如何思考。

- **蒸馏目标的形式可能掩盖实际的优化方向。** 在我们的实验中，直接最小化前向 KL 会让学生更接近拥有解答的教师，却同时缩短推理、降低性能；裁剪 OPSD 则在提升性能的同时，增大学生与教师之间的 KL。梯度分析表明，裁剪改变了有效目标分布，因此不能简单地把性能收益解释为对原始教师模仿得更好。
- **反转对齐可以激活推理。** TRA 显式构造反向目标，提高学生相对教师更偏好的 token 的目标概率。在 Qwen3-1.7B、Qwen3-4B 和 Qwen3-8B 上，远离拥有解答的教师会增加推理长度并提升推理性能。这一干预直接验证了思考调节机制。
- **这一现象不依赖相关解答知识。** 从不相关训练题目采样的解答同样可以带来推理扩展和性能收益。相关与不相关解答引起的 token 似然变化方向也高度一致，尤其体现在探索、反思类表达上。这些观察将收益与推理行为的改变联系起来，而非目标题目解答知识的传递。
- **答案特权通过答案一致性调节思考。** 特权答案与学生生成的答案匹配时，远离教师会增加思考；不匹配时，远离教师则会减少思考。“匹配”与“正确”是不同概念。这解释了为何答案特权与解答特权可能产生不同效果。
- **更强的教师也会受到影响。** 使用 Qwen3-4B-Instruct-2507 教导 Qwen3-1.7B 时，加入特权解答使七个基准上的平均 Avg@16 从 53.6% 降至 51.2%。即使教师显著强于学生，特权信息仍会抑制推理。
- **思考更多并不总是更好。** 反转强度控制推理扩展的程度。过度扩展可能耗尽固定生成预算、截断最终答案，因此有效的思考调节需要同时考虑推理性能与回复长度。

论文中的学生和教师均使用 **non-thinking 模式**。更长的推理通过训练产生，实验全程没有开启模型显式的 thinking 模式。

## 实验结果

### AIME24 性能与推理长度

<p align="center">
  <img src="pictures/aime24_results.svg" width="62%" alt="AIME24 Avg@16：与 Base、OPSD、RLCSD、RLSD、PreSO 和 DualOPSD 的对比。">
  <img src="pictures/aime24_reasoning_length.svg" width="36%" alt="Base、OPSD 和 TRA 在 AIME24 上的平均推理长度。">
</p>

上图对应 arXiv 投稿版的图 1。TRA 在 Qwen3-1.7B、Qwen3-4B 和 Qwen3-8B 上的 AIME24 Avg@16 分别达到 **41.0%、67.1% 和 73.8%**，超过全部对比方法。在 **32,768-token 回复上限**下，平均推理长度分别增长至基础模型的 **5.58、3.75 和 3.80 倍**。

### 七个推理基准上的 Avg@16

下表完整对应 **arXiv 投稿版正文的表 4**。分数为 Avg@16（%），**粗体**表示同一模型规模下的最优结果，下标表示相对 Base 的提升（百分点）。分数与增益按论文分别四舍五入。

| 模型 | 方法 | AMC23 | AIME24 | AIME25 | AIME26 | MATH-500 | SciBench | LogiQA2.0 | Mean |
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

TRA 在全部 **21 个模型与基准组合**上均超过 Base 和 OPSD，三个模型规模的平均 Avg@16 较 OPSD 分别提升 **16.6、23.0 和 14.2 个百分点**。模型仅使用 OpenThoughts-114k 中的数学题训练，但收益也延伸到了科学与逻辑推理。

**评测协议。** OPSD 与 TRA 均选取各自表现最好的检查点，评测 prompt 仅包含题目。学生和教师在训练、评测中始终使用 **non-thinking 模式**。每题采样 **16 个回复**，使用 `temperature: 0.6`、`top_p: 0.95`，最大回复长度为 **32,768 tokens**。Avg@16 是这些回复的平均准确率；Pass@16 则统计至少一个回复正确的题目比例。超过 200 个样本的基准均匀随机抽取 200 个样本；Mean 为七个基准分数的算术平均。

## 方法

对于学生生成的轨迹，记学生在第 $t$ 个位置的下一 token 分布为 $p_t$，拥有特权上下文的冻结教师分布为 $q_t$。TRA 构造停止梯度的反向目标：

$$
r_{t,n}(v) = \frac{p_t(v)\left(p_t(v)/q_t(v)\right)^n}{\sum_u p_t(u)\left(p_t(u)/q_t(u)\right)^n}.
$$

$$
\mathcal{L}_{\mathrm{TRA}} = \mathbb{E}\left[\frac{1}{T}\sum_{t=1}^{T}D_{\mathrm{KL}}\left(\mathrm{sg}(r_{t,n})\,\|\,p_t\right)\right].
$$

其中 $\mathrm{sg}$ 表示停止梯度。当 $n=1$ 时，目标分布正比于 $p_t^2/q_t$。FKL 则直接最小化 $D_{\mathrm{KL}}(\mathrm{sg}(q_t)\,\|\,p_t)$。两种算法都使用**带特权上下文的冻结基础模型作为教师**，只更新学生的 LoRA adapter。

学生与教师分布均在学生选出的 top-k 词表支持集上计算，默认 `algorithm.kl_top_k: 512`。TRA 在整个支持集上归一化反向目标，不进行额外的概率阈值筛选。

![反转强度 n=1 与 n=0.1 时 TRA 的训练动态，包括 KL、回复长度、Avg@16 和 Pass@16。](pictures/tra_training_dynamics.svg)

论文研究了 $n=1$ 和 $n=0.1$ 两种设置；仓库中的 TRA 配置默认使用 `1.0`。需要减弱反转强度时，可设为 `tra_ratio_power: 0.1`。

**TRA 的推理长度膨胀极快，实际训练可以只运行 30 个优化步，设置 `controller.max_steps: 30` 即可。** 过度推理可能耗尽生成预算、截断最终答案，因此比较检查点时应同时观察准确率、回复长度和截断率。

### 特权上下文

**TRA 和 FKL 均支持**通过 `algorithm.privilege` 选择下列任意一种形式，并要求 `algorithm.privileged: true`。

| 配置值 | 教师获得的额外上下文 |
| --- | --- |
| `solution` | 当前题目的参考解答 |
| `mismatched_solution` | 从其他训练题目采样的题目与解答对 |
| `answer` | 当前题目的参考答案 |
| `matched_answer` | 从当前学生回复中提取的最终答案 |
| `mismatched_answer` | 选择一个与当前学生回复的答案不匹配的答案 |

解答通过题目与解答构成的对话示例提供，随后接目标题目；答案直接附加到题目 prompt 中。学生始终只根据题目生成回复。

![只提供答案时，特权答案与学生答案是否匹配，会改变思考调节的方向。](pictures/answer_consistency.svg)

这里的“匹配”针对**学生生成的答案**，与该答案本身是否正确无关。在论文的答案特权实验中，远离匹配答案的教师会增加思考，而远离不匹配答案的教师会减少思考。

Token 层面的分析进一步区分了两种机制：特权解答会抑制 “wait”“check” 等推理控制表达，TRA 通过抵消这类捷径来鼓励更充分的推理；特权答案则更明显地影响终止行为，匹配答案提高 EOS 的似然，不匹配答案降低 EOS 的似然。反转这些信号会改变学生何时停止生成，这也解释了为何相似的回复长度增长未必带来相似的推理收益。

## 快速开始

准备 Linux、Python **3.11**、兼容 CUDA 的 NVIDIA 驱动和 `tmux`，通过以下命令安装锁定的依赖：

```bash
git clone https://github.com/qiangqiang-he/thinking-switches.git
cd thinking-switches
bash scripts/setup_env.sh
source .venv/bin/activate
```

采用 LoRA 时，**Qwen3-1.7B 和 Qwen3-4B 均可在双卡 RTX 4090 上有效训练**，**Qwen3-8B 可在双卡 RTX 5090 上有效训练**。

在本地准备模型文件与 JSON/JSONL 数据集，数据格式参考 [data/sample.json](data/sample.json)。仓库只提供五条人工构造的样例。启动前请在 YAML 中设置实际模型和数据路径。

### 训练

[TRA 配置](configs/tra)和 [FKL 配置](configs/fkl)均覆盖双卡、四卡和八卡。异步模式分离 Actor 与 Learner 的 GPU，最多四个 batch 在途；共卡模式分时使用相同 GPU，仅一个 batch 在途。例如：

```bash
bash scripts/start_train.sh configs/tra/2gpu_colocated.yaml
```

### 离线评测

在 [configs/eval.yaml](configs/eval.yaml) 中设置评测集名称、路径、`k`（每题回复数量）、`model.base_model_path` 和可选的 `model.lora_path`；评测基础模型时将 adapter 路径设为 `null`。

```bash
bash scripts/start_eval.sh configs/eval.yaml
```

两个启动脚本默认使用后台 **tmux** 会话，添加 `--no-tmux` 可前台运行。默认最大回复长度为**训练 8,192 tokens、评测 32,768 tokens**。

详细实验设置与复现说明将另行补充至[实验文档](docs/experiments_cn.md)，目前仅预留文档入口。

## 代码结构

```text
algorithm_plugins/   TRA、FKL 与特权上下文构造
engine/              Controller、Actor、Learner 与离线 Evaluator
utils/               配置、损失、prompt、检查点与判分工具
configs/             各卡数训练配置与离线评测配置
docs/                预留的实验文档入口
scripts/             环境安装和 Bash 启动脚本
data/                五条格式样例
pictures/            文档使用的图片
```

Controller 管理 batch 调度和 adapter 版本；Actor 使用 vLLM 生成学生轨迹；Learner 计算特权教师分布，并使用 PyTorch 优化 LoRA adapter。

## 作者与许可

论文作者：**Qiangqiang He**、**Jin Li**、**Mingxuan Du** 和 **Benfeng Xu**。Qiangqiang He 与 Jin Li 为共同第一作者。

代码作者与维护者：**Qiangqiang He** · [qqh@smail.nju.edu.cn](mailto:qqh@smail.nju.edu.cn)。

训练运行框架改编自 FrugalOPL。代码采用 [Apache License 2.0](LICENSE)，作者与声明见 [AUTHORS](AUTHORS) 和 [NOTICE](NOTICE)。

## 论文

论文已**提交至 arXiv**，公开论文链接与引用信息将在获得 arXiv 编号后补充。上方结果与图片均按本次投稿版更新。

## 交流讨论

欢迎通过 [GitHub Discussions](https://github.com/qiangqiang-he/thinking-switches/discussions) 或下方微信群交流方法、实验与复现问题。Hugging Face 链接将在后续补充。

### 微信群

扫描下方二维码加入 **TRA | 后训练交流群**，交流 TRA 与后训练相关研究。

<p align="center">
  <img src="pictures/wechat_group_qr.jpg" width="420" alt="TRA 后训练交流群的微信群二维码。">
</p>

本次二维码有效期为 **2026 年 12 月 6 日前**。若二维码失效，请联系 [Qiangqiang He](mailto:qqh@smail.nju.edu.cn) 获取新的入群邀请。
