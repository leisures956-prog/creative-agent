# Multimodal Creative Agent

从中文短文或参考图生成视频，并评估生成质量与工具调用策略。项目包含两条可分别阅读的实验线：一条关注生成工作流如何执行和复核，另一条研究语言模型如何根据任务状态选择工具。

[实验报告](docs/experiments/REPORT.md) · [分任务结果](docs/experiments/tasks.csv) · [指标核查表](docs/experiments/checks.csv) · [脚本索引](docs/SCRIPT_INDEX.md)

## 真实生成预览

| 公园与飞盘 | 咖啡店 |
|:---:|:---:|
| ![小狗与飞盘](docs/assets/demos/dog.gif) | ![咖啡店多镜头](docs/assets/demos/cafe.gif) |

两段示例均从中文短文出发，逐镜生成关键帧和视频，再合成约 15 秒的成片。预览为降帧、缩小尺寸后的无声 GIF。

## 从一段短文到三个镜头

> 两只虎斑猫躺在粉色沙发上休息。主人走近沙发并轻轻抚摸猫咪。猫咪在阳光下睁开眼睛并伸展身体。

分镜规划器将这篇短文拆成 3 个目标时长为 5 秒的镜头。Wan2.1 逐镜生成关键帧和视频片段，FFmpeg 合成成片。该次实测为 243 帧、16 FPS、15.1875 秒。人工复核发现抚摸镜头存在手指形变，后续版本仅在演示范围内有条件接受。

## 系统架构

[![多模态创作 Agent 架构，包含文章和参考图生成、离线质检、独立策略后训练](docs/assets/architecture.svg)](docs/assets/architecture.svg)

两条生成路径分别验证。质检使用历史视频与缓存预测分配人工复核优先级。策略实验单独评估模型的工具选择和参数生成能力，未将 GRPO 接入视频生成主流程。

## 关键实验

| 问题 | 结果 | 适用范围 |
|---|---|---|
| 分镜满足数量和时长要求吗？ | 20/20 | 合成短文，确定性规划 |
| 可以合成多镜头视频吗？ | 3 篇短文、9 个分镜均完成 | 3 条成片中 2 条通过全部 6 项人工检查 |
| 自动质检能否替代人工？ | 证据评分组检出 8/37 个缺陷，误报 4 项 | 33 条去重视频，常规队列仍有 12 条问题视频 |
| 偏好优化能否改善工具调用？ | SFT 105/134，DPO 106/134 | v1.39 同轮严格匹配，净增 1 条 |
| 受限动作训练能否迁移到自由生成？ | DPO 与 GRPO 均为 17/42 | v1.43 自由生成原文逐条一致 |

## 实验结果与消融分析

### 工具调用与参数生成

Qwen3-1.7B 经 LoRA SFT 后使用 448 对偏好样本进行 DPO。v1.39 的新增正确来自一条视频超时任务的时长修正，资源引用仍有 27/46 条未严格匹配。

![SFT 与 DPO 的工具调用指标，严格匹配从 105 增至 106 条](docs/assets/experiments/tool-policy.svg)

### 自动质检的取舍

D 组比 E 组多检出 5 项真实缺陷，同时多出 2 项误报。D 组用于视频级回放时，优先队列命中 6/18 条问题视频，另有 12 条进入常规队列，因此保留人工复核。

![五种视觉评分配置的 Macro-F1、缺陷召回、误报与评分覆盖](docs/assets/experiments/visual-judge.svg)

<details>
<summary>展开查看 GRPO 训练信号与独立评测</summary>

### 组内奖励差异

在候选动作菜单上训练时，每次选择一个字母。196 个训练请求中有 41 组产生奖励差异，共执行 28 次参数更新。

![不同任务和采样设置下产生奖励差异的组占比](docs/assets/experiments/reward-signal.svg)

### Holdout 与自由生成回归

原序菜单净增 1 题，换序后净增 0 题。42 条自由生成输出逐条一致。v1.39 与 v1.43 的 DPO 旧任务基线相差一道澄清回复，详见[复现审计](docs/experiments/REPORT.md)。

![DPO 与 GRPO 在留出任务和原工具测试集上的同轮对照](docs/assets/experiments/holdout.svg)

</details>

[分任务统计](docs/experiments/tasks.csv) · [图表生成脚本](scripts/render_v1453.py)（从仓库根执行，使用已记录的统计值）

## 运行测试

在仓库根目录、已有的 Python 3.11 creative-agent-v1 环境中执行。已验证的暂存区副本通过 87 项测试。该结果未覆盖全新环境安装与完整 GPU 实验。

~~~bash
conda activate creative-agent-v1
PYTHONPATH=src python -m pytest -q
~~~

仓库附带 [20 条分镜测试样本](data/benchmark/article_video/article_video_cases.jsonl)。完整数据、模型权重、第三方推理源码、训练检查点与原始媒体单独管理。

### 本地配置

~~~bash
cp -n configs/runtime.example.sh configs/runtime.local.sh
~~~

填写本地配置中的 ASSET_ROOT 和 WAN_PYTHON，确认文件内容后在 Bash 中执行以下命令。

~~~bash
source configs/runtime.local.sh
~~~

本地配置已由 Git 忽略。运行历史脚本前请检查数据、模型路径和输出目录。三个环境的包版本记录分别见 [Agent](requirements/agent.snapshot.txt)、[生成](requirements/generation.snapshot.txt)、[训练](requirements/training.snapshot.txt)。快照不包含 CUDA 驱动、FFmpeg 和 Conda 原生库，无法单独保证环境复现。

## 代码导航

| 模块 | 阅读入口 |
|---|---|
| 工作流与工具协议 | [runner.py](src/creative_agent/workflow/runner.py) · [contracts.py](src/creative_agent/tools/contracts.py) |
| 参考图理解与生成 | [providers](src/creative_agent/providers/) · [tools](src/creative_agent/tools/) |
| 分镜与质量控制 | [scene_planner.py](src/creative_agent/article_video/scene_planner.py) · [人工复核路由](src/creative_agent/workflow/v1_36_review.py) |
| 后训练与独立评测 | [受限动作 GRPO](scripts/v1_42.py) · [Holdout 回归](scripts/v1_43.py) |

## 发布范围与许可

公开版包含核心源码、测试和实验报告，省略依赖内部目录的五个历史脚本。原创软件使用 [MIT](LICENSE) 许可。媒体与外部依赖见[第三方说明](THIRD_PARTY.md)。
