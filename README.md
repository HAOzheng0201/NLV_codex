# VLN-Now：面向 2026 的视觉-语言-导航入门研究项目

这是一个适合刚进入大模型与具身智能方向的研究生使用的 Vision-Language Navigation
项目模板。它不是复刻早期只在离散全景图上跑的老式 VLN demo，而是围绕当前 VLN 研究中更重要的几个问题组织：

- 自然语言指令、视觉观测、动作决策的闭环。
- 连续/低层动作意识：`forward / turn_left / turn_right / stop`，而不是直接跳到导航图节点。
- 语义地图与显式规划：提供一个 MapGPT 风格的可解释基线。
- 可训练策略：用 PyTorch 实现行为克隆策略，方便继续替换成 CLIP、SigLIP、LLM/VLM 或 Transformer memory。
- 可复现实验：包含数据生成、训练、评测、渲染、测试和环境配置。

项目默认使用轻量的合成语义网格环境，这样你可以先完整跑通研究流程。后续可以把 `vln_now/env.py`
和 `vln_now/render.py` 替换成 Habitat/VLN-CE、Matterport3D、R2R/RxR 或真实机器人接口。

## 研究背景

VLN 的目标是让智能体根据人类自然语言指令，在视觉环境中移动并到达目标。近几年这个方向已经从
“全景图节点分类”逐步走向“foundation model + 显式推理 + 语义地图 + 真实机器人约束”。

推荐先读这几篇来建立坐标系：

- [Vision-and-Language Navigation Today and Tomorrow: A Survey in the Era of Foundation Models](https://arxiv.org/abs/2407.07035)，2024/2024-12 修订，概括 foundation models 对 VLN 的影响。
- [NavGPT: Explicit Reasoning in Vision-and-Language Navigation with Large Language Models](https://arxiv.org/abs/2305.16986)，展示 LLM 如何做显式导航推理。
- [Beyond the Nav-Graph: Vision-and-Language Navigation in Continuous Environments](https://arxiv.org/abs/2004.02857)，VLN-CE，把任务推进到连续环境和低层动作。
- [Think Global, Act Local: Dual-scale Graph Transformer for Vision-and-Language Navigation](https://arxiv.org/abs/2202.11742)，代表在线拓扑地图和全局规划思路。

## 项目结构

```text
VLN/
  configs/
    default.yaml          # 标准实验配置
    tiny.yaml             # 快速冒烟测试配置
  scripts/
    make_dataset.py       # 生成合成 VLN 数据
    train_bc.py           # 训练行为克隆策略
    evaluate.py           # 评测 map / oracle / bc 策略
    demo_episode.py       # 渲染一条导航轨迹
  tests/
    test_smoke.py         # 最小可运行性测试
  vln_now/
    actions.py            # 动作空间与朝向工具
    config.py             # YAML 配置加载
    data.py               # 合成环境、指令和最短路径生成
    dataset.py            # PyTorch step-level 数据集
    env.py                # VLN 环境交互逻辑
    metrics.py            # SR、SPL、距离等指标
    models.py             # 视觉-语言行为克隆模型
    planners.py           # oracle 与语义地图规划基线
    render.py             # 语义地图和 egocentric 视觉观测渲染
    tokenizer.py          # 简单词表与 tokenizer
    utils.py              # JSONL、随机种子等工具
  environment.yml         # Conda 环境
  requirements.txt        # pip 依赖
  pyproject.toml          # Python 包配置
```

## 环境配置

推荐使用 Conda：

```bash
conda env create -f environment.yml
conda activate vln-now
```

或者使用 venv：

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

如果你有 CUDA 版本的 PyTorch 需求，请按你的显卡和 CUDA 版本从 PyTorch 官网安装对应包。

## 快速开始

先用 tiny 配置跑一个最小闭环：

```bash
python scripts/make_dataset.py --config configs/tiny.yaml
python scripts/evaluate.py --config configs/tiny.yaml --policy map --split val
python scripts/demo_episode.py --config configs/tiny.yaml --split val --index 0 --out outputs/demo_episode.png
pytest
```

生成的图片在 `outputs/demo_episode.png`。图中彩色格子代表语义物体，深色格子代表墙体，线条代表导航轨迹。

正式一些的训练流程：

```bash
python scripts/make_dataset.py --config configs/default.yaml
python scripts/train_bc.py --config configs/default.yaml
python scripts/evaluate.py --config configs/default.yaml --policy bc --split val
python scripts/evaluate.py --config configs/default.yaml --policy map --split val
```

## 当前任务定义

每个 episode 包含：

- `grid`：语义地图，包含墙、空地和多个 landmark。
- `instruction`：自然语言导航指令，例如“找到 charging dock，从当前朝向向东走几步，然后停止”。
- `start` / `start_heading`：起点和初始朝向。
- `goal` / `target`：目标坐标和目标语义物体。
- `path`：BFS 最短路径。
- `teacher_actions`：低层动作序列，作为行为克隆监督。

环境观测包含：

- `rgb`：围绕智能体的 egocentric 视觉 patch，shape 为 `3 x view_size x view_size`。
- `instruction`：完整语言指令。
- `position`、`heading`、`target`：用于调试和基线评测。

## 模型与基线

`BCPolicy` 是一个清晰的入门模型：

1. GRU 编码指令文本。
2. 小型 CNN 编码 egocentric RGB patch。
3. embedding 编码当前朝向。
4. 拼接多模态特征，输出 4 个动作 logits。

项目还提供两个基线：

- `ShortestPathOracle`：知道真实目标和完整地图，是性能上界 sanity check。
- `SemanticMapPolicy`：从指令中使用 episode 目标语义，定位地图 landmark 后 BFS 规划，模拟现代 VLN 中“语义地图 + 显式规划”的思想。

## 评测指标

`scripts/evaluate.py` 输出：

- `success_rate`：是否在目标半径内执行 `stop`。
- `spl`：Success weighted by Path Length，衡量成功且路径是否高效。
- `final_distance`：最终位置到目标距离。
- `oracle_distance`：执行过程中离目标最近距离。
- `path_length`：实际移动步数，不统计原地转向。

## 适合研究生继续扩展的方向

你可以按难度逐步升级：

1. 把 `BCPolicy` 的 GRU 换成 Transformer encoder。
2. 在 `vln_now/models.py` 中加入历史 memory，接近 HAMT/DUET 类思路。
3. 用 CLIP/SigLIP 图像编码器替换小 CNN，把 `render.py` 的颜色格图替换为真实图像。
4. 在 `planners.py` 中维护在线拓扑图，而不是直接读取全局地图。
5. 接入 Habitat Lab 和 VLN-CE，把本项目的动作接口映射到连续模拟器动作。
6. 用 LLM 做 high-level subgoal decomposition，再让低层策略执行。
7. 增加数据增强：同一路径生成多种自然语言指令，研究语言泛化。
8. 加入 failure analysis：统计 agent 停错、撞墙、绕路、目标混淆等错误类型。

## 常见问题

### 为什么不用一开始就跑 R2R/VLN-CE？

真实 VLN 数据和模拟器很重要，但安装和数据许可成本较高。这个项目先保证你能在本机理解完整闭环：
数据、环境、模型、训练、评测、可视化。理解后再换真实数据会轻松很多。

### 这个项目和“大模型”有什么关系？

当前代码没有强制下载大模型，避免入门阶段被显存、网络和依赖卡住。但接口设计是面向大模型扩展的：
指令编码器可以换 LLM embedding，视觉编码器可以换 VLM，`SemanticMapPolicy` 可以升级成 LLM planner。

### 怎么判断自己改进是否有效？

先和 `map`、`oracle`、`bc` 三个 baseline 对比。真实研究里，还要做 unseen 环境、语言改写、长路径、目标混淆等
stress test。

## 许可证

本项目采用 MIT License，可用于课程项目、科研原型和个人学习。
