# One-shot FGL MoE

Generalizable One-Shot Federated Graph Learning with a Mixture-of-Experts design.

## 1. 项目简介

One-shot FGL MoE 是一个面向图联邦学习（Federated Graph Learning, FGL）的单轮通信（one-shot）框架。
核心目标是：

- 在仅 1 轮全局通信下，尽量保持跨客户端泛化能力。
- 通过共享专家 + 私有残差专家，兼顾共享知识迁移和客户端个性化。
- 提供 Case B 评估流程，用于验证 family 复用、tail 客户端收益和私有分支使用关系。

## 2. 方法要点

### 2.1 共享主干（shared backbone）

- 文件入口：`backbone/GCN.py`
- 作用：学习可迁移的图表示（embedding），并参与联邦聚合。

### 2.2 共享专家（shared experts）

- 文件入口：`algorithm/OneShotFGL_MoE.py`
- 作用：在共享表示上建模可复用的局部模式。
- 聚合方式：不是简单按索引平均，而是通过 prototype 匹配形成全局 expert bank。

### 2.3 私有残差专家（private residual expert）

- 作用：只拟合共享分支难以覆盖的个性化残差。
- 特点：仅保留在客户端，不上传全局。
- gate 机制：由共享输出不确定性特征驱动（而非直接看 embedding）。

## 3. 项目结构

```text
OneShotFGL_MoE/
  main.py
  args.py
  algorithm/
    Base.py
    OneShotFGL_MoE.py
  backbone/
    GCN.py
  datasets/
    dataset_loader.py
    raw_data/
      case_b_eval/
        case_b_client_family.json
        metadata.json
        RUN_CASE_B.md
  utils/
    taskflow.py
    case_eval_b.py
    case_b_sweep_search.py
    case_b_tl_ablation.py
    plot_case_b_eval.py
```

## 4. 环境准备

建议使用 Python 3.9+。

### 4.1 创建环境（可选）

```bash
conda create -n one_shot_fgl_moe python=3.10 -y
conda activate one_shot_fgl_moe
```

### 4.2 安装依赖

由于仓库暂未提供 `requirements.txt`，请按你的 CUDA / PyTorch 版本安装以下核心依赖：

```bash
pip install torch torchvision torchaudio
pip install torch-geometric
pip install numpy scipy scikit-learn networkx pandas matplotlib
```

如果你已经有可运行的本地环境，可直接跳过。

## 5. 快速开始

### 5.1 最小运行

```bash
python main.py
```

### 5.2 指定数据集与 one-shot 配置

```bash
python main.py \
  --dataset texas \
  --fed_algorithm OneShotFGL_MoE \
  --num_rounds 1 \
  --num_clients 16 \
  --seed 0
```

## 6. Case B 评估流程

Case B 用于验证以下问题：

- family 客户端是否复用相似专家。
- tail 客户端是否受益于私有残差分支。
- 异质性与私有分支使用程度是否相关。

### 6.1 运行

```bash
python main.py \
  --dataset texas \
  --fed_algorithm OneShotFGL_MoE \
  --num_rounds 1 \
  --num_clients 16 \
  --case_eval_dir datasets/raw_data/case_b_eval
```

### 6.2 输出文件

训练结束后，在 `case_eval_dir` 下可见：

- `learned_case_b_eval_summary.json`
- `learned_case_b_eval_full.json`
- `learned_case_b_client_metrics.csv`
- `learned_case_b_routing_matrix.csv`

### 6.3 可视化

```bash
python utils/plot_case_b_eval.py --case_dir datasets/raw_data/case_b_eval
```

会生成 `viz_case_b/` 下的图：

- `case_b_client_perf_private.png`
- `case_b_routing_heatmap.png`
- `case_b_family_reuse_gap.png`

## 7. 关键参数说明

以下参数定义在 `args.py`：

- `--num_rounds`：全局通信轮数（one-shot 通常为 1）。
- `--num_clients`：客户端数量。
- `--T_L`：本地训练步数。
- `--fed_algorithm`：当前默认 `OneShotFGL_MoE`。
- `--num_shared_experts`：共享专家数。
- `--private_expert_enabled`：是否启用私有专家（0/1）。
- `--private_gate_enabled`：是否启用私有 gate（0/1）。
- `--router_temperature`：router 温度。
- `--routing_prior_mix`：路由先验融合强度。
- `--case_eval_dir`：Case B 评估目录。
- `--case_b_tail_ratio`：自动 tail 划分比例（未手动提供 tail_clients 时生效）。

## 8. Case B 配置示例

`datasets/raw_data/case_b_eval/case_b_client_family.json` 示例：

```json
{
  "family_by_client": {
    "0": "family_a",
    "1": "family_a",
    "2": "family_b"
  },
  "tail_clients": [2],
  "heterogeneity_by_client": {
    "0": 0.2,
    "1": 0.3,
    "2": 0.9
  }
}
```

说明：

- `family_by_client`：定义 family 分组。
- `tail_clients`：显式指定 tail 客户端（可选）。
- `heterogeneity_by_client`：异质性先验（可选，用于相关性分析）。

## 9. 常见问题

### Q1: 为什么没有结果文件？

请确认是否设置了 `--case_eval_dir`，且目录下有 `metadata.json` 或 `case_b_client_family.json`。

### Q2: tail_clients 不写可以吗？

可以。系统会根据 `--case_b_tail_ratio` 自动按低精度客户端划分 tail。

### Q3: 如何做参数搜索？

可使用：

```bash
python utils/case_b_sweep_search.py
```

并在 `logs/case_b_sweep` 查看 leaderboard 结果。

## 10. 入口链路（代码定位）

- `main.py`：解析参数、设置随机种子、启动 TaskFlow。
- `utils/taskflow.py`：构建 clients / server，执行训练流程。
- `algorithm/Base.py`：联邦基类（训练循环、基础聚合、全局评估）。
- `algorithm/OneShotFGL_MoE.py`：One-shot FGL MoE 核心逻辑（专家、路由、bank、Case B）。

---

如果你准备对外开源，建议下一步补充：

- `requirements.txt`
- 复现实验脚本（按数据集给固定命令）
- 结果表格（mean/worst/tail/private usage）
