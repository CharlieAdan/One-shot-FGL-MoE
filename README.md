# One-shot FGL MoE: Generalizable One-Shot Federated Graph Learning with Proxy-Based Topology Knowledge Retention

# Abstract

Federated Graph Learning (FGL) proposes an effective approach to collaboratively training Graph Neural Networks (GNNs) while maintaining privacy. Nevertheless, communication efficiency becomes a critical bottleneck in environments with limited resources. In this context, one-shot FGL emerges as a promising solution by restricting communication to a single round. However, prevailing FGL methods face two key challenges in the one-shot setting: 1) They heavily rely on gradual personalized optimization over multiple rounds, undermining the capability of the global model to efficiently generalize across diverse graph structures.
2) They are prone to overfitting to local data distributions due to extreme structural bias, leading to catastrophic forgetting. To address these issues, we introduce **One-shot FGL MoE**, an innovative one-shot FGL framework. In One-shot FGL MoE, we establish a proxy model for each client to leverage diverse local knowledge and integrate it to train the global model. During training, we compute the Topology-Consistency Criterion to identify and consolidate parameters essential for capturing topological knowledge, thereby mitigating catastrophic forgetting. Extensive experiments on real-world tasks demonstrate the superiority and generalization capability of One-shot FGL MoE.



它和专家的区别
共享主干 self.model

负责：

学通用表示
从图数据里提 embedding
在所有客户端之间做联邦聚合

特点：

是“共用底座”
服务器会直接平均/融合它的参数
共享专家 self.shared_experts

负责：

基于 embedding 做更细的模式建模
表达一些可以迁移的“局部知识”

特点：

也能共享，但不是简单按编号平均
服务器会先按 prototype 相似度聚类，再形成 expert bank
私有专家 self.private_expert

负责：

处理客户端自己的个性化需求

特点：

不上传到全局
只留在本地用

## 私有残差版 MoE

当前 Case B 已改成更适合 one-shot FGL 的私有残差方案：

- `shared experts` 继续负责可迁移的通用结构。
- `private expert` 改成更小的残差分支，只学习共享模型拟合不了的残差。
- `private gate` 由共享输出的不确定性特征驱动，而不是直接看 embedding。
- 训练采用两阶段：先训 shared，再冻结 shared 只训 private。
- 可用 `--private_expert_enabled 0/1` 切换 shared-only 和 private-enabled 两种模式，方便做消融对比。

关键日志与导出项：

- 训练/评估日志会打印 `client_mean_private_usage`。
- Case B 评估会导出 `private_usage`、`tail_mean_private_usage`、`head_mean_private_usage`、`heterogeneity_private_corr`。
- 结果文件仍然包括 `learned_case_b_eval_summary.json`、`learned_case_b_eval_full.json`、`learned_case_b_client_metrics.csv`、`learned_case_b_routing_matrix.csv`。

## Case B 一键入口

Case B 的目标是验证“共享专家复用 + 私有残差个性化”是否同时提升平均性能与尾部客户端表现。

当 `--case_eval_dir` 下存在 `case_b_client_family.json`（或该目录的 `metadata.json` 中 `"case": "B"`）时，训练结束后会自动导出 Case B 评估结果：

- `learned_case_b_eval_summary.json`
- `learned_case_b_eval_full.json`
- `learned_case_b_client_metrics.csv`
- `learned_case_b_routing_matrix.csv`

推荐的 `case_b_client_family.json` 结构如下：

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

其中：

- `family_by_client` 用来评估“相似客户端是否共享同一批专家”；
- `tail_clients` 用来评估“尾部客户端是否受益”；
- `heterogeneity_by_client` 可选，用来分析“异质性与私有分支依赖度”的相关性。

若未提供 `tail_clients`，系统会按 `--case_b_tail_ratio`（默认 0.2）自动将最低精度客户端划为尾部。