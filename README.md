# GHOST: Generalizable One-Shot Federated Graph Learning with Proxy-Based Topology Knowledge Retention

# Abstract

Federated Graph Learning (FGL) proposes an effective approach to collaboratively training Graph Neural Networks (GNNs) while maintaining privacy. Nevertheless, communication efficiency becomes a critical bottleneck in environments with limited resources. In this context, one-shot FGL emerges as a promising solution by restricting communication to a single round. However, prevailing FGL methods face two key challenges in the one-shot setting: 1) They heavily rely on gradual personalized optimization over multiple rounds, undermining the capability of the global model to efficiently generalize across diverse graph structures.
2) They are prone to overfitting to local data distributions due to extreme structural bias, leading to catastrophic forgetting. To address these issues, we introduce **GHOST**, an innovative one-shot FGL framework. In GHOST, we establish a proxy model for each client to leverage diverse local knowledge and integrate it to train the global model. During training, we compute the Topology-Consistency Criterion to identify and consolidate parameters essential for capturing topological knowledge, thereby mitigating catastrophic forgetting. Extensive experiments on real-world tasks demonstrate the superiority and generalization capability of GHOST.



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