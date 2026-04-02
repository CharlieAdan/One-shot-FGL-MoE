1.画出骨架图
taskflow:
datasets/dataset_loader加载数据
backbone/GCN构造层和模型
BaseServer里面会触发本地训练  实际模型在GHOST里面
upload aggregation同时都在这里触发
不过upload就是基类的在这里输出test   aggregation是GHOST类重写了 
（Q:本地模型没计算最佳val保存）


2.看具体alogrithm：
base  GHOST
client server


3.基座模型
taskflow->backbone(get_model) 


仓库都是args文件参数驱动
algorithm 目录承载方法逻辑


# MOE_BASE_GHOST文档

## 五步流程图

流程图（只保留 5 步）

1) 数据怎么进来
main.py -> TaskFlow -> load_dataset -> 划分 clients/server_data

2) client 本地训练在哪
BaseServer.run 中循环调用 clients[cid].train()

3) 上传什么
客户端训练后的参数/生成器知识（按算法不同）

4) server 怎么整合
server.aggregate 执行聚合（GHOST 重写 aggregate）

5) 最后怎么评估
BaseServer.global_evaluate 在 test_mask 上算 loss/acc


## 五步对应代码

1) 数据怎么进来
- MOE_BASE_GHOST/main.py:8 创建 TaskFlow
- MOE_BASE_GHOST/utils/taskflow.py:21 调 load_dataset
- MOE_BASE_GHOST/utils/taskflow.py:40,50 构造并收集 clients
- MOE_BASE_GHOST/utils/taskflow.py:61 构造 server

2) client 本地训练在哪
- MOE_BASE_GHOST/algorithm/Base.py:35 在 server 侧触发本地训练循环
- MOE_BASE_GHOST/algorithm/GHOST.py:106 GHOSTClient.train 实现训练逻辑

3) 上传什么
- FedAvg 路径：上传的是 client.model.parameters()
	位置：MOE_BASE_GHOST/algorithm/Base.py:57
- GHOST 路径：服务器使用 self.clients[cid].generator 进行知识整合
	位置：MOE_BASE_GHOST/algorithm/GHOST.py:46

4) server 怎么整合
- GHOST 聚合主逻辑：MOE_BASE_GHOST/algorithm/GHOST.py:32
- 基类 FedAvg 聚合：MOE_BASE_GHOST/algorithm/Base.py:53

5) 最后怎么评估
- MOE_BASE_GHOST/algorithm/Base.py:63 global_evaluate


## 你要改的位置（定位清单）

1) backbone 在哪
- 模型入口工厂：MOE_BASE_GHOST/backbone/__init__.py:18 def get_model(...)
- 具体 GCN 模型实现：MOE_BASE_GHOST/backbone/GCN.py

2) 上传对象在哪构造
- client 对象构造：MOE_BASE_GHOST/utils/taskflow.py:49
- client 放入上传池（clients 列表）：MOE_BASE_GHOST/utils/taskflow.py:50
- server 读取上传对象（GHOST）：MOE_BASE_GHOST/algorithm/GHOST.py:46
- server 读取上传对象（FedAvg 参数）：MOE_BASE_GHOST/algorithm/Base.py:57

3) server aggregation 在哪
- GHOST 聚合实现：MOE_BASE_GHOST/algorithm/GHOST.py:32
- 基类聚合实现：MOE_BASE_GHOST/algorithm/Base.py:53


## 备注

- 入口链路：main.py:8-9 -> taskflow.py:85-86 -> server.run()
- 随机种子设置入口：main.py:7