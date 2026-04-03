# 2026/04/02/.1
## 未修改一 
你这次输出里没有致命错误，程序已跑完并给出结果（test_acc 0.4647）。
真正的问题主要是下面这些，按优先级排：

潜在逻辑问题：参数重要性可能被“历史梯度污染”
定义位置：utils.py:153
调用位置：GHOST.py:59
原因：compute_criterion 里直接 backward，但调用前没有先清梯度；param.grad 可能包含之前步骤残留，导致 criterion 不是“当前伪图的纯梯度”。
影响：retention 权重估计可能偏移，训练稳定性和收敛会受影响。
PyTorch 兼容性警告：非 tuple 多维索引将来会变行为/报错
位置：dataset_loader.py:73
位置：dataset_loader.py:74
位置：dataset_loader.py:75
原因：train_mask[[...]] 这种写法已被标记弃用。
影响：当前可跑，后续 PyTorch 版本可能报错或结果变了。
PyTorch 兼容性警告：对非 2D 张量使用 .T 已弃用路径
位置：utils.py:165
原因：这里的 (h_i @ conv1_weight) 大概率不是 2D，.T 会走将弃用语义。
影响：未来版本可能报错；且这段在边循环里，性能也偏慢。
第三方包告警：outdated 依赖 pkg_resources（即将移除）
触发源是 ogb 依赖链里的 outdated，不是你项目核心代码直接写的问题。
影响：只是告警，不影响本次训练。
补充

你之前问的 torch 版本被改，是因为 uv 解析到了 CPU 版本；这和这次训练日志本身无关，但会影响后续性能与算子兼容。
你在子目录跑是成功的；在仓库根目录跑 main.py 报错通常是入口路径不对（根目录和子目录不是同一个入口脚本）。
如果你要，我可以下一步直接帮你改这 3 处代码（索引、.T、criterion 梯度污染）并再跑一遍，做到无这些警告。

## 修改一
修改文件：set_seed.py
保留原有调用方式不变（main 里原来的 set_random_seed(args.seed) 还能直接用）
新增了确定性设置，核心包括：
CUDA 可用时再设置 cuda 种子，避免无 CUDA 环境下不必要调用
开启 cudnn deterministic，关闭 cudnn benchmark
关闭 TF32（减少不同硬件/内核路径带来的波动）
启用 torch.use_deterministic_algorithms(True)
### 结果
![alt text](image.png) 可复现

## 未修改二 
dataloader
为什么会这样：

这段函数以前很可能是多次划分场景，常见写法是 train_mask[i][indices]。
后来当前版本把 mask 做成一维（train_mask 只有 num_nodes），但改动时留下了外层列表，变成 train_mask[[indices]]。
旧版本还能跑，现在只是警告；后续版本可能行为变化或报错。
所以你的判断是对的：它不像是“有明确收益的双括号设计”，更像迁移过程中的残留。

## 修改二
已应用最小补丁，只改了一行：
在 utils.py:157 的 compute_criterion 开头加入
model.zero_grad(set_to_none=True)
效果是：每次计算参数重要性前先清空旧梯度，避免历史梯度污染；其余训练逻辑完全不变。

### 结果
没变
loss  1.4812
acc  0.4647



## 修改三
加了数据集扰动的构建方式


### 问题
要考虑fairness在训练过程中的损失设计


四、但现在还不能说得太满

虽然比之前强很多，但我建议你不要把 Case A 说成“已经完全证明了 proposal 的机制主张”。原因有三点。

1）它评估的是 proxy，不是严格的因果识别

现在评的是：

routing signature 和 oracle mixture 的相关性
dominant label 对齐
cluster purity

这些都很有用，但它们本质上还是 proxy evidence，不是严格证明“某个 expert 就是某个 latent mechanism”。

2）expert slot 和 mechanism slot 的对齐是后验匹配出来的

因为用了匈牙利匹配去最大化绝对 Pearson 相关性，所以这个评估是在问：

“能不能找到一个对齐，使得它们看起来最像”

这很合理，但也意味着：

expert 语义不是天然固定的；
结果带有后验最优对齐色彩。

所以更准确地说，它证明的是：
模型学到的 expert/routing 结构与 oracle mechanism 存在显著可对齐性，而不是严格一一可解释。

3）还没有完成“不是参数量导致”的控制实验

你的 proposal 里还有一句很重要：

proposal 的优势来自恢复潜在异质结构机制，而不是简单增加参数量。

但目前 Case A 代码里我还没看到这种明确的对照：

同参数量但无 router / 无 matching / 无 private expert 的 baseline
或者 expert 数量增加但不做机制恢复设计的对照

所以 Case A 已经能支持“机制恢复在发生”，但还不够支撑：
“性能提升主要由机制恢复导致，而不是模型更大导致。”

二、这次为什么会变好

从 metadata 里看，Case A 的构造已经明显改善了：

case_mechanism_alpha = 0.2
case_a_mix_sharpen = 0.6
case_a_min_dominance = 0.55
case_a_balance_dominant = 1
case_a_balance_strength = 0.5

而且 dominant mechanism 分布现在更均衡：

community: 3
boundary: 3
heterophily: 2
feature: 2

这比之前那种 heterophily 一家独大要合理得多。
这正是为什么：

expert slot 不再全塌到同一个机制
routing 对齐准确率明显提升
signed correlation 变成正的

所以你的直觉是对的：
Case A 数据构造一旦更尖、更均衡，机制恢复评估就会更可信。