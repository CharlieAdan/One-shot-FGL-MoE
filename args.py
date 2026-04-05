import argparse
import os

parser = argparse.ArgumentParser()

parser.add_argument("--dataset", type=str, default="cora")
current_path = os.path.abspath(__file__)
dataset_path = os.path.join(os.path.dirname(current_path), "datasets")
root_dir = os.path.join(dataset_path, "raw_data")
if not os.path.exists(root_dir):
    os.makedirs(root_dir)
parser.add_argument("--dataset_dir", type=str, default=root_dir)
parser.add_argument("--case_data_dir", type=str, default=None)
parser.add_argument("--auto_build_case_data", action="store_true")
parser.add_argument("--case_build_force", action="store_true")
parser.add_argument("--case_a_base_dataset", type=str, default="cora")
parser.add_argument("--case_b_base_dataset", type=str, default="texas")
parser.add_argument("--case_mechanism_alpha", type=float, default=0.2)
parser.add_argument("--case_a_mix_sharpen", type=float, default=0.6)
parser.add_argument("--case_a_min_dominance", type=float, default=0.55)
parser.add_argument("--case_a_balance_dominant", type=int, default=1)
parser.add_argument("--case_a_balance_strength", type=float, default=0.5)
parser.add_argument("--case_num_families", type=int, default=3)
parser.add_argument("--case_feature_noise", type=float, default=0.2)
parser.add_argument("--case_topology_rewire", type=float, default=0.2)
parser.add_argument("--case_a_generation_mode", type=str, default="node_allocation")
parser.add_argument("--case_a_fully_synthetic", action="store_true")
parser.add_argument("--case_a_synthetic_graph_model", type=str, default="sbm")
parser.add_argument("--case_a_synthetic_num_nodes", type=int, default=2400)
parser.add_argument("--case_a_synthetic_num_classes", type=int, default=7)
parser.add_argument("--case_a_synthetic_feature_dim", type=int, default=128)
parser.add_argument("--case_a_synthetic_num_communities", type=int, default=4)
parser.add_argument("--case_a_synthetic_avg_degree", type=float, default=8.0)
parser.add_argument("--case_a_synthetic_homophily", type=float, default=0.8)
parser.add_argument("--case_a_synthetic_feature_noise", type=float, default=0.25)
parser.add_argument("--case_a_synthetic_latent_strength", type=float, default=0.8)
parser.add_argument("--case_a_synthetic_clients_per_mechanism", type=int, default=4)
parser.add_argument("--case_a_quality_min_score", type=float, default=0.6)
parser.add_argument("--case_a_quality_max_retries", type=int, default=6)
parser.add_argument("--case_boundary_quantile", type=float, default=0.75)
parser.add_argument("--case_heterophily_quantile", type=float, default=0.75)
parser.add_argument("--case_feature_community_quantile", type=float, default=0.65)
parser.add_argument("--case_community_fill_cap_ratio", type=float, default=1.0)
parser.add_argument("--case_allow_uneven_client_size", type=int, default=1)
parser.add_argument("--case_min_nodes_per_client", type=int, default=50)
parser.add_argument("--case_max_nodes_per_client_ratio", type=float, default=1.8)
parser.add_argument("--case_size_dirichlet_alpha", type=float, default=0.8)
parser.add_argument("--case_feature_kmeans_clusters", type=int, default=4)

log_path = os.path.join(os.path.dirname(current_path), "logs")
if not os.path.exists(log_path):
    os.makedirs(log_path)

parser.add_argument("--logs_dir", type=str, default=log_path)
# 邻域偏移任务     非IID划分方式有  label_skew, domain_skew, feature_skew, quantity_skew
parser.add_argument("--specified_domain_skew_task", type=str, default=None)
# 节点分类任务
parser.add_argument("--task", type=str, default="node_classification")
# 异质性划分方式  不同客户端有不同标签分布
parser.add_argument("--skew_type", type=str, default="label_skew")
parser.add_argument("--train_val_test_split", type=list, default=[0.2, 0.4, 0.4])
# 图学习的传导式（transductive 整张图结构能看到 只是部分节点没有标签 计算loss时不计算而已 我觉得）和归纳式（inductive 测试节点/图在训练时不可见）
parser.add_argument("--dataset_split_metric", type=str, default="transductive")
# 总通信轮数
parser.add_argument("--num_rounds", type=int, default=1)
parser.add_argument("--num_clients", type=int, default=10)
# 本地训练轮数
parser.add_argument("--T_L", type=int, default=100)
# 客户端采样率
parser.add_argument("--cl_sample_rate", type=float, default=1.0)
# 全局模型统一评估
parser.add_argument("--evaluation_mode", type=str, default="global")
# 算法名称
parser.add_argument("--fed_algorithm", type=str, default="GHOST")
# 神经网络类型
parser.add_argument("--model", type=str, default="GCN")
parser.add_argument("--hidden_dim", type=int, default=128)
parser.add_argument("--num_layers", type=int, default=2)
parser.add_argument("--dropout", type=float, default=0.3)
# feature-loss  正则缩放  这三个独特属于GHOST的超参数  其他算法不需要设置
parser.add_argument("--f_scale", type=float, default=1)
parser.add_argument("--r_scale", type=float, default=1e-11)
parser.add_argument("--n_scale", type=float, default=1e-11)
parser.add_argument("--learning_rate", type=float, default=0.005)
parser.add_argument("--weight_decay", type=float, default=4e-4)

# MoE proposal parameters
parser.add_argument("--num_shared_experts", type=int, default=4)
parser.add_argument("--expert_rank", type=int, default=32)
parser.add_argument("--expert_dropout", type=float, default=0.1)
parser.add_argument("--expert_match_tau", type=float, default=0.75)
parser.add_argument("--global_bank_size", type=int, default=16)
parser.add_argument("--bank_weight_log_compress", type=int, default=1)
parser.add_argument("--private_residual_weight", type=float, default=0.3)
parser.add_argument("--router_temperature", type=float, default=0.7)
parser.add_argument("--router_temperature_final", type=float, default=0.25)
parser.add_argument("--router_temperature_schedule", type=str, default="linear")
parser.add_argument("--router_temperature_min_oneshot", type=float, default=0.2)
parser.add_argument("--routing_prior_mix", type=float, default=0.1)
parser.add_argument("--bank_blend", type=float, default=0.5)
parser.add_argument("--bank_blend_high", type=float, default=0.3)
parser.add_argument("--bank_sim_threshold_low", type=float, default=0.5)
parser.add_argument("--bank_sim_threshold_high", type=float, default=0.8)
parser.add_argument("--router_entropy_weight", type=float, default=0.003)
parser.add_argument("--router_balance_weight", type=float, default=0.03)
parser.add_argument("--router_entropy_weight_late", type=float, default=0.006)
parser.add_argument("--router_balance_weight_late", type=float, default=0.06)
parser.add_argument("--router_schedule_warmup_ratio", type=float, default=0.5)
parser.add_argument("--router_topk", type=int, default=2)
parser.add_argument("--router_topk_warmup_ratio", type=float, default=0.3)
parser.add_argument("--private_gate_enabled", type=int, default=1)
parser.add_argument("--expert_decorr_weight", type=float, default=0.0)
parser.add_argument("--expert_decorr_margin", type=float, default=0.2)
parser.add_argument("--router_supervision_weight", type=float, default=0.2)
parser.add_argument("--router_supervision_mode", type=str, default="kl")
parser.add_argument("--expert_anchor_weight", type=float, default=0.1)
parser.add_argument("--oneshot_curriculum_enabled", type=int, default=0)
parser.add_argument("--routing_prior_mix_start", type=float, default=0.0)
parser.add_argument("--routing_prior_mix_end", type=float, default=0.1)
# 生成器里面的噪声
parser.add_argument("--noise_dim", type=int, default=64)
parser.add_argument("--M", type=int, default=3)
# 生成器训练轮数
parser.add_argument("--T_G", type=int, default=5)
# GHOST的损失函数中各项的权重  这四个超参数也独特属于GHOST算法
parser.add_argument("--lambda_d", type=float, default=0.05)
parser.add_argument("--lambda_f", type=float, default=0.1)
parser.add_argument("--lambda_r", type=float, default=1)
parser.add_argument("--lambda_n", type=float, default=1)


parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--device_id", type=int, default=0)
# 非iid划分参数  Dirichlet分布的alpha参数  alpha越小越不均匀  alpha越大越均匀
parser.add_argument("--dirichlet_alpha", type=float, default=0.05)
# 约束最小数量  每个客户端至少有多少个样本  alpha越小越不均匀  alpha越大越均匀
parser.add_argument("--least_samples", type=int, default=5)
# 最大划分重试次数
parser.add_argument("--dirichlet_try_cnt", type=int, default=10000)


args = parser.parse_args()
