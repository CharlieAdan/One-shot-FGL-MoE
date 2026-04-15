import time

import numpy as np
import torch
from torch_geometric.data import Data

from algorithm import get_client, get_server
from backbone import get_model
from datasets.dataset_loader import load_dataset
from datasets.partition import dirichlet_partitioner, get_subgraph_by_node
from datasets.processing import (
    split_train_val,
    split_train_val_test,
    split_train_val_test_inductive,
)
from utils.logger import DefaultLogger
from utils.subgraph_evaluator import summarize_subgraph


class TaskFlow:
    def __init__(self, args):
        self.args = args
        self.device = torch.device(
            "cuda:" + str(args.device_id) if torch.cuda.is_available() else "cpu"
        )
        exp_name = (
            time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())
            + "-"
            + args.task
            + "-"
            + args.dataset
            + "-"
            + args.fed_algorithm
            + "-MOE"
        )
        self.logger = DefaultLogger(exp_name, args.logs_dir)
        self.server = self._build_pipeline()

    def _build_pipeline(self):
        if self.args.task != "node_classification":
            raise NotImplementedError(
                "Current TaskFlow rewrite only supports node_classification."
            )
        if self.args.skew_type != "label_skew":
            raise NotImplementedError(
                "Current TaskFlow rewrite only supports label_skew."
            )

        return self._build_from_global_dataset()

    def _make_server_model(self, input_dim, out_dim):
        server_model = get_model(
            self.args.model,
            input_dim,
            self.args.hidden_dim,
            out_dim,
            self.args.num_layers,
            self.args.dropout,
        )
        server_model.to(self.device)
        return server_model

    def _make_clients(self, clients_data, input_dim, out_dim):
        clients = []
        for client_data in clients_data:
            client_model = get_model(
                self.args.model,
                input_dim,
                self.args.hidden_dim,
                out_dim,
                self.args.num_layers,
                self.args.dropout,
            )
            client_model.to(self.device)
            client_data.to(self.device)
            client = get_client(
                self.args.fed_algorithm, self.args, client_model, client_data
            )
            clients.append(client)
        return clients

    def _merge_clients_as_eval_graph(self, clients_data):
        x_list, y_list, edge_list = [], [], []
        train_mask_list, val_mask_list, test_mask_list = [], [], []

        offset = 0
        for data in clients_data:
            num_nodes = data.num_nodes
            x_list.append(data.x)
            y_list.append(data.y)
            if data.edge_index.numel() > 0:
                edge_list.append(data.edge_index + offset)

            if hasattr(data, "train_mask"):
                train_mask_list.append(data.train_mask)
            else:
                train_mask_list.append(torch.zeros(num_nodes, dtype=torch.bool))
            if hasattr(data, "val_mask"):
                val_mask_list.append(data.val_mask)
            else:
                val_mask_list.append(torch.zeros(num_nodes, dtype=torch.bool))
            if hasattr(data, "test_mask"):
                test_mask_list.append(data.test_mask)
            else:
                test_mask_list.append(torch.zeros(num_nodes, dtype=torch.bool))

            offset += num_nodes

        edge_index = (
            torch.cat(edge_list, dim=1)
            if len(edge_list) > 0
            else torch.empty((2, 0), dtype=torch.long)
        )
        merged = Data(
            x=torch.cat(x_list, dim=0),
            edge_index=edge_index,
            y=torch.cat(y_list, dim=0),
        )
        merged.train_mask = torch.cat(train_mask_list, dim=0)
        merged.val_mask = torch.cat(val_mask_list, dim=0)
        merged.test_mask = torch.cat(test_mask_list, dim=0)
        return merged

    def _print_client_subgraph_summary(self, clients_data):
        if not bool(getattr(self.args, "print_client_subgraph_stats", True)):
            return
        print("client subgraph summary:")
        for cid, client_data in enumerate(clients_data):
            stat = summarize_subgraph(client_data)
            print(
                "cid={} nodes={} edges={} avg_degree={:.2f} homophily={:.4f}".format(
                    cid,
                    stat["num_nodes"],
                    stat["num_edges"],
                    stat["avg_degree"],
                    stat["homophily"],
                )
            )

    def _build_from_global_dataset(self):
        dataset = load_dataset(
            self.args.train_val_test_split, self.args.dataset_dir, self.args.dataset
        )
        self.dataset = dataset

        input_dim = dataset.num_node_features
        out_dim = int(len(np.unique(dataset.y.tolist())))
        self.args.num_classes = out_dim
        self.args.lambda_r = self.args.lambda_r * self.args.r_scale
        self.args.lambda_n = self.args.lambda_n * self.args.n_scale
        self.args.lambda_f = self.args.lambda_f * self.args.f_scale

        server_model = self._make_server_model(input_dim, out_dim)

        if self.args.dataset_split_metric == "transductive":
            clients_nodes = dirichlet_partitioner(
                dataset,
                self.args.num_clients,
                self.args.dirichlet_alpha,
                self.args.least_samples,
                self.args.dirichlet_try_cnt,
                plot_partition=bool(getattr(self.args, "plot_client_label_hist", True)),
            )
            clients_data = [
                get_subgraph_by_node(dataset, clients_nodes[i])
                for i in range(len(clients_nodes))
            ]
            clients_data = [
                split_train_val_test(clients_data[i], self.args.train_val_test_split)
                for i in range(len(clients_data))
            ]
            self._print_client_subgraph_summary(clients_data)
            clients = self._make_clients(clients_data, input_dim, out_dim)

            server_nodes = []
            for data in clients_data:
                for node in range(len(data.global_map)):
                    if bool(data.test_mask[node]):
                        server_nodes.append(data.global_map[node])
            server_nodes = sorted(list(set(server_nodes)))

            if len(server_nodes) == 0:
                server_data = self._merge_clients_as_eval_graph(clients_data)
            else:
                server_data = get_subgraph_by_node(dataset, server_nodes)
                server_data.test_mask = torch.ones(len(server_nodes), dtype=torch.bool)

            server_data.to(self.device)
            return get_server(
                self.args.fed_algorithm,
                self.args,
                clients,
                server_model,
                server_data,
                self.logger,
            )

        if self.args.dataset_split_metric == "inductive":
            test_data, train_val_data = split_train_val_test_inductive(
                dataset, self.args.train_val_test_split
            )
            clients_nodes = dirichlet_partitioner(
                train_val_data,
                self.args.num_clients,
                self.args.dirichlet_alpha,
                self.args.least_samples,
                self.args.dirichlet_try_cnt,
                plot_partition=bool(getattr(self.args, "plot_client_label_hist", True)),
            )
            clients_data = [
                get_subgraph_by_node(train_val_data, clients_nodes[i])
                for i in range(len(clients_nodes))
            ]

            for i in range(len(clients_data)):
                clients_data[i] = split_train_val(
                    clients_data[i],
                    [
                        self.args.train_val_test_split[0],
                        self.args.train_val_test_split[1],
                    ],
                )

            self._print_client_subgraph_summary(clients_data)

            clients = self._make_clients(clients_data, input_dim, out_dim)
            test_data.to(self.device)
            return get_server(
                self.args.fed_algorithm,
                self.args,
                clients,
                server_model,
                test_data,
                self.logger,
            )

        raise ValueError(
            "Unsupported dataset_split_metric: " + str(self.args.dataset_split_metric)
        )

    def run(self):
        self.server.run()
