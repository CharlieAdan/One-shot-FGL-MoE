import torch

def calculate_homophily(data):
    """
    Calculates the homophily ratio of a graph.
    Homophily is the fraction of edges that connect nodes with the same class label.
    
    Args:
        data (torch_geometric.data.Data): The graph data object, which must have 'edge_index' and 'y' attributes.
        
    Returns:
        float: The homophily ratio.
    """
    edge_index = data.edge_index
    labels = data.y
    
    num_edges = edge_index.shape[1]
    if num_edges == 0:
        return 0.0

    # Get the labels of the source and target nodes for each edge
    src_labels = labels[edge_index[0]]
    tgt_labels = labels[edge_index[1]]

    # Count how many edges connect nodes of the same class
    same_class_edges = (src_labels == tgt_labels).sum().item()

    homophily_ratio = same_class_edges / num_edges
    return homophily_ratio


def summarize_subgraph(data):
    num_nodes = int(data.num_nodes)
    num_edges = int(data.edge_index.shape[1])
    avg_degree = 0.0 if num_nodes <= 0 else float(2.0 * num_edges / max(num_nodes, 1))
    homophily = float(calculate_homophily(data))

    return {
        "num_nodes": num_nodes,
        "num_edges": num_edges,
        "avg_degree": avg_degree,
        "homophily": homophily,
    }
