"""UGBA's poison-node selection: the cluster and cluster+degree heuristics."""

from __future__ import annotations

from torch_geometric.utils import degree
from sklearn.cluster import KMeans
import torch

from src.utils.node_poison_helper import poison_pool, select_poison_nodes


def _max_norm(values: torch.Tensor) -> torch.Tensor:
    """Rescale 1-D scores to [0, 1]; a constant input gives all zeros."""
    v_min, v_max = values.min(), values.max()

    span = v_max - v_min

    if span <= 0:

        return torch.zeros_like(values)

    return (values - v_min) / span


def select_poison_nodes_clustered(
    data,
    embeddings: torch.Tensor,
    target_class: int,
    num_poison: int,
    num_poison_ratio: float,
    seed: int,
    method: str,
    dis_weight: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select poison nodes by the cluster or cluster + degree heuristic.

    Candidates are scored by

        max_norm(distance to own cluster centre) + dis_weight * max_norm(degree)

    (the degree term under "cluster_degree" only), and the n_attach lowest
    scores are taken, as in the reference. Unlike the reference, which draws
    from the unlabelled pool, the candidates are poison_pool's, so all node
    attacks share one pool and budget; "random" is select_poison_nodes.

    Args:
        data: The single training graph.
        embeddings: [N, D] selection-encoder embeddings on the CPU; the
            clusters are fitted on the training rows only.
        target_class: Backdoor target class, excluded from the pool.
        num_poison: Number of poison nodes; wins when positive.
        num_poison_ratio: Share of the pool, used when num_poison is 0.
        seed: Seed of KMeans and of the random draw.
        method: "random", "cluster" or "cluster_degree".
        dis_weight: Weight of the degree term.

    Returns:
        (idx_train, idx_attach) index tensors.
    """

    if method == "random":

        return select_poison_nodes(data, target_class, num_poison, num_poison_ratio, seed)

    idx_train, non_target, n_attach = poison_pool(data, target_class, num_poison, num_poison_ratio)

    embeddings = embeddings.detach().cpu()

    num_clusters = min(int(data.y.max().item()) + 1, len(idx_train))

    kmeans = KMeans(n_clusters=num_clusters, random_state=seed, n_init=10)

    kmeans.fit(embeddings[idx_train].numpy())

    cluster_ids = kmeans.predict(embeddings.numpy())

    centres = torch.as_tensor(kmeans.cluster_centers_[cluster_ids], dtype=embeddings.dtype)

    distances = torch.linalg.norm(embeddings - centres, dim=1)

    scores = _max_norm(distances[non_target])

    if method == "cluster_degree":

        degrees = degree(data.edge_index[0], num_nodes=data.num_nodes) + degree(data.edge_index[1], num_nodes=data.num_nodes)

        scores = scores + dis_weight * _max_norm(degrees[non_target])

    ranking = torch.argsort(scores)

    return idx_train, non_target[ranking[:n_attach]]
