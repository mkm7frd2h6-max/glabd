"""The reward SubgraphX gives a node coalition: its local Shapley value.

The Monte-Carlo estimate averages the change in one class's probability when
the coalition joins a random subset of its neighbourhood; a node left out
keeps its edges and gets zero features, as in the reference.
"""

from __future__ import annotations

from typing import Callable
import copy

import networkx as nx
import numpy as np
import torch

ValueFunction = Callable[[torch.Tensor], torch.Tensor]


def class_probability(
    model: torch.nn.Module,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    target_class: int,
) -> ValueFunction:
    """target_class's probability on masked copies of one graph, as a function.

    The function maps [S, n] node masks to the [S] probabilities of the
    copies whose masked-out nodes carry zero features; each copy is scored as
    a graph of its own.
    """
    num_nodes = x.size(0)

    def value(masks: torch.Tensor) -> torch.Tensor:
        copies = masks.size(0)

        features = (x.unsqueeze(0) * masks.unsqueeze(2)).reshape(copies * num_nodes, -1)

        offsets = torch.arange(copies, device=x.device) * num_nodes

        edges = (edge_index.unsqueeze(0) + offsets.view(-1, 1, 1)).permute(1, 0, 2)

        batch = torch.arange(copies, device=x.device).repeat_interleave(num_nodes)

        with torch.no_grad():

            logits = model(features, edges.reshape(2, -1), batch)

        return torch.softmax(logits, dim=-1)[:, target_class]

    return value


def mc_l_shapley(
    coalition: list[int],
    graph: nx.DiGraph,
    value: ValueFunction,
    local_radius: int,
    sample_num: int,
    rng,
    device: torch.device,
) -> float:
    """Monte-Carlo estimate of a coalition's local Shapley value.

    The coalition is one player among the nodes within local_radius - 1 hops
    of it; each sample draws an order of the players and compares the value
    with and without the coalition on the players before it. Nodes outside
    the neighbourhood are always present.

    Args:
        coalition: Node ids of the coalition.
        graph: The graph as a directed networkx graph with both directions.
        value: Maps [S, n] node masks to [S] class probabilities.
        local_radius: Hops of the local region, the coalition counting as the
            first.
        sample_num: Number of sampled orders.
        rng: Source of randomness with a permutation method.
        device: Device the masks are created on.
    """
    num_nodes = graph.number_of_nodes()

    local_region = copy.copy(coalition)

    for _ in range(local_radius - 1):

        neighbours: list[int] = []

        for node in local_region:

            neighbours += list(graph.neighbors(node))

        local_region += neighbours

        local_region = list(set(local_region))

    placeholder = num_nodes

    others = [node for node in local_region if node not in coalition]

    exclude = np.ones((sample_num, num_nodes), dtype=np.float32)

    for sample in range(sample_num):

        order = rng.permutation(np.array(others + [placeholder]))

        before = order[: np.where(order == placeholder)[0][0]]

        exclude[sample, local_region] = 0.0

        exclude[sample, before] = 1.0

    include = exclude.copy()

    include[:, coalition] = 1.0

    gain = value(torch.from_numpy(include).to(device)) - value(torch.from_numpy(exclude).to(device))

    return float(gain.mean())
