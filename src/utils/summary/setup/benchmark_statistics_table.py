"""tab:dataset_stats_graph: the benchmark statistics.

Read from the TU datasets themselves, not from a run.
"""

from __future__ import annotations

import numpy as np

from src.utils.summary.common.stored_results import GRAPH_DATASETS, StoredResults
from src.utils.summary.common.table_cells import half_up, row


def table_rows(results: StoredResults) -> list[str]:
    """The rows of tab:dataset_stats_graph, one per benchmark.

    Graphs and Classes are counted over the whole dataset. Nodes, Edges and
    Degree are means over its graphs: the node count, the undirected edge
    count (half the stored directed edges) and the mean degree of the graph,
    2 E / N. Features is the dimension of the node features.
    """
    lines = []

    for name in GRAPH_DATASETS:

        dataset = results.dataset(name)

        nodes = np.array([int(graph.num_nodes) for graph in dataset])

        directed = np.array([int(graph.edge_index.size(1)) for graph in dataset])

        lines.append(row(name, len(dataset), dataset.num_classes, half_up(nodes.mean(), 2), half_up((directed / 2).mean(), 2), half_up((directed / nodes).mean(), 2), dataset.num_node_features))

    return lines
