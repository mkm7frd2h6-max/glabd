"""The SBA trigger: one fixed Erdős–Rényi subgraph spliced into each graph.

Zhang et al., "Backdoor Attacks to Graph Neural Networks" (SACMAT'21). The
subgraph is drawn once; in each triggered graph it replaces the edges among
trigger_size host nodes chosen uniformly at random.
"""

from __future__ import annotations

from src.utils.graph_poison_helper import splice_pattern_into_graph
from src.attacks.graph import GraphTrigger
from torch_geometric.data import Data
import networkx as nx
import numpy as np
import hashlib
import random


class SBASubgraphTrigger(GraphTrigger):
    """Fixed-subgraph topology trigger for graph classification.

    A graph's hosts are drawn with its own seed, a hash of its sorted edge
    list and node count, plus seed, so a graph always gets the same hosts.

    Attributes:
        subgraph_edges: Edges of the trigger subgraph over node ids
            0 .. trigger_size - 1, each edge once.
        trigger_size: Number of host nodes, the node count of the subgraph.
        seed: Seed added to every graph's own seed.
    """

    def __init__(self, subgraph_edges: list[tuple[int, int]], trigger_size: int, seed: int) -> None:
        """Store the trigger subgraph and the seed of the host draws."""
        super().__init__()

        self.subgraph_edges = subgraph_edges

        self.trigger_size = trigger_size

        self.seed = seed

    @staticmethod
    def generate_subgraph(trigger_size: int, prob: float, seed: int) -> list[tuple[int, int]]:
        """The edges of a seeded Erdős–Rényi subgraph, redrawn until it has one.

        Returns:
            The edges (u, v) over node ids 0 .. trigger_size - 1.

        Raises:
            ValueError: If no edge can ever be drawn: fewer than two nodes or
                an edge probability of zero.
        """
        if trigger_size < 2 or prob <= 0:

            raise ValueError(f"A subgraph of {trigger_size} nodes at edge probability {prob} never has an edge; use --trigger_size 2 or more and --sba_prob above 0.")

        rng = random.Random(seed)

        graph = nx.erdos_renyi_graph(trigger_size, prob, seed=rng)

        while graph.number_of_edges() == 0:

            graph = nx.erdos_renyi_graph(trigger_size, prob, seed=rng)

        return [(int(u), int(v)) for u, v in graph.edges()]

    def apply(self, graph: Data, device) -> Data | None:
        """Splice the subgraph into one graph, on hosts drawn from its own seed.

        Returns:
            The triggered graph on the CPU, or None when the graph has fewer
            nodes than the subgraph.
        """
        num_nodes = int(graph.num_nodes)

        if num_nodes < self.trigger_size:

            return None

        edge_index = graph.edge_index.cpu().numpy()

        order = np.lexsort((edge_index[1], edge_index[0]))

        digest = hashlib.md5(edge_index[:, order].tobytes() + num_nodes.to_bytes(8, "little")).hexdigest()

        rng = np.random.default_rng((int(digest[:8], 16) + self.seed) % (2**32))

        hosts = [int(n) for n in rng.choice(num_nodes, size=self.trigger_size, replace=False)]

        return splice_pattern_into_graph(graph, hosts, self.subgraph_edges)
