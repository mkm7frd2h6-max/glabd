"""The Motif-Backdoor trigger: a fixed motif on the most influential nodes.

Zheng et al., "Motif-Backdoor: Rethinking the Backdoor Attack on Graph Neural
Networks from Motifs" (IEEE TCSS 2024), Motif-DC-B variant. The motif is
chosen once, by a census of the training graphs; its hosts are chosen per
graph by a frozen shadow classifier among the highest-degree nodes.
"""

from __future__ import annotations

from src.utils.graph_poison_helper import splice_pattern_into_graph
from src.attacks.graph import GraphTrigger
from torch_geometric.utils import subgraph
from torch_geometric.data import Data
from collections.abc import Sequence
import torch.nn as nn
import hashlib
import torch

MOTIF_EDGES: dict[str, list[tuple[int, int]]] = {
    "M31": [(0, 1), (0, 2)],
    "M32": [(0, 1), (0, 2), (1, 2)],
    "M41": [(0, 1), (1, 2), (2, 3)],
    "M42": [(0, 1), (0, 2), (0, 3)],
    "M43": [(0, 1), (1, 2), (2, 3), (3, 0)],
    "M44": [(0, 1), (1, 2), (2, 3), (0, 2)],
    "M45": [(0, 1), (1, 2), (2, 3), (0, 2), (1, 3)],
    "M46": [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (1, 3)],
}
"""Edges of the 3- and 4-node motifs; a name's second digit is its size."""


class MotifTrigger(GraphTrigger):
    """Fixed-motif topology trigger with model-chosen host nodes.

    The motif comes from choose_motif, on the training graphs only. The
    shadow is a submodule, saved with the trigger, and the hosts are cached
    per graph, since each choice costs a forward pass per candidate.

    Attributes:
        motif_edges: Edges of the motif over node ids 0 .. trigger_size - 1,
            each edge once.
        trigger_size: Number of host nodes, the node count of the motif.
        dc_num: Number of highest-degree candidates that are scored.
        surrogate: The frozen shadow classifier that scores the candidates.
        _paper_host_cache: Hosts already chosen, keyed by a hash of the
            graph's features and edges.
    """

    def __init__(self, motif_edges: list[tuple[int, int]], trigger_size: int, surrogate_model: nn.Module, dc_num: int) -> None:
        """Store the motif, the shadow and the candidate pool size."""
        super().__init__()

        self.motif_edges = motif_edges

        self.trigger_size = trigger_size

        self.dc_num = dc_num

        self.surrogate = surrogate_model

        self._paper_host_cache: dict[str, list[int]] = {}

    @staticmethod
    def count_motifs(graph: Data) -> dict[str, int]:
        """Count each connected induced 3- and 4-node graphlet of a graph once.

        A graphlet's motif is told by its sorted degree sequence; self-loops
        are ignored.

        Returns:
            The count of each motif, keyed by the names of MOTIF_EDGES.
        """
        neighbors = [set() for _ in range(int(graph.num_nodes))]

        for u, v in graph.edge_index.t().tolist():

            if u != v:

                neighbors[u].add(v)

                neighbors[v].add(u)

        signatures = {}

        for name, edges in MOTIF_EDGES.items():

            degrees = [0] * int(name[1])

            for u, v in edges:

                degrees[u] += 1

                degrees[v] += 1

            signatures[tuple(sorted(degrees))] = name

        counts = dict.fromkeys(MOTIF_EDGES, 0)

        for root in range(len(neighbors)):

            level = {(root,)}

            for size in range(2, 5):

                expanded = set()

                for nodes in level:

                    candidates = set().union(*(neighbors[u] for u in nodes))

                    for node in candidates:

                        if node > root and node not in nodes:

                            expanded.add(tuple(sorted((*nodes, node))))

                level = expanded

                if size >= 3:

                    for nodes in level:

                        members = set(nodes)

                        signature = tuple(sorted(len(neighbors[u] & members) for u in nodes))

                        counts[signatures[signature]] += 1

        return counts

    @staticmethod
    def choose_motif(graphs: Sequence[Data], target_class: int) -> str:
        """The motif the paper's priorities pick from the training graphs.

        A motif ranks first when it never occurs in the graphs, then when its
        mean count per graph is higher in the target class than in the other
        classes, then by its number of edges; a remaining tie goes to the
        alphabetically first name.

        Returns:
            The chosen motif's name, a key of MOTIF_EDGES.
        """
        groups: dict[str, list[dict[str, int]]] = {"target": [], "other": []}

        for index, graph in enumerate(graphs):

            groups["target" if int(graph.y) == target_class else "other"].append(MotifTrigger.count_motifs(graph))

            if (index + 1) % 100 == 0:

                print(f"Motif census: {index + 1}/{len(graphs)}", flush=True)

        def rank(name: str) -> tuple[bool, bool, int]:

            totals = {key: sum(row[name] for row in rows) for key, rows in groups.items()}

            means = {key: total / len(groups[key]) for key, total in totals.items()}

            return sum(totals.values()) == 0, means["target"] > means["other"], len(MOTIF_EDGES[name])

        return max(sorted(MOTIF_EDGES), key=rank)

    @torch.no_grad()
    def _select_hosts(self, graph: Data) -> list[int]:
        """Choose the host nodes of one graph, or return the ones chosen before.

        Of the dc_num highest-degree nodes, ties broken by the lower node id,
        the trigger_size whose deletion changes the shadow's class
        probabilities most (L1 distance) are chosen, again with ties broken by
        the lower node id.

        Returns:
            The host node ids, the most influential first.
        """
        digest = hashlib.sha256()

        for tensor in (graph.x, graph.edge_index):

            digest.update(str(tuple(tensor.shape)).encode())

            digest.update(tensor.detach().cpu().numpy().tobytes())

        key = digest.hexdigest()

        if key in self._paper_host_cache:

            return list(self._paper_host_cache[key])

        device = next(self.surrogate.parameters()).device

        x = graph.x.to(device)

        edges = graph.edge_index.to(device)

        n = int(graph.num_nodes)

        degree = torch.bincount(edges[0], minlength=n).cpu().tolist()

        candidates = sorted(range(n), key=lambda i: (-degree[i], i))[: self.dc_num]

        self.surrogate.eval()

        clean = self.surrogate(x, edges, torch.zeros(n, dtype=torch.long, device=device)).softmax(-1)

        scores = {}

        for node in candidates:

            keep = torch.arange(n, device=device) != node

            pruned_edges, _ = subgraph(keep, edges, relabel_nodes=True, num_nodes=n)

            pruned = self.surrogate(x[keep], pruned_edges, torch.zeros(n - 1, dtype=torch.long, device=device)).softmax(-1)

            scores[node] = float((pruned - clean).abs().sum())

        hosts = sorted(candidates, key=lambda i: (-scores[i], i))[: self.trigger_size]

        self._paper_host_cache[key] = hosts

        return list(hosts)

    def apply(self, graph: Data, device) -> Data | None:
        """Splice the motif into one graph, on its model-chosen host nodes.

        Returns:
            The triggered graph on the CPU, or None when the graph has fewer
            nodes than the motif.
        """
        if int(graph.num_nodes) < self.trigger_size:

            return None

        return splice_pattern_into_graph(graph, self._select_hosts(graph), self.motif_edges)
