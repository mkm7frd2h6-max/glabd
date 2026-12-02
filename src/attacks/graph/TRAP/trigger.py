"""The TRAP trigger: gradient-guided edge flips.

Yang et al., "Transferable Graph Backdoor Attack" (RAID 2022). For each graph
a frozen surrogate gives the gradient of the target-class loss for every node
pair, and the pairs whose flip lowers that loss most are flipped: an absent
edge is inserted, a present one deleted.
"""

from __future__ import annotations

from src.utils.graph_poison_helper import splice_pattern_into_graph
from src.attacks.graph import GraphTrigger
from torch_geometric.data import Data
import torch.nn.functional as F
import torch.nn as nn
import numpy as np
import hashlib
import torch


def _graph_key(graph: Data) -> str:
    """The flip cache's key: a hash of the shapes and bytes of x and edges."""
    digest = hashlib.sha256()

    for tensor in (graph.x, graph.edge_index):

        digest.update(str(tuple(tensor.shape)).encode())

        digest.update(tensor.detach().cpu().numpy().tobytes())

    return digest.hexdigest()


class TRAPTrigger(GraphTrigger):
    """Input-specific topology trigger chosen by a surrogate's gradient.

    A pair's score is the gradient of the surrogate's target-class
    cross-entropy at the pair's adjacency entry, sign reversed for an absent
    edge, so a high score means flipping lowers the loss. The num_flips
    highest pairs are flipped at once, from one gradient. The surrogate is a
    submodule, saved with the trigger; the flips are cached per graph.

    Attributes:
        surrogate: The frozen classifier the gradient is taken through.
        num_flips: Node pairs flipped per graph.
        target_class: Class the loss pulls a graph towards.
        _flip_cache: Flips already chosen, keyed by _graph_key.
    """

    def __init__(self, surrogate_model: nn.Module, num_flips: int, target_class: int) -> None:
        """Store the surrogate, trained on the clean graphs, and the budget."""
        super().__init__()

        self.surrogate = surrogate_model

        self.num_flips = num_flips

        self.target_class = target_class

        self._flip_cache: dict[str, list[tuple[int, int]]] = {}

    def _pair_scores(self, graph: Data) -> np.ndarray:
        """Score each pair u < v, row-major, by how much a flip lowers the loss.

        Every pair is passed as an edge weighted by its adjacency entry, both
        directions sharing one weight. With a GCN surrogate, as the scripts
        pass, a zero-weight edge equals no edge, so the output is the clean
        graph's yet absent pairs get a gradient too.
        """
        device = next(self.surrogate.parameters()).device

        n = int(graph.num_nodes)

        row, col = torch.triu_indices(n, n, offset=1, device=device)

        edges = graph.edge_index.to(device)

        adjacency = torch.zeros(n, n, device=device)

        adjacency[edges[0], edges[1]] = 1.0

        present = torch.maximum(adjacency, adjacency.t())[row, col]

        self.surrogate.eval()

        with torch.enable_grad():

            weight = present.clone().requires_grad_(True)

            logits = self.surrogate(graph.x.to(device), torch.cat([torch.stack([row, col]), torch.stack([col, row])], dim=1), torch.zeros(n, dtype=torch.long, device=device), edge_weight=torch.cat([weight, weight]))

            loss = F.cross_entropy(logits, torch.tensor([self.target_class], device=device))

            (gradient,) = torch.autograd.grad(loss, weight)

        return (gradient * (2.0 * present - 1.0)).double().cpu().numpy()

    def _select_flips(self, graph: Data) -> list[tuple[int, int]]:
        """The node pairs to flip, highest score first, cached per graph.

        Scores within 1e-4 of the largest count as equal and are ordered by
        node pair, so pairs a symmetry makes equal do not depend on the
        gradient's last digit.

        Returns:
            num_flips pairs (u, v) with u < v, or every pair of a graph that
            has fewer.
        """
        key = _graph_key(graph)

        if key in self._flip_cache:

            return list(self._flip_cache[key])

        scores = self._pair_scores(graph)

        scale = float(np.abs(scores).max())

        if scale > 0:

            scores = np.round(scores / (scale * 1e-4))

        order = np.lexsort((np.arange(scores.size), -scores))[: self.num_flips]

        n = int(graph.num_nodes)

        row, col = np.triu_indices(n, k=1)

        flips = [(int(row[i]), int(col[i])) for i in order]

        self._flip_cache[key] = flips

        return list(flips)

    @staticmethod
    def _flipped(graph: Data, flips: list[tuple[int, int]]) -> Data:
        """The graph with each pair (u, v), u < v, of flips flipped."""
        hosts = sorted({node for pair in flips for node in pair})

        local = {node: i for i, node in enumerate(hosts)}

        edges = graph.edge_index.cpu().numpy()

        among = {(min(u, v), max(u, v)) for u, v in zip(edges[0].tolist(), edges[1].tolist()) if u != v and u in local and v in local}

        pattern = [(local[u], local[v]) for u, v in sorted(among ^ set(flips))]

        return splice_pattern_into_graph(graph, hosts, pattern)

    def apply(self, graph: Data, device) -> Data | None:
        """Flip the highest-scoring node pairs of one graph.

        The gradient is taken on the surrogate's device; device is unused.

        Returns:
            The triggered graph on the CPU, or None when the graph has fewer
            nodes than num_flips.
        """
        if int(graph.num_nodes) < self.num_flips:

            return None

        return self._flipped(graph, self._select_flips(graph))
