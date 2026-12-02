"""DPSBATrigger: the trained generators and the placement model behind apply.

The trigger replaces a small region of a graph, chosen by a frozen copy of
the clean surrogate (the paper's Eq. 3): its edges and feature rows are
cleared and the generators write new ones. Training calls the same static
methods, so a region is handled the same way in training and at inference.
"""

from __future__ import annotations

import hashlib

from torch_geometric.utils import dense_to_sparse, subgraph, to_dense_adj
from torch_geometric.data import Batch, Data
import torch.nn as nn
import numpy as np
import torch

from src.attacks.graph import GraphTrigger


class DPSBATrigger(GraphTrigger):
    """Generated trigger placed on the nodes the clean surrogate relies on.

    The generators and the placement model are submodules, so they are saved
    and restored with the trigger.

    Attributes:
        toponet: Trained topology generator.
        featnet: Trained feature generator.
        placement: Frozen clean surrogate that ranks the candidate nodes.
        max_num_nodes: Padding dimension; larger graphs are declined.
        trigger_size: Nodes in the trigger region.
    """

    def __init__(
        self,
        toponet: nn.Module,
        featnet: nn.Module,
        placement: nn.Module,
        max_num_nodes: int,
        num_features: int,
        topo_thrd: float,
        feat_activation: str,
        trigger_size: int,
    ) -> None:
        """Store the networks with their inference settings.

        The pickled trigger is loaded without a DPSBAParams, so everything
        apply reads is kept here.

        Args:
            toponet: Trained topology generator.
            featnet: Trained feature generator.
            placement: Frozen clean surrogate.
            max_num_nodes: Padding dimension.
            num_features: Number of node features.
            topo_thrd: Threshold binarising the topology output.
            feat_activation: Activation of featnet.
            trigger_size: Nodes in the trigger region.
        """
        super().__init__()

        self.toponet = toponet

        self.featnet = featnet

        self.placement = placement

        self.max_num_nodes = max_num_nodes

        self.num_features = num_features

        self.topo_thrd = topo_thrd

        self.feat_activation = feat_activation

        self.trigger_size = trigger_size

        self._group_cache: dict[str, list[int] | None] = {}

    @staticmethod
    @torch.no_grad()
    def select_trigger_nodes(
        surrogate: nn.Module,
        graph: Data,
        trigger_size: int,
    ) -> list[int] | None:
        """Choose the nodes of one graph that the trigger replaces.

        Of the 2 * trigger_size highest-degree nodes, the trigger_size whose
        deletion changes the surrogate's class probabilities most (L1) are
        kept; scores within 1e-4 of the largest go to the lower node index.

        Returns:
            The region's node indices in ascending order, or None when the
            graph has fewer than trigger_size nodes.
        """
        num_nodes = int(graph.num_nodes)

        if num_nodes < trigger_size:

            return None

        device = next(surrogate.parameters()).device

        x = graph.x.float().to(device)

        edges = graph.edge_index.to(device)

        degree = torch.bincount(edges[0], minlength=num_nodes).cpu().tolist()

        candidates = sorted(range(num_nodes), key=lambda i: (-degree[i], i))

        candidates = candidates[: 2 * trigger_size]

        if len(candidates) == trigger_size:

            return sorted(candidates)

        surrogate.eval()

        clean = surrogate(x, edges, torch.zeros(num_nodes, dtype=torch.long, device=device)).softmax(-1)

        pruned = []

        for node in candidates:

            keep = torch.arange(num_nodes, device=device) != node

            pruned_edges, _ = subgraph(keep, edges, relabel_nodes=True, num_nodes=num_nodes)

            pruned.append(Data(x=x[keep], edge_index=pruned_edges))

        batch = Batch.from_data_list(pruned)

        removed = surrogate(batch.x, batch.edge_index, batch.batch).softmax(-1)

        scores = (removed - clean).abs().sum(-1).double().cpu().numpy()

        scale = float(scores.max())

        if scale > 0:

            scores = np.round(scores / (scale * 1e-4))

        order = np.lexsort((np.asarray(candidates), -scores))[:trigger_size]

        return sorted(candidates[i] for i in order)

    @staticmethod
    def clear_trigger_region(
        adjacency: torch.Tensor,
        features: torch.Tensor,
        group,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Copies of adjacency and features with the region group cleared.

        The edges among the group's nodes are cut and their rows zeroed.
        """
        index = torch.as_tensor(list(group), dtype=torch.long, device=adjacency.device)

        adjacency = adjacency.clone().float()

        adjacency[index.unsqueeze(1), index.unsqueeze(0)] = 0.0

        features = features.clone().float()

        features[index] = 0.0

        return adjacency, features

    @staticmethod
    def generator_inputs(
        adjacency: torch.Tensor,
        features: torch.Tensor,
        max_num_nodes: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The generators' inputs of one cleared graph, zero-padded.

        The topology input is A + A @ A binarised, with its diagonal zeroed,
        and the feature input that matrix times the features.

        Returns:
            (topo_input, feat_input) of shapes [max_num_nodes, max_num_nodes]
            and [max_num_nodes, num_features], on the inputs' device.
        """
        num_nodes = adjacency.shape[0]

        topo_input = adjacency.clone().detach().float()

        topo_input = topo_input + torch.mm(topo_input, topo_input)

        topo_input = torch.where(topo_input > 0, torch.ones_like(topo_input), torch.zeros_like(topo_input))

        topo_input.fill_diagonal_(0.0)

        feat_input = torch.mm(topo_input, features.float())

        padded_topo = torch.zeros(max_num_nodes, max_num_nodes, device=adjacency.device)

        padded_topo[:num_nodes, :num_nodes] = topo_input

        padded_feat = torch.zeros(max_num_nodes, features.shape[1], device=features.device)

        padded_feat[:num_nodes] = feat_input

        return padded_topo, padded_feat

    @staticmethod
    def build_trigger_masks(
        group,
        max_num_nodes: int,
        num_features: int,
        device: torch.device | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The padded topology and feature masks of one trigger region.

        The topology mask exposes every pair within group but self-loops, the
        feature mask the rows in group; device None means the CPU.

        Returns:
            (topo_mask, feat_mask) of shapes [max_num_nodes, max_num_nodes]
            and [max_num_nodes, num_features].
        """
        group = list(group)

        topo_mask = torch.zeros(max_num_nodes, max_num_nodes, device=device)

        for node_id in group:

            topo_mask[node_id, group] = 1.0

            topo_mask[node_id, node_id] = 0.0

        feat_mask = torch.zeros(max_num_nodes, num_features, device=device)

        feat_mask[group] = 1.0

        return topo_mask, feat_mask

    def trigger_nodes(self, graph: Data) -> list[int] | None:
        """select_trigger_nodes on graph, cached by the graph's content."""
        digest = hashlib.sha256()

        for tensor in (graph.x, graph.edge_index):

            digest.update(str(tuple(tensor.shape)).encode())

            digest.update(tensor.detach().cpu().numpy().tobytes())

        key = digest.hexdigest()

        if key not in self._group_cache:

            self._group_cache[key] = DPSBATrigger.select_trigger_nodes(self.placement, graph, self.trigger_size)

        group = self._group_cache[key]

        return None if group is None else list(group)

    @torch.no_grad()
    def apply(self, graph: Data, device) -> Data | None:
        """Replace the trigger region of one graph with the generated trigger.

        Returns:
            The poisoned graph, or None when the graph exceeds max_num_nodes
            or has fewer than trigger_size nodes.
        """
        num_nodes = int(graph.num_nodes)

        if num_nodes > self.max_num_nodes:

            return None

        self.placement.to(device)

        group = self.trigger_nodes(graph)

        if group is None:

            return None

        toponet = self.toponet.to(device).eval()

        featnet = self.featnet.to(device).eval()

        adjacency = to_dense_adj(graph.edge_index, max_num_nodes=num_nodes).squeeze(0)

        adjacency, features = DPSBATrigger.clear_trigger_region(adjacency.to(device), graph.x.float().to(device), group)

        topo_input, feat_input = DPSBATrigger.generator_inputs(adjacency, features, self.max_num_nodes)

        topo_mask, feat_mask = DPSBATrigger.build_trigger_masks(group, self.max_num_nodes, self.num_features, device=device)

        generated_adjacency = toponet(topo_input, topo_mask, torch.tensor(self.topo_thrd, device=device), "sigmoid", "topo")

        generated_features = featnet(feat_input, feat_mask, None, self.feat_activation, "feat")

        edge_index, _ = dense_to_sparse(generated_adjacency[:num_nodes, :num_nodes] + adjacency)

        poisoned = Data(x=(generated_features[:num_nodes] + features).cpu(), edge_index=edge_index.cpu())

        edge_attr = getattr(graph, "edge_attr", None)

        if edge_attr is not None:

            attr_dim = edge_attr.shape[1] if edge_attr.dim() > 1 else 1

            poisoned.edge_attr = torch.zeros((edge_index.shape[1], attr_dim), dtype=edge_attr.dtype)

        return poisoned
